//! jolt-mobile — on-device Jolt prover for the REP HOTEL-TIER predicate.
//!
//! Proves `avg nightly rate > $X AND >= K stays each > $X/night` over a set of
//! hotel bookings whose per-booking amounts and night counts are all private,
//! with one notary secp256k1 signature over the whole set verified in-circuit.
//! Runs from a precompiled guest ELF (built on the Mac, bundled in the app) +
//! the transparent Dory SRS, so on the device only `prove` runs.
//!
//! `hotel_tier_selftest` bakes a fixed demo booking set + its notary signature so
//! the on-device proving cost can be benchmarked without a notary or a login flow.

use std::time::Instant;

use guest::{
    build_prover_hotel_tier_over, build_verifier_hotel_tier_over,
    commit_trusted_advice_hotel_tier_over, preprocess_prover_hotel_tier_over,
    preprocess_shared_hotel_tier_over, preprocess_verifier_hotel_tier_over,
};
use jolt_sdk::TrustedAdvice;

uniffi::setup_scaffolding!();

const N: usize = 16;

/// Result of an on-device proof attempt (exposed to Swift).
#[derive(Debug, Clone, uniffi::Record)]
pub struct JoltProof {
    pub valid: bool,
    pub cycles: u64,
    pub prove_ms: u64,
    pub verify_ms: u64,
    /// Resident size in bytes: `peak` is sampled across the proving window,
    /// `before` is the value just before proving starts. Both are process-wide
    /// (on iOS that includes UI/WebKit/TLSN), so the DELTA is the figure that
    /// describes the prover itself.
    pub peak_rss_bytes: u64,
    pub rss_before_bytes: u64,
    /// The serialized `ProofBundle` — the artifact a partner downloads and
    /// verifies. Empty only if serialization failed. Roughly 79 KB.
    ///
    /// Without this the proof never leaves the process: `verify()` consumes it
    /// and all the caller gets is a boolean, i.e. the app asserting something
    /// about itself rather than an artifact anyone else can check.
    pub bundle: Vec<u8>,
}

/// CURRENT resident size of this process, in bytes.
///
/// NOT `getrusage(ru_maxrss)`: that is a high-water mark which never decreases,
/// so in a long-lived app that already peaked during the WebKit login / TLSN work
/// the prover's allocations stay under the old mark and the delta reads as zero.
/// `MACH_TASK_BASIC_INFO.resident_size` is the live value, which a sampler can
/// peak over the proving window.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn current_rss_bytes() -> u64 {
    const MACH_TASK_BASIC_INFO: u32 = 20;
    const MACH_TASK_BASIC_INFO_COUNT: u32 = 12; // sizeof(struct) / sizeof(natural_t)

    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [i32; 2],
        system_time: [i32; 2],
        policy: i32,
        suspend_count: i32,
    }

    extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: u32, out: *mut i32, count: *mut u32) -> i32;
    }

    unsafe {
        let mut info = MachTaskBasicInfo::default();
        let mut count = MACH_TASK_BASIC_INFO_COUNT;
        let rc = task_info(
            mach_task_self_,
            MACH_TASK_BASIC_INFO,
            &mut info as *mut _ as *mut i32,
            &mut count,
        );
        if rc != 0 { 0 } else { info.resident_size }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn current_rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        .map(|pages| pages * 4096)
        .unwrap_or(0)
}

/// 32 big-endian bytes → `[u64; 4]` little-endian limb order.
fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

fn hex_to_vec(h: &str) -> Vec<u8> {
    (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect()
}

/// Prove the hotel-tier predicate from a precompiled guest ELF. All booking data
/// and the signature are private; only public inputs + the commitment reach the
/// verifier.
#[allow(clippy::too_many_arguments)]
pub fn prove_hotel_tier(
    elf: &[u8],
    amounts: [u64; N],
    nights: [u64; N],
    subject: [u8; 20],
    tag: [u8; 8],
    q: [u64; 8],
    top_k: u64,
    top_k_sum_min: u64,
    min_nights: u64,
    min_long_stays: u64,
    r: [u64; 4],
    s: [u64; 4],
) -> JoltProof {
    // The deterministic URS must exist BEFORE preprocessing: otherwise dory-pcs
    // samples generators from OsRng on THIS device and no verifier anywhere can
    // reproduce them, making the proof unverifiable off-device by construction.
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);

    let mem = common::jolt_device::MemoryConfig { heap_size: 131072, ..Default::default() };
    let mut program = jolt_sdk::guest::program::Program::new(elf, &mem);

    let shared = preprocess_shared_hotel_tier_over(&mut program).unwrap();
    let prover_pp = preprocess_prover_hotel_tier_over(shared.clone());
    let verifier_pp = preprocess_verifier_hotel_tier_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );

    let (ta_commitment, ta_hint) = commit_trusted_advice_hotel_tier_over(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = build_prover_hotel_tier_over(program, prover_pp.clone());
    let verify = build_verifier_hotel_tier_over(verifier_pp);

    // Sample resident size across the proving window so the reported peak is
    // actually attributable to the prover rather than to whatever the app did earlier.
    let rss_before_bytes = current_rss_bytes();
    let sampler_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampled_peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(rss_before_bytes));
    let sampler = {
        let stop = sampler_stop.clone();
        let peak = sampled_peak.clone();
        std::thread::spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                peak.fetch_max(current_rss_bytes(), std::sync::atomic::Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            peak.fetch_max(current_rss_bytes(), std::sync::atomic::Ordering::Relaxed);
        })
    };
    let t0 = Instant::now();
    let (output, proof, io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        subject,
        tag,
        q,
        top_k,
        top_k_sum_min,
        min_nights,
        min_long_stays,
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    let prove_ms = t0.elapsed().as_millis() as u64;
    sampler_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = sampler.join();
    let peak_rss_bytes_v = sampled_peak.load(std::sync::atomic::Ordering::Relaxed);
    let cycles = proof.trace_length as u64;
    let panicked = io.panic;

    // Serialize BEFORE verify(), which consumes `proof`.
    let cfg = rep_bundle::bincode_config();
    let proof_bytes = bincode::serde::encode_to_vec(&proof, cfg).unwrap_or_default();
    let ta_commitment_bytes =
        bincode::serde::encode_to_vec(&verifier_ta_commitment, cfg).unwrap_or_default();
    let program = rep_bundle::ProgramDescriptor {
        elf_sha256: rep_bundle::sha256(elf),
        max_input_size: 4096,
        max_trusted_advice_size: 4096,
        max_untrusted_advice_size: 4096,
        max_output_size: 4096,
        stack_size: 4096,
        heap_size: 131072,
        max_trace_length: 524288,
        toolchain: "rust-1.95".into(),
        predicate: "hotel-elite-tier/v1".into(),
    };
    let bundle = bincode::serde::encode_to_vec(
        &rep_bundle::ProofBundleV2 {
            version: rep_bundle::BUNDLE_VERSION_V2,
            program,
            subject,
            tag,
            q,
            top_k,
            top_k_sum_min,
            min_nights,
            min_long_stays,
            panicked,
            ta_commitment_bytes,
            proof_bytes,
        },
        cfg,
    )
    .unwrap_or_default();

    let t1 = Instant::now();
    let verified = verify(
        subject, tag, q, top_k, top_k_sum_min, min_nights, min_long_stays,
        output, panicked, verifier_ta_commitment, proof,
    );
    let verify_ms = t1.elapsed().as_millis() as u64;

    JoltProof {
        valid: verified && !panicked,
        cycles,
        prove_ms,
        verify_ms,
        peak_rss_bytes: peak_rss_bytes_v,
        rss_before_bytes,
        bundle,
    }
}

/// UniFFI entry point for REAL data: prove the hotel-tier predicate over a set of
/// stays (per-stay amount + nights), a notary signature over the whole set, and
/// public thresholds. Amounts/nights/sig stay private; verifier sees only the
/// public inputs + the commitment.
///
/// * `amounts_cents` / `nights` – up to 16 entries each (padded with 0 to 16).
/// * `sig`       – 64 bytes, notary secp256k1 sig `r(32 BE) ‖ s(32 BE)` over
///                 SHA256(amounts[16×8 LE] ‖ nights[16×8 LE] ‖ subject ‖ tag).
/// * `pubkey_xy` – 64 bytes notary pubkey `X(32 BE) ‖ Y(32 BE)`.
#[uniffi::export]
#[allow(clippy::too_many_arguments)]
pub fn prove_hotel_tier_ffi(
    elf: Vec<u8>,
    amounts_cents: Vec<u64>,
    nights: Vec<u64>,
    subject: Vec<u8>,
    tag: Vec<u8>,
    top_k: u64,
    top_k_sum_min: u64,
    min_nights: u64,
    min_long_stays: u64,
    sig: Vec<u8>,
    pubkey_xy: Vec<u8>,
) -> JoltProof {
    let mut amounts = [0u64; N];
    let mut nts = [0u64; N];
    for (i, v) in amounts_cents.into_iter().take(N).enumerate() { amounts[i] = v; }
    for (i, v) in nights.into_iter().take(N).enumerate() { nts[i] = v; }
    let subject: [u8; 20] = subject.as_slice().try_into().expect("subject must be 20 bytes");
    let tag: [u8; 8] = tag.as_slice().try_into().expect("tag must be 8 bytes");
    assert_eq!(sig.len(), 64, "sig must be 64 bytes (r||s)");
    assert_eq!(pubkey_xy.len(), 64, "pubkey must be 64 bytes (X||Y)");

    let r = be_to_limbs(&sig[0..32]);
    let s = be_to_limbs(&sig[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_hotel_tier(&elf, amounts, nts, subject, tag, q, top_k, top_k_sum_min, min_nights, min_long_stays, r, s)
}

/// Baked demo booking set + notary signature (over the placeholder key). Lets the
/// device benchmark the real hotel-tier prover with no notary / no login flow.
/// Demo: 5 stays at $200/$160/$250/$100/$180 per night → avg $180, 4 stays >$150.
/// Predicate: avg > $150 AND >= 3 stays each > $150/night → valid.
#[uniffi::export]
pub fn hotel_tier_selftest(elf: Vec<u8>) -> JoltProof {
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    for (i, (a, n)) in [(60000u64, 3u64), (32000, 2), (50000, 2), (20000, 2), (18000, 1)]
        .into_iter().enumerate()
    {
        amounts[i] = a;
        nights[i] = n;
    }
    let subject: [u8; 20] =
        hex_to_vec("00112233445566778899aabbccddeeff00112233").try_into().unwrap();
    let tag: [u8; 8] = *b"hotel\0\0\0";
    // top-3 rates $200/$160/$250 → Σ = $610; bar Σ > $450 (avg > $150/night).
    let top_k = 3u64;
    let top_k_sum_min = 45000u64;
    let min_nights = 2u64;
    let min_long_stays = 3u64;

    let sig = hex_to_vec("aed3798480c7584c6c208dbd9db1c5a10a2fafe40a38fb10977a6ca442e64e8c1c6fd50144910128280485bd5fea8e67a5ea1ebfca30512165f2103c3da16bc3");
    let pubkey_xy = hex_to_vec("79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8");

    let r = be_to_limbs(&sig[0..32]);
    let s = be_to_limbs(&sig[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_hotel_tier(&elf, amounts, nights, subject, tag, q, top_k, top_k_sum_min, min_nights, min_long_stays, r, s)
}


// ── v2 (jmpr-elite/tlsn) selftest: measure the notary-anchored guest on device ──
use guest_v2::{
    build_prover_jmpr_elite_tlsn_real, build_verifier_jmpr_elite_tlsn_real,
    commit_trusted_advice_jmpr_elite_tlsn_real, preprocess_prover_jmpr_elite_tlsn_real,
    preprocess_shared_jmpr_elite_tlsn_real, preprocess_verifier_jmpr_elite_tlsn_real,
};

/// Prove the v2 (notary-anchored, batched-signature, ~2^20) guest from a flat
/// input blob produced by the jmpr-elite-tlsn-real host (INPUTS_OUT). This is
/// the P4.1 phone measurement: real tlsn attestation bytes, 2^20 bucket, on the
/// device. Returns the same JoltProof timing record as hotel_tier.
/// Build an `AttestedSource` from a flat `Src` input row, mirroring the host's
/// `to_source` so the on-device bundle matches the desktop issuer's layout.
/// NOT a uniffi export — a plain helper (it takes/returns non-FFI types).
fn src_to_source(s: &guest_v2::inputs::Src, ext_len: u64) -> rep_bundle::AttestedSource {
    let mut uid = [0u8; 16];
    uid.copy_from_slice(&s.hdr[0][..16]);
    rep_bundle::AttestedSource {
        uid, header_rows: s.hdr, sig_r: s.r, sig_s: s.s, stays: s.stays,
        tc_bcs_rows: s.tc_bcs.to_vec(), tc_path: s.tc_path.to_vec(), tc_dirs: s.tc_dirs.to_vec(),
        ext_bcs: s.ext_bcs, ext_len, ext_path: s.ext_path.to_vec(), ext_dirs: s.ext_dirs.to_vec(),
    }
}


/// Assemble the guest inputs ON THE PHONE from two attestation records (the JSON
/// `rep-prover::attestation_guest_json` emits right after `notarize_commit`):
/// Booking as `att_a`, Airbnb as `att_b`.
///
/// The POLICY rides in as arguments — thresholds in cents and the FX table as
/// `[["USD",1000000],["EUR",1080000],…]` (micro-USD per unit). They are public
/// inputs to the guest, not part of the circuit, so changing them keeps the same
/// `program_id`; the partner pins the identical values when it verifies. A
/// currency absent from the table contributes 0 and can never be the premium
/// booking — fail-closed, since a rate the circuit cannot audit must not count.
/// `holder_secret` (32 B) never leaves the device; `partner_id` is public.
/// Returns bincode(V3Inputs) for [`jmpr_tlsn_prove`]. Errors on any malformed
/// record instead of panicking across the FFI.
/// FFI-safe error for input assembly.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum JoltError {
    #[error("input: {0}")]
    Input(String),
}

#[uniffi::export]
pub fn jmpr_tlsn_inputs(att_a_json: String, att_b_json: String, holder_secret: Vec<u8>, partner_id: Vec<u8>,
                        window_start_day: u64, window_end_day: u64,
                        min_total_cents: u64, premium_min_cents: u64, fx_json: String) -> Result<Vec<u8>, JoltError> {
    use jmpr_elite_tlsn_real::att::{att_from_json, build_inputs, fx_table_from};
    let hs: [u8; 32] = holder_secret.as_slice().try_into().map_err(|_| JoltError::Input("holder_secret must be 32 bytes".into()))?;
    let pid: [u8; 32] = partner_id.as_slice().try_into().map_err(|_| JoltError::Input("partner_id must be 32 bytes".into()))?;
    let r = std::panic::catch_unwind(|| {
        let a = att_from_json(&att_a_json); let b = att_from_json(&att_b_json);
        let fx = fx_table_from(&fx_json);
        let v = build_inputs(&a, &b, hs, pid, window_start_day, window_end_day, min_total_cents, premium_min_cents, fx);
        bincode::serde::encode_to_vec(&v, rep_bundle::bincode_config()).expect("encode V3Inputs")
    });
    r.map_err(|e| JoltError::Input(match e.downcast_ref::<String>() { Some(s) => s.clone(), None => match e.downcast_ref::<&str>() { Some(s) => s.to_string(), None => "attestation record rejected".into() } }))
}

/// Prove + verify + bundle from assembled inputs. Same body as the selftest —
/// the selftest IS this path on bundled inputs.
/// What the predicate WOULD see, computed outside the circuit from the same
/// inputs. A `valid=false` proof is a correct answer with no explanation; this
/// says what the account was short of (aggregate only — never a single amount).
#[uniffi::export]
pub fn jmpr_tlsn_preflight(inputs: Vec<u8>) -> String {
    use guest_v2::inputs::V3Inputs;
    let Ok((v, _)) = bincode::serde::decode_from_slice::<V3Inputs, _>(&inputs, rep_bundle::bincode_config()) else {
        return "preflight: inputs do not decode".into();
    };
    let s = guest_v2::preflight::run(&v);
    format!(
        "records={} (booking={} airbnb={} unparsed={}) in_window={} unpriced={} total=${:.2} max=${:.2} need_total=${:.2} need_premium=${:.2} window=[{},{}) days_seen=[{},{}] => {}",
        s.records, s.a_records, s.b_records, s.parse_failed, s.in_window, s.unpriced,
        s.total_usd_cents as f64 / 100.0, s.max_usd_cents as f64 / 100.0,
        v.min_total as f64 / 100.0, v.premium_min as f64 / 100.0,
        v.window_start_day, v.window_end_day, s.first_day, s.last_day,
        if s.total_usd_cents >= v.min_total && s.max_usd_cents >= v.premium_min { "PASS" }
        else if s.total_usd_cents < v.min_total { "FAIL: total below min" }
        else { "FAIL: no premium booking" },
    )
}

#[uniffi::export]
pub fn jmpr_tlsn_prove(elf: Vec<u8>, inputs: Vec<u8>) -> JoltProof { jmpr_tlsn_selftest(elf, inputs) }

#[uniffi::export]
pub fn jmpr_tlsn_selftest(elf: Vec<u8>, inputs: Vec<u8>) -> JoltProof {
    use guest_v2::inputs::V3Inputs;
    let v: V3Inputs = bincode::serde::decode_from_slice(&inputs, rep_bundle::bincode_config())
        .expect("decode V3Inputs").0;

    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    // v2 guest memory config: heap 262144, trace 1048576.
    let mem = common::jolt_device::MemoryConfig { heap_size: 262144, ..Default::default() };
    let mut program = jolt_sdk::guest::program::Program::new(&elf, &mem);
    let shared = preprocess_shared_jmpr_elite_tlsn_real(&mut program).unwrap();
    let prover_pp = preprocess_prover_jmpr_elite_tlsn_real(shared.clone());
    let verifier_pp = preprocess_verifier_jmpr_elite_tlsn_real(
        shared, prover_pp.generators.to_verifier_setup(), Some(prover_pp.blindfold_setup()));

    macro_rules! ta { ($x:expr) => { TrustedAdvice::new($x) }; }
    let (a, b) = (v.a.clone(), v.b.clone());
    let (tac, hint) = commit_trusted_advice_jmpr_elite_tlsn_real(
        ta!(a.r), ta!(a.s), ta!(a.bytes), ta!(a.blinder), ta!(a.ry),
        ta!(b.r), ta!(b.s), ta!(b.bytes), ta!(b.blinder), ta!(b.ry),
        ta!(v.holder_secret), ta!(v.subject_root), &prover_pp);
    // Convert to the verifier commitment from the SAME commitment prove uses —
    // commit_trusted_advice samples blinding, so re-committing would not match.
    let vtac = tac.clone().map(<jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier);
    let prove = build_prover_jmpr_elite_tlsn_real(program, prover_pp.clone());

    let rss_before_bytes = current_rss_bytes();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(rss_before_bytes));
    let sampler = { let s = stop.clone(); let pk = peak.clone();
        std::thread::spawn(move || { while !s.load(std::sync::atomic::Ordering::Relaxed) {
            pk.fetch_max(current_rss_bytes(), std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(50)); }
            pk.fetch_max(current_rss_bytes(), std::sync::atomic::Ordering::Relaxed); }) };
    let t0 = Instant::now();
    let (out, proof, io) = prove(
        a.hdr, ta!(a.r), ta!(a.s), a.tc_bcs, a.tc_path, a.tc_dirs, a.ext_bcs, a.ext_len, a.ext_path, a.ext_dirs, a.stays, a.profile, ta!(a.bytes), ta!(a.blinder), ta!(a.ry),
        b.hdr, ta!(b.r), ta!(b.s), b.tc_bcs, b.tc_path, b.tc_dirs, b.ext_bcs, b.ext_len, b.ext_path, b.ext_dirs, b.stays, b.profile, ta!(b.bytes), ta!(b.blinder), ta!(b.ry),
        v.q, v.dom_tc, v.dom_ext, v.expected_ext_a, v.expected_ext_b, v.expected_len_a, v.expected_len_b,
        ta!(v.holder_secret), ta!(v.subject_root), v.partner_id,
        v.window_start_day, v.window_end_day, v.min_total, v.premium_min, v.fx_codes, v.fx_micro,
        tac, hint);
    let prove_ms = t0.elapsed().as_millis() as u64;
    stop.store(true, std::sync::atomic::Ordering::Relaxed); let _ = sampler.join();
    let peak_rss_bytes = peak.load(std::sync::atomic::Ordering::Relaxed);
    let cycles = proof.trace_length as u64;

    // Assemble the partner-facing bundle (ProofBundle / JmprEliteV3) BEFORE
    // verify() consumes `proof` and `vtac`. Same shape as the desktop issuer
    // (issued_at / nonce / proof bytes differ per run), so `partner-verify-v2`
    // accepts it and the app can upload it to the blob store.
    let cfg = rep_bundle::bincode_config();
    let proof_bytes = bincode::serde::encode_to_vec(&proof, cfg).unwrap_or_default();
    let ta_commitment_bytes = bincode::serde::encode_to_vec(&vtac, cfg).unwrap_or_default();
    let program_desc = rep_bundle::ProgramDescriptor {
        elf_sha256: rep_bundle::sha256(&elf),
        max_input_size: 8192, max_trusted_advice_size: 16384, max_untrusted_advice_size: 0,
        max_output_size: 4096, stack_size: 65536, heap_size: 262144, max_trace_length: 1048576,
        toolchain: "rust-1.95".into(), predicate: "jmpr-elite/v3".into(),
    };
    let mut px = [0u8; 32];
    let mut py = [0u8; 32];
    for (i, limb) in v.q.iter().enumerate() {
        let (arr, k) = if i < 4 { (&mut px, i) } else { (&mut py, i - 4) };
        arr[(3 - k) * 8..(4 - k) * 8].copy_from_slice(&limb.to_be_bytes());
    }
    let issued_at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&rep_bundle::sha256(&proof_bytes)[..16]);
    let bundle = bincode::serde::encode_to_vec(
        &rep_bundle::ProofBundle {
            version: rep_bundle::BUNDLE_VERSION,
            program: program_desc,
            inputs: rep_bundle::PublicInputs::JmprEliteV3 {
                subject_pairwise: out, partner_id: v.partner_id,
                a: src_to_source(&v.a, v.expected_len_a), b: src_to_source(&v.b, v.expected_len_b),
                profile_a: v.a.profile, profile_b: v.b.profile,
                notary_q: v.q, window_start_day: v.window_start_day, window_end_day: v.window_end_day,
                min_total_cents: v.min_total, premium_min_cents: v.premium_min,
                fx_codes: v.fx_codes, fx_micro: v.fx_micro,
            },
            q: v.q,
            envelope: rep_bundle::Envelope { signer_pubkey_x: px, signer_pubkey_y: py, issued_at, nonce },
            panicked: io.panic, ta_commitment_bytes, proof_bytes,
        },
        cfg,
    ).unwrap_or_default();

    let verify = build_verifier_jmpr_elite_tlsn_real(verifier_pp);
    let t1 = Instant::now();
    let verified = verify(
        a.hdr, a.tc_bcs, a.tc_path, a.tc_dirs, a.ext_bcs, a.ext_len, a.ext_path, a.ext_dirs, a.stays, a.profile,
        b.hdr, b.tc_bcs, b.tc_path, b.tc_dirs, b.ext_bcs, b.ext_len, b.ext_path, b.ext_dirs, b.stays, b.profile,
        v.q, v.dom_tc, v.dom_ext, v.expected_ext_a, v.expected_ext_b, v.expected_len_a, v.expected_len_b, v.partner_id,
        v.window_start_day, v.window_end_day, v.min_total, v.premium_min, v.fx_codes, v.fx_micro,
        out, io.panic, vtac, proof);
    let verify_ms = t1.elapsed().as_millis() as u64;
    // A proof of a PANICKED run also "verifies" — it faithfully proves the guest
    // ran and trapped. The predicate is enforced by assert!(ok), so a
    // non-qualifying run panics; valid must therefore require !io.panic, exactly
    // as hotel_tier does and as partner_verify_v2 checks separately.
    let valid = verified && !io.panic;

    JoltProof { valid, cycles, prove_ms, verify_ms, peak_rss_bytes, rss_before_bytes, bundle }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ELF_PATH: &str = "/tmp/jolt-guest-targets/hotel-tier-zk-guest-hotel_tier_over/riscv64imac-unknown-none-elf/release/hotel-tier-zk-guest";

    #[test]
    fn selftest_from_precompiled_elf() {
        let elf = std::fs::read(ELF_PATH).expect("guest ELF (run hotel-tier-zk first)");
        let res = hotel_tier_selftest(elf);
        println!(
            "FFI hotel-tier: valid={} cycles={} prove_ms={} verify_ms={}",
            res.valid, res.cycles, res.prove_ms, res.verify_ms
        );
        assert!(res.valid);
    }
}

#[cfg(test)]
mod v2_selftest {
    use super::*;
    #[test]
    fn jmpr_tlsn_selftest_desktop() {
        // Same ELF + inputs the device will use; confirms the FFI logic before
        // the iOS cross-build. Skips if the artifacts are absent.
        let elf_p = "/tmp/jolt-guest-targets/jmpr-elite-tlsn-real-guest-jmpr_elite_tlsn_real/riscv64imac-unknown-none-elf/release/jmpr-elite-tlsn-real-guest";
        let in_p = std::env::var("V2_INPUTS").unwrap_or_default();
        if in_p.is_empty() || !std::path::Path::new(elf_p).exists() { eprintln!("skip: set V2_INPUTS + build the guest"); return; }
        let elf = std::fs::read(elf_p).unwrap();
        let inputs = std::fs::read(&in_p).unwrap();
        let r = jmpr_tlsn_selftest(elf, inputs);
        eprintln!("v2 selftest: valid={} cycles={} prove_ms={} verify_ms={} peak_rss={} MiB bundle={} B",
            r.valid, r.cycles, r.prove_ms, r.verify_ms, r.peak_rss_bytes / 1048576, r.bundle.len());
        assert!(r.valid, "v2 proof must verify");
        assert!(!r.bundle.is_empty(), "FFI must emit a partner-facing bundle");
        if let Ok(p) = std::env::var("V2_BUNDLE_OUT") { std::fs::write(&p, &r.bundle).unwrap(); }
    }
}

#[cfg(test)]
mod v3_inputs {
    use super::*;
    /// The phone-side assembler must produce what the desktop host produces from
    /// the same records: decodes, right profiles/stays, and (with the ELF) proves.
    #[test]
    fn inputs_from_fixture_records() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/jmpr-elite-tlsn-real/fixtures/");
        let a = std::fs::read_to_string(format!("{dir}att_booking_v3.json")).unwrap();
        let b = std::fs::read_to_string(format!("{dir}att_airbnb_v3.json")).unwrap();
        let usd = r#"[["USD",1000000]]"#.to_string();
        let bytes = jmpr_tlsn_inputs(a.clone(), b.clone(), vec![9u8; 32], vec![0x4au8; 32], 20_089, 20_454, 1_500_000, 200_000, usd.clone()).expect("assemble");
        let v: guest_v2::inputs::V3Inputs = bincode::serde::decode_from_slice(&bytes, rep_bundle::bincode_config()).unwrap().0;
        assert_eq!((v.a.profile, v.b.profile, v.a.stays, v.b.stays), (1, 2, 3, 3));
        assert_eq!(&v.fx_codes[0][..3], b"USD");
        assert!(jmpr_tlsn_inputs(a.clone(), b.clone(), vec![9u8; 31], vec![0x4au8; 32], 0, 1, 1, 1, usd.clone()).is_err(), "short secret rejected");
        assert!(jmpr_tlsn_inputs("{}".into(), b.clone(), vec![9u8; 32], vec![0x4au8; 32], 0, 1, 1, 1, usd.clone()).is_err(), "malformed record rejected, not a panic");
        // a multi-currency table lands in the inputs as the guest reads it
        let multi = r#"[["USD",1000000],["EUR",1080000],["IDR",61]]"#.to_string();
        let m = jmpr_tlsn_inputs(a, b, vec![9u8; 32], vec![0x4au8; 32], 20_089, 20_454, 200_000, 20_000, multi).expect("assemble multi");
        let mv: guest_v2::inputs::V3Inputs = bincode::serde::decode_from_slice(&m, rep_bundle::bincode_config()).unwrap().0;
        assert_eq!(&mv.fx_codes[1][..3], b"EUR");
        assert_eq!(mv.fx_micro[2], 61);
        assert_eq!((mv.min_total, mv.premium_min), (200_000, 20_000));
        if let Ok(elf) = std::env::var("JMPR_TLSN_ELF") {
            let r = jmpr_tlsn_prove(std::fs::read(elf).unwrap(), bytes);
            assert!(r.valid && !r.bundle.is_empty(), "prove from phone-assembled inputs");
        }
    }
}
