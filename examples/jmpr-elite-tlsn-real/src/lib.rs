//! Partner-side SDK for verifying REP `jmpr-elite/v3` proof bundles (real-response layout,
//! rep/REP_JMPR_REAL_LAYOUT_SPEC.md).
//!
//! This is the reusable core a partner (JMPR / Dunia) links or runs to decide
//! ELITE. Until now the entire pin-then-verify orchestration lived inside the
//! `partner-verify-v2` binary's `main()` and could not be imported; here it is a
//! single `verify_jmpr_elite()` returning a structured [`Verdict`] that both
//! the human CLI and the `--json` machine interface render.
//!
//! Trust model (unchanged): the partner pins the NOTARY's key, the guest program,
//! the thresholds, the expected host + layout profile per source, and the FX table. REP is not a party this
//! verifier has to believe about the member's data. Every policy check runs
//! BEFORE any cryptography; a failed policy check means the ZK proof is never
//! evaluated.
//!
//! Replay is left to the caller: `verify_jmpr_elite` takes a read-only
//! `is_fresh` predicate over attestation Uids and reports freshness as a check;
//! the caller records the Uids only after a granted verdict.

pub mod att;

/// How many currencies the policy's FX table holds (the guest's own bound).
pub const FX_N: usize = guest::FX_N;

use rep_bundle::{sha256, AttestedSource, ProgramDescriptor, ProofBundle, PublicInputs};
use serde::Serialize;

/// What the partner requires. These are the partner's own constants, passed into
/// the ZK verifier instead of the bundle's — so a tampered bundle cannot move a
/// threshold: the policy pin below establishes equality, and the proof is checked
/// against OUR values.
#[derive(Clone, Debug)]
pub struct Policy {
    pub min_total_cents: u64,
    pub premium_min_cents: u64,
    pub partner_id: [u8; 32],
    pub max_window_days: u64,
    /// Expected TLS host per source, exactly as the notary attested it.
    pub host_a: String,
    pub host_b: String,
    /// Layout profile per source (guest::PROFILE_BOOKING / PROFILE_AIRBNB); pinned
    /// with the host so a Booking attestation cannot be parsed under Airbnb rules.
    pub profile_a: u64,
    pub profile_b: u64,
    pub n_max: u64,
    /// FX table the guest converted with: `usd_cents = cents · micro / 1e6`. The
    /// bundle's table must equal this one byte for byte; rates are policy, not the
    /// prover's choice. Default: USD only — any other currency contributes 0.
    pub fx_codes: [[u8; 4]; guest::FX_N],
    pub fx_micro: [u64; guest::FX_N],
}

impl Policy {
    /// The agreed JMPR cohort policy (contract clause 3.1a, pure-travel path =
    /// 2 of 3 signals): annual (≤400-day) Booking + Airbnb travel spend in the
    /// low five figures AND at least one premium booking of US$2,000+.
    pub fn jmpr_elite() -> Self {
        let mut fx_codes = [[0u8; 4]; guest::FX_N]; fx_codes[0][..3].copy_from_slice(b"USD");
        let mut fx_micro = [0u64; guest::FX_N]; fx_micro[0] = guest::FX_USD_MICRO;
        Policy {
            min_total_cents: 1_500_000,   // signal (ii): low five figures
            premium_min_cents: 200_000,   // signal (iii): a booking ≥ $2,000
            partner_id: [0x4au8; 32],
            max_window_days: 400,
            host_a: "www.booking.com".into(),
            host_b: "www.airbnb.com".into(),
            profile_a: guest::PROFILE_BOOKING,
            profile_b: guest::PROFILE_AIRBNB,
            n_max: guest::N_MAX as u64,
            fx_codes, fx_micro,
        }
    }
    #[deprecated(note = "renamed to Policy::jmpr_elite (v3 layout)")]
    pub fn jmpr_elite_v2() -> Self { Self::jmpr_elite() }
}

/// One named policy/crypto check, in the order it was evaluated.
#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub name: String,
    pub pass: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// The full outcome, serialisable as JSON for a non-Rust caller.
#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    /// The single bit the partner acts on.
    pub granted: bool,
    /// Human-readable predicate the bundle proves.
    pub predicate: String,
    /// Hex program id (hash of the audited program descriptor). The partner must
    /// pin this against the value REP published for the audited guest.
    pub program_id: String,
    /// Dedupe / revoke key, present only when granted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grant_key: Option<String>,
    pub uid_a: String,
    pub uid_b: String,
    /// Every check, in evaluation order.
    pub checks: Vec<Check>,
    /// `Some(bool)` once the ZK proof was evaluated; `None` if a policy check
    /// short-circuited before any cryptography ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crypto_verified: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_ms: Option<u64>,
    /// First failing check's name when denied; `None` when granted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl Verdict {
    fn denied(predicate: String, program_id: String, uid_a: String, uid_b: String, checks: Vec<Check>) -> Self {
        let reason = checks.iter().find(|c| !c.pass).map(|c| c.name.clone());
        Verdict { granted: false, predicate, program_id, grant_key: None, uid_a, uid_b, checks, crypto_verified: None, verify_ms: None, reason }
    }
}

/// `bcs(Extension{ id: "rep.host", value: host })` — what the partner expects,
/// byte for byte, for a source. Pinned here; never taken from the bundle.
pub fn expected_ext(host: &str) -> ([u8; 32], u64) {
    let mut b = vec![8u8];
    b.extend_from_slice(b"rep.host");
    b.push(host.len() as u8);
    b.extend_from_slice(host.as_bytes());
    let mut o = [0u8; 32];
    o[..b.len()].copy_from_slice(&b);
    (o, b.len() as u64)
}

/// The audited program descriptor derived from a guest ELF. `program_id()` over
/// this is what pins the exact program the proof must have run.
pub fn audited_program(elf_sha256: [u8; 32]) -> ProgramDescriptor {
    ProgramDescriptor {
        elf_sha256,
        max_input_size: 8192,
        max_trusted_advice_size: 16384,
        max_untrusted_advice_size: 0,
        max_output_size: 4096,
        stack_size: 65536,
        heap_size: 262144,
        max_trace_length: 1048576,
        toolchain: "rust-1.95".into(),
        predicate: "jmpr-elite/v3".into(),
    }
}

/// Parse a 64-byte big-endian x‖y hex into the `[u64; 8]` limb layout the bundle
/// and guest use. Returns `None` on malformed input.
pub fn notary_from_hex(h: &str) -> Option<[u64; 8]> {
    let xy = hex::decode(h.trim()).ok()?;
    if xy.len() != 64 { return None; }
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&xy[..32]));
    q[4..].copy_from_slice(&be_to_limbs(&xy[32..]));
    Some(q)
}

fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut l = [0u8; 8];
        l.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(l);
    }
    out
}

fn to_arrays(src: &AttestedSource) -> ([[u8; 32]; guest::TC_ROWS], [[u8; 32]; guest::DEPTH], [u8; guest::DEPTH], [[u8; 32]; guest::DEPTH], [u8; guest::DEPTH]) {
    let mut tc = [[0u8; 32]; guest::TC_ROWS];
    for (i, r) in src.tc_bcs_rows.iter().take(guest::TC_ROWS).enumerate() { tc[i] = *r; }
    let mut tp = [[0u8; 32]; guest::DEPTH];
    for (i, r) in src.tc_path.iter().take(guest::DEPTH).enumerate() { tp[i] = *r; }
    let mut td = [0u8; guest::DEPTH];
    for (i, d) in src.tc_dirs.iter().take(guest::DEPTH).enumerate() { td[i] = *d; }
    let mut ep = [[0u8; 32]; guest::DEPTH];
    for (i, r) in src.ext_path.iter().take(guest::DEPTH).enumerate() { ep[i] = *r; }
    let mut ed = [0u8; guest::DEPTH];
    for (i, d) in src.ext_dirs.iter().take(guest::DEPTH).enumerate() { ed[i] = *d; }
    (tc, tp, td, ep, ed)
}

/// Verify a `jmpr-elite/v3` bundle against a partner policy and a trusted-notary
/// registry. Pure: it performs no replay side effects — pass `is_fresh` to
/// consult the caller's Uid registry, and record the Uids yourself only if the
/// returned verdict is `granted`.
///
/// `now_day` is days since the Unix epoch (UTC). The ZK proof is evaluated only
/// if every policy check passes.
pub fn verify_jmpr_elite(
    bundle_bytes: &[u8],
    elf: &[u8],
    policy: &Policy,
    trusted_notaries: &[[u64; 8]],
    now_day: u64,
    is_fresh: impl Fn(&[u8; 16]) -> bool,
) -> Result<Verdict, String> {
    let b = ProofBundle::decode(bundle_bytes).map_err(|e| format!("bundle decode: {e}"))?;
    let program_id_hex = hex::encode(b.program.program_id());

    let PublicInputs::JmprEliteV3 {
        subject_pairwise, partner_id, a, b: bb, profile_a, profile_b, notary_q,
        window_start_day, window_end_day, min_total_cents, premium_min_cents, fx_codes, fx_micro,
    } = b.inputs.clone()
    else {
        return Err(format!("wrong predicate: bundle carries {}, this verifier checks jmpr-elite/v3", b.program.predicate));
    };

    let predicate = b.predicate_text();
    let uid_a = hex::encode(a.uid);
    let uid_b = hex::encode(bb.uid);

    let expected = audited_program(sha256(elf));
    let mut checks: Vec<Check> = Vec::new();
    // a macro, not a closure, so it does not hold a mutable borrow of `checks`
    // across the `checks.iter()` read below.
    macro_rules! add { ($name:expr, $pass:expr, $detail:expr) => {
        checks.push(Check { name: ($name).into(), pass: $pass, detail: $detail });
    } }

    // 1. program identity
    let drift = expected.diff(&b.program);
    add!("program identity (ELF + memory config)", b.program.program_id() == expected.program_id(),
        if drift.is_empty() { String::new() } else { format!("drift: {}", drift.join("; ")) });

    // 2. notary key
    add!("notary key in trusted set", trusted_notaries.contains(&notary_q),
        if trusted_notaries.is_empty() { "no trusted notaries configured".into() } else { String::new() });
    add!("bundle q equals inputs.notary_q", b.q == notary_q, String::new());
    let mut snap = [0u64; 8];
    snap[..4].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_x));
    snap[4..].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_y));
    add!("envelope key snapshot equals notary_q", snap == notary_q, String::new());

    // 3. thresholds — signal (ii) annual spend, signal (iii) a premium booking
    add!("min_total", min_total_cents == policy.min_total_cents, format!("${:.0}", min_total_cents as f64 / 100.0));
    add!("premium_min", premium_min_cents == policy.premium_min_cents, format!("${:.0}", premium_min_cents as f64 / 100.0));

    // 4. window: bounded AND ends no later than today
    add!("window <= max days", window_end_day > window_start_day && window_end_day - window_start_day <= policy.max_window_days,
        format!("{} days", window_end_day.saturating_sub(window_start_day)));
    add!("window ends no later than today", window_end_day <= now_day + 1,
        format!("ends day {window_end_day}, today {now_day}"));

    // 5. host bytes + length pinned, per source
    let (exp_a, len_a) = expected_ext(&policy.host_a);
    let (exp_b, len_b) = expected_ext(&policy.host_b);
    add!(format!("source A host is {}", policy.host_a), a.ext_bcs == exp_a && a.ext_len == len_a, String::new());
    add!(format!("source B host is {}", policy.host_b), bb.ext_bcs == exp_b && bb.ext_len == len_b, String::new());

    add!("source A layout profile", profile_a == policy.profile_a, format!("{profile_a}"));
    add!("source B layout profile", profile_b == policy.profile_b, format!("{profile_b}"));
    // 5b. FX table is the policy's, byte for byte
    add!("fx table equals policy", fx_codes == policy.fx_codes && fx_micro == policy.fx_micro,
        policy.fx_codes.iter().zip(policy.fx_micro.iter()).filter(|(c, m)| c[0] != 0 && **m != 0)
            .map(|(c, m)| format!("{}={:.4}", String::from_utf8_lossy(&c[..3]), *m as f64 / 1e6)).collect::<Vec<_>>().join(","));
    // 6. records within N_MAX
    add!("records within N_MAX", (1..=policy.n_max).contains(&a.stays) && (1..=policy.n_max).contains(&bb.stays),
        format!("{} + {}", a.stays, bb.stays));

    // 7. partner id
    add!("partner_id is this partner", partner_id == policy.partner_id, format!("{}…", &hex::encode(partner_id)[..8]));

    // 8. did not panic
    add!("guest did not panic", !b.panicked, String::new());

    // 9. replay: both Uids unseen and distinct
    add!("attestation A unseen (Uid)", is_fresh(&a.uid), String::new());
    add!("attestation B unseen (Uid)", is_fresh(&bb.uid) && a.uid != bb.uid, String::new());

    if checks.iter().any(|c| !c.pass) {
        return Ok(Verdict::denied(predicate, program_id_hex, uid_a, uid_b, checks));
    }

    // ── cryptographic verification (only reached when every policy check passed) ──
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    let mem = jolt_sdk::MemoryConfig {
        heap_size: expected.heap_size, stack_size: expected.stack_size,
        max_input_size: expected.max_input_size, max_output_size: expected.max_output_size,
        max_trusted_advice_size: expected.max_trusted_advice_size, max_untrusted_advice_size: expected.max_untrusted_advice_size,
        ..Default::default()
    };
    let mut program = jolt_sdk::guest::program::Program::new(elf, &mem);
    let shared = guest::preprocess_shared_jmpr_elite_tlsn_real(&mut program).map_err(|e| format!("preprocess: {e:?}"))?;
    let prover_pp = guest::preprocess_prover_jmpr_elite_tlsn_real(shared.clone());
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_tlsn_real(shared, prover_pp.generators.to_verifier_setup(), Some(prover_pp.blindfold_setup()));
    let verify = guest::build_verifier_jmpr_elite_tlsn_real(verifier_pp);

    let ta_commitment = bincode::serde::decode_from_slice(&b.ta_commitment_bytes, rep_bundle::bincode_config())
        .map_err(|e| format!("commitment decode: {e}"))?.0;
    let proof = bincode::serde::decode_from_slice(&b.proof_bytes, rep_bundle::bincode_config())
        .map_err(|e| format!("proof decode: {e}"))?.0;

    // domain separators are protocol constants — computed here, never from the bundle
    let dom = |name: &str| -> [u8; 16] { let h: [u8; 32] = blake3::hash(name.as_bytes()).into(); let mut o = [0u8; 16]; o.copy_from_slice(&h[..16]); o };
    let dom_tc = dom("tlsn_core::transcript::TranscriptCommitment");
    let dom_ext = dom("Extension");
    let (tca, tpa, tda, epa, eda) = to_arrays(&a);
    let (tcb, tpb, tdb, epb, edb) = to_arrays(&bb);

    let t0 = std::time::Instant::now();
    // POLICY values and EXPECTED host bytes, never the bundle's — the pins above
    // established equality, so passing ours means a tampered bundle cannot win.
    let ok = verify(
        a.header_rows, tca, tpa, tda, a.ext_bcs, a.ext_len, epa, eda, a.stays, policy.profile_a,
        bb.header_rows, tcb, tpb, tdb, bb.ext_bcs, bb.ext_len, epb, edb, bb.stays, policy.profile_b,
        notary_q, dom_tc, dom_ext, exp_a, exp_b, len_a, len_b, policy.partner_id,
        window_start_day, window_end_day, policy.min_total_cents, policy.premium_min_cents,
        policy.fx_codes, policy.fx_micro,
        subject_pairwise, b.panicked, ta_commitment, proof,
    );
    let verify_ms = t0.elapsed().as_millis() as u64;
    add!("zk proof valid", ok, format!("{verify_ms} ms"));

    let granted = ok; // panic already gated above; ok implies the guest ran to a valid output
    let grant_key = granted.then(|| hex::encode(subject_pairwise));
    let reason = (!granted).then(|| "zk proof valid".to_string());

    Ok(Verdict {
        granted, predicate, program_id: program_id_hex, grant_key, uid_a, uid_b, checks,
        crypto_verified: Some(ok), verify_ms: Some(verify_ms), reason,
    })
}

/// Kept for existing callers; the verifier is the v3 one.
#[deprecated(note = "renamed to verify_jmpr_elite (v3 layout)")]
pub fn verify_jmpr_elite_v2(
    bundle_bytes: &[u8], elf: &[u8], policy: &Policy, trusted_notaries: &[[u64; 8]], now_day: u64,
    is_fresh: impl Fn(&[u8; 16]) -> bool,
) -> Result<Verdict, String> { verify_jmpr_elite(bundle_bytes, elf, policy, trusted_notaries, now_day, is_fresh) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_ext_matches_bcs_layout() {
        let (o, len) = expected_ext("www.booking.com");
        assert_eq!(len, 25); // 1 (id len) + 8 ("rep.host") + 1 (val len) + 15
        assert_eq!(o[0], 8);
        assert_eq!(&o[1..9], b"rep.host");
        assert_eq!(o[9], 15);
        assert_eq!(&o[10..25], b"www.booking.com");
    }

    #[test]
    fn notary_hex_roundtrips_to_limbs() {
        let q = [1u64, 2, 3, 4, 5, 6, 7, 8];
        // reserialize to be x‖y hex the way the verdict prints it, then parse back
        let mut xy = [0u8; 64];
        for i in 0..4 { xy[i * 8..i * 8 + 8].copy_from_slice(&q[3 - i].to_be_bytes()); }
        for i in 0..4 { xy[32 + i * 8..32 + i * 8 + 8].copy_from_slice(&q[4 + 3 - i].to_be_bytes()); }
        assert_eq!(notary_from_hex(&hex::encode(xy)), Some(q));
        assert_eq!(notary_from_hex("deadbeef"), None); // wrong length
    }

    // End-to-end, gated on artifacts. Set SDK_TEST_ELF and one of the bundles.
    //   SDK_TEST_ELF=<guest elf> SDK_TEST_GOOD=<bundle> SDK_TEST_NOTARY=<xy hex> cargo test -p jmpr-elite-tlsn-real granted
    #[test]
    fn granted_and_denied_end_to_end() {
        let (Ok(elf_p), Ok(notary_hex)) = (std::env::var("SDK_TEST_ELF"), std::env::var("SDK_TEST_NOTARY")) else {
            eprintln!("skip: set SDK_TEST_ELF + SDK_TEST_NOTARY (+ SDK_TEST_GOOD / SDK_TEST_ATTACK)"); return;
        };
        let elf = std::fs::read(&elf_p).unwrap();
        let policy = Policy::jmpr_elite_v2();
        let trusted = vec![notary_from_hex(&notary_hex).unwrap()];
        let now = 20_700u64;
        if let Ok(good) = std::env::var("SDK_TEST_GOOD") {
            let v = verify_jmpr_elite_v2(&std::fs::read(good).unwrap(), &elf, &policy, &trusted, now, |_| true).unwrap();
            assert!(v.granted, "good bundle must be granted: {:?}", v.reason);
            assert!(v.grant_key.is_some());
        }
        if let Ok(attack) = std::env::var("SDK_TEST_ATTACK") {
            let v = verify_jmpr_elite_v2(&std::fs::read(attack).unwrap(), &elf, &policy, &trusted, now, |_| true).unwrap();
            assert!(!v.granted, "attack bundle must be denied");
            assert_eq!(v.reason.as_deref(), Some("guest did not panic"));
        }
    }
}
