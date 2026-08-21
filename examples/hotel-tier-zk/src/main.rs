//! REP × Jolt — HOTEL-TIER proof (partner "hotel rooms > $150/night"), amounts hidden.
//!
//! Proves over a set of hotel bookings (per-booking amount + nights all private):
//!   top-K stays by nightly rate average above a bar  AND  >= min_long_stays
//!   stays of >= min_nights nights,
//! with ONE notary signature over the whole set. Build with `--features jolt-sdk/zk`.
//!
//! Also emits the FFI material (sig / pubkey hex over the demo set) so the iOS
//! self-test can bake it in and benchmark the same proof on-device.

use std::time::Instant;
use tracing::info;

use rep_bundle::{bincode_config, sha256, ProgramDescriptor, ProofBundleV2, BUNDLE_VERSION_V2};

/// Peak RSS (host-only benchmark helper; the shared crate stays free of libc).
fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) != 0 { return 0; }
        let v = ru.ru_maxrss as u64;
        if cfg!(any(target_os = "macos", target_os = "ios")) { v } else { v * 1024 }
    }
}

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;

const N: usize = 16;
// Demo notary signing key — PLACEHOLDER (scalar = 1). Never commit a real key.
const NOTARY_PRIV: &str = "0000000000000000000000000000000000000000000000000000000000000001";

fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

/// Canonical blob the notary signs: amounts(16×8 LE) ‖ nights(16×8 LE) ‖ subject(20) ‖ tag(8).
fn build_blob(amounts: &[u64; N], nights: &[u64; N], subject: &[u8; 20], tag: &[u8; 8]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(N * 8 + N * 8 + 20 + 8);
    for a in amounts { blob.extend_from_slice(&a.to_le_bytes()); }
    for n in nights { blob.extend_from_slice(&n.to_le_bytes()); }
    blob.extend_from_slice(subject);
    blob.extend_from_slice(tag);
    blob
}

pub fn main() {
    tracing_subscriber::fmt::init();

    // ---- SYNTHETIC demo stays (all PRIVATE) ----
    // Deliberately NOT a real person's booking history: this file is public, and
    // per-stay amounts + hotel names + dates are exactly what the predicate exists
    // to hide. Round numbers, chosen to exercise both clauses:
    //   top-3 nightly rates $250 + $120 + $90 = $460 > 3 x $100  -> clause 1 holds
    //   stays of >= 4 nights: 5                                  -> clause 2 holds
    // The on-device run against real Booking/Airbnb data lives in the app, never here.
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let demo: [(u64, u64); 9] = [
        (25000, 1),  // $250.00 /  1n = $250.00/night
        (36000, 4),  // $360.00 /  4n = $ 90.00/night
        (12000, 1),  // $120.00 /  1n = $120.00/night
        (15000, 3),  // $150.00 /  3n = $ 50.00/night
        (20000, 5),  // $200.00 /  5n = $ 40.00/night
        (18000, 5),  // $180.00 /  5n = $ 36.00/night
        (10000, 3),  // $100.00 /  3n = $ 33.33/night
        (21000, 6),  // $210.00 /  6n = $ 35.00/night
        (60000, 30), // $600.00 / 30n = $ 20.00/night
    ];
    for (i, (a, n)) in demo.iter().enumerate() { amounts[i] = *a; nights[i] = *n; }

    let subject: [u8; 20] = hex::decode("00112233445566778899aabbccddeeff00112233")
        .unwrap().try_into().unwrap();
    let tag: [u8; 8] = *b"hotel\0\0\0";
    // Partner policy — FIXED constants, never derived from the customer's data
    // (a threshold computed from the witnesses would leak them right back out).
    let top_k: u64 = std::env::var("TOP_K")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let top_k_sum_min: u64 = std::env::var("TOP_K_SUM_MIN")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(30000);      // $100/night x 3
    let min_nights: u64 = std::env::var("MIN_NIGHTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(4);          // "Stay 4 Pay 3"
    let min_long_stays: u64 = std::env::var("MIN_LONG_STAYS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(3);

    // Notary signs the whole set once.
    let blob = build_blob(&amounts, &nights, &subject, &tag);
    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let sig: Signature = sk.sign(&blob);
    let sb = sig.to_bytes();
    let r = be_to_limbs(&sb[0..32]); // PRIVATE
    let s = be_to_limbs(&sb[32..64]); // PRIVATE
    let ep = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8]; // public
    q[0..4].copy_from_slice(&be_to_limbs(ep.x().unwrap()));
    q[4..8].copy_from_slice(&be_to_limbs(ep.y().unwrap()));

    // Emit FFI material for the iOS self-test to bake in.
    eprintln!("DEMO_SIG_HEX={}", hex::encode(&sb));
    eprintln!("DEMO_PUBKEY_XY_HEX={}{}",
        hex::encode(ep.x().unwrap()), hex::encode(ep.y().unwrap()));
    eprintln!("DEMO_SUBJECT_HEX={}", hex::encode(&subject));
    eprintln!("DEMO_AMOUNTS={:?}", &amounts[..5]);
    eprintln!("DEMO_NIGHTS={:?}", &nights[..5]);

    // ---- Jolt ----
    // Deterministic URS must be in place BEFORE preprocessing, else dory-pcs
    // generates a random one and no other machine can reproduce it.
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_hotel_tier_over(target_dir);
    let shared = guest::preprocess_shared_hotel_tier_over(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_hotel_tier_over(shared.clone());
    #[cfg(not(feature = "zk"))]
    let blindfold_setup = None;
    #[cfg(feature = "zk")]
    let blindfold_setup = Some(prover_pp.blindfold_setup());
    let verifier_pp = guest::preprocess_verifier_hotel_tier_over(
        shared, prover_pp.generators.to_verifier_setup(), blindfold_setup,
    );

    // Private witnesses in the guest fn's TrustedAdvice order: amounts, nights, r, s.
    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_hotel_tier_over(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_hotel_tier_over(program, prover_pp.clone());
    let verify = guest::build_verifier_hotel_tier_over(verifier_pp);

    let rss_before = peak_rss_bytes();
    let now = Instant::now();
    let (output, proof, program_io) = prove(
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
    let rss_peak = peak_rss_bytes();
    info!("Prover runtime: {} ms, trace_length: {}", now.elapsed().as_millis(), proof.trace_length);
    info!(
        "PROVER MEMORY: peak RSS {:.1} MiB (before prove {:.1} MiB, prover added ~{:.1} MiB)",
        rss_peak as f64 / 1048576.0,
        rss_before as f64 / 1048576.0,
        rss_peak.saturating_sub(rss_before) as f64 / 1048576.0
    );
    // ---- Emit the bundle that travels device -> REP server -> partner ----
    // Serialise BEFORE verify(), which consumes `proof`.
    let proof_bytes = bincode::serde::encode_to_vec(&proof, bincode_config())
        .expect("proof serializes");
    let ta_commitment_bytes = bincode::serde::encode_to_vec(&verifier_ta_commitment, bincode_config())
        .expect("commitment serializes");
    info!("PROOF SIZE: {} bytes ({:.1} KiB)", proof_bytes.len(), proof_bytes.len() as f64 / 1024.0);

    let elf_path = format!(
        "{target_dir}/hotel-tier-zk-guest-hotel_tier_over/riscv64imac-unknown-none-elf/release/hotel-tier-zk-guest"
    );
    // The program descriptor: binary + the memory/trace configuration it was
    // proven under + toolchain. HEAP_OVERRIDE exists only to demonstrate the
    // drift trap — bump it and the identity changes even though the ELF does not.
    let heap_size: u64 = std::env::var("HEAP_OVERRIDE")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(131072);
    let program = ProgramDescriptor {
        elf_sha256: sha256(&std::fs::read(&elf_path).expect("read guest ELF")),
        max_input_size: 4096,
        max_trusted_advice_size: 4096,
        max_untrusted_advice_size: 4096,
        max_output_size: 4096,
        stack_size: 4096,
        heap_size,                       // #[jolt::provable(heap_size = 131072)]
        max_trace_length: 524288,        // #[jolt::provable(max_trace_length = …)]
        toolchain: "rust-1.95".into(),   // rust-toolchain.toml
        predicate: "hotel-elite-tier/v1".into(),
    };

    let out = std::env::var("BUNDLE_OUT").unwrap_or_else(|_| "/tmp/rep-hotel-tier-bundle.bin".into());
    let b = ProofBundleV2 {
        version: BUNDLE_VERSION_V2,
        program: program.clone(),
        subject, tag, q,
        top_k, top_k_sum_min, min_nights, min_long_stays,
        panicked: program_io.panic,
        ta_commitment_bytes,
        proof_bytes,
    };
    let encoded = bincode::serde::encode_to_vec(&b, bincode_config()).expect("bundle serializes");
    std::fs::write(&out, &encoded).expect("write bundle");
    info!("BUNDLE -> {} ({} bytes, {:.1} KiB)", out, encoded.len(), encoded.len() as f64 / 1024.0);
    info!("  program_id = {}", hex::encode(program.program_id()));
    info!("  elf_sha256 = {}", hex::encode(program.elf_sha256));
    info!("  predicate  = {}", b.predicate_text());

    // Verify — amounts/nights/sig NOT passed; only public inputs + commitment.
    let is_valid = verify(
        subject, tag, q, top_k, top_k_sum_min, min_nights, min_long_stays,
        output, program_io.panic, verifier_ta_commitment, proof,
    );

    info!("panic: {}", program_io.panic);
    info!("PROOF VALID: {}", is_valid);
    if is_valid && !program_io.panic {
        info!(
            "==> PROVEN in zk: top-{} stays average > ${}/night AND >= {} stays of >= {} nights — every amount & night count hidden",
            top_k, top_k_sum_min / top_k / 100, min_long_stays, min_nights
        );
    }
}
