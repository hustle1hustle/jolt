//! REP × Jolt — HOTEL-TIER proof (partner "hotel rooms > $150/night"), amounts hidden.
//!
//! Proves over a set of hotel bookings (per-booking amount + nights all private):
//!   average nightly rate > threshold  AND  >= min_stays stays each above threshold,
//! with ONE notary signature over the whole set. Build with `--features jolt-sdk/zk`.
//!
//! Also emits the FFI material (sig / pubkey hex over the demo set) so the iOS
//! self-test can bake it in and benchmark the same proof on-device.

use std::time::Instant;
use tracing::info;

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

    // ---- Demo bookings (all PRIVATE). Rates $/night: 200,160,250,100,180 ----
    // total = $1800, nights = 10, avg = $180/night. 4 of 5 stays > $150/night.
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let demo: [(u64, u64); 5] = [
        (60000, 3), // $600 / 3 = $200/night ✓
        (32000, 2), // $320 / 2 = $160/night ✓
        (50000, 2), // $500 / 2 = $250/night ✓
        (20000, 2), // $200 / 2 = $100/night ✗
        (18000, 1), // $180 / 1 = $180/night ✓
    ];
    for (i, (a, n)) in demo.iter().enumerate() { amounts[i] = *a; nights[i] = *n; }

    let subject: [u8; 20] = hex::decode("00112233445566778899aabbccddeeff00112233")
        .unwrap().try_into().unwrap();
    let tag: [u8; 8] = *b"hotel\0\0\0";
    let per_night_min: u64 = std::env::var("PER_NIGHT_MIN")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(15000); // $150.00 — public
    let min_stays: u64 = std::env::var("MIN_STAYS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(3);      // public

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

    let now = Instant::now();
    let (output, proof, program_io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        subject,
        tag,
        q,
        per_night_min,
        min_stays,
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    info!("Prover runtime: {} ms, trace_length: {}", now.elapsed().as_millis(), proof.trace_length);

    // Verify — amounts/nights/sig NOT passed; only public inputs + commitment.
    let is_valid = verify(
        subject, tag, q, per_night_min, min_stays,
        output, program_io.panic, verifier_ta_commitment, proof,
    );

    info!("panic: {}", program_io.panic);
    info!("PROOF VALID: {}", is_valid);
    if is_valid && !program_io.panic {
        info!(
            "==> PROVEN in zk: avg nightly rate > ${} AND >= {} stays each > ${}/night — every amount & night count hidden",
            per_night_min / 100, min_stays, per_night_min / 100
        );
    }
}
