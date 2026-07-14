//! REP × Jolt — booking-spend predicate with a HIDDEN amount (trusted advice).
//!
//! The amount and the notary signature are private witnesses; the verifier gets
//! only a commitment to them. Build with `--features jolt-sdk/zk` for BlindFold
//! hiding (otherwise the commitment is only binding).

use std::time::Instant;
use tracing::info;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;

const NOTARY_PRIV: &str = "8578c853bb4c3869df05defeeec0b0bca33ceed56cc028915c706d921b7af894";

fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

pub fn main() {
    tracing_subscriber::fmt::init();

    // ---- Claim over the real booking amount ----
    let amount_cents: u64 = std::env::var("AMOUNT_CENTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(32369); // $323.69 — PRIVATE
    let threshold_cents: u64 = std::env::var("THRESHOLD_CENTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(30000); // $300.00 — public
    let subject: [u8; 20] = hex::decode("00112233445566778899aabbccddeeff00112233")
        .unwrap()
        .try_into()
        .unwrap();
    let server_tag: [u8; 8] = *b"booking\0";

    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount_cents.to_le_bytes());
    claim[8..28].copy_from_slice(&subject);
    claim[28..36].copy_from_slice(&server_tag);

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let sig: Signature = sk.sign(&claim);
    let sb = sig.to_bytes();
    let r = be_to_limbs(&sb[0..32]); // PRIVATE
    let s = be_to_limbs(&sb[32..64]); // PRIVATE
    let ep = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8]; // public (notary pubkey)
    q[0..4].copy_from_slice(&be_to_limbs(ep.x().unwrap()));
    q[4..8].copy_from_slice(&be_to_limbs(ep.y().unwrap()));

    // ---- Jolt ----
    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_booking_spend_over(target_dir);
    let shared = guest::preprocess_shared_booking_spend_over(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_booking_spend_over(shared.clone());
    // ZK: the verifier preprocessing must carry the BlindFold setup (derived from
    // the prover's generators). Without `zk` it's None.
    #[cfg(not(feature = "zk"))]
    let blindfold_setup = None;
    #[cfg(feature = "zk")]
    let blindfold_setup = Some(prover_pp.blindfold_setup());
    let verifier_pp = guest::preprocess_verifier_booking_spend_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        blindfold_setup,
    );

    // Commit the PRIVATE witnesses (amount, r, s) — the verifier gets this
    // commitment, never the values.
    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_booking_spend_over(
        TrustedAdvice::new(amount_cents),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_booking_spend_over(program, prover_pp.clone());
    let verify = guest::build_verifier_booking_spend_over(verifier_pp);

    let now = Instant::now();
    let (output, proof, program_io) = prove(
        TrustedAdvice::new(amount_cents),
        threshold_cents,
        subject,
        server_tag,
        q,
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    let prove_ms = now.elapsed().as_millis();
    info!("Prover runtime: {} ms", prove_ms);

    // Verify — NOTE: amount / r / s are NOT passed. Only public inputs + the
    // commitment. The verifier learns the predicate holds, not the amount.
    let is_valid = verify(
        threshold_cents,
        subject,
        server_tag,
        q,
        output,
        program_io.panic,
        verifier_ta_commitment,
        proof,
    );

    info!("panic: {}", program_io.panic);
    info!("PROOF VALID: {}", is_valid);
    if is_valid && !program_io.panic {
        info!(
            "==> PROVEN in zk: notary-signed booking spend > ${}.00  — amount NOT in the verifier's inputs (hidden)",
            threshold_cents / 100
        );
    }
}
