//! REP × Jolt — AGGREGATE travel-spend proof with HIDDEN amounts.
//!
//! Proves `airbnb_spend + booking_spend > threshold` from two notary-signed
//! claims, revealing neither amount nor the total. Build with `--features
//! jolt-sdk/zk` for BlindFold hiding.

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

/// Sign `amount ‖ subject ‖ tag` with the notary key → (r, s) as [u64; 4] limbs.
fn sign_claim(
    sk: &SigningKey,
    amount_cents: u64,
    subject: &[u8; 20],
    tag: &[u8; 8],
) -> ([u64; 4], [u64; 4]) {
    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount_cents.to_le_bytes());
    claim[8..28].copy_from_slice(subject);
    claim[28..36].copy_from_slice(tag);
    let sig: Signature = sk.sign(&claim);
    let sb = sig.to_bytes();
    (be_to_limbs(&sb[0..32]), be_to_limbs(&sb[32..64]))
}

pub fn main() {
    tracing_subscriber::fmt::init();

    // ---- Two notary-attested travel spends (both PRIVATE) ----
    let amount_a: u64 = std::env::var("AMOUNT_A_CENTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(25000); // Airbnb $250.00
    let amount_b: u64 = std::env::var("AMOUNT_B_CENTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(32369); // Booking $323.69
    let threshold_cents: u64 = std::env::var("THRESHOLD_CENTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(50000);  // $500.00 — public
    let subject: [u8; 20] = hex::decode("00112233445566778899aabbccddeeff00112233")
        .unwrap().try_into().unwrap();
    let tag_a: [u8; 8] = *b"airbnb\0\0";
    let tag_b: [u8; 8] = *b"booking\0";

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let (r_a, s_a) = sign_claim(&sk, amount_a, &subject, &tag_a); // PRIVATE
    let (r_b, s_b) = sign_claim(&sk, amount_b, &subject, &tag_b); // PRIVATE
    let ep = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8]; // public notary pubkey (one notary signs both)
    q[0..4].copy_from_slice(&be_to_limbs(ep.x().unwrap()));
    q[4..8].copy_from_slice(&be_to_limbs(ep.y().unwrap()));

    // ---- Jolt ----
    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_travel_spend_over(target_dir);
    let shared = guest::preprocess_shared_travel_spend_over(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_travel_spend_over(shared.clone());
    #[cfg(not(feature = "zk"))]
    let blindfold_setup = None;
    #[cfg(feature = "zk")]
    let blindfold_setup = Some(prover_pp.blindfold_setup());
    let verifier_pp = guest::preprocess_verifier_travel_spend_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        blindfold_setup,
    );

    // Commit the PRIVATE witnesses (both amounts + both signatures) in the guest
    // fn's TrustedAdvice order: amount_a, amount_b, r_a, s_a, r_b, s_b.
    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_travel_spend_over(
        TrustedAdvice::new(amount_a),
        TrustedAdvice::new(amount_b),
        TrustedAdvice::new(r_a),
        TrustedAdvice::new(s_a),
        TrustedAdvice::new(r_b),
        TrustedAdvice::new(s_b),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_travel_spend_over(program, prover_pp.clone());
    let verify = guest::build_verifier_travel_spend_over(verifier_pp);

    let now = Instant::now();
    let (output, proof, program_io) = prove(
        TrustedAdvice::new(amount_a),
        TrustedAdvice::new(amount_b),
        threshold_cents,
        subject,
        tag_a,
        tag_b,
        q,
        TrustedAdvice::new(r_a),
        TrustedAdvice::new(s_a),
        TrustedAdvice::new(r_b),
        TrustedAdvice::new(s_b),
        ta_commitment,
        ta_hint,
    );
    info!("Prover runtime: {} ms, trace_length: {}", now.elapsed().as_millis(), proof.trace_length);

    // Verify — amounts / signatures are NOT passed; only public inputs + the
    // commitment. The verifier learns the aggregate predicate holds, not the
    // components or the total.
    let is_valid = verify(
        threshold_cents,
        subject,
        tag_a,
        tag_b,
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
            "==> PROVEN in zk: notary-signed Airbnb+Booking travel spend > ${}.00  — neither amount nor the total is in the verifier's inputs (hidden)",
            threshold_cents / 100
        );
    }
}
