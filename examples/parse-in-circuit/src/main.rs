//! Host for the in-circuit parsing measurement.
//!
//! The transcript here is a SYNTHETIC stand-in shaped like Booking's response.
//! A real one must never sit in a source file — it is the raw evidence.

use std::time::Instant;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;
#[allow(unused_imports)]
use jolt_sdk::{ProofCommitmentScheme, PCS, F};

const T: usize = 1024;
// Demo notary key — PLACEHOLDER (scalar = 1). Never commit a real key.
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

fn main() {
    tracing_subscriber::fmt::init();

    // Synthetic transcript window: 8 bookings in Booking's response shape,
    // padded to the fixed window the guest scans.
    let mut text = String::new();
    let amounts = [120_000u64, 105_000, 96_000, 68_000, 90_000, 40_000, 28_000, 18_000];
    // only the bookings that fit inside the 1 KB window are actually scanned
    for (i, a) in amounts.iter().enumerate() {
        text.push_str(&format!(
            "{{\"id\":\"bk{i}\",\"amount\":{a},\"currency\":\"USD\",\"nights\":3,\"hotel\":\"redacted\"}},"
        ));
    }
    while text.len() < T { text.push(' '); }
    let flat = &text.as_bytes()[..T];
    let mut transcript = [[0u8; 32]; 32];
    for c in 0..32 { transcript[c].copy_from_slice(&flat[c * 32..(c + 1) * 32]); }

    let subject = [7u8; 20];
    let tag = *b"booking\0";

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let mut blob = Vec::new();
    for c in &transcript { blob.extend_from_slice(c); }
    blob.extend_from_slice(&subject);
    blob.extend_from_slice(&tag);
    let sig: Signature = sk.sign(&blob);

    let pt = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
    q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));
    let (r, s) = (be_to_limbs(&sig.r().to_bytes()), be_to_limbs(&sig.s().to_bytes()));

    println!("транскрипт {T} B, нотарий подписал СЫРЫЕ байты, сумма ожидается ${:.2}",
             amounts.iter().sum::<u64>() as f64 / 100.0);

    let mut program = guest::compile_parse_in_circuit("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_parse_in_circuit(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_parse_in_circuit(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_parse_in_circuit(shared, verifier_setup, None);

    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_parse_in_circuit(
        TrustedAdvice::new(transcript),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_parse_in_circuit(program, prover_pp.clone());
    let verify = guest::build_verifier_parse_in_circuit(verifier_pp);

    let now = Instant::now();
    let (out, proof, io) = prove(
        TrustedAdvice::new(transcript),
        subject, tag, q,
        500_000, // $5,000
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();

    println!("over threshold: {out}");
    println!("prove: {elapsed:.2} s");
    let t0 = Instant::now();
    let ok = verify(subject, tag, q, 500_000, out, io.panic, verifier_ta_commitment, proof);
    println!("verify: {:.3} s  valid={ok}", t0.elapsed().as_secs_f64());
}
