//! Host for the clause-2-only measurement. Same synthetic stays as the full
//! predicate so the two numbers are comparable; SYNTHETIC because per-stay
//! amounts and nights are exactly what this proof exists to hide.

use std::time::Instant;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;
#[allow(unused_imports)]
use jolt_sdk::{ProofCommitmentScheme, PCS, F};

const N: usize = 24;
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

    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let stays: [(u64, u64); 8] = [
        (120_000, 4), (105_000, 3), (96_000, 3), (68_000, 2),
        (90_000, 3), (40_000, 2),      // 17 nights above the bar
        (28_000, 4), (18_000, 3),      // below it, must not count
    ];
    for (i, (a, n)) in stays.iter().enumerate() {
        amounts[i] = *a;
        nights[i] = *n;
    }

    let subject = [7u8; 20];
    let tag = *b"booking\0";

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let mut blob = Vec::new();
    for a in &amounts { blob.extend_from_slice(&a.to_le_bytes()); }
    for n in &nights { blob.extend_from_slice(&n.to_le_bytes()); }
    blob.extend_from_slice(&subject);
    blob.extend_from_slice(&tag);
    let sig: Signature = sk.sign(&blob);

    let pt = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
    q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));
    let (r, s) = (be_to_limbs(&sig.r().to_bytes()), be_to_limbs(&sig.s().to_bytes()));

    println!("вход (приватный): ожидаем qualifying nights = 17, порог 15");

    let mut program = guest::compile_jmpr_nights("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_jmpr_nights(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_nights(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_jmpr_nights(shared, verifier_setup, None);

    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_jmpr_nights(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_jmpr_nights(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_nights(verifier_pp);

    let now = Instant::now();
    let (out, proof, io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        subject, tag, q,
        15_000, // $150 a night
        15,     // nights
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();

    println!("qualifies: {out}");
    println!("prove: {elapsed:.2} s");
    let t = Instant::now();
    let ok = verify(subject, tag, q, 15_000, 15, out, io.panic, verifier_ta_commitment, proof);
    println!("verify: {:.3} s  valid={ok}", t.elapsed().as_secs_f64());
}
