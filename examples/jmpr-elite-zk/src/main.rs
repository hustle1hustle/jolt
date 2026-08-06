//! Host side of the JMPR Elite gate. Measures what the predicate costs.
//!
//! The stays below are SYNTHETIC. This file is public, and per-stay amounts,
//! nights and dates are precisely what the predicate exists to keep private —
//! putting a real booking history here would defeat the thing being measured.
//! Round numbers, chosen so both clauses are exercised rather than trivially
//! satisfied.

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

    // ── synthetic year ───────────────────────────────────────────────────────
    // 6 stays above $150/night totalling 17 nights (clears the 15-night bar),
    // plus cheap stays that must NOT count toward it.
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let stays: [(u64, u64); 8] = [
        (120_000, 4), // $300/night × 4
        (105_000, 3), // $350 × 3
        (96_000, 3),  // $320 × 3
        (68_000, 2),  // $340 × 2
        (90_000, 3),  // $300 × 3
        (40_000, 2),  // $200 × 2   → 17 nights above the bar
        (28_000, 4),  // $70  × 4   → below, must not count
        (18_000, 3),  // $60  × 3   → below, must not count
    ];
    for (i, (a, n)) in stays.iter().enumerate() {
        amounts[i] = *a;
        nights[i] = *n;
    }
    let total_b: u64 = 1_500_000; // $15,000 on the second source

    let subject = [7u8; 20];
    let tag_a = *b"booking\0";
    let tag_b = *b"airbnb\0\0";

    // ── notary signs each source ─────────────────────────────────────────────
    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();

    let mut blob_a = Vec::new();
    for a in &amounts { blob_a.extend_from_slice(&a.to_le_bytes()); }
    for n in &nights { blob_a.extend_from_slice(&n.to_le_bytes()); }
    blob_a.extend_from_slice(&subject);
    blob_a.extend_from_slice(&tag_a);
    let sig_a: Signature = sk.sign(&blob_a);

    let mut blob_b = Vec::new();
    blob_b.extend_from_slice(&total_b.to_le_bytes());
    blob_b.extend_from_slice(&subject);
    blob_b.extend_from_slice(&tag_b);
    let sig_b: Signature = sk.sign(&blob_b);

    let pt = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
    q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));

    let (ra, sa) = (be_to_limbs(&sig_a.r().to_bytes()), be_to_limbs(&sig_a.s().to_bytes()));
    let (rb, sb) = (be_to_limbs(&sig_b.r().to_bytes()), be_to_limbs(&sig_b.s().to_bytes()));

    let expected_total = amounts.iter().sum::<u64>() + total_b;
    println!("вход (приватный): сумма ${:.2}, ожидаем qualifying nights = 17",
             expected_total as f64 / 100.0);

    // ── prove ────────────────────────────────────────────────────────────────
    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_jmpr_elite(target_dir);
    let shared = guest::preprocess_shared_jmpr_elite(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_jmpr_elite(shared, verifier_setup, None);

    // Private witnesses in the guest fn's TrustedAdvice order.
    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_jmpr_elite(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        TrustedAdvice::new(ra),
        TrustedAdvice::new(sa),
        TrustedAdvice::new(rb),
        TrustedAdvice::new(sb),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_jmpr_elite(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_elite(verifier_pp);

    let now = Instant::now();
    let (out, proof, io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        subject,
        tag_a,
        tag_b,
        q,
        2_000_000, // $20,000
        15_000,    // $150 a night
        15,        // nights
        TrustedAdvice::new(ra),
        TrustedAdvice::new(sa),
        TrustedAdvice::new(rb),
        TrustedAdvice::new(sb),
        ta_commitment,
        ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();

    println!("qualifies: {out}");
    println!("prove: {elapsed:.2} s");
    let t = Instant::now();
    let ok = verify(
        subject, tag_a, tag_b, q, 2_000_000, 15_000, 15,
        out, io.panic, verifier_ta_commitment, proof,
    );
    println!("verify: {:.3} s  valid={ok}", t.elapsed().as_secs_f64());
}
