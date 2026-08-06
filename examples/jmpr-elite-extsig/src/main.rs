//! Host for the single-signature JMPR Elite measurement.
//!
//! Same synthetic year as `jmpr-elite-zk` so the two numbers compare directly.
//! SYNTHETIC deliberately: per-stay amounts and nights are exactly what this
//! proof exists to hide, so real ones must never sit in a public source file.

use std::time::Instant;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;
#[allow(unused_imports)]
use jolt_sdk::{ProofCommitmentScheme, PCS, F};
use rep_bundle::bincode_config;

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

fn sha2_digest(b: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b);
    h.finalize().into()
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
    let total_b: u64 = 1_500_000; // $15,000 on the second source

    let subject = [7u8; 20];
    let tag_a = *b"booking\0";
    let tag_b = *b"airbnb\0\0";
    // The attested window. Both sessions fall inside it; they need not be close
    // to each other in time, and here they are not.
    let window_start: u64 = 1_754_006_400;
    let window_end: u64 = 1_785_542_400;

    // ── ONE signature over BOTH sources ──────────────────────────────────────
    // Built from two presentations the wallet already holds. They were notarised
    // weeks apart; nothing here requires concurrent TLS sessions.
    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let mut blob = Vec::new();
    for a in &amounts { blob.extend_from_slice(&a.to_le_bytes()); }
    for n in &nights { blob.extend_from_slice(&n.to_le_bytes()); }
    blob.extend_from_slice(&total_b.to_le_bytes());
    blob.extend_from_slice(&subject);
    blob.extend_from_slice(&tag_a);
    blob.extend_from_slice(&tag_b);
    blob.extend_from_slice(&window_start.to_le_bytes());
    blob.extend_from_slice(&window_end.to_le_bytes());
    assert_eq!(blob.len(), N * 8 + N * 8 + 8 + 20 + 8 + 8 + 8 + 8, "blob layout must match the guest");
    let sig: Signature = sk.sign(&blob);

    let pt = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
    q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));
    let (r, s) = (be_to_limbs(&sig.r().to_bytes()), be_to_limbs(&sig.s().to_bytes()));

    let expected = amounts.iter().sum::<u64>() + total_b;
    println!("вход (приватный): сумма ${:.2}, qualifying nights = 17, блоб {} B, подпись ОДНА",
             expected as f64 / 100.0, blob.len());

    let mut program = guest::compile_jmpr_elite_extsig("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_jmpr_elite_extsig(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_extsig(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_extsig(shared, verifier_setup, None);

    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_jmpr_elite_extsig(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_jmpr_elite_extsig(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_elite_extsig(verifier_pp);

    let now = Instant::now();
    let (out, proof, io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        subject, tag_a, tag_b, window_start, window_end,
        2_000_000, // $20,000
        15_000,    // $150 a night
        15,        // nights
        ta_commitment,
        ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();

    // The partner's own step: verify the notary's signature over the digest the
    // proof exposed, natively. Milliseconds, standard library, no circuit.
    use k256::ecdsa::signature::Verifier;
    let digest_out: [u8; 32] = out;
    assert_eq!(digest_out.as_slice(), sha2_digest(&blob).as_slice(), "digest must match the signed blob");
    sk.verifying_key().verify(&blob, &sig).expect("notary signature verifies natively");
    println!("qualifies: true  (подпись проверена СНАРУЖИ, дайджест публичен)");
    println!("prove: {elapsed:.2} s");

    // Serialise BEFORE verify(), which consumes `proof`. This is what actually
    // travels phone -> partner, so its size is an integration constraint, not a
    // curiosity.
    let proof_bytes = bincode::serde::encode_to_vec(&proof, bincode_config()).expect("proof serializes");
    let tac_bytes = bincode::serde::encode_to_vec(&verifier_ta_commitment, bincode_config()).expect("commitment serializes");
    println!("proof: {} B ({:.1} KiB), ta_commitment: {} B",
             proof_bytes.len(), proof_bytes.len() as f64 / 1024.0, tac_bytes.len());
    let t = Instant::now();
    let ok = verify(
        subject, tag_a, tag_b, window_start, window_end,
        2_000_000, 15_000, 15,
        out, io.panic, verifier_ta_commitment, proof,
    );
    println!("verify: {:.3} s  valid={ok}", t.elapsed().as_secs_f64());
}
