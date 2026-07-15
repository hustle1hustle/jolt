//! jolt-mobile — on-device Jolt prover for the REP AGGREGATE travel-spend
//! predicate (Airbnb + Booking).
//!
//! Proves `airbnb_spend + booking_spend > threshold` from a *precompiled* guest
//! ELF (built on the Mac, shipped in the app bundle) + the transparent Dory SRS,
//! so no cargo / RISC-V toolchain is needed at runtime — only `prove`. Both
//! amounts and both notary signatures are private (`jolt::TrustedAdvice` + the
//! `zk`/BlindFold feature); the verifier learns only that the notary-attested
//! sum for this identity clears the threshold — not the components, not the total.

use std::time::Instant;

use guest::{
    build_prover_travel_spend_over, build_verifier_travel_spend_over,
    commit_trusted_advice_travel_spend_over, preprocess_prover_travel_spend_over,
    preprocess_shared_travel_spend_over, preprocess_verifier_travel_spend_over,
};
use jolt_sdk::TrustedAdvice;

uniffi::setup_scaffolding!();

/// Result of an on-device proof attempt (exposed to Swift).
#[derive(Debug, Clone, uniffi::Record)]
pub struct ProofResult {
    /// True iff the proof verifies AND the guest did not panic — i.e. both notary
    /// signatures checked out AND the summed spend > threshold, in zero knowledge.
    pub valid: bool,
    /// zkVM cycle count (trace length) — on-device cost signal.
    pub cycles: u64,
    /// Wall-clock milliseconds spent proving on this device.
    pub prove_ms: u64,
    /// Wall-clock milliseconds spent verifying.
    pub verify_ms: u64,
}

/// 32 big-endian bytes → `[u64; 4]` in `from_u64_arr`'s little-endian limb order.
fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

/// Prove, from a precompiled guest ELF, that two notary-signed claims (Airbnb +
/// Booking) for the same subject sum to more than `threshold_cents`. Verifies
/// the proof in-process too. Both amounts and signatures stay hidden.
#[allow(clippy::too_many_arguments)]
pub fn prove_travel_spend(
    elf: &[u8],
    amount_a: u64,
    amount_b: u64,
    threshold_cents: u64,
    subject: [u8; 20],
    tag_a: [u8; 8],
    tag_b: [u8; 8],
    r_a: [u64; 4],
    s_a: [u64; 4],
    r_b: [u64; 4],
    s_b: [u64; 4],
    q: [u64; 8],
) -> ProofResult {
    let mem = common::jolt_device::MemoryConfig {
        heap_size: 131072,
        ..Default::default()
    };
    let mut program = jolt_sdk::guest::program::Program::new(elf, &mem);

    let shared = preprocess_shared_travel_spend_over(&mut program).unwrap();
    let prover_pp = preprocess_prover_travel_spend_over(shared.clone());
    // ZK: verifier preprocessing carries the BlindFold setup (hiding).
    let verifier_pp = preprocess_verifier_travel_spend_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );

    // Commit the PRIVATE witnesses in the guest fn's TrustedAdvice order:
    // amount_a, amount_b, r_a, s_a, r_b, s_b. The verifier gets only this
    // commitment, never the values.
    let (ta_commitment, ta_hint) = commit_trusted_advice_travel_spend_over(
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

    let prove = build_prover_travel_spend_over(program, prover_pp.clone());
    let verify = build_verifier_travel_spend_over(verifier_pp);

    let t0 = Instant::now();
    let (output, proof, io) = prove(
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
    let prove_ms = t0.elapsed().as_millis() as u64;
    let cycles = proof.trace_length as u64;
    let panicked = io.panic;

    // Verify WITHOUT the amounts / signatures — only the public inputs + the
    // commitment. The verifier never learns the components or the total.
    let t1 = Instant::now();
    let verified = verify(
        threshold_cents,
        subject,
        tag_a,
        tag_b,
        q,
        output,
        panicked,
        verifier_ta_commitment,
        proof,
    );
    let verify_ms = t1.elapsed().as_millis() as u64;

    ProofResult {
        valid: verified && !panicked,
        cycles,
        prove_ms,
        verify_ms,
    }
}

/// UniFFI entry point. Byte-oriented so Swift passes raw material:
/// * `elf`         – the bundled `travel-spend-guest` RISC-V ELF.
/// * `subject`     – 20-byte wallet address (identity binding, same for both).
/// * `tag_a/tag_b` – 8 bytes each, e.g. b"airbnb\0\0" and b"booking\0".
/// * `sig_a/sig_b` – 64 bytes each, the Notary secp256k1 signatures `r(32 BE) ‖ s(32 BE)`.
/// * `pubkey_xy`   – 64 bytes, the Notary public key `X(32 BE) ‖ Y(32 BE)`.
#[uniffi::export]
#[allow(clippy::too_many_arguments)]
pub fn prove_travel_spend_ffi(
    elf: Vec<u8>,
    amount_a: u64,
    amount_b: u64,
    threshold_cents: u64,
    subject: Vec<u8>,
    tag_a: Vec<u8>,
    tag_b: Vec<u8>,
    sig_a: Vec<u8>,
    sig_b: Vec<u8>,
    pubkey_xy: Vec<u8>,
) -> ProofResult {
    let subject: [u8; 20] = subject.as_slice().try_into().expect("subject must be 20 bytes");
    let tag_a: [u8; 8] = tag_a.as_slice().try_into().expect("tag_a must be 8 bytes");
    let tag_b: [u8; 8] = tag_b.as_slice().try_into().expect("tag_b must be 8 bytes");
    assert_eq!(sig_a.len(), 64, "sig_a must be 64 bytes (r||s)");
    assert_eq!(sig_b.len(), 64, "sig_b must be 64 bytes (r||s)");
    assert_eq!(pubkey_xy.len(), 64, "pubkey must be 64 bytes (X||Y)");

    let r_a = be_to_limbs(&sig_a[0..32]);
    let s_a = be_to_limbs(&sig_a[32..64]);
    let r_b = be_to_limbs(&sig_b[0..32]);
    let s_b = be_to_limbs(&sig_b[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_travel_spend(
        &elf, amount_a, amount_b, threshold_cents, subject, tag_a, tag_b, r_a, s_a, r_b, s_b, q,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELF_PATH: &str = "/tmp/jolt-guest-targets/travel-spend-zk-guest-travel_spend_over/riscv64imac-unknown-none-elf/release/travel-spend-zk-guest";
    const NOTARY_PRIV: &str =
        "8578c853bb4c3869df05defeeec0b0bca33ceed56cc028915c706d921b7af894";

    fn sign(sk: &k256::ecdsa::SigningKey, amount: u64, subject: &[u8], tag: &[u8]) -> Vec<u8> {
        use k256::ecdsa::{signature::Signer, Signature};
        let mut claim = [0u8; 36];
        claim[0..8].copy_from_slice(&amount.to_le_bytes());
        claim[8..28].copy_from_slice(subject);
        claim[28..36].copy_from_slice(tag);
        let sig: Signature = sk.sign(&claim);
        sig.to_bytes().to_vec()
    }

    #[test]
    fn prove_from_precompiled_elf() {
        use k256::ecdsa::SigningKey;
        use k256::elliptic_curve::sec1::ToEncodedPoint;

        let elf = std::fs::read(ELF_PATH).expect("guest ELF (run travel-spend-zk first)");

        let amount_a: u64 = 25000; // Airbnb $250.00
        let amount_b: u64 = 32369; // Booking $323.69
        let threshold_cents: u64 = 50000; // $500.00
        let subject = hex::decode("00112233445566778899aabbccddeeff00112233").unwrap();
        let tag_a = b"airbnb\0\0".to_vec();
        let tag_b = b"booking\0".to_vec();

        let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
        let sig_a = sign(&sk, amount_a, &subject, &tag_a);
        let sig_b = sign(&sk, amount_b, &subject, &tag_b);
        let ep = sk.verifying_key().to_encoded_point(false);
        let mut pubkey_xy = Vec::with_capacity(64);
        pubkey_xy.extend_from_slice(ep.x().unwrap());
        pubkey_xy.extend_from_slice(ep.y().unwrap());

        let res = prove_travel_spend_ffi(
            elf, amount_a, amount_b, threshold_cents, subject, tag_a, tag_b, sig_a, sig_b, pubkey_xy,
        );
        println!(
            "FFI prove: valid={} cycles={} prove_ms={} verify_ms={}",
            res.valid, res.cycles, res.prove_ms, res.verify_ms
        );
        assert!(res.valid);
    }
}
