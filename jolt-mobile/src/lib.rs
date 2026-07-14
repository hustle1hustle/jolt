//! jolt-mobile — on-device Jolt prover for the REP booking-spend predicate.
//!
//! Proves `booking spend > threshold` from a *precompiled* guest ELF (built on
//! the Mac, shipped in the app bundle) + the transparent Dory SRS, so no cargo /
//! RISC-V toolchain is needed at runtime — only `prove`. This is what lets the
//! proof run on an iPhone.

use std::time::Instant;

use guest::{
    build_prover_booking_spend_over, build_verifier_booking_spend_over,
    commit_trusted_advice_booking_spend_over, preprocess_prover_booking_spend_over,
    preprocess_shared_booking_spend_over, preprocess_verifier_booking_spend_over,
};
use jolt_sdk::TrustedAdvice;

uniffi::setup_scaffolding!();

/// Result of an on-device proof attempt (exposed to Swift).
#[derive(Debug, Clone, uniffi::Record)]
pub struct BookingProof {
    /// True iff the proof verifies AND the guest did not panic — i.e. the Notary
    /// signature checked out AND spend > threshold, all in zero knowledge.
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

/// Prove, from a precompiled guest ELF, that a Notary-signed booking claim
/// carries `amount_cents > threshold_cents`. Verifies the proof in-process too.
pub fn prove_booking_spend(
    elf: &[u8],
    amount_cents: u64,
    threshold_cents: u64,
    subject: [u8; 20],
    server_tag: [u8; 8],
    r: [u64; 4],
    s: [u64; 4],
    q: [u64; 8],
) -> BookingProof {
    let mem = common::jolt_device::MemoryConfig {
        heap_size: 131072,
        ..Default::default()
    };
    let mut program = jolt_sdk::guest::program::Program::new(elf, &mem);

    let shared = preprocess_shared_booking_spend_over(&mut program).unwrap();
    let prover_pp = preprocess_prover_booking_spend_over(shared.clone());
    // ZK: verifier preprocessing carries the BlindFold setup (hiding).
    let verifier_pp = preprocess_verifier_booking_spend_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );

    // Commit the PRIVATE witnesses (amount + signature). The verifier gets only
    // this commitment, never the values.
    let (ta_commitment, ta_hint) = commit_trusted_advice_booking_spend_over(
        TrustedAdvice::new(amount_cents),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = build_prover_booking_spend_over(program, prover_pp.clone());
    let verify = build_verifier_booking_spend_over(verifier_pp);

    let t0 = Instant::now();
    let (output, proof, io) = prove(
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
    let prove_ms = t0.elapsed().as_millis() as u64;
    let cycles = proof.trace_length as u64;
    let panicked = io.panic;

    // Opt-in proof-size measurement (env-gated so shipping behaviour is
    // unchanged). Writes the serialized proof + commitment and prints their
    // sizes — the bytes a verifier actually consumes.
    if std::env::var("JOLT_PROOF_SIZE").is_ok() {
        let _ = jolt_sdk::serialize_and_print_size("proof", "/tmp/booking-proof.bin", &proof);
        let _ = jolt_sdk::serialize_and_print_size(
            "ta_commitment",
            "/tmp/booking-ta-commitment.bin",
            &verifier_ta_commitment,
        );
    }

    // Verify WITHOUT the amount / signature — only the public inputs + the
    // commitment. The verifier never learns the amount.
    let t1 = Instant::now();
    let verified = verify(
        threshold_cents,
        subject,
        server_tag,
        q,
        output,
        panicked,
        verifier_ta_commitment,
        proof,
    );
    let verify_ms = t1.elapsed().as_millis() as u64;

    BookingProof {
        valid: verified && !panicked,
        cycles,
        prove_ms,
        verify_ms,
    }
}

/// UniFFI entry point. Byte-oriented so Swift passes raw material:
/// * `elf`        – the bundled `booking-spend-guest` RISC-V ELF.
/// * `subject`    – 20-byte wallet address (identity binding).
/// * `server_tag` – 8 bytes, e.g. b"booking\0".
/// * `sig`        – 64 bytes, the Notary secp256k1 signature `r(32 BE) ‖ s(32 BE)`.
/// * `pubkey_xy`  – 64 bytes, the Notary public key `X(32 BE) ‖ Y(32 BE)`.
#[uniffi::export]
pub fn prove_booking_spend_ffi(
    elf: Vec<u8>,
    amount_cents: u64,
    threshold_cents: u64,
    subject: Vec<u8>,
    server_tag: Vec<u8>,
    sig: Vec<u8>,
    pubkey_xy: Vec<u8>,
) -> BookingProof {
    let subject: [u8; 20] = subject.as_slice().try_into().expect("subject must be 20 bytes");
    let server_tag: [u8; 8] = server_tag
        .as_slice()
        .try_into()
        .expect("server_tag must be 8 bytes");
    assert_eq!(sig.len(), 64, "sig must be 64 bytes (r||s)");
    assert_eq!(pubkey_xy.len(), 64, "pubkey must be 64 bytes (X||Y)");

    let r = be_to_limbs(&sig[0..32]);
    let s = be_to_limbs(&sig[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_booking_spend(
        &elf,
        amount_cents,
        threshold_cents,
        subject,
        server_tag,
        r,
        s,
        q,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELF_PATH: &str = "/tmp/jolt-guest-targets/booking-spend-zk-guest-booking_spend_over/riscv64imac-unknown-none-elf/release/booking-spend-zk-guest";
    const NOTARY_PRIV: &str =
        "8578c853bb4c3869df05defeeec0b0bca33ceed56cc028915c706d921b7af894";

    #[test]
    fn prove_from_precompiled_elf() {
        use k256::ecdsa::{signature::Signer, Signature, SigningKey};
        use k256::elliptic_curve::sec1::ToEncodedPoint;

        let elf = std::fs::read(ELF_PATH).expect("guest ELF (run booking-spend first)");

        let amount_cents: u64 = 32369;
        let threshold_cents: u64 = 30000;
        let subject = hex::decode("00112233445566778899aabbccddeeff00112233").unwrap();
        let server_tag = b"booking\0".to_vec();

        let mut claim = [0u8; 36];
        claim[0..8].copy_from_slice(&amount_cents.to_le_bytes());
        claim[8..28].copy_from_slice(&subject);
        claim[28..36].copy_from_slice(&server_tag);

        let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
        let sig: Signature = sk.sign(&claim);
        let sig_bytes = sig.to_bytes().to_vec();
        let ep = sk.verifying_key().to_encoded_point(false);
        let mut pubkey_xy = Vec::with_capacity(64);
        pubkey_xy.extend_from_slice(ep.x().unwrap());
        pubkey_xy.extend_from_slice(ep.y().unwrap());

        // Emit the FFI inputs as hex so the iOS demo can bundle them (the Notary
        // key lives on the Mac; the app receives the signed claim).
        eprintln!("DEMO_SIG_HEX={}", hex::encode(&sig_bytes));
        eprintln!("DEMO_PUBKEY_XY_HEX={}", hex::encode(&pubkey_xy));
        eprintln!("DEMO_SUBJECT_HEX={}", hex::encode(&subject));

        let res = prove_booking_spend_ffi(
            elf,
            amount_cents,
            threshold_cents,
            subject,
            server_tag,
            sig_bytes,
            pubkey_xy,
        );
        println!(
            "FFI prove: valid={} cycles={} prove_ms={} verify_ms={}",
            res.valid, res.cycles, res.prove_ms, res.verify_ms
        );
        assert!(res.valid);
    }
}
