//! jolt-mobile — on-device Jolt prover for the REP HOTEL-TIER predicate.
//!
//! Proves `avg nightly rate > $X AND >= K stays each > $X/night` over a set of
//! hotel bookings whose per-booking amounts and night counts are all private,
//! with one notary secp256k1 signature over the whole set verified in-circuit.
//! Runs from a precompiled guest ELF (built on the Mac, bundled in the app) +
//! the transparent Dory SRS, so on the device only `prove` runs.
//!
//! `hotel_tier_selftest` bakes a fixed demo booking set + its notary signature so
//! the on-device proving cost can be benchmarked without a notary or a login flow.

use std::time::Instant;

use guest::{
    build_prover_hotel_tier_over, build_verifier_hotel_tier_over,
    commit_trusted_advice_hotel_tier_over, preprocess_prover_hotel_tier_over,
    preprocess_shared_hotel_tier_over, preprocess_verifier_hotel_tier_over,
};
use jolt_sdk::TrustedAdvice;

uniffi::setup_scaffolding!();

const N: usize = 16;

/// Result of an on-device proof attempt (exposed to Swift).
#[derive(Debug, Clone, uniffi::Record)]
pub struct JoltProof {
    pub valid: bool,
    pub cycles: u64,
    pub prove_ms: u64,
    pub verify_ms: u64,
}

/// 32 big-endian bytes → `[u64; 4]` little-endian limb order.
fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

fn hex_to_vec(h: &str) -> Vec<u8> {
    (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect()
}

/// Prove the hotel-tier predicate from a precompiled guest ELF. All booking data
/// and the signature are private; only public inputs + the commitment reach the
/// verifier.
#[allow(clippy::too_many_arguments)]
pub fn prove_hotel_tier(
    elf: &[u8],
    amounts: [u64; N],
    nights: [u64; N],
    subject: [u8; 20],
    tag: [u8; 8],
    q: [u64; 8],
    per_night_min: u64,
    min_stays: u64,
    r: [u64; 4],
    s: [u64; 4],
) -> JoltProof {
    let mem = common::jolt_device::MemoryConfig { heap_size: 131072, ..Default::default() };
    let mut program = jolt_sdk::guest::program::Program::new(elf, &mem);

    let shared = preprocess_shared_hotel_tier_over(&mut program).unwrap();
    let prover_pp = preprocess_prover_hotel_tier_over(shared.clone());
    let verifier_pp = preprocess_verifier_hotel_tier_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );

    let (ta_commitment, ta_hint) = commit_trusted_advice_hotel_tier_over(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = build_prover_hotel_tier_over(program, prover_pp.clone());
    let verify = build_verifier_hotel_tier_over(verifier_pp);

    let t0 = Instant::now();
    let (output, proof, io) = prove(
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
    let prove_ms = t0.elapsed().as_millis() as u64;
    let cycles = proof.trace_length as u64;
    let panicked = io.panic;

    let t1 = Instant::now();
    let verified = verify(
        subject, tag, q, per_night_min, min_stays,
        output, panicked, verifier_ta_commitment, proof,
    );
    let verify_ms = t1.elapsed().as_millis() as u64;

    JoltProof { valid: verified && !panicked, cycles, prove_ms, verify_ms }
}

/// UniFFI entry point for REAL data: prove the hotel-tier predicate over a set of
/// stays (per-stay amount + nights), a notary signature over the whole set, and
/// public thresholds. Amounts/nights/sig stay private; verifier sees only the
/// public inputs + the commitment.
///
/// * `amounts_cents` / `nights` – up to 16 entries each (padded with 0 to 16).
/// * `sig`       – 64 bytes, notary secp256k1 sig `r(32 BE) ‖ s(32 BE)` over
///                 SHA256(amounts[16×8 LE] ‖ nights[16×8 LE] ‖ subject ‖ tag).
/// * `pubkey_xy` – 64 bytes notary pubkey `X(32 BE) ‖ Y(32 BE)`.
#[uniffi::export]
#[allow(clippy::too_many_arguments)]
pub fn prove_hotel_tier_ffi(
    elf: Vec<u8>,
    amounts_cents: Vec<u64>,
    nights: Vec<u64>,
    subject: Vec<u8>,
    tag: Vec<u8>,
    per_night_min: u64,
    min_stays: u64,
    sig: Vec<u8>,
    pubkey_xy: Vec<u8>,
) -> JoltProof {
    let mut amounts = [0u64; N];
    let mut nts = [0u64; N];
    for (i, v) in amounts_cents.into_iter().take(N).enumerate() { amounts[i] = v; }
    for (i, v) in nights.into_iter().take(N).enumerate() { nts[i] = v; }
    let subject: [u8; 20] = subject.as_slice().try_into().expect("subject must be 20 bytes");
    let tag: [u8; 8] = tag.as_slice().try_into().expect("tag must be 8 bytes");
    assert_eq!(sig.len(), 64, "sig must be 64 bytes (r||s)");
    assert_eq!(pubkey_xy.len(), 64, "pubkey must be 64 bytes (X||Y)");

    let r = be_to_limbs(&sig[0..32]);
    let s = be_to_limbs(&sig[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_hotel_tier(&elf, amounts, nts, subject, tag, q, per_night_min, min_stays, r, s)
}

/// Baked demo booking set + notary signature (over the placeholder key). Lets the
/// device benchmark the real hotel-tier prover with no notary / no login flow.
/// Demo: 5 stays at $200/$160/$250/$100/$180 per night → avg $180, 4 stays >$150.
/// Predicate: avg > $150 AND >= 3 stays each > $150/night → valid.
#[uniffi::export]
pub fn hotel_tier_selftest(elf: Vec<u8>) -> JoltProof {
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    for (i, (a, n)) in [(60000u64, 3u64), (32000, 2), (50000, 2), (20000, 2), (18000, 1)]
        .into_iter().enumerate()
    {
        amounts[i] = a;
        nights[i] = n;
    }
    let subject: [u8; 20] =
        hex_to_vec("00112233445566778899aabbccddeeff00112233").try_into().unwrap();
    let tag: [u8; 8] = *b"hotel\0\0\0";
    let per_night_min = 15000u64; // $150
    let min_stays = 3u64;

    let sig = hex_to_vec("aed3798480c7584c6c208dbd9db1c5a10a2fafe40a38fb10977a6ca442e64e8c1c6fd50144910128280485bd5fea8e67a5ea1ebfca30512165f2103c3da16bc3");
    let pubkey_xy = hex_to_vec("79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8");

    let r = be_to_limbs(&sig[0..32]);
    let s = be_to_limbs(&sig[32..64]);
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(&pubkey_xy[0..32]));
    q[4..8].copy_from_slice(&be_to_limbs(&pubkey_xy[32..64]));

    prove_hotel_tier(&elf, amounts, nights, subject, tag, q, per_night_min, min_stays, r, s)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ELF_PATH: &str = "/tmp/jolt-guest-targets/hotel-tier-zk-guest-hotel_tier_over/riscv64imac-unknown-none-elf/release/hotel-tier-zk-guest";

    #[test]
    fn selftest_from_precompiled_elf() {
        let elf = std::fs::read(ELF_PATH).expect("guest ELF (run hotel-tier-zk first)");
        let res = hotel_tier_selftest(elf);
        println!(
            "FFI hotel-tier: valid={} cycles={} prove_ms={} verify_ms={}",
            res.valid, res.cycles, res.prove_ms, res.verify_ms
        );
        assert!(res.valid);
    }
}
