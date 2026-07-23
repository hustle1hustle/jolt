#![cfg_attr(feature = "guest", no_std)]

//! REP × Jolt — HOTEL-TIER predicate (partner requirement "hotel rooms > $150/night").
//!
//! Proves, over a set of hotel bookings whose per-booking amounts and night
//! counts are ALL private, a compound tier predicate — revealing only pass/fail:
//!   1. the AVERAGE nightly rate exceeds the threshold  (Σamount > min · Σnights),
//!   2. AND at least `min_stays` individual stays each exceed the threshold
//!      (count of i with amount_i > min · nights_i  >=  min_stays),
//! while a SINGLE notary secp256k1 signature attests the whole booking set.
//!
//! Why this needs a zkVM (not commitments + Bulletproofs): part (1), the
//! average, cross-multiplies to a LINEAR relation and would be a Bulletproof on
//! its own. Part (2) is the arbitrary-logic piece — a per-stay comparison →
//! indicator bit → count → threshold, where WHICH stays qualify stays hidden —
//! plus verifying the notary signature over the reconstructed set in-circuit.
//! That branching/counting over private data is what earns the zkVM.
//!
//! Amounts/nights/signature are `jolt::TrustedAdvice` (private); the `zk`
//! (BlindFold) feature hides the trace + commitment. Public: subject, tag, notary
//! key, the threshold (per_night_min), and min_stays. Unused booking slots are 0
//! and fold harmlessly into the hash, the sums, and the count.

use core::ops::Deref;

use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

const N: usize = 16; // max bookings in one proof
const BLOB: usize = N * 8 + N * 8 + 20 + 8; // amounts ‖ nights ‖ subject ‖ tag

#[jolt::provable(heap_size = 131072, max_trace_length = 524288)]
fn hotel_tier_over(
    amounts: jolt::TrustedAdvice<[u64; N]>, // per-booking spend, cents (private; unused = 0)
    nights: jolt::TrustedAdvice<[u64; N]>,  // per-booking nights (private; unused = 0)
    subject: [u8; 20],                      // public — identity binding
    tag: [u8; 8],                           // public, e.g. b"hotel\0\0\0"
    q: [u64; 8],                            // public — notary pubkey
    per_night_min: u64,                     // public — 15000 ($150) / 30000 ($300)
    min_stays: u64,                         // public — e.g. 3
    r: jolt::TrustedAdvice<[u64; 4]>,       // private — notary sig
    s: jolt::TrustedAdvice<[u64; 4]>,
) {
    let amounts = *amounts.deref();
    let nights = *nights.deref();

    // Reconstruct the exact blob the notary signed over the whole set, verify ONE
    // signature over its SHA-256. Binds every booking (incl. zeroed slots) to the
    // notary, so the prover can't fabricate or drop bookings.
    let mut blob = [0u8; BLOB];
    let mut o = 0usize;
    let mut i = 0usize;
    while i < N {
        blob[o..o + 8].copy_from_slice(&amounts[i].to_le_bytes());
        o += 8;
        i += 1;
    }
    i = 0;
    while i < N {
        blob[o..o + 8].copy_from_slice(&nights[i].to_le_bytes());
        o += 8;
        i += 1;
    }
    blob[o..o + 20].copy_from_slice(&subject);
    o += 20;
    blob[o..o + 8].copy_from_slice(&tag);

    let digest = Sha256::digest(&blob);
    let z = digest_to_scalar(&digest);
    let z = Secp256k1Fr::from_u64_arr(&z).unwrap_or_spoil_proof();
    let r = Secp256k1Fr::from_u64_arr(&*r.deref()).unwrap_or_spoil_proof();
    let s = Secp256k1Fr::from_u64_arr(&*s.deref()).unwrap_or_spoil_proof();
    let q = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();

    // In-circuit aggregation + per-stay counting — the arbitrary logic that needs
    // the zkVM. Unused slots (0,0) never qualify (0 > 0 is false) and add nothing.
    let mut total: u64 = 0;
    let mut total_nights: u64 = 0;
    let mut qualifying: u64 = 0;
    let mut i = 0usize;
    while i < N {
        total = total.wrapping_add(amounts[i]);
        total_nights = total_nights.wrapping_add(nights[i]);
        // nightly rate > threshold  ⟺  amount > threshold · nights  (no division)
        if amounts[i] > per_night_min.wrapping_mul(nights[i]) {
            qualifying = qualifying.wrapping_add(1);
        }
        i += 1;
    }

    (total_nights > 0).then_some(()).unwrap_or_spoil_proof();
    // (1) average nightly rate > threshold — linear, rides along for free
    (total > per_night_min.wrapping_mul(total_nights))
        .then_some(())
        .unwrap_or_spoil_proof();
    // (2) at least min_stays stays each above the nightly threshold — the zkVM part
    (qualifying >= min_stays).then_some(()).unwrap_or_spoil_proof();
}

fn digest_to_scalar(d: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&d[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
        i += 1;
    }
    out
}
