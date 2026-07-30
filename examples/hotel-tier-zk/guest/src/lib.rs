#![cfg_attr(feature = "guest", no_std)]

//! REP × Jolt — ELITE TIER predicate (JMPR partner: "Hotel Rooms >$150/night"
//! qualification + the "Stay 4 Pay 3" / "Stay 5 Pay 4" benefit).
//!
//! Proves, over a set of hotel bookings whose per-booking amounts and night
//! counts are ALL private, a compound tier predicate — revealing only pass/fail:
//!   1. the member's TOP-K stays by nightly rate average above a bar
//!      (Σ of the k highest per-stay rates  >  top_k_sum_min),
//!   2. AND at least `min_long_stays` stays run `min_nights` nights or longer,
//! while a SINGLE notary secp256k1 signature attests the whole booking set.
//!
//! Why this needs a zkVM (not commitments + Bulletproofs) — and note this is a
//! STRONGER claim than the flat-average version this replaces:
//!   * A flat average cross-multiplies to a LINEAR relation (Σamount > bar·Σnights)
//!     and is therefore just a Bulletproof — it earns the zkVM nothing. It is also
//!     a poor signal: one long cheap stay drags it to the floor.
//!   * TOP-K requires SELECTING the k largest of private values — data-dependent
//!     control flow, i.e. a sort. A linear commitment scheme cannot pick the top k
//!     without revealing which they are.
//!   * The per-stay rate is an integer DIVISION amount_i / nights_i on private
//!     data — not expressible as a linear relation over commitments.
//!   * Counting which stays are "long" hides WHICH ones qualify.
//!   * All of it is bound to a stock SHA-256 + secp256k1 ECDSA notary signature
//!     verified in-circuit. Real notaries/TLSNotary emit exactly that; making it
//!     commitment-friendly would need BBS+/CL signatures instead.
//!
//! Amounts/nights/signature are `jolt::TrustedAdvice` (private); the `zk`
//! (BlindFold) feature hides the trace + commitment. Public: subject, tag, notary
//! key, and the four thresholds. Unused booking slots are 0: they hash in, rate to
//! 0 so they never win a top-k slot ahead of a real stay, and never count as long.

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
    top_k: u64,                             // public — e.g. 3
    top_k_sum_min: u64,                     // public — Σ of top-k rates must EXCEED this (cents)
    min_nights: u64,                        // public — a "long stay" is >= this many nights
    min_long_stays: u64,                    // public — need at least this many long stays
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

    // Thresholds must be sane, else the predicate is vacuous.
    (top_k > 0 && top_k <= N as u64 && min_nights > 0)
        .then_some(())
        .unwrap_or_spoil_proof();

    // Per-stay integer nightly rate, cents/night. A DIVISION on private data:
    // trivial in a zkVM, not a linear relation over commitments.
    let mut rates = [0u64; N];
    i = 0;
    while i < N {
        rates[i] = if nights[i] > 0 { amounts[i] / nights[i] } else { 0 };
        i += 1;
    }

    // (1) TOP-K by repeated max — the selection/sort over private values that a
    // linear scheme cannot do. Which stays win the top-k slots never leaves here.
    let mut used = [false; N];
    let mut top_sum: u64 = 0;
    let mut picked: u64 = 0;
    while picked < top_k {
        let mut best: u64 = 0;
        let mut best_i: usize = N; // sentinel
        let mut j = 0usize;
        while j < N {
            // `>=` so an unused slot is always selected even when every rate is 0
            if !used[j] && rates[j] >= best {
                best = rates[j];
                best_i = j;
            }
            j += 1;
        }
        (best_i < N).then_some(()).unwrap_or_spoil_proof();
        used[best_i] = true;
        top_sum = top_sum.wrapping_add(best);
        picked += 1;
    }
    (top_sum > top_k_sum_min).then_some(()).unwrap_or_spoil_proof();

    // (2) Long-stay count — "Stay 4 Pay 3" / "Stay 5 Pay 4" eligibility, hiding
    // WHICH stays are the long ones. amounts[i] > 0 keeps padding slots out.
    let mut long_stays: u64 = 0;
    i = 0;
    while i < N {
        if nights[i] >= min_nights && amounts[i] > 0 {
            long_stays = long_stays.wrapping_add(1);
        }
        i += 1;
    }
    (long_stays >= min_long_stays)
        .then_some(())
        .unwrap_or_spoil_proof();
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
