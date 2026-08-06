#![cfg_attr(feature = "guest", no_std)]
//! REP × Jolt — the JMPR Elite discount gate, measured.
//!
//! The partner's likely condition, verbatim:
//!
//!   annual spend across Booking + Airbnb  >= $20,000
//!   AND at least 15 nights in that year at a nightly rate above $150
//!
//! Two conjuncts, and neither survives the banded-verdict format. Bands cannot
//! be summed — Booking "T2" plus Airbnb "T2" places the total anywhere between
//! $2k and $10k — so a partner holding two verdicts cannot evaluate the first
//! clause at all. Proving it here keeps both amounts and the total private.
//!
//! Note what the second clause counts: NIGHTS, not stays. Three stays of five
//! nights qualify; five stays of two do not. That also makes it CHEAPER than the
//! hotel-tier predicate this borrows from — a filtered accumulate, no top-k
//! selection, so no sort over private values.
//!
//! Cost is dominated by the two ECDSA verifications, not by the arithmetic: one
//! signature per attested source. That is the shape of every predicate here —
//! the number of signatures sets the price, the predicate barely moves it.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

/// Stays carried in one proof. 24 covers a heavy year of hotel nights; unused
/// slots are zero and can never contribute — rate 0 fails the bar, nights 0 add
/// nothing.
const N: usize = 24;
/// amounts ‖ nights ‖ subject ‖ tag — the blob the notary signs over the SET.
const BLOB_A: usize = N * 8 + N * 8 + 20 + 8;
/// total ‖ subject ‖ tag — the second source attests one figure.
const BLOB_B: usize = 8 + 20 + 8;

#[jolt::provable(stack_size = 65536, heap_size = 262144, max_trace_length = 8388608)]
fn jmpr_elite(
    // ── source A: Booking, per-stay (private) ────────────────────────────────
    amounts_a: jolt::TrustedAdvice<[u64; N]>, // cents per stay
    nights_a: jolt::TrustedAdvice<[u64; N]>,  // nights per stay
    // ── source B: Airbnb, an annual total (private) ──────────────────────────
    total_b: jolt::TrustedAdvice<[u64; 1]>, // cents (array: the tracer trips on a scalar TrustedAdvice)
    // ── public ───────────────────────────────────────────────────────────────
    subject: [u8; 20],
    tag_a: [u8; 8],
    tag_b: [u8; 8],
    q: [u64; 8],            // notary pubkey
    min_total: u64,         // 2_000_000 cents = $20,000
    nightly_bar: u64,       // 15_000 cents = $150
    min_nights: u64,        // 15
    // ── signatures (private) ─────────────────────────────────────────────────
    r_a: jolt::TrustedAdvice<[u64; 4]>,
    s_a: jolt::TrustedAdvice<[u64; 4]>,
    r_b: jolt::TrustedAdvice<[u64; 4]>,
    s_b: jolt::TrustedAdvice<[u64; 4]>,
) -> bool {
    let amounts = *amounts_a.deref();
    let nights = *nights_a.deref();
    let total_b = (*total_b.deref())[0];

    // ── source A: one signature over the whole set ───────────────────────────
    // Signing the SET rather than each stay is what stops the prover dropping an
    // inconvenient booking or inventing a flattering one: every slot, including
    // the zeroed ones, is inside the signed blob.
    start_cycle_tracking("blob_a_and_sha");
    let mut blob = [0u8; BLOB_A];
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
    blob[o..o + 8].copy_from_slice(&tag_a);
    let digest_a = Sha256::digest(&blob);
    end_cycle_tracking("blob_a_and_sha");

    start_cycle_tracking("ecdsa_verify_a");
    let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&digest_a)).unwrap_or_spoil_proof();
    let ra = Secp256k1Fr::from_u64_arr(&*r_a.deref()).unwrap_or_spoil_proof();
    let sa = Secp256k1Fr::from_u64_arr(&*s_a.deref()).unwrap_or_spoil_proof();
    let qq = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, ra, sa, qq).unwrap_or_spoil_proof();
    end_cycle_tracking("ecdsa_verify_a");

    // ── source B: one signature over one figure ──────────────────────────────
    start_cycle_tracking("blob_b_and_sha");
    let mut blob_b = [0u8; BLOB_B];
    blob_b[0..8].copy_from_slice(&total_b.to_le_bytes());
    blob_b[8..28].copy_from_slice(&subject);
    blob_b[28..36].copy_from_slice(&tag_b);
    let digest_b = Sha256::digest(&blob_b);
    end_cycle_tracking("blob_b_and_sha");

    start_cycle_tracking("ecdsa_verify_b");
    let zb = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&digest_b)).unwrap_or_spoil_proof();
    let rb = Secp256k1Fr::from_u64_arr(&*r_b.deref()).unwrap_or_spoil_proof();
    let sb = Secp256k1Fr::from_u64_arr(&*s_b.deref()).unwrap_or_spoil_proof();
    let qb = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(zb, rb, sb, qb).unwrap_or_spoil_proof();
    end_cycle_tracking("ecdsa_verify_b");

    // ── conjunct 1: the aggregate neither party can compute from bands ───────
    start_cycle_tracking("sum_and_threshold");
    let mut total_a: u64 = 0;
    i = 0;
    while i < N {
        total_a = total_a.wrapping_add(amounts[i]);
        i += 1;
    }
    let grand = total_a.wrapping_add(total_b);
    let spend_ok = grand >= min_total;
    end_cycle_tracking("sum_and_threshold");

    // ── conjunct 2: nights above the bar ─────────────────────────────────────
    // Integer division on private data. Cheap here, and not expressible as a
    // linear relation over commitments — which is the whole reason this is a
    // zkVM rather than a Bulletproof.
    start_cycle_tracking("qualifying_nights");
    let mut qualifying: u64 = 0;
    i = 0;
    while i < N {
        let rate = if nights[i] > 0 { amounts[i] / nights[i] } else { 0 };
        if rate > nightly_bar {
            qualifying = qualifying.wrapping_add(nights[i]);
        }
        i += 1;
    }
    let nights_ok = qualifying >= min_nights;
    end_cycle_tracking("qualifying_nights");

    // Only the conjunction leaves. Not the total, not which stays qualified, not
    // how far past either bar the member sits.
    spend_ok && nights_ok
}

/// Big-endian digest → the little-endian limb order the inline expects.
fn digest_to_scalar(d: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut i = 0usize;
    while i < 4 {
        let mut w = [0u8; 8];
        w.copy_from_slice(&d[24 - i * 8..32 - i * 8]);
        out[i] = u64::from_be_bytes(w);
        i += 1;
    }
    out
}
