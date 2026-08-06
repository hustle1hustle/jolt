#![cfg_attr(feature = "guest", no_std)]
//! Clause 2 of the JMPR Elite gate, ALONE: ">= 15 nights at a rate above $150".
//!
//! Split out to price the branching half on its own. Clause 1 (annual spend over
//! a threshold) is linear and belongs in Pedersen + a range proof, where it costs
//! milliseconds; only this clause genuinely needs a zkVM, because counting how
//! many stays clear a bar is comparison -> indicator -> sum -> threshold over
//! private values, and an indicator is not a linear combination.
//!
//! One source, so ONE signature. That is the whole story of the cost: the second
//! source in the full predicate paid for a second ECDSA and bought nothing this
//! clause needs — the airbnb annual total says nothing about nightly rates.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

const N: usize = 24;
/// Unchanged from the full predicate: the rate is amount/nights, so BOTH arrays
/// stay in the signed blob even though only the count leaves the circuit.
const BLOB: usize = N * 8 + N * 8 + 20 + 8;

#[jolt::provable(stack_size = 65536, heap_size = 262144, max_trace_length = 8388608)]
fn jmpr_nights(
    amounts: jolt::TrustedAdvice<[u64; N]>, // cents per stay (private)
    nights: jolt::TrustedAdvice<[u64; N]>,  // nights per stay (private)
    subject: [u8; 20],
    tag: [u8; 8],
    q: [u64; 8],      // notary pubkey
    nightly_bar: u64, // 15_000 cents = $150
    min_nights: u64,  // 15
    r: jolt::TrustedAdvice<[u64; 4]>,
    s: jolt::TrustedAdvice<[u64; 4]>,
) -> bool {
    let amounts = *amounts.deref();
    let nights = *nights.deref();

    start_cycle_tracking("blob_and_sha");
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
    end_cycle_tracking("blob_and_sha");

    start_cycle_tracking("ecdsa_verify");
    let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&digest)).unwrap_or_spoil_proof();
    let rr = Secp256k1Fr::from_u64_arr(&*r.deref()).unwrap_or_spoil_proof();
    let ss = Secp256k1Fr::from_u64_arr(&*s.deref()).unwrap_or_spoil_proof();
    let qq = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
    end_cycle_tracking("ecdsa_verify");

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
    let ok = qualifying >= min_nights;
    end_cycle_tracking("qualifying_nights");

    ok
}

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
