#![cfg_attr(feature = "guest", no_std)]
//! What does it cost to PARSE the transcript inside the circuit?
//!
//! Today the attestor parses `recv` with regexes and signs the numbers it found.
//! That step is the one link no proof system covers: whether
//! `/"amount":([0-9.]+)/` really captures "annual booking spend" is a judgment
//! about a third party's JSON API, not a computation.
//!
//! This guest moves the extraction inside: the notary signs the RAW transcript,
//! the circuit hashes it, verifies that signature, scans it for the pattern, sums
//! what it finds, and compares against a threshold. The attestor's parser is out
//! of the trust base — replaced by the parser compiled into this guest.
//!
//! Note what that does and does not buy. It proves the scan was applied
//! faithfully. It proves nothing about whether the scan is the RIGHT one — a
//! guest keyed on the wrong field is just as wrong, and just as provable.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

/// Disclosed transcript window. Fixed and padded: the trace must not vary with
/// the real length, or its size leaks it.
pub const T: usize = 1024;
/// serde only derives for arrays up to 32, so the window arrives as 32×32.
pub const CH: usize = 32;
/// The needle: `"amount":` followed by digits. The shape Booking returns.
const PAT: [u8; 9] = *b"\"amount\":";

#[jolt::provable(stack_size = 65536, heap_size = 262144, max_trace_length = 8388608)]
fn parse_in_circuit(
    transcript: jolt::TrustedAdvice<[[u8; CH]; CH]>, // the authenticated recv (private)
    subject: [u8; 20],
    tag: [u8; 8],
    q: [u64; 8],
    min_total: u64,
    r: jolt::TrustedAdvice<[u64; 4]>,
    s: jolt::TrustedAdvice<[u64; 4]>,
) -> bool {
    let chunks = *transcript.deref();
    let mut t = [0u8; T];
    let mut c = 0usize;
    while c < CH {
        t[c * CH..(c + 1) * CH].copy_from_slice(&chunks[c]);
        c += 1;
    }

    // The notary signs the RAW bytes, not extracted values — that is the whole
    // point: nobody gets to decide what the numbers are before the circuit runs.
    start_cycle_tracking("sha_transcript");
    let mut blob = [0u8; T + 28];
    blob[..T].copy_from_slice(&t);
    blob[T..T + 20].copy_from_slice(&subject);
    blob[T + 20..T + 28].copy_from_slice(&tag);
    let digest = Sha256::digest(&blob);
    end_cycle_tracking("sha_transcript");

    start_cycle_tracking("ecdsa_verify");
    let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&digest)).unwrap_or_spoil_proof();
    let rr = Secp256k1Fr::from_u64_arr(&*r.deref()).unwrap_or_spoil_proof();
    let ss = Secp256k1Fr::from_u64_arr(&*s.deref()).unwrap_or_spoil_proof();
    let qq = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
    end_cycle_tracking("ecdsa_verify");

    // The scan. Every byte is visited whether or not it matches, because a
    // data-dependent early exit would make the trace length reveal the content.
    start_cycle_tracking("scan_and_sum");
    let mut total: u64 = 0;
    let mut i = 0usize;
    while i + PAT.len() < T {
        let mut hit = true;
        let mut k = 0usize;
        while k < PAT.len() {
            if t[i + k] != PAT[k] {
                hit = false;
            }
            k += 1;
        }
        if hit {
            // digits after the needle, capped so the loop is bounded
            let mut v: u64 = 0;
            let mut j = i + PAT.len();
            let mut d = 0usize;
            while d < 12 && j < T {
                let c = t[j];
                if c >= b'0' && c <= b'9' {
                    v = v.wrapping_mul(10).wrapping_add((c - b'0') as u64);
                } else {
                    d = 12; // stop consuming, without branching out of the loop
                }
                j += 1;
                d += 1;
            }
            total = total.wrapping_add(v);
        }
        i += 1;
    }
    end_cycle_tracking("scan_and_sum");

    total >= min_total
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
