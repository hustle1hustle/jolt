#![cfg_attr(feature = "guest", no_std)]

//! REP × Jolt — booking-spend predicate with a HIDDEN amount.
//!
//! Same predicate as `booking-spend`, but the amount AND the notary signature
//! are `jolt::TrustedAdvice` (private witnesses): the verifier receives only a
//! commitment to them, never the values. So a valid proof shows "the notary
//! signed a booking claim for this subject/server with spend > threshold"
//! WITHOUT revealing the amount ($323.69) or the signature (which would
//! fingerprint the amount). Public: threshold, subject, server_tag, notary key.
//!
//! Build the prover with feature `zk` (BlindFold) so the commitment + trace are
//! hiding — without it the amount commitment is only binding and a low-entropy
//! amount could be brute-forced.

use core::ops::Deref;

use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

#[jolt::provable(heap_size = 131072, max_trace_length = 524288)]
fn booking_spend_over(
    amount_cents: jolt::TrustedAdvice<u64>,
    threshold_cents: u64,
    subject: [u8; 20],
    server_tag: [u8; 8],
    q: [u64; 8],
    r: jolt::TrustedAdvice<[u64; 4]>,
    s: jolt::TrustedAdvice<[u64; 4]>,
) {
    let amount = *amount_cents.deref();
    let r = *r.deref();
    let s = *s.deref();

    // Reconstruct the 36-byte claim the notary signed.
    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount.to_le_bytes());
    claim[8..28].copy_from_slice(&subject);
    claim[28..36].copy_from_slice(&server_tag);

    let digest = Sha256::digest(&claim);
    let z = digest_to_scalar(&digest);

    // Verify the notary signature over the (hidden) claim.
    let z = Secp256k1Fr::from_u64_arr(&z).unwrap_or_spoil_proof();
    let r = Secp256k1Fr::from_u64_arr(&r).unwrap_or_spoil_proof();
    let s = Secp256k1Fr::from_u64_arr(&s).unwrap_or_spoil_proof();
    let q = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();

    // The predicate over the hidden amount.
    (amount > threshold_cents).then_some(()).unwrap_or_spoil_proof();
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
