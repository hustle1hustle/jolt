#![cfg_attr(feature = "guest", no_std)]

//! REP × Jolt — booking-spend predicate guest.
//!
//! Proves that a Notary-signed booking claim carries a spend strictly greater
//! than a public threshold, binding the amount to the Notary's secp256k1
//! signature INSIDE the circuit.
//!
//! The Notary (the same party that verified the TLSNotary presentation for
//! `secure.booking.com`) signs a compact claim:
//!
//!     claim = amount_cents (8 LE) ‖ subject (20) ‖ server_tag (8)   // 36 bytes
//!
//! The guest recomputes `z = SHA256(claim)` from the claim fields, verifies the
//! Notary's ECDSA signature over `z`, and asserts `amount_cents > threshold`.
//! Because `z` is recomputed from `amount_cents` in-circuit, a valid proof binds
//! the predicate to *this* signed amount — the prover cannot substitute another.
//!
//! `subject` is the wallet the claim is bound to (identity), `server_tag` pins
//! the origin (e.g. b"booking\0"). Both are public, so a verifier learns WHO
//! proved WHAT about WHICH site — but not the amount (see note on advice below).

use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

#[jolt::provable(heap_size = 131072, max_trace_length = 524288)]
fn booking_spend_over(
    amount_cents: u64,
    threshold_cents: u64,
    subject: [u8; 20],
    server_tag: [u8; 8],
    r: [u64; 4],
    s: [u64; 4],
    q: [u64; 8],
) {
    // Reconstruct the exact 36-byte claim the Notary signed.
    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount_cents.to_le_bytes());
    claim[8..28].copy_from_slice(&subject);
    claim[28..36].copy_from_slice(&server_tag);

    // z = SHA256(claim) as the scalar the ECDSA math consumes.
    let digest = Sha256::digest(&claim);
    let z = digest_to_scalar(&digest);

    // Verify the Notary signature over the claim. Any mismatch spoils the proof.
    let z = Secp256k1Fr::from_u64_arr(&z).unwrap_or_spoil_proof();
    let r = Secp256k1Fr::from_u64_arr(&r).unwrap_or_spoil_proof();
    let s = Secp256k1Fr::from_u64_arr(&s).unwrap_or_spoil_proof();
    let q = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();

    // The predicate. Assert (not return): a valid proof MEANS spend > threshold.
    (amount_cents > threshold_cents).then_some(()).unwrap_or_spoil_proof();
}

/// A 32-byte big-endian SHA-256 digest → secp256k1 scalar as `[u64; 4]` in the
/// little-endian LIMB order `from_u64_arr` expects (limb[0] = least significant,
/// each limb decoded big-endian). Matches the secp256k1 example's `z` layout.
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
