#![cfg_attr(feature = "guest", no_std)]

//! REP × Jolt — AGGREGATE travel-spend predicate with HIDDEN amounts.
//!
//! Proves that the user's total travel spend across TWO independently
//! notary-attested sources (Airbnb + Booking.com) exceeds a threshold — WITHOUT
//! revealing either amount or the total. This is the case a plain notary
//! signature can't cover: a single signature attests one value, but summing two
//! separately-attested private values and proving the aggregate predicate needs
//! computation over private inputs — a zkVM's job.
//!
//! For each source the guest recomputes the 36-byte claim the notary signed
//! (`amount ‖ subject ‖ server_tag`), verifies the notary's secp256k1 signature
//! over it, then sums the amounts and asserts `total > threshold`. The SAME
//! `subject` binds both claims to one identity (you can't add a stranger's
//! Airbnb spend to your Booking spend). `amount_a/b` and both signatures are
//! `jolt::TrustedAdvice` (private); the verifier gets only a commitment. Build
//! with feature `zk` (BlindFold) so the commitment + trace are hiding.
//!
//! Public inputs: threshold, subject, the two server tags, notary key. What the
//! verifier learns: "this identity's Airbnb+Booking spend, both notary-attested,
//! is over $threshold" — not the components, not the total.

use core::ops::Deref;

use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

#[jolt::provable(heap_size = 131072, max_trace_length = 1048576)]
fn travel_spend_over(
    amount_a: jolt::TrustedAdvice<u64>,        // Airbnb spend (private)
    amount_b: jolt::TrustedAdvice<u64>,        // Booking spend (private)
    threshold_cents: u64,                      // public
    subject: [u8; 20],                         // public — same identity for both
    tag_a: [u8; 8],                            // public, e.g. b"airbnb\0\0"
    tag_b: [u8; 8],                            // public, e.g. b"booking\0"
    q: [u64; 8],                               // public — notary pubkey (one notary)
    r_a: jolt::TrustedAdvice<[u64; 4]>,        // Airbnb sig (private)
    s_a: jolt::TrustedAdvice<[u64; 4]>,
    r_b: jolt::TrustedAdvice<[u64; 4]>,        // Booking sig (private)
    s_b: jolt::TrustedAdvice<[u64; 4]>,
) {
    let amount_a = *amount_a.deref();
    let amount_b = *amount_b.deref();

    // Each source: verify the notary signed `amount ‖ subject ‖ tag`. The shared
    // subject binds both to one identity.
    verify_notary_claim(amount_a, &subject, &tag_a, &q, *r_a.deref(), *s_a.deref());
    verify_notary_claim(amount_b, &subject, &tag_b, &q, *r_b.deref(), *s_b.deref());

    // Aggregate the two attested spends and check the predicate on the SUM.
    // Overflow (impossible for real amounts) collapses to 0, which fails the
    // predicate — never a false positive.
    let total = amount_a.checked_add(amount_b).unwrap_or(0);
    (total > threshold_cents).then_some(()).unwrap_or_spoil_proof();
}

/// Verify the notary's secp256k1 signature over `amount ‖ subject ‖ tag`.
fn verify_notary_claim(
    amount: u64,
    subject: &[u8; 20],
    tag: &[u8; 8],
    q: &[u64; 8],
    r: [u64; 4],
    s: [u64; 4],
) {
    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount.to_le_bytes());
    claim[8..28].copy_from_slice(subject);
    claim[28..36].copy_from_slice(tag);

    let digest = Sha256::digest(&claim);
    let z = digest_to_scalar(&digest);

    let z = Secp256k1Fr::from_u64_arr(&z).unwrap_or_spoil_proof();
    let r = Secp256k1Fr::from_u64_arr(&r).unwrap_or_spoil_proof();
    let s = Secp256k1Fr::from_u64_arr(&s).unwrap_or_spoil_proof();
    let q = Secp256k1Point::from_u64_arr(q).unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();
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
