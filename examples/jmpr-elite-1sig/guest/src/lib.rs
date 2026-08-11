#![cfg_attr(feature = "guest", no_std)]
//! The full JMPR Elite gate under ONE notary signature covering BOTH sources.
//!
//! Same predicate as `jmpr-elite-zk` — annual spend across two sources >= $20k
//! OR >= 15 nights above $150/night — but the notary signs a single blob rather
//! than one per source. Nothing about the trust model changes: the two-signature
//! version already required both blobs to carry the SAME `subject` and verify
//! against the SAME pubkey, so merging them makes structural what was checked.
//! What changes is the price. A second ECDSA cost 205,670 cycles; the eight extra
//! bytes it becomes here cost nothing.
//!
//! This does NOT need two concurrent TLS sessions. The signature verified here is
//! REP's re-sign over values extracted from already-verified presentations, and
//! presentations are durable — the sessions can be weeks apart.
//!
//! The window is signed AND public. Without it "annual spend" is unfalsifiable:
//! nothing would stop a prover pooling three years of stays into one blob and
//! calling it a year. The partner must see which period the verdict covers.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

const N: usize = 24;
/// amounts ‖ nights ‖ total_b ‖ subject_root ‖ tag_a ‖ tag_b ‖ window_start ‖ window_end
const BLOB: usize = N * 8 + N * 8 + 8 + 32 + 8 + 8 + 8 + 8;

/// Domain bytes for the two subject derivations. One byte suffices because every
/// operand is fixed width — the messages are 33 and 65 bytes, different lengths
/// with different first bytes. Add a variable-width operand and this needs a
/// length prefix, or `(a‖b)` starts colliding with `(a'‖b')`.
const DOM_ROOT: u8 = 0x01;
const DOM_PAIR: u8 = 0x02;

#[jolt::provable(max_output_size = 4096, stack_size = 65536, heap_size = 262144, max_trace_length = 524288)]
fn jmpr_elite_1sig(
    // ── private ──────────────────────────────────────────────────────────────
    amounts: jolt::TrustedAdvice<[u64; N]>, // per-stay cents, source A
    nights: jolt::TrustedAdvice<[u64; N]>,  // per-stay nights, source A
    total_b: jolt::TrustedAdvice<[u64; 1]>, // annual total, source B
    // The holder's zk-subject secret and the subject the notary signed. BOTH are
    // private: publishing the root is what made the old design linkable, and the
    // secret is what turns "these bytes are the subject" into an actual proof of
    // ownership — knowing the preimage IS being the subject.
    holder_secret: jolt::TrustedAdvice<[u8; 32]>,
    subject_root: jolt::TrustedAdvice<[u8; 32]>,
    // ── public ───────────────────────────────────────────────────────────────
    // NOT in the signed blob, deliberately: a per-partner value inside the blob
    // would force the notary to re-sign per verifier, putting it online in the
    // presentation path and handing it a log of who the holder presents to.
    partner_id: [u8; 32],
    tag_a: [u8; 8],
    tag_b: [u8; 8],
    window_start: u64,
    window_end: u64,
    q: [u64; 8],
    min_total: u64,
    nightly_bar: u64,
    min_nights: u64,
    // ── the ONE signature ────────────────────────────────────────────────────
    r: jolt::TrustedAdvice<[u64; 4]>,
    s: jolt::TrustedAdvice<[u64; 4]>,
) -> [u8; 32] {
    let amounts = *amounts.deref();
    let nights = *nights.deref();
    let total_b = (*total_b.deref())[0];
    let hs = *holder_secret.deref();
    let root = *subject_root.deref();

    // ── ownership, in-circuit ────────────────────────────────────────────────
    // The notary signed `root`. Proving knowledge of its preimage is what makes
    // the presenter the subject rather than someone holding a copy of the proof.
    start_cycle_tracking("subject_binding");
    let mut pre = [0u8; 33];
    pre[0] = DOM_ROOT;
    pre[1..33].copy_from_slice(&hs);
    let recomputed = Sha256::digest(&pre);
    let mut i = 0usize;
    while i < 32 {
        assert!(recomputed[i] == root[i]);
        i += 1;
    }
    end_cycle_tracking("subject_binding");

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
    blob[o..o + 8].copy_from_slice(&total_b.to_le_bytes());
    o += 8;
    blob[o..o + 32].copy_from_slice(&root);
    o += 32;
    blob[o..o + 8].copy_from_slice(&tag_a);
    o += 8;
    blob[o..o + 8].copy_from_slice(&tag_b);
    o += 8;
    blob[o..o + 8].copy_from_slice(&window_start.to_le_bytes());
    o += 8;
    blob[o..o + 8].copy_from_slice(&window_end.to_le_bytes());
    let digest = Sha256::digest(&blob);
    end_cycle_tracking("blob_and_sha");

    start_cycle_tracking("ecdsa_verify");
    let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&digest)).unwrap_or_spoil_proof();
    let rr = Secp256k1Fr::from_u64_arr(&*r.deref()).unwrap_or_spoil_proof();
    let ss = Secp256k1Fr::from_u64_arr(&*s.deref()).unwrap_or_spoil_proof();
    let qq = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
    ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
    end_cycle_tracking("ecdsa_verify");

    start_cycle_tracking("sum_and_threshold");
    let mut total_a: u64 = 0;
    i = 0;
    while i < N {
        total_a = total_a.wrapping_add(amounts[i]);
        i += 1;
    }
    let spend_ok = total_a.wrapping_add(total_b) >= min_total;
    end_cycle_tracking("sum_and_threshold");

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

    // The gate is an ASSERTION now, not a returned bool — the single output slot
    // carries the pairwise subject instead. A holder who does not qualify builds
    // no valid proof, and the verifier reads that from `panicked`, which it has
    // to check anyway.
    assert!(spend_ok || nights_ok);

    // ── the only identity that leaves ────────────────────────────────────────
    // Different for every partner, and not computable from any other partner's
    // value, from the graph node commitment, or from the context nullifier.
    start_cycle_tracking("pairwise_subject");
    let mut m = [0u8; 65];
    m[0] = DOM_PAIR;
    m[1..33].copy_from_slice(&hs);
    m[33..65].copy_from_slice(&partner_id);
    let out = Sha256::digest(&m);
    end_cycle_tracking("pairwise_subject");
    out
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
