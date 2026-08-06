#![cfg_attr(feature = "guest", no_std)]
//! The full JMPR Elite gate under ONE notary signature covering BOTH sources.
//!
//! Same predicate as `jmpr-elite-zk` — annual spend across two sources >= $20k
//! AND >= 15 nights above $150/night — but the notary signs a single blob rather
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
use jolt_inlines_sha2::Sha256;

const N: usize = 24;
/// amounts ‖ nights ‖ total_b ‖ subject ‖ tag_a ‖ tag_b ‖ window_start ‖ window_end
const BLOB: usize = N * 8 + N * 8 + 8 + 20 + 8 + 8 + 8 + 8;

#[jolt::provable(max_output_size = 4096, stack_size = 65536, heap_size = 262144, max_trace_length = 8388608)]
fn jmpr_elite_extsig(
    // ── private ──────────────────────────────────────────────────────────────
    amounts: jolt::TrustedAdvice<[u64; N]>, // per-stay cents, source A
    nights: jolt::TrustedAdvice<[u64; N]>,  // per-stay nights, source A
    total_b: jolt::TrustedAdvice<[u64; 1]>, // annual total, source B
    // ── public ───────────────────────────────────────────────────────────────
    subject: [u8; 20],
    tag_a: [u8; 8],
    tag_b: [u8; 8],
    window_start: u64,
    window_end: u64,
    min_total: u64,
    nightly_bar: u64,
    min_nights: u64,
) -> [u8; 32] {
    let amounts = *amounts.deref();
    let nights = *nights.deref();
    let total_b = (*total_b.deref())[0];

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
    blob[o..o + 20].copy_from_slice(&subject);
    o += 20;
    blob[o..o + 8].copy_from_slice(&tag_a);
    o += 8;
    blob[o..o + 8].copy_from_slice(&tag_b);
    o += 8;
    blob[o..o + 8].copy_from_slice(&window_start.to_le_bytes());
    o += 8;
    blob[o..o + 8].copy_from_slice(&window_end.to_le_bytes());
    let digest = Sha256::digest(&blob);
    end_cycle_tracking("blob_and_sha");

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

    // The digest leaves as a PUBLIC output. The partner checks the notary's
    // ECDSA over it natively, outside this proof — that is the whole point of
    // this variant, and the whole cost of it: `digest` is a stable fingerprint
    // of the stay set, so two verifiers can compare it and link the holder.
    // The gate is an ASSERTION, not a returned bool: a holder who does not
    // qualify produces no proof at all. The partner reads the outcome from the
    // absence of a panic, which it already checks.
    assert!(spend_ok && nights_ok);
    digest
}

