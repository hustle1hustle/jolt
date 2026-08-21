#![cfg_attr(feature = "guest", no_std)]
//! The JMPR Elite gate anchored DIRECTLY to the TLSNotary attestation — no REP
//! signature, no `/claim-set`, no server that sees a stay.
//!
//! What the notary actually signs (tlsn rev a49dd637, `attestation/src/lib.rs`):
//! a 52-byte `Header { id: [u8;16], version: u32, root: [u8;32] }` over
//! secp256k1. The root is a Merkle root (rs_merkle, SHA-256, node = H(l‖r)) over
//! the attestation's fields — `server_name`, `cert_commitment`, and the
//! transcript commitments. A hash commitment to a transcript range is the leaf
//! `H(bytes ‖ blinder)` with a 16-byte blinder (`hash_plaintext`). The notary
//! never sees `bytes` or `blinder` — only the hash — so this is the ONE place a
//! signature can come from without any party reading the data.
//!
//! The guest therefore proves, per presentation:
//!   1. ecdsa_verify(SHA256(Header), r, s, q_notary)        — the notary signed this root
//!   2. leaf_data = SHA256(bytes ‖ blinder), and its Merkle path reaches Header.root
//!   3. leaf_host = SHA256(server_name_bytes ‖ blinder_h), path reaches the SAME root,
//!      and server_name == the expected host      — else a notarised session with
//!      evil.com carrying `"amount":999999` would pass
//!   4. parse `bytes` — committed as digits only, fixed width — into amounts/nights/dates
//! then the predicate as in `jmpr-elite-1sig`, plus the window in-circuit.
//!
//! Committed byte layout (what the prover asked the notary to commit, as a
//! RangeSet over the transcript): per stay, 8 ASCII digits of cents, 2 of
//! nights, 5 of checkout day-number (days since 1970-01-01). 15 bytes × N stays.
//! The ranges can start and end anywhere in the transcript, so `"amount":` and
//! `,"currency"` are simply not in the committed set — the circuit never sees
//! JSON, only digits. (Checkout as a day-number is a simplification for the
//! measurement: a real range would commit the ISO date's 10 bytes and the guest
//! would do the civil-date arithmetic; that is ~30 cycles a stay and does not
//! move the number below.)
//!
//! This is the measurement target for "remove /claim-set". Everything that was
//! an estimate in REP_NO_CLAIMSET_RESEARCH.md is a cycle-tracked region here.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

/// Stays per presentation committed by the prover. 10 is what the live Booking
/// run returned; the research note's "~200 B per presentation" assumes this.
pub const N: usize = 10;
/// ASCII bytes per stay: 8 cents + 2 nights + 5 checkout-day.
pub const STAY_BYTES: usize = 15;
pub const DATA_BYTES: usize = N * STAY_BYTES; // 150
/// serde derives stop at 32-byte arrays, so wide inputs travel as rows of 32.
pub const DATA_ROWS: usize = (DATA_BYTES + 31) / 32; // 5 → 160 B, last 10 zero
/// Merkle depth: the attestation body has a handful of fields; 8 leaves → 3 levels.
pub const DEPTH: usize = 3;
pub const HOST_MAX: usize = 24; // "www.booking.com" is 15; "www.airbnb.com" 14

const DOM_ROOT: u8 = 0x01;
const DOM_PAIR: u8 = 0x02;

/// One presentation's public material. Everything here the partner sees.
/// Private material (bytes, blinders) arrives as TrustedAdvice.
#[derive(Clone, Copy)]
pub struct Attest {
    pub header: [[u8; 32]; 2],     // 52 signed bytes ‖ 12 zero pad, as two rows
    pub path_data: [[u8; 32]; DEPTH],
    pub path_data_dirs: [u8; DEPTH], // 0 = sibling on right, 1 = sibling on left
    pub path_host: [[u8; 32]; DEPTH],
    pub path_host_dirs: [u8; DEPTH],
}

#[jolt::provable(max_output_size = 4096, stack_size = 65536, heap_size = 262144, max_trace_length = 1048576)]
fn jmpr_elite_tlsn(
    // ── presentation A (booking) ─────────────────────────────────────────────
    hdr_a: [[u8; 32]; 2],
    path_a: [[u8; 32]; DEPTH],
    dirs_a: [u8; DEPTH],
    hpath_a: [[u8; 32]; DEPTH],
    hdirs_a: [u8; DEPTH],
    r_a: jolt::TrustedAdvice<[u64; 4]>,
    s_a: jolt::TrustedAdvice<[u64; 4]>,
    bytes_a: jolt::TrustedAdvice<[[u8; 32]; DATA_ROWS]>,
    blind_a: jolt::TrustedAdvice<[u8; 16]>,
    host_a: jolt::TrustedAdvice<[u8; HOST_MAX]>,
    host_len_a: u64,
    hblind_a: jolt::TrustedAdvice<[u8; 16]>,
    // ── presentation B (airbnb) ──────────────────────────────────────────────
    hdr_b: [[u8; 32]; 2],
    path_b: [[u8; 32]; DEPTH],
    dirs_b: [u8; DEPTH],
    hpath_b: [[u8; 32]; DEPTH],
    hdirs_b: [u8; DEPTH],
    r_b: jolt::TrustedAdvice<[u64; 4]>,
    s_b: jolt::TrustedAdvice<[u64; 4]>,
    bytes_b: jolt::TrustedAdvice<[[u8; 32]; DATA_ROWS]>,
    blind_b: jolt::TrustedAdvice<[u8; 16]>,
    host_b: jolt::TrustedAdvice<[u8; HOST_MAX]>,
    host_len_b: u64,
    hblind_b: jolt::TrustedAdvice<[u8; 16]>,
    // ── shared ───────────────────────────────────────────────────────────────
    q: [u64; 8],                    // the NOTARY's key — pinned by the partner
    expected_host_a: [u8; HOST_MAX],
    expected_host_b: [u8; HOST_MAX],
    holder_secret: jolt::TrustedAdvice<[u8; 32]>,
    subject_root: jolt::TrustedAdvice<[u8; 32]>,
    partner_id: [u8; 32],
    window_start_day: u64,
    window_end_day: u64,
    min_total: u64,
    nightly_bar: u64,
    min_nights: u64,
) -> [u8; 32] {
    // ── 0. ownership: subject_root is derived from holder_secret ────────────
    start_cycle_tracking("subject_binding");
    let hs = *holder_secret.deref();
    let root = *subject_root.deref();
    let mut m = [0u8; 33];
    m[0] = DOM_ROOT;
    m[1..].copy_from_slice(&hs);
    let d = Sha256::digest(&m);
    let mut i = 0usize;
    while i < 32 {
        if d[i] != root[i] {
            jolt::end_cycle_tracking("subject_binding");
            panic!("subject_root mismatch");
        }
        i += 1;
    }
    end_cycle_tracking("subject_binding");

    // ── 1–3 for A, then B ─────────────────────────────────────────────────
    let (amounts_a, nights_a, days_a) = attest_and_parse(
        "A", &hdr_a, &path_a, &dirs_a, &hpath_a, &hdirs_a,
        &*r_a.deref(), &*s_a.deref(), &q,
        bytes_a.deref(), blind_a.deref(), host_a.deref(), host_len_a as usize, hblind_a.deref(),
        &expected_host_a,
    );
    let (amounts_b, nights_b, days_b) = attest_and_parse(
        "B", &hdr_b, &path_b, &dirs_b, &hpath_b, &hdirs_b,
        &*r_b.deref(), &*s_b.deref(), &q,
        bytes_b.deref(), blind_b.deref(), host_b.deref(), host_len_b as usize, hblind_b.deref(),
        &expected_host_b,
    );

    // ── 5. predicate, with the window IN-CIRCUIT ──────────────────────────
    start_cycle_tracking("predicate_with_window");
    let mut total: u64 = 0;
    let mut qualifying: u64 = 0;
    let mut k = 0usize;
    while k < N {
        // window filter on both sources: checkout in [start, end)
        if days_a[k] >= window_start_day && days_a[k] < window_end_day {
            total = total.wrapping_add(amounts_a[k]);
            if nights_a[k] > 0 && amounts_a[k] / nights_a[k] > nightly_bar {
                qualifying = qualifying.wrapping_add(nights_a[k]);
            }
        }
        if days_b[k] >= window_start_day && days_b[k] < window_end_day {
            total = total.wrapping_add(amounts_b[k]);
            if nights_b[k] > 0 && amounts_b[k] / nights_b[k] > nightly_bar {
                qualifying = qualifying.wrapping_add(nights_b[k]);
            }
        }
        k += 1;
    }
    let spend_ok = total >= min_total;
    let nights_ok = qualifying >= min_nights;
    end_cycle_tracking("predicate_with_window");
    assert!(spend_ok || nights_ok);

    // ── 6. the only identity that leaves ──────────────────────────────────
    start_cycle_tracking("pairwise_subject");
    let mut pm = [0u8; 65];
    pm[0] = DOM_PAIR;
    pm[1..33].copy_from_slice(&hs);
    pm[33..65].copy_from_slice(&partner_id);
    let out = Sha256::digest(&pm);
    end_cycle_tracking("pairwise_subject");
    out
}

/// Steps 1–4 for one presentation. Returns the parsed stays.
#[allow(clippy::too_many_arguments)]
fn attest_and_parse(
    tag: &str,
    header: &[[u8; 32]; 2],
    path: &[[u8; 32]; DEPTH], dirs: &[u8; DEPTH],
    hpath: &[[u8; 32]; DEPTH], hdirs: &[u8; DEPTH],
    r: &[u64; 4], s: &[u64; 4], q: &[u64; 8],
    bytes_rows: &[[u8; 32]; DATA_ROWS], blinder: &[u8; 16],
    host: &[u8; HOST_MAX], host_len: usize, hblinder: &[u8; 16],
    expected_host: &[u8; HOST_MAX],
) -> ([u64; N], [u64; N], [u64; N]) {
    // 1. the notary signed this header
    if tag == "A" { start_cycle_tracking("ecdsa_A"); } else { start_cycle_tracking("ecdsa_B"); }
    let mut hdr = [0u8; 52];
    hdr[..32].copy_from_slice(&header[0]);
    hdr[32..].copy_from_slice(&header[1][..20]);
    let hdigest = Sha256::digest(&hdr);
    let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&hdigest)).unwrap_or_spoil_proof();
    let rr = Secp256k1Fr::from_u64_arr(r).unwrap_or_spoil_proof();
    let ss = Secp256k1Fr::from_u64_arr(s).unwrap_or_spoil_proof();
    let qq = Secp256k1Point::from_u64_arr(q).unwrap_or_spoil_proof();
    ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
    if tag == "A" { end_cycle_tracking("ecdsa_A"); } else { end_cycle_tracking("ecdsa_B"); }

    let mut root = [0u8; 32];
    root.copy_from_slice(&hdr[20..52]);

    // 2. data leaf = H(bytes ‖ blinder), path → root
    let mut bytes = [0u8; DATA_BYTES];
    let mut ri = 0usize;
    while ri < DATA_BYTES {
        bytes[ri] = bytes_rows[ri / 32][ri % 32];
        ri += 1;
    }
    let bytes = &bytes;
    if tag == "A" { start_cycle_tracking("leaf_merkle_A"); } else { start_cycle_tracking("leaf_merkle_B"); }
    let mut pre = [0u8; DATA_BYTES + 16];
    pre[..DATA_BYTES].copy_from_slice(bytes);
    pre[DATA_BYTES..].copy_from_slice(blinder);
    let leaf = Sha256::digest(&pre);
    let computed = merkle_up(&leaf, path, dirs);
    assert_eq32(&computed, &root);

    // 3. host leaf = H(server_name ‖ blinder_h), path → SAME root, name == expected
    let mut hpre = [0u8; HOST_MAX + 16];
    hpre[..HOST_MAX].copy_from_slice(host);
    hpre[HOST_MAX..].copy_from_slice(hblinder);
    // only the first host_len bytes are the name; commit is over the padded buffer
    // for fixed width — the prover commits exactly these HOST_MAX bytes.
    let hleaf = Sha256::digest(&hpre);
    let hcomputed = merkle_up(&hleaf, hpath, hdirs);
    assert_eq32(&hcomputed, &root);
    let mut i = 0usize;
    while i < HOST_MAX {
        if i < host_len && host[i] != expected_host[i] {
            panic!("host mismatch");
        }
        i += 1;
    }
    if tag == "A" { end_cycle_tracking("leaf_merkle_A"); } else { end_cycle_tracking("leaf_merkle_B"); }

    // 4. parse digits: per stay 8 cents ‖ 2 nights ‖ 5 day
    if tag == "A" { start_cycle_tracking("parse_A"); } else { start_cycle_tracking("parse_B"); }
    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let mut days = [0u64; N];
    let mut k = 0usize;
    while k < N {
        let o = k * STAY_BYTES;
        amounts[k] = digits(&bytes[o..o + 8]);
        nights[k] = digits(&bytes[o + 8..o + 10]);
        days[k] = digits(&bytes[o + 10..o + 15]);
        k += 1;
    }
    if tag == "A" { end_cycle_tracking("parse_A"); } else { end_cycle_tracking("parse_B"); }
    (amounts, nights, days)
}

/// rs_merkle: node = H(left ‖ right), no prefix. `dir` = 1 ⇒ sibling is on the left.
fn merkle_up(leaf: &[u8; 32], path: &[[u8; 32]; DEPTH], dirs: &[u8; DEPTH]) -> [u8; 32] {
    let mut cur = *leaf;
    let mut lvl = 0usize;
    while lvl < DEPTH {
        let mut pair = [0u8; 64];
        if dirs[lvl] == 1 {
            pair[..32].copy_from_slice(&path[lvl]);
            pair[32..].copy_from_slice(&cur);
        } else {
            pair[..32].copy_from_slice(&cur);
            pair[32..].copy_from_slice(&path[lvl]);
        }
        cur = Sha256::digest(&pair);
        lvl += 1;
    }
    cur
}

fn digits(b: &[u8]) -> u64 {
    let mut v: u64 = 0;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c < b'0' || c > b'9' {
            panic!("non-digit in committed range");
        }
        v = v.wrapping_mul(10).wrapping_add((c - b'0') as u64);
        i += 1;
    }
    v
}

fn assert_eq32(a: &[u8; 32], b: &[u8; 32]) {
    let mut i = 0usize;
    while i < 32 {
        if a[i] != b[i] {
            panic!("merkle root mismatch");
        }
        i += 1;
    }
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
