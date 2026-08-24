#![cfg_attr(feature = "guest", no_std)]
//! The JMPR Elite gate over REAL tlsn attestation bytes (rev a49dd637).
//!
//! Unlike `jmpr-elite-tlsn`, nothing here is a model. The host feeds bytes that
//! the actual `tlsn-attestation` crate produced — header BCS, the leaf preimages
//! with their domain separators, Merkle paths with rs_merkle's odd-node
//! promotion — and the guest reproduces the library's hashing exactly:
//!
//!   header   : ECDSA over the raw 54-byte BCS of Header (no domain prefix)
//!   leaf     : SHA256( blake3("TypeName")[..16] ‖ bcs(field) )
//!   node     : SHA256( left ‖ right ), odd node promoted unhashed
//!   commit   : SHA256( concat(ranges) ‖ blinder[16] ) — this hash sits INSIDE the
//!              bcs of TranscriptCommitment::Hash(PlaintextHash{..}), so the guest
//!              rebuilds that 517-byte bcs around it
//!   host     : a notary-added `rep.host` Extension leaf — the protocol has no
//!              server_name leaf; the name is otherwise only provable via X.509
//!
//! Per presentation the guest proves: notary signed this root; the `rep.host`
//! leaf under it names the expected host; the commitment leaf under it opens to
//! bytes I know; those bytes are digits that parse to stays. Then the predicate
//! with the window in-circuit.

use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

mod batch;

/// BATCH = true: one folded verification for both signatures (prover advises R_i.y).
/// BATCH = false: two independent ecdsa_verify calls (the measured baseline).
pub const BATCH: bool = true;

/// Upper bound on stays per presentation. The guest takes the ACTUAL count as a
/// public input (`stays_a`, `stays_b` ≤ N_MAX) and hashes exactly that many
/// bytes — one ELF for any account size. Padding a RangeSet is impossible (it
/// indexes real transcript bytes), so variable length is the only honest shape.
pub const N_MAX: usize = 10;
/// Each field is committed together with its JSON KEY, so the leaf under the
/// signed root binds not just the digits but that they are the value of
/// `"amount"`, `"nights"`, `"checkout_day"`. Without this a prover could commit
/// ranges over any favourable digit run in the genuine transcript (a hotelId, a
/// timestamp) and relabel it as spend — the notary only attests byte ranges, not
/// their JSON meaning. Per-stay committed bytes:
///   "amount":NNNNNNNN  (9 key + 8 digits = 17)
///   "nights":NN        (9 key + 2 digits = 11)
///   "checkout_day":NNNNN (15 key + 5 digits = 20)
pub const K_AMOUNT: &[u8] = b"\"amount\":";          // 9
pub const K_NIGHTS: &[u8] = b"\"nights\":";          // 9
pub const K_DAY: &[u8] = b"\"checkout_day\":";       // 15
pub const AM_KEY: usize = 9;  pub const AM_DIG: usize = 8;
pub const NI_KEY: usize = 9;  pub const NI_DIG: usize = 2;
pub const DA_KEY: usize = 15; pub const DA_DIG: usize = 5;
pub const STAY_BYTES: usize = AM_KEY + AM_DIG + NI_KEY + NI_DIG + DA_KEY + DA_DIG; // 48
pub const DATA_MAX: usize = N_MAX * STAY_BYTES;          // 480
pub const DATA_ROWS: usize = (DATA_MAX + 31) / 32;       // 15
/// bcs(TranscriptCommitment::Hash(PlaintextHash)) = 3 + 16·ranges + 2 + 32, with
/// ranges = 3·stays. At N_MAX: 517. The 32-byte hash is the LAST 32 bytes.
pub const RANGES_PER_STAY: usize = 3;
pub const TC_MAX: usize = 3 + 16 * RANGES_PER_STAY * N_MAX + 2 + 32;   // 517
pub const TC_ROWS: usize = (TC_MAX + 31) / 32;            // 17
#[inline(always)] pub const fn tc_len(stays: usize) -> usize { 3 + 16 * RANGES_PER_STAY * stays + 2 + 32 }
#[inline(always)] pub const fn data_len(stays: usize) -> usize { stays * STAY_BYTES }
/// bcs(Extension{id:"rep.host", value:host}) ≤ 1+8+1+HOST_MAX; padded to rows.
pub const EXT_MAX: usize = 32;
pub const DEPTH: usize = 3;                              // 6 leaves → 3 levels
pub const DOM_LEN: usize = 16;

const DOM_ROOT: u8 = 0x01;
const DOM_PAIR: u8 = 0x02;

#[jolt::provable(max_output_size = 4096, stack_size = 65536, heap_size = 262144, max_trace_length = 1048576)]
fn jmpr_elite_tlsn_real(
    // ── A ───────────────────────────────────────────────────────────────────
    hdr_a: [[u8; 32]; 2],            // 54 B bcs(Header) ‖ zero pad
    r_a: jolt::TrustedAdvice<[u64; 4]>,
    s_a: jolt::TrustedAdvice<[u64; 4]>,
    tc_bcs_a: [[u8; 32]; TC_ROWS],   // public: bcs of the commitment, hash bytes INCLUDED (they are public in the attestation)
    tc_path_a: [[u8; 32]; DEPTH],
    tc_dirs_a: [u8; DEPTH],          // 0 sib right, 1 sib left, 2 promoted
    ext_bcs_a: [u8; EXT_MAX],
    ext_len_a: u64,
    ext_path_a: [[u8; 32]; DEPTH],
    ext_dirs_a: [u8; DEPTH],
    stays_a: u64,                    // public: how many stays are committed (≤ N_MAX)
    bytes_a: jolt::TrustedAdvice<[[u8; 32]; DATA_ROWS]>,
    blind_a: jolt::TrustedAdvice<[u8; 16]>,
    ry_a: jolt::TrustedAdvice<[u64; 4]>,     // advised R_a.y for batch mode
    // ── B ───────────────────────────────────────────────────────────────────
    hdr_b: [[u8; 32]; 2],
    r_b: jolt::TrustedAdvice<[u64; 4]>,
    s_b: jolt::TrustedAdvice<[u64; 4]>,
    tc_bcs_b: [[u8; 32]; TC_ROWS],
    tc_path_b: [[u8; 32]; DEPTH],
    tc_dirs_b: [u8; DEPTH],
    ext_bcs_b: [u8; EXT_MAX],
    ext_len_b: u64,
    ext_path_b: [[u8; 32]; DEPTH],
    ext_dirs_b: [u8; DEPTH],
    stays_b: u64,
    bytes_b: jolt::TrustedAdvice<[[u8; 32]; DATA_ROWS]>,
    blind_b: jolt::TrustedAdvice<[u8; 16]>,
    ry_b: jolt::TrustedAdvice<[u64; 4]>,
    // ── shared ──────────────────────────────────────────────────────────────
    q: [u64; 8],
    dom_tc: [u8; DOM_LEN],           // blake3("tlsn_core::transcript::TranscriptCommitment")[..16]
    dom_ext: [u8; DOM_LEN],          // blake3("Extension")[..16]
    expected_ext_a: [u8; EXT_MAX],   // bcs(Extension{rep.host, www.booking.com}) — the partner pins this
    expected_ext_b: [u8; EXT_MAX],
    expected_len_a: u64,             // pinned WITH the bytes — never taken from the prover
    expected_len_b: u64,
    holder_secret: jolt::TrustedAdvice<[u8; 32]>,
    subject_root: jolt::TrustedAdvice<[u8; 32]>,
    partner_id: [u8; 32],
    window_start_day: u64,
    window_end_day: u64,
    min_total: u64,
    premium_min: u64,
) -> [u8; 32] {
    start_cycle_tracking("subject_binding");
    let hs = *holder_secret.deref();
    let root = *subject_root.deref();
    let mut m = [0u8; 33];
    m[0] = DOM_ROOT;
    m[1..].copy_from_slice(&hs);
    assert_eq32(&Sha256::digest(&m), &root);
    end_cycle_tracking("subject_binding");

    let (am_a, _ni_a, da_a, z_a) = one(
        "A", &hdr_a, &*r_a.deref(), &*s_a.deref(), &q,
        &tc_bcs_a, &tc_path_a, &tc_dirs_a, &ext_bcs_a, ext_len_a as usize, &ext_path_a, &ext_dirs_a,
        bytes_a.deref(), blind_a.deref(), &dom_tc, &dom_ext, &expected_ext_a, expected_len_a as usize,
        stays_a as usize,
    );
    let (am_b, _ni_b, da_b, z_b) = one(
        "B", &hdr_b, &*r_b.deref(), &*s_b.deref(), &q,
        &tc_bcs_b, &tc_path_b, &tc_dirs_b, &ext_bcs_b, ext_len_b as usize, &ext_path_b, &ext_dirs_b,
        bytes_b.deref(), blind_b.deref(), &dom_tc, &dom_ext, &expected_ext_b, expected_len_b as usize,
        stays_b as usize,
    );

    if BATCH {
        start_cycle_tracking("ecdsa_batch2");
        let za = Secp256k1Fr::from_u64_arr(&z_a).unwrap_or_spoil_proof();
        let zb = Secp256k1Fr::from_u64_arr(&z_b).unwrap_or_spoil_proof();
        let ra = Secp256k1Fr::from_u64_arr(&*r_a.deref()).unwrap_or_spoil_proof();
        let rb = Secp256k1Fr::from_u64_arr(&*r_b.deref()).unwrap_or_spoil_proof();
        let sa = Secp256k1Fr::from_u64_arr(&*s_a.deref()).unwrap_or_spoil_proof();
        let sb = Secp256k1Fr::from_u64_arr(&*s_b.deref()).unwrap_or_spoil_proof();
        let qq = Secp256k1Point::from_u64_arr(&q).unwrap_or_spoil_proof();
        batch::batch2_verify([&za, &zb], [&ra, &rb], [&sa, &sb], [&*ry_a.deref(), &*ry_b.deref()], &qq);
        end_cycle_tracking("ecdsa_batch2");
    }

    start_cycle_tracking("predicate_with_window");
    // Contract JMPR cohort (clause 3.1a), pure-travel path = 2 of 3 signals:
    //   (ii) annual travel spend in the low five figures  → total >= min_total, and
    //   (iii) at least one premium booking of US$2,000+   → some stay >= premium_min.
    // Both measured over the same in-circuit window. Nights stay committed (bound
    // under the notary signature) but are not a gate in this path.
    let mut total: u64 = 0;
    let mut has_premium: bool = false;
    let mut k = 0usize;
    while k < N_MAX {
        if da_a[k] >= window_start_day && da_a[k] < window_end_day {
            total = total.wrapping_add(am_a[k]);
            if am_a[k] >= premium_min { has_premium = true; }
        }
        if da_b[k] >= window_start_day && da_b[k] < window_end_day {
            total = total.wrapping_add(am_b[k]);
            if am_b[k] >= premium_min { has_premium = true; }
        }
        k += 1;
    }
    let ok = total >= min_total && has_premium;
    end_cycle_tracking("predicate_with_window");
    assert!(ok);

    start_cycle_tracking("pairwise_subject");
    let mut pm = [0u8; 65];
    pm[0] = DOM_PAIR;
    pm[1..33].copy_from_slice(&hs);
    pm[33..65].copy_from_slice(&partner_id);
    let out = Sha256::digest(&pm);
    end_cycle_tracking("pairwise_subject");
    out
}

#[allow(clippy::too_many_arguments)]
fn one(
    tag: &str,
    hdr: &[[u8; 32]; 2], r: &[u64; 4], s: &[u64; 4], q: &[u64; 8],
    tc_bcs: &[[u8; 32]; TC_ROWS], tc_path: &[[u8; 32]; DEPTH], tc_dirs: &[u8; DEPTH],
    ext_bcs: &[u8; EXT_MAX], ext_len: usize, ext_path: &[[u8; 32]; DEPTH], ext_dirs: &[u8; DEPTH],
    bytes_rows: &[[u8; 32]; DATA_ROWS], blinder: &[u8; 16],
    dom_tc: &[u8; DOM_LEN], dom_ext: &[u8; DOM_LEN], expected_ext: &[u8; EXT_MAX], expected_len: usize,
    stays: usize,
) -> ([u64; N_MAX], [u64; N_MAX], [u64; N_MAX], [u64; 4]) {
    if stays == 0 || stays > N_MAX { panic!("stays out of range"); }
    let dlen = data_len(stays);
    let tlen = tc_len(stays);
    // 1. notary signed the 54-byte header — here only the digest; the signature
    //    check is either done per-presentation (BATCH=false) or folded by the caller.
    let mut h54 = [0u8; 54];
    h54[..32].copy_from_slice(&hdr[0]);
    h54[32..].copy_from_slice(&hdr[1][..22]);
    let hd = Sha256::digest(&h54);
    if !BATCH {
        if tag == "A" { start_cycle_tracking("ecdsa_A"); } else { start_cycle_tracking("ecdsa_B"); }
        let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&hd)).unwrap_or_spoil_proof();
        let rr = Secp256k1Fr::from_u64_arr(r).unwrap_or_spoil_proof();
        let ss = Secp256k1Fr::from_u64_arr(s).unwrap_or_spoil_proof();
        let qq = Secp256k1Point::from_u64_arr(q).unwrap_or_spoil_proof();
        ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
        if tag == "A" { end_cycle_tracking("ecdsa_A"); } else { end_cycle_tracking("ecdsa_B"); }
    }
    // root = last 32 bytes of the 54-byte header (id16 ‖ ver4 ‖ alg1 ‖ len1 ‖ root32)
    let mut root = [0u8; 32];
    root.copy_from_slice(&h54[22..54]);

    // 2. commitment leaf: recompute the inner hash from the preimage, splice it into
    //    the public bcs, hash with the domain, walk to root
    if tag == "A" { start_cycle_tracking("commit_leaf_A"); } else { start_cycle_tracking("commit_leaf_B"); }
    // preimage = digits[..dlen] ‖ blinder — hashed over exactly dlen + 16 bytes
    let mut pre = [0u8; DATA_MAX + 16];
    let mut i = 0usize;
    while i < dlen { pre[i] = bytes_rows[i / 32][i % 32]; i += 1; }
    pre[dlen..dlen + 16].copy_from_slice(blinder);
    let inner = Sha256::digest(&pre[..dlen + 16]);
    // leaf preimage = domain ‖ bcs[..tlen]; the bcs must ALSO declare `stays·3`
    // ranges (byte 2 is the ULEB128 range count for ≤127), else a prover could
    // claim fewer stays than the commitment covers and hash a truncated bcs.
    let mut leaf_pre = [0u8; DOM_LEN + TC_MAX];
    leaf_pre[..DOM_LEN].copy_from_slice(dom_tc);
    i = 0;
    while i < tlen { leaf_pre[DOM_LEN + i] = tc_bcs[i / 32][i % 32]; i += 1; }
    if leaf_pre[DOM_LEN + 2] as usize != RANGES_PER_STAY * stays { panic!("range count mismatch"); }
    // the public bcs carries the hash too; require it to equal what we recomputed,
    // then hash the whole thing — so the leaf is bound to OUR preimage
    assert_eq32(&inner, &slice32(&leaf_pre, DOM_LEN + tlen - 32));
    let tc_leaf = Sha256::digest(&leaf_pre[..DOM_LEN + tlen]);
    assert_eq32(&merkle_up(&tc_leaf, tc_path, tc_dirs), &root);
    if tag == "A" { end_cycle_tracking("commit_leaf_A"); } else { end_cycle_tracking("commit_leaf_B"); }

    // 3. host leaf: the notary-added extension equals the partner's expected bytes.
    //    The comparison length is the PARTNER's (expected_len), never the prover's
    //    ext_len: a prover-chosen length of 0 would skip the compare. ext_len is
    //    still needed to hash the right number of bytes — and it must agree.
    if tag == "A" { start_cycle_tracking("host_leaf_A"); } else { start_cycle_tracking("host_leaf_B"); }
    if ext_len != expected_len { panic!("host mismatch"); }
    i = 0;
    while i < EXT_MAX {
        if i < expected_len && ext_bcs[i] != expected_ext[i] { panic!("host mismatch"); }
        i += 1;
    }
    let mut ext_pre = [0u8; DOM_LEN + EXT_MAX];
    ext_pre[..DOM_LEN].copy_from_slice(dom_ext);
    ext_pre[DOM_LEN..].copy_from_slice(ext_bcs);
    let ext_leaf = Sha256::digest(&ext_pre[..DOM_LEN + ext_len]);
    assert_eq32(&merkle_up(&ext_leaf, ext_path, ext_dirs), &root);
    if tag == "A" { end_cycle_tracking("host_leaf_A"); } else { end_cycle_tracking("host_leaf_B"); }

    // 4. parse digits — but first assert each field's committed bytes are
    //    literally `"amount":` / `"nights":` / `"checkout_day":` followed by the
    //    digits. This is what binds the digits to their JSON meaning: the leaf is
    //    under the signed root, so the key prefix is attested too, and a prover
    //    can no longer commit an arbitrary digit run and call it spend.
    if tag == "A" { start_cycle_tracking("parse_A"); } else { start_cycle_tracking("parse_B"); }
    let mut am = [0u64; N_MAX]; let mut ni = [0u64; N_MAX]; let mut da = [0u64; N_MAX];
    let mut k = 0usize;
    while k < stays {
        let o = k * STAY_BYTES;
        assert_key(&pre[o..o + AM_KEY], K_AMOUNT);
        am[k] = digits(&pre[o + AM_KEY..o + AM_KEY + AM_DIG]);
        let no = o + AM_KEY + AM_DIG;                                  // 17
        assert_key(&pre[no..no + NI_KEY], K_NIGHTS);
        ni[k] = digits(&pre[no + NI_KEY..no + NI_KEY + NI_DIG]);
        let do_ = no + NI_KEY + NI_DIG;                               // 28
        assert_key(&pre[do_..do_ + DA_KEY], K_DAY);
        da[k] = digits(&pre[do_ + DA_KEY..do_ + DA_KEY + DA_DIG]);
        k += 1;
    }
    if tag == "A" { end_cycle_tracking("parse_A"); } else { end_cycle_tracking("parse_B"); }
    (am, ni, da, digest_to_scalar(&hd))
}

/// rs_merkle: node = H(left‖right); dir 2 = this level's node was promoted (odd count).
fn merkle_up(leaf: &[u8; 32], path: &[[u8; 32]; DEPTH], dirs: &[u8; DEPTH]) -> [u8; 32] {
    let mut cur = *leaf;
    let mut lvl = 0usize;
    while lvl < DEPTH {
        if dirs[lvl] != 2 {
            let mut pair = [0u8; 64];
            if dirs[lvl] == 1 { pair[..32].copy_from_slice(&path[lvl]); pair[32..].copy_from_slice(&cur); }
            else { pair[..32].copy_from_slice(&cur); pair[32..].copy_from_slice(&path[lvl]); }
            cur = Sha256::digest(&pair);
        }
        lvl += 1;
    }
    cur
}

fn slice32(b: &[u8], off: usize) -> [u8; 32] { let mut o = [0u8; 32]; o.copy_from_slice(&b[off..off + 32]); o }

fn digits(b: &[u8]) -> u64 {
    let mut v: u64 = 0; let mut i = 0usize;
    while i < b.len() { let c = b[i]; if c < b'0' || c > b'9' { panic!("non-digit"); } v = v.wrapping_mul(10).wrapping_add((c - b'0') as u64); i += 1; }
    v
}
fn assert_eq32(a: &[u8; 32], b: &[u8; 32]) { let mut i = 0usize; while i < 32 { if a[i] != b[i] { panic!("hash mismatch"); } i += 1; } }
/// The committed field prefix must be exactly the JSON key. Spoils the proof
/// (panic) on any mismatch — this is the semantic binding of Finding 1.
fn assert_key(got: &[u8], want: &[u8]) {
    if got.len() != want.len() { panic!("bad key len"); }
    let mut i = 0usize; while i < want.len() { if got[i] != want[i] { panic!("bad key"); } i += 1; }
}
fn digest_to_scalar(d: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4]; let mut i = 0usize;
    while i < 4 { let mut w = [0u8; 8]; w.copy_from_slice(&d[24 - i * 8..32 - i * 8]); out[i] = u64::from_be_bytes(w); i += 1; }
    out
}

/// Host-only: a flat, serializable snapshot of every guest input, so the
/// on-device prover (jolt-mobile) can run this exact proof from a blob without
/// re-deriving anything. Excluded from the no_std guest build.
#[cfg(not(feature = "guest"))]
pub mod inputs {
    use super::{DATA_ROWS, DEPTH, DOM_LEN, EXT_MAX, TC_ROWS};
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize, Clone)]
    pub struct Src {
        pub hdr: [[u8; 32]; 2],
        pub r: [u64; 4], pub s: [u64; 4], pub ry: [u64; 4],
        pub tc_bcs: [[u8; 32]; TC_ROWS], pub tc_path: [[u8; 32]; DEPTH], pub tc_dirs: [u8; DEPTH],
        pub ext_bcs: [u8; EXT_MAX], pub ext_len: u64, pub ext_path: [[u8; 32]; DEPTH], pub ext_dirs: [u8; DEPTH],
        pub stays: u64,
        pub bytes: [[u8; 32]; DATA_ROWS], pub blinder: [u8; 16],
    }

    #[derive(Serialize, Deserialize, Clone)]
    pub struct V2Inputs {
        pub a: Src, pub b: Src,
        pub q: [u64; 8], pub dom_tc: [u8; DOM_LEN], pub dom_ext: [u8; DOM_LEN],
        pub expected_ext_a: [u8; EXT_MAX], pub expected_ext_b: [u8; EXT_MAX],
        pub expected_len_a: u64, pub expected_len_b: u64,
        pub holder_secret: [u8; 32], pub subject_root: [u8; 32], pub partner_id: [u8; 32],
        pub window_start_day: u64, pub window_end_day: u64,
        pub min_total: u64, pub premium_min: u64,
    }
}
