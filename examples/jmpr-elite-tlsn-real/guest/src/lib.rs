#![cfg_attr(feature = "guest", no_std)]
//! The JMPR Elite gate over REAL tlsn attestation bytes (rev a49dd637) — v3,
//! real-response layout (rep/REP_JMPR_REAL_LAYOUT_SPEC.md).
//!
//! Nothing here is a model. The host feeds bytes that the actual
//! `tlsn-attestation` crate produced — header BCS, the leaf preimages with their
//! domain separators, Merkle paths with rs_merkle's odd-node promotion — and the
//! guest reproduces the library's hashing exactly:
//!
//!   header   : ECDSA over the raw 54-byte BCS of Header (no domain prefix)
//!   leaf     : SHA256( blake3("TypeName")[..16] ‖ bcs(field) )
//!   node     : SHA256( left ‖ right ), odd node promoted unhashed
//!   commit   : SHA256( concat(ranges) ‖ blinder[16] ) — this hash sits INSIDE the
//!              bcs of TranscriptCommitment::Hash(PlaintextHash{..}), so the guest
//!              rebuilds that bcs around it
//!   host     : a notary-added `rep.host` Extension leaf — the protocol has no
//!              server_name leaf; the name is otherwise only provable via X.509
//!
//! v3: the committed ranges are the PROVIDER'S OWN bytes — a Booking MyTrips
//! reservation window, an Airbnb payment-history transaction — and the guest reads
//! the RangeSet (byte positions) out of the public `tc_bcs`. Positions are under
//! the notary's signature, so structural facts of a response ("this transaction's
//! timestamp is 600–1450 bytes after its amount") become in-circuit constraints
//! that bind the fields of ONE record to each other.
use core::ops::Deref;
use jolt::{end_cycle_tracking, start_cycle_tracking};
use jolt_inlines_secp256k1::{ecdsa_verify, Secp256k1Fr, Secp256k1Point, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;

mod batch;

/// BATCH = true: one folded verification for both signatures (prover advises R_i.y).
pub const BATCH: bool = true;

/// Upper bound on stays per presentation; the ACTUAL count is a public input.
pub const N_MAX: usize = 10;
/// Committed bytes per source, upper bound. The prover picks the subset of
/// records that fits (dropping records only lowers the total). Every proof pays
/// for the DECLARED size (postcard input deserialization ≈ 37 cycles/byte), and
/// ≈ 80 cycles per committed byte on top — measured 2026-08-30, see the spec §5.
pub const DATA_MAX: usize = 2048;
/// serde/postcard arrays stop at 32 elements, so the advice is 4 × 16 × 32 bytes.
pub const DATA_BLK: usize = 4;
pub const DATA_BLK_ROWS: usize = 16;
pub type DataRows = [[[u8; 32]; DATA_BLK_ROWS]; DATA_BLK];
/// bcs(TranscriptCommitment::Hash(PlaintextHash)) = 3 + 16·ranges + 2 + 32.
pub const RANGES_MAX: usize = 3 * N_MAX;                  // 30
pub const TC_MAX: usize = 3 + 16 * RANGES_MAX + 2 + 32;   // 517
pub const TC_ROWS: usize = (TC_MAX + 31) / 32;            // 17
#[inline(always)] pub const fn tc_len(ranges: usize) -> usize { 3 + 16 * ranges + 2 + 32 }
/// bcs(Extension{id:"rep.host", value:host}) ≤ 1+8+1+HOST_MAX; padded to rows.
pub const EXT_MAX: usize = 32;
pub const DEPTH: usize = 3;                               // 6 leaves → 3 levels
pub const DOM_LEN: usize = 16;

// ── profiles (public input, must match the pinned rep.host) ──────────────────
pub const PROFILE_BOOKING: u64 = 1;
pub const PROFILE_AIRBNB: u64 = 2;
#[inline(always)] pub const fn ranges_per_stay(profile: u64) -> usize {
    if profile == PROFILE_BOOKING { 1 } else if profile == PROFILE_AIRBNB { 3 } else { 0 }
}

// Booking MyTrips: one window per AccommodationReservation, keys in any order.
pub const BK_WINDOW_MAX: usize = 768;
pub const K_START: &[u8] = b"\"startDateTime\":\"";
pub const K_END: &[u8] = b"\"endDateTime\":\"";
/// The price object's OPENING only. Its fields arrive in any order — a live
/// MyTrips payload put `__typename` first in 4 of 10 reservations and elsewhere
/// in the rest, and an anchor that demanded the typed prefix silently found only
/// those 4 (measured on device 2026-09-03: records=10 anchors=4). The type is
/// still required, just not required to come first: `K_TYPENAME_PRICE` must
/// appear inside the object.
pub const K_PRICE: &[u8] = b"\"price\":{";
pub const K_TYPENAME_PRICE: &[u8] = b"\"__typename\":\"Price\"";
pub const K_AMOUNT: &[u8] = b"\"amount\":";
pub const K_CURRENCY: &[u8] = b"\"currency\":\"";
// Airbnb GuestPaymentHistory: three ranges per transaction node.
pub const AB_R1_PREFIX: &[u8] = b"\"amount\":\"$";
pub const AB_R1_SUFFIX: &[u8] = b"\",\"currency\":\"USD\"";
pub const AB_R1_MAX: usize = 40;
pub const AB_R2: &[u8] = b"\"transaction_status\":\"SUCCEEDED\"";       // 32
pub const AB_R3_PREFIX: &[u8] = b"\"ts_process_after\":\"";              // 20 + 10 date
pub const AB_R2_BAND: (u64, u64) = (300, 1750);
pub const AB_R3_BAND: (u64, u64) = (600, 1450);
pub const AB_NODE_MIN: u64 = 1900;

/// FX table: `usd_cents = cents · micro / 1_000_000`; absent currency → 0.
pub const FX_N: usize = 8;
pub const FX_USD_MICRO: u64 = 1_000_000;

const DOM_ROOT: u8 = 0x01;
const DOM_PAIR: u8 = 0x02;

#[jolt::provable(max_input_size = 8192, max_trusted_advice_size = 16384, max_output_size = 4096, stack_size = 65536, heap_size = 262144, max_trace_length = 1048576)]
fn jmpr_elite_tlsn_real(
    // ── A ───────────────────────────────────────────────────────────────────
    hdr_a: [[u8; 32]; 2],            // 54 B bcs(Header) ‖ zero pad
    r_a: jolt::TrustedAdvice<[u64; 4]>,
    s_a: jolt::TrustedAdvice<[u64; 4]>,
    tc_bcs_a: [[u8; 32]; TC_ROWS],   // public: bcs of the commitment, RangeSet + hash included
    tc_path_a: [[u8; 32]; DEPTH],
    tc_dirs_a: [u8; DEPTH],          // 0 sib right, 1 sib left, 2 promoted
    ext_bcs_a: [u8; EXT_MAX],
    ext_len_a: u64,
    ext_path_a: [[u8; 32]; DEPTH],
    ext_dirs_a: [u8; DEPTH],
    stays_a: u64,                    // public: how many records are committed (≤ N_MAX)
    profile_a: u64,                  // public: PROFILE_BOOKING / PROFILE_AIRBNB
    bytes_a: jolt::TrustedAdvice<DataRows>,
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
    profile_b: u64,
    bytes_b: jolt::TrustedAdvice<DataRows>,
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
    fx_codes: [[u8; 4]; FX_N],       // 3 ASCII letters ‖ 0; policy-pinned
    fx_micro: [u64; FX_N],
) -> [u8; 32] {
    start_cycle_tracking("subject_binding");
    let hs = *holder_secret.deref();
    let root = *subject_root.deref();
    let mut m = [0u8; 33];
    m[0] = DOM_ROOT;
    m[1..].copy_from_slice(&hs);
    assert_eq32(&Sha256::digest(&m), &root);
    end_cycle_tracking("subject_binding");

    let (usd_a, da_a, z_a) = one(
        "A", &hdr_a, &*r_a.deref(), &*s_a.deref(), &q,
        &tc_bcs_a, &tc_path_a, &tc_dirs_a, &ext_bcs_a, ext_len_a as usize, &ext_path_a, &ext_dirs_a,
        bytes_a.deref(), blind_a.deref(), &dom_tc, &dom_ext, &expected_ext_a, expected_len_a as usize,
        stays_a as usize, profile_a, &fx_codes, &fx_micro,
    );
    let (usd_b, da_b, z_b) = one(
        "B", &hdr_b, &*r_b.deref(), &*s_b.deref(), &q,
        &tc_bcs_b, &tc_path_b, &tc_dirs_b, &ext_bcs_b, ext_len_b as usize, &ext_path_b, &ext_dirs_b,
        bytes_b.deref(), blind_b.deref(), &dom_tc, &dom_ext, &expected_ext_b, expected_len_b as usize,
        stays_b as usize, profile_b, &fx_codes, &fx_micro,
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
    // Both measured over the same in-circuit window, in USD cents after the
    // policy-pinned FX table (an unlisted currency contributes 0 — fail closed).
    let mut total: u64 = 0;
    let mut has_premium: bool = false;
    let mut k = 0usize;
    while k < N_MAX {
        if da_a[k] >= window_start_day && da_a[k] < window_end_day {
            total = total.wrapping_add(usd_a[k]);
            if usd_a[k] >= premium_min { has_premium = true; }
        }
        if da_b[k] >= window_start_day && da_b[k] < window_end_day {
            total = total.wrapping_add(usd_b[k]);
            if usd_b[k] >= premium_min { has_premium = true; }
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

/// Verifies one presentation (signature digest, commitment leaf, host leaf) and
/// parses its committed records. Returns (usd_cents, day, z) per stay; unused
/// slots are 0 (day 0 is outside any window).
#[allow(clippy::too_many_arguments)]
fn one(
    tag: &str,
    hdr: &[[u8; 32]; 2], r: &[u64; 4], s: &[u64; 4], q: &[u64; 8],
    tc_bcs: &[[u8; 32]; TC_ROWS], tc_path: &[[u8; 32]; DEPTH], tc_dirs: &[u8; DEPTH],
    ext_bcs: &[u8; EXT_MAX], ext_len: usize, ext_path: &[[u8; 32]; DEPTH], ext_dirs: &[u8; DEPTH],
    bytes_rows: &DataRows, blinder: &[u8; 16],
    dom_tc: &[u8; DOM_LEN], dom_ext: &[u8; DOM_LEN], expected_ext: &[u8; EXT_MAX], expected_len: usize,
    stays: usize, profile: u64, fx_codes: &[[u8; 4]; FX_N], fx_micro: &[u64; FX_N],
) -> ([u64; N_MAX], [u64; N_MAX], [u64; 4]) {
    if stays == 0 || stays > N_MAX { panic!("stays out of range"); }
    let rps = ranges_per_stay(profile);
    if rps == 0 { panic!("unknown profile"); }
    let nranges = rps * stays;
    let tlen = tc_len(nranges);

    // 0. the RangeSet out of the public bcs: byte 2 is the ULEB128 range count
    //    (≤ 127), then (start, end) u64 LE pairs. Positions are under the signed
    //    root, so the prover cannot move a range; it can only choose which to commit.
    if tag == "A" { start_cycle_tracking("ranges_A"); } else { start_cycle_tracking("ranges_B"); }
    if tcb(tc_bcs, 2) as usize != nranges { panic!("range count mismatch"); }
    let mut starts = [0u64; RANGES_MAX]; let mut lens = [0usize; RANGES_MAX];
    let mut dlen = 0usize; let mut prev_end = 0u64;
    let mut i = 0usize;
    while i < nranges {
        let st = tc_u64(tc_bcs, 3 + 16 * i); let en = tc_u64(tc_bcs, 11 + 16 * i);
        if en <= st || st < prev_end { panic!("ranges not ascending"); }
        starts[i] = st; lens[i] = (en - st) as usize; dlen += lens[i]; prev_end = en;
        i += 1;
    }
    if dlen > DATA_MAX { panic!("data too long"); }
    if tag == "A" { end_cycle_tracking("ranges_A"); } else { end_cycle_tracking("ranges_B"); }

    // 1. notary signed the 54-byte header — here only the digest; the signature
    //    check is folded by the caller (BATCH) or done here.
    let mut h54 = [0u8; 54];
    h54[..32].copy_from_slice(&hdr[0]);
    h54[32..].copy_from_slice(&hdr[1][..22]);
    let hd = Sha256::digest(&h54);
    if !BATCH {
        let z = Secp256k1Fr::from_u64_arr(&digest_to_scalar(&hd)).unwrap_or_spoil_proof();
        let rr = Secp256k1Fr::from_u64_arr(r).unwrap_or_spoil_proof();
        let ss = Secp256k1Fr::from_u64_arr(s).unwrap_or_spoil_proof();
        let qq = Secp256k1Point::from_u64_arr(q).unwrap_or_spoil_proof();
        ecdsa_verify(z, rr, ss, qq).unwrap_or_spoil_proof();
    }
    let mut root = [0u8; 32];
    root.copy_from_slice(&h54[22..54]);

    // 2. commitment leaf: recompute the inner hash from the preimage, splice it into
    //    the public bcs, hash with the domain, walk to root
    if tag == "A" { start_cycle_tracking("commit_leaf_A"); } else { start_cycle_tracking("commit_leaf_B"); }
    let mut pre = [0u8; DATA_MAX + 16];
    // row-wise copy: whole 32-byte rows up to the last partial one (no per-byte div/mod)
    let full_rows = dlen / 32;
    let mut row = 0usize;
    while row < full_rows { pre[row * 32..row * 32 + 32].copy_from_slice(&bytes_rows[row / 16][row % 16]); row += 1; }
    let rem = dlen % 32;
    if rem != 0 { pre[full_rows * 32..dlen].copy_from_slice(&bytes_rows[full_rows / 16][full_rows % 16][..rem]); }
    pre[dlen..dlen + 16].copy_from_slice(blinder);
    let inner = Sha256::digest(&pre[..dlen + 16]);
    let mut leaf_pre = [0u8; DOM_LEN + TC_MAX];
    leaf_pre[..DOM_LEN].copy_from_slice(dom_tc);
    let full = tlen / 32; row = 0;
    while row < full { leaf_pre[DOM_LEN + row * 32..DOM_LEN + row * 32 + 32].copy_from_slice(&tc_bcs[row]); row += 1; }
    if tlen % 32 != 0 { leaf_pre[DOM_LEN + full * 32..DOM_LEN + tlen].copy_from_slice(&tc_bcs[full][..tlen % 32]); }
    assert_eq32(&inner, &slice32(&leaf_pre, DOM_LEN + tlen - 32));
    let tc_leaf = Sha256::digest(&leaf_pre[..DOM_LEN + tlen]);
    assert_eq32(&merkle_up(&tc_leaf, tc_path, tc_dirs), &root);
    if tag == "A" { end_cycle_tracking("commit_leaf_A"); } else { end_cycle_tracking("commit_leaf_B"); }

    // 3. host leaf: the notary-added extension equals the partner's expected bytes.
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

    // 4. parse the provider's own bytes, per profile
    if tag == "A" { start_cycle_tracking("parse_A"); } else { start_cycle_tracking("parse_B"); }
    let mut usd = [0u64; N_MAX]; let mut day = [0u64; N_MAX];
    let mut off = 0usize; let mut k = 0usize;
    if profile == PROFILE_BOOKING {
        while k < stays {
            let w = &pre[off..off + lens[k]];
            let (cents, ccy, d) = parse_booking_window(w);
            usd[k] = fx(cents, &ccy, fx_codes, fx_micro); day[k] = d;
            off += lens[k]; k += 1;
        }
    } else {
        let mut prev_r1 = 0u64;
        while k < stays {
            let (l1, l2, l3) = (lens[3 * k], lens[3 * k + 1], lens[3 * k + 2]);
            let (s1, s2, s3) = (starts[3 * k], starts[3 * k + 1], starts[3 * k + 2]);
            if k > 0 && s1 - prev_r1 < AB_NODE_MIN { panic!("band"); }
            let cents = parse_airbnb_r1(&pre[off..off + l1]);
            // R2 and R3 arrive in POSITION order (a RangeSet is ascending), and in a
            // real transaction node `transaction_status` and `ts_process_after` can
            // appear either way round — their measured offset bands overlap. So each
            // segment is identified by its own key, not by which slot it landed in;
            // exactly one status and one timestamp must be present, and each band is
            // then applied to the field it actually belongs to.
            let (o2, o3) = (off + l1, off + l1 + l2);
            let b_is_status = l2 == AB_R2.len() && key_at(&pre[o2..o2 + l2], 0, AB_R2);
            let c_is_status = l3 == AB_R2.len() && key_at(&pre[o3..o3 + l3], 0, AB_R2);
            let (status_start, ts_start, ts_at, ts_len) = if b_is_status && !c_is_status {
                (s2, s3, o3, l3)
            } else if c_is_status && !b_is_status {
                (s3, s2, o2, l2)
            } else {
                panic!("bad key");
            };
            if ts_len != AB_R3_PREFIX.len() + 10 { panic!("bad key len"); }
            assert_key(&pre[ts_at..ts_at + AB_R3_PREFIX.len()], AB_R3_PREFIX);
            if status_start - s1 < AB_R2_BAND.0 || status_start - s1 > AB_R2_BAND.1 { panic!("band"); }
            if ts_start - s1 < AB_R3_BAND.0 || ts_start - s1 > AB_R3_BAND.1 { panic!("band"); }
            let d = parse_date(&pre[ts_at + AB_R3_PREFIX.len()..ts_at + ts_len]);
            usd[k] = cents; day[k] = d;                   // Airbnb: USD pinned in R1
            prev_r1 = s1; off += l1 + l2 + l3; k += 1;
        }
    }
    if tag == "A" { end_cycle_tracking("parse_A"); } else { end_cycle_tracking("parse_B"); }
    (usd, day, digest_to_scalar(&hd))
}

/// Booking MyTrips reservation window: exactly one `"startDateTime":"`, one
/// `"endDateTime":"`, one price object; `"amount":` and `"currency":"` exactly
/// once, both inside the price object. Returns (cents, currency, checkout day).
/// Single pass: every key starts with `"`; the second byte selects the candidate.
fn parse_booking_window(w: &[u8]) -> (u64, [u8; 3], u64) {
    let n = w.len();
    if n > BK_WINDOW_MAX || n < 64 { panic!("window len"); }
    let (mut ps, mut pe, mut pp, mut pa, mut pc) = (usize::MAX, usize::MAX, usize::MAX, usize::MAX, usize::MAX);
    let (mut cs, mut ce, mut cp, mut ca, mut cc) = (0u8, 0u8, 0u8, 0u8, 0u8);
    let mut i = 0usize;
    while i + 1 < n {
        if w[i] == b'"' {
            let c = w[i + 1];
            if c == b's' { if key_at(w, i, K_START) { ps = i; cs += 1; } }
            else if c == b'e' { if key_at(w, i, K_END) { pe = i; ce += 1; } }
            else if c == b'p' { if key_at(w, i, K_PRICE) { pp = i; cp += 1; } }
            else if c == b'a' { if key_at(w, i, K_AMOUNT) { pa = i; ca += 1; } }
            else if c == b'c' { if key_at(w, i, K_CURRENCY) { pc = i; cc += 1; } }
        }
        i += 1;
    }
    if cs != 1 || ce != 1 || cp != 1 || ca != 1 || cc != 1 { panic!("duplicate key"); }
    // price object: from the key to the first `}`; no `{` inside
    let mut j = pp + K_PRICE.len(); let close;
    loop {
        if j >= n { panic!("price object"); }
        if w[j] == b'{' { panic!("price object"); }
        if w[j] == b'}' { close = j; break; }
        j += 1;
    }
    if pa < pp || pa > close || pc < pp || pc > close { panic!("amount outside price"); }
    // the object must still be a Price, wherever its __typename sits inside
    let mut typed = false;
    let mut t = pp + K_PRICE.len();
    while t + K_TYPENAME_PRICE.len() <= close {
        if key_at(w, t, K_TYPENAME_PRICE) { typed = true; break; }
        t += 1;
    }
    if !typed { panic!("price object"); }
    let start_day = parse_date(&w[ps + K_START.len()..ps + K_START.len() + 10]);
    let end_day = parse_date(&w[pe + K_END.len()..pe + K_END.len() + 10]);
    if end_day <= start_day || end_day - start_day > 365 { panic!("nights"); }
    let cents = parse_decimal(w, pa + K_AMOUNT.len(), close + 1);   // `end` is exclusive; the `}` at `close` is the terminator
    let mut ccy = [0u8; 3]; let c0 = pc + K_CURRENCY.len();
    let mut t = 0usize;
    while t < 3 { let b = w[c0 + t]; if b < b'A' || b > b'Z' { panic!("currency"); } ccy[t] = b; t += 1; }
    if w[c0 + 3] != b'"' { panic!("currency"); }
    (cents, ccy, end_day)
}

/// Airbnb R1: `"amount":"$1,234.56","currency":"USD"` — the `$` right after the
/// quote is part of the key, so a refund (`"- $`) can never be committed.
fn parse_airbnb_r1(r: &[u8]) -> u64 {
    let n = r.len();
    if n > AB_R1_MAX || n < AB_R1_PREFIX.len() + 1 + AB_R1_SUFFIX.len() { panic!("bad key len"); }
    assert_key(&r[..AB_R1_PREFIX.len()], AB_R1_PREFIX);
    let mut i = AB_R1_PREFIX.len(); let mut int: u64 = 0; let mut nd = 0usize;
    while i < n && (r[i] == b',' || (r[i] >= b'0' && r[i] <= b'9')) {
        if r[i] != b',' { int = int.wrapping_mul(10).wrapping_add((r[i] - b'0') as u64); nd += 1; }
        i += 1;
    }
    if nd == 0 || nd > 8 { panic!("amount"); }
    let mut cents = int.wrapping_mul(100);
    if i < n && r[i] == b'.' {
        if i + 2 >= n { panic!("amount"); }
        cents = cents.wrapping_add(digit(r[i + 1]).wrapping_mul(10)).wrapping_add(digit(r[i + 2]));
        i += 3;
    }
    if n - i != AB_R1_SUFFIX.len() { panic!("bad key len"); }
    assert_key(&r[i..], AB_R1_SUFFIX);
    cents
}

/// `D{1,8}(.D{1,5})?` ending at `,` or `}` before `end`; cents truncated, never
/// rounded up.
fn parse_decimal(w: &[u8], from: usize, end: usize) -> u64 {
    let mut i = from; let mut int: u64 = 0; let mut nd = 0usize;
    while i < end && w[i] >= b'0' && w[i] <= b'9' { int = int.wrapping_mul(10).wrapping_add((w[i] - b'0') as u64); nd += 1; i += 1; }
    if nd == 0 || nd > 8 { panic!("amount"); }
    let mut cents = int.wrapping_mul(100);
    if i < end && w[i] == b'.' {
        i += 1; let mut f = 0usize; let mut mul = 10u64;
        while i < end && w[i] >= b'0' && w[i] <= b'9' {
            if f < 2 { cents = cents.wrapping_add(((w[i] - b'0') as u64).wrapping_mul(mul)); mul /= 10; }
            f += 1; i += 1;
        }
        if f == 0 || f > 5 { panic!("amount"); }
    }
    if i >= end || (w[i] != b',' && w[i] != b'}') { panic!("amount"); }
    cents
}

/// `YYYY-MM-DD` → days since 1970-01-01 (Hinnant's days_from_civil).
fn parse_date(d: &[u8]) -> u64 {
    if d.len() != 10 || d[4] != b'-' || d[7] != b'-' { panic!("date"); }
    let y = digit(d[0]) * 1000 + digit(d[1]) * 100 + digit(d[2]) * 10 + digit(d[3]);
    let m = digit(d[5]) * 10 + digit(d[6]);
    let dd = digit(d[8]) * 10 + digit(d[9]);
    if y < 2000 || y > 2100 || m < 1 || m > 12 || dd < 1 || dd > 31 { panic!("date"); }
    let (y, m, dd) = (y as i64, m as i64, dd as i64);
    let y = if m <= 2 { y - 1 } else { y };
    let era = y / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + dd - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146097 + doe - 719468) as u64
}

fn fx(cents: u64, ccy: &[u8; 3], codes: &[[u8; 4]; FX_N], micro: &[u64; FX_N]) -> u64 {
    let mut i = 0usize;
    while i < FX_N {
        if codes[i][0] == ccy[0] && codes[i][1] == ccy[1] && codes[i][2] == ccy[2] {
            return ((cents as u128 * micro[i] as u128) / 1_000_000u128) as u64;
        }
        i += 1;
    }
    0
}

#[inline(always)] fn digit(b: u8) -> u64 { if b < b'0' || b > b'9' { panic!("non-digit"); } (b - b'0') as u64 }
#[inline(always)] fn tcb(t: &[[u8; 32]; TC_ROWS], i: usize) -> u8 { t[i / 32][i % 32] }
fn tc_u64(t: &[[u8; 32]; TC_ROWS], at: usize) -> u64 {
    let mut v = 0u64; let mut i = 0usize;
    while i < 8 { v |= (tcb(t, at + i) as u64) << (8 * i); i += 1; }
    v
}
fn key_at(w: &[u8], at: usize, key: &[u8]) -> bool {
    if at + key.len() > w.len() { return false; }
    let mut i = 0usize;
    while i < key.len() { if w[at + i] != key[i] { return false; } i += 1; }
    true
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
fn assert_eq32(a: &[u8; 32], b: &[u8; 32]) { let mut i = 0usize; while i < 32 { if a[i] != b[i] { panic!("hash mismatch"); } i += 1; } }
/// The committed bytes must be exactly the expected key — the semantic binding.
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
    use super::{DataRows, DEPTH, DOM_LEN, EXT_MAX, FX_N, TC_ROWS};
    use serde::{Deserialize, Serialize};
    #[derive(Serialize, Deserialize, Clone)]
    pub struct Src {
        pub hdr: [[u8; 32]; 2],
        pub r: [u64; 4], pub s: [u64; 4], pub ry: [u64; 4],
        pub tc_bcs: [[u8; 32]; TC_ROWS], pub tc_path: [[u8; 32]; DEPTH], pub tc_dirs: [u8; DEPTH],
        pub ext_bcs: [u8; EXT_MAX], pub ext_len: u64, pub ext_path: [[u8; 32]; DEPTH], pub ext_dirs: [u8; DEPTH],
        pub stays: u64, pub profile: u64,
        pub bytes: DataRows, pub blinder: [u8; 16],
    }
    #[derive(Serialize, Deserialize, Clone)]
    pub struct V3Inputs {
        pub a: Src, pub b: Src,
        pub q: [u64; 8], pub dom_tc: [u8; DOM_LEN], pub dom_ext: [u8; DOM_LEN],
        pub expected_ext_a: [u8; EXT_MAX], pub expected_ext_b: [u8; EXT_MAX],
        pub expected_len_a: u64, pub expected_len_b: u64,
        pub holder_secret: [u8; 32], pub subject_root: [u8; 32], pub partner_id: [u8; 32],
        pub window_start_day: u64, pub window_end_day: u64,
        pub min_total: u64, pub premium_min: u64,
        pub fx_codes: [[u8; 4]; FX_N], pub fx_micro: [u64; FX_N],
    }
}

/// Host-only PREFLIGHT: the predicate's arithmetic, outside the circuit.
///
/// A `valid=false` proof is a correct answer with no explanation — the guest
/// panics and that is all a caller learns. This runs the same parse, the same FX
/// table and the same window on the same inputs and reports the aggregate, so a
/// failing account can be told what it was short of. Excluded from the guest
/// build (`cfg(not(feature = "guest"))`), so the ELF and `program_id` are
/// untouched by its presence.
#[cfg(not(feature = "guest"))]
pub mod preflight {
    use super::*;

    pub struct Summary {
        pub records: usize,
        pub parse_failed: usize,
        pub a_records: usize,
        pub b_records: usize,
        pub in_window: usize,
        pub total_usd_cents: u64,
        pub max_usd_cents: u64,
        pub unpriced: usize,
        pub first_day: u64,
        pub last_day: u64,
    }

    fn one(src: &inputs::Src, fx_codes: &[[u8; 4]; FX_N], fx_micro: &[u64; FX_N],
           ws: u64, we: u64, out: &mut Summary) {
        let stays = src.stays as usize;
        let rps = ranges_per_stay(src.profile);
        if rps == 0 || stays == 0 { return; }
        // the RangeSet lengths, exactly as the guest reads them
        let tcb = |i: usize| src.tc_bcs[i / 32][i % 32];
        let tc_u64 = |at: usize| { let mut v = 0u64; for i in 0..8 { v |= (tcb(at + i) as u64) << (8 * i); } v };
        let n = rps * stays;
        let mut lens = vec![0usize; n];
        let mut dlen = 0usize;
        for i in 0..n {
            let (st, en) = (tc_u64(3 + 16 * i), tc_u64(11 + 16 * i));
            lens[i] = (en - st) as usize; dlen += lens[i];
        }
        let mut pre = vec![0u8; dlen];
        for i in 0..dlen { pre[i] = src.bytes[i / 512][(i % 512) / 32][i % 32]; }
        let mut off = 0usize;
        for k in 0..stays {
            let (cents, day) = if src.profile == PROFILE_BOOKING {
                let w = &pre[off..off + lens[k]];
                off += lens[k];
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parse_booking_window(w))) {
                    Ok((c, ccy, d)) => {
                        let usd = fx(c, &ccy, fx_codes, fx_micro);
                        if usd == 0 { out.unpriced += 1; }
                        (usd, d)
                    }
                    Err(_) => { out.parse_failed += 1; continue; }
                }
            } else {
                let (l1, l2, l3) = (lens[3 * k], lens[3 * k + 1], lens[3 * k + 2]);
                let r1 = &pre[off..off + l1];
                // same identify-by-key rule as the circuit
                let (o2, o3) = (off + l1, off + l1 + l2);
                let b_is_status = l2 == AB_R2.len() && &pre[o2..o2 + l2] == AB_R2;
                let (ts_at, ts_len) = if b_is_status { (o3, l3) } else { (o2, l2) };
                let d3 = &pre[ts_at + AB_R3_PREFIX.len()..ts_at + ts_len];
                off += l1 + l2 + l3;
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (parse_airbnb_r1(r1), parse_date(d3)))) {
                    Ok(v) => v,
                    Err(_) => { out.parse_failed += 1; continue; }
                }
            };
            out.records += 1;
            if src.profile == PROFILE_BOOKING { out.a_records += 1; } else { out.b_records += 1; }
            if out.first_day == 0 || day < out.first_day { out.first_day = day; }
            if day > out.last_day { out.last_day = day; }
            if day >= ws && day < we {
                out.in_window += 1;
                out.total_usd_cents += cents;
                if cents > out.max_usd_cents { out.max_usd_cents = cents; }
            }
        }
    }

    /// Runs both sources and returns the aggregate the predicate would see.
    pub fn run(v: &inputs::V3Inputs) -> Summary {
        let mut out = Summary { records: 0, parse_failed: 0, a_records: 0, b_records: 0, in_window: 0, total_usd_cents: 0, max_usd_cents: 0, unpriced: 0, first_day: 0, last_day: 0 };
        one(&v.a, &v.fx_codes, &v.fx_micro, v.window_start_day, v.window_end_day, &mut out);
        one(&v.b, &v.fx_codes, &v.fx_micro, v.window_start_day, v.window_end_day, &mut out);
        out
    }
}
