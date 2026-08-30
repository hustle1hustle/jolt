//! Attestation record → guest inputs. The JSON schema is the one the fixture
//! generator (`fixtures/rep_fixture.rs.txt`) writes on the desktop and
//! `rep-prover::attestation_to_guest_json` writes on the phone; `att_from_json`
//! is the single parser of it, `build_inputs` the single assembler of
//! `V3Inputs`. Host-only (needs k256 for the advised R.y).
use rep_bundle::AttestedSource;
use serde_json::Value;
use k256::{elliptic_curve::{ops::Reduce, sec1::{FromEncodedPoint, ToEncodedPoint}, PrimeField}, AffinePoint, ProjectivePoint, Scalar, U256};
use sha2::Digest as _;
use guest::inputs::{Src, V3Inputs};
use guest::{DataRows, DATA_MAX, DEPTH, DOM_LEN, EXT_MAX, FX_N, N_MAX, TC_ROWS, ranges_per_stay, tc_len};

fn hx(s: &str) -> Vec<u8> { hex::decode(s).expect("hex") }
pub fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 { let mut l = [0u8; 8]; l.copy_from_slice(&b[i * 8..i * 8 + 8]); out[3 - i] = u64::from_be_bytes(l); }
    out
}
fn rows<const R: usize>(b: &[u8]) -> [[u8; 32]; R] {
    let mut o = [[0u8; 32]; R];
    for (i, x) in b.iter().enumerate() { o[i / 32][i % 32] = *x; }
    o
}
pub fn data_rows(b: &[u8]) -> DataRows {
    let mut o: DataRows = [[[0u8; 32]; 16]; guest::DATA_BLK];
    for (i, x) in b.iter().enumerate() { o[i / 512][(i % 512) / 32][i % 32] = *x; }
    o
}
fn arr<const L: usize>(b: &[u8]) -> [u8; L] { let mut o = [0u8; L]; o[..b.len()].copy_from_slice(b); o }

/// One notarised source, parsed. `bytes`/`blinder` are the guest's TrustedAdvice.
#[derive(Clone)]
pub struct Att {
    pub
hdr: [[u8; 32]; 2], pub r: [u64; 4], pub s: [u64; 4], pub q: [u64; 8],
    pub tc_bcs: [[u8; 32]; TC_ROWS], pub tc_path: [[u8; 32]; DEPTH], pub tc_dirs: [u8; DEPTH],
    pub ext_bcs: [u8; EXT_MAX], pub ext_len: u64, pub ext_path: [[u8; 32]; DEPTH], pub ext_dirs: [u8; DEPTH],
    pub bytes: DataRows, pub blinder: [u8; 16],
    pub stays: u64, pub profile: u64,
    pub ry: [u64; 4],
    pub dom_tc: [u8; DOM_LEN], pub dom_ext: [u8; DOM_LEN], pub host: String,
}

/// Parse a fixture / phone attestation record (file path).
pub fn load(path: &str) -> Att { att_from_json(&std::fs::read_to_string(path).expect(path)) }

/// Parse a fixture / phone attestation record (JSON text). Panics on a malformed
/// record — every assert names the violated invariant.
pub fn att_from_json(json: &str) -> Att {
    let j: Value = serde_json::from_str(json).expect("attestation json");
    let hdr = hx(j["header_bcs_hex"].as_str().unwrap()); assert_eq!(hdr.len(), 54, "bcs(Header) must be 54 B");
    let data = hx(j["tc"]["committed_bytes_hex"].as_str().unwrap());
    assert!(data.len() <= DATA_MAX, "committed bytes {} > DATA_MAX", data.len());
    let stays = j["stays"].as_u64().expect("stays") as usize; assert!(stays >= 1 && stays <= N_MAX, "stays {stays} outside 1..=N_MAX");
    let profile = j["profile"].as_u64().expect("profile"); assert!(ranges_per_stay(profile) > 0, "unknown profile {profile}");
    let tc = hx(j["tc"]["bcs_hex"].as_str().unwrap());
    assert_eq!(tc.len(), tc_len(ranges_per_stay(profile) * stays), "tc bcs length must match ranges_per_stay·stays");
    let ext = hx(j["ext"]["bcs_hex"].as_str().unwrap()); assert!(ext.len() <= EXT_MAX);
    let xy = hx(j["notary_pubkey_xy_hex"].as_str().unwrap()); assert_eq!(xy.len(), 64);
    let mut q = [0u64; 8]; q[..4].copy_from_slice(&be_to_limbs(&xy[..32])); q[4..].copy_from_slice(&be_to_limbs(&xy[32..]));
    let path = |k: &str| -> ([[u8; 32]; DEPTH], [u8; DEPTH]) {
        let mut p = [[0u8; 32]; DEPTH]; let mut d = [0u8; DEPTH];
        let ph = j[k]["path_hex"].as_array().unwrap(); let dh = j[k]["dirs"].as_array().unwrap();
        assert_eq!(ph.len(), DEPTH, "tree depth differs from guest DEPTH");
        for i in 0..DEPTH { p[i].copy_from_slice(&hx(ph[i].as_str().unwrap())); d[i] = dh[i].as_u64().unwrap() as u8; }
        (p, d)
    };
    let (tc_path, tc_dirs) = path("tc"); let (ext_path, ext_dirs) = path("ext");
    // R = u1·G + u2·Q, u1 = z/s, u2 = r/s — the point the verifier cannot get from r alone.
    let ry = {
        let rb = hx(j["sig_r_hex"].as_str().unwrap()); let sb = hx(j["sig_s_hex"].as_str().unwrap());
        let z = sha2::Sha256::digest(&hdr);
        let to_s = |b: &[u8]| Scalar::from_repr(k256::FieldBytes::clone_from_slice(b)).unwrap();
        let zs = <Scalar as Reduce<U256>>::reduce_bytes(k256::FieldBytes::from_slice(&z));
        let (rs, ss) = (to_s(&rb), to_s(&sb));
        let sinv = ss.invert().unwrap();
        let qpt: AffinePoint = Option::from(AffinePoint::from_encoded_point(&k256::EncodedPoint::from_affine_coordinates(k256::FieldBytes::from_slice(&xy[..32]), k256::FieldBytes::from_slice(&xy[32..]), false))).unwrap();
        let rpt = (ProjectivePoint::GENERATOR * (zs * sinv) + ProjectivePoint::from(qpt) * (rs * sinv)).to_affine();
        let ep = rpt.to_encoded_point(false);
        assert_eq!(ep.x().unwrap().as_slice(), &rb[..], "R.x must equal r — signature is valid natively");
        be_to_limbs(ep.y().unwrap())
    };
    Att {
        hdr: rows::<2>(&hdr),
        r: be_to_limbs(&hx(j["sig_r_hex"].as_str().unwrap())), s: be_to_limbs(&hx(j["sig_s_hex"].as_str().unwrap())), q,
        tc_bcs: rows::<TC_ROWS>(&tc), tc_path, tc_dirs,
        ext_bcs: arr::<EXT_MAX>(&ext), ext_len: ext.len() as u64, ext_path, ext_dirs,
        bytes: data_rows(&data), blinder: arr::<16>(&hx(j["tc"]["blinder_hex"].as_str().unwrap())),
        stays: stays as u64, profile,
        ry,
        dom_tc: arr::<DOM_LEN>(&hx(j["tc"]["domain_hex"].as_str().unwrap())), dom_ext: arr::<DOM_LEN>(&hx(j["ext"]["domain_hex"].as_str().unwrap())),
        host: j["ext"]["host"].as_str().unwrap().to_string(),
    }
}

pub fn to_source(a: &Att, ext_len: u64) -> AttestedSource {
    let mut uid = [0u8; 16]; uid.copy_from_slice(&a.hdr[0][..16]);
    AttestedSource {
        uid, header_rows: a.hdr, sig_r: a.r, sig_s: a.s, stays: a.stays,
        tc_bcs_rows: a.tc_bcs.to_vec(), tc_path: a.tc_path.to_vec(), tc_dirs: a.tc_dirs.to_vec(),
        ext_bcs: a.ext_bcs, ext_len, ext_path: a.ext_path.to_vec(), ext_dirs: a.ext_dirs.to_vec(),
    }
}

/// Policy FX table from `FX='[["USD",1000000],…]'` (micro-USD per unit); USD only by default.
pub fn fx_table() -> ([[u8; 4]; FX_N], [u64; FX_N]) { fx_table_from(&std::env::var("FX").unwrap_or_else(|_| r#"[["USD",1000000]]"#.into())) }

/// The USD-only default table (what `Policy::jmpr_elite()` pins).
pub fn fx_usd_only() -> ([[u8; 4]; FX_N], [u64; FX_N]) { fx_table_from(r#"[["USD",1000000]]"#) }

pub fn fx_table_from(src: &str) -> ([[u8; 4]; FX_N], [u64; FX_N]) {
    let rows: Vec<(String, u64)> = serde_json::from_str(&src).expect("FX json");
    assert!(rows.len() <= FX_N);
    let (mut codes, mut micro) = ([[0u8; 4]; FX_N], [0u64; FX_N]);
    for (i, (c, m)) in rows.iter().enumerate() {
        assert_eq!(c.len(), 3); codes[i][..3].copy_from_slice(c.as_bytes()); micro[i] = *m;
    }
    (codes, micro)
}


/// Everything the guest takes, from two parsed attestations and the policy.
/// `subject_root` is derived from `holder_secret` (SHA256(0x01 ‖ secret)).
#[allow(clippy::too_many_arguments)]
pub fn build_inputs(a: &Att, b: &Att, holder_secret: [u8; 32], partner_id: [u8; 32],
                    window_start_day: u64, window_end_day: u64, min_total: u64, premium_min: u64,
                    fx: ([[u8; 4]; FX_N], [u64; FX_N])) -> V3Inputs {
    assert_eq!(a.q, b.q, "both attestations must be from the same notary");
    assert_eq!(a.dom_tc, b.dom_tc); assert_eq!(a.dom_ext, b.dom_ext);
    let subject_root: [u8; 32] = { let mut h = sha2::Sha256::new(); h.update([1u8]); h.update(holder_secret); h.finalize().into() };
    let mk = |att: &Att| Src {
        hdr: att.hdr, r: att.r, s: att.s, ry: att.ry,
        tc_bcs: att.tc_bcs, tc_path: att.tc_path, tc_dirs: att.tc_dirs,
        ext_bcs: att.ext_bcs, ext_len: att.ext_len, ext_path: att.ext_path, ext_dirs: att.ext_dirs,
        stays: att.stays, profile: att.profile, bytes: att.bytes, blinder: att.blinder,
    };
    V3Inputs {
        a: mk(a), b: mk(b),
        q: a.q, dom_tc: a.dom_tc, dom_ext: a.dom_ext,
        expected_ext_a: a.ext_bcs, expected_ext_b: b.ext_bcs, expected_len_a: a.ext_len, expected_len_b: b.ext_len,
        holder_secret, subject_root, partner_id,
        window_start_day, window_end_day, min_total, premium_min, fx_codes: fx.0, fx_micro: fx.1,
    }
}
