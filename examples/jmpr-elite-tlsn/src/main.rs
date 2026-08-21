//! Host for the no-/claim-set measurement: the guest verifies the NOTARY's
//! signature over the attestation header and opens hash commitments under its
//! Merkle root — no REP key anywhere.
//!
//! This host plays two roles that are separate machines in production:
//!   - the notary: builds the Merkle tree over attestation fields and signs the
//!     52-byte header (it never sees `bytes` or the blinders — here it does,
//!     because it is the same process, but it uses only their HASHES);
//!   - the prover: keeps bytes + blinders and feeds them as TrustedAdvice.
//!
//! Tree shape mirrors tlsn's attestation body: 8 leaves, SHA-256, rs_merkle
//! layout (node = H(left ‖ right)). Leaf 0 = server_name commitment,
//! leaf 1 = cert commitment (opaque here), leaf 2 = the data commitment, the
//! rest zero-padded — fixed so the Merkle path length is a constant the guest
//! can take as DEPTH = 3.

use std::time::Instant;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;
use sha2::{Digest, Sha256};
use jolt_sdk::{ProofCommitmentScheme, PCS, F};
use rep_bundle::bincode_config;

use guest::{DATA_BYTES, DATA_ROWS, DEPTH, HOST_MAX, N, STAY_BYTES};

/// DEMO notary key — scalar 1, a placeholder. The real notary's key lives in
/// `NOTARY_SIGNING_KEY` on the notary host and never in a source file.
const NOTARY_PRIV: &str = "0000000000000000000000000000000000000000000000000000000000000001";

fn sha(b: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b);
    h.finalize().into()
}

fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

/// Encode stays as the committed digit layout: 8 cents ‖ 2 nights ‖ 5 day.
fn encode_stays(stays: &[(u64, u64, u64); N]) -> [u8; DATA_BYTES] {
    let mut out = [b'0'; DATA_BYTES];
    for (k, (cents, nights, day)) in stays.iter().enumerate() {
        let o = k * STAY_BYTES;
        out[o..o + 8].copy_from_slice(format!("{cents:08}").as_bytes());
        out[o + 8..o + 10].copy_from_slice(format!("{nights:02}").as_bytes());
        out[o + 10..o + 15].copy_from_slice(format!("{day:05}").as_bytes());
    }
    out
}

fn host_buf(name: &str) -> ([u8; HOST_MAX], u64) {
    let mut b = [0u8; HOST_MAX];
    b[..name.len()].copy_from_slice(name.as_bytes());
    (b, name.len() as u64)
}

/// rs_merkle-shaped 8-leaf tree. Returns root and the (path, dirs) for a leaf.
struct Tree { levels: Vec<Vec<[u8; 32]>> }
impl Tree {
    fn build(leaves: [[u8; 32]; 8]) -> Self {
        let mut levels = vec![leaves.to_vec()];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let mut next = Vec::new();
            for pair in prev.chunks(2) {
                let mut buf = [0u8; 64];
                buf[..32].copy_from_slice(&pair[0]);
                buf[32..].copy_from_slice(&pair[1]);
                next.push(sha(&buf));
            }
            levels.push(next);
        }
        Self { levels }
    }
    fn root(&self) -> [u8; 32] { self.levels.last().unwrap()[0] }
    fn path(&self, mut idx: usize) -> ([[u8; 32]; DEPTH], [u8; DEPTH]) {
        let mut path = [[0u8; 32]; DEPTH];
        let mut dirs = [0u8; DEPTH];
        for lvl in 0..DEPTH {
            let sib = idx ^ 1;
            path[lvl] = self.levels[lvl][sib];
            dirs[lvl] = if idx % 2 == 1 { 1 } else { 0 }; // 1 ⇒ sibling on the left
            idx /= 2;
        }
        (path, dirs)
    }
}

struct Attested {
    header: [[u8; 32]; 2],
    r: [u64; 4], s: [u64; 4],
    path: [[u8; 32]; DEPTH], dirs: [u8; DEPTH],
    hpath: [[u8; 32]; DEPTH], hdirs: [u8; DEPTH],
    bytes: [[u8; 32]; DATA_ROWS], blinder: [u8; 16],
    host: [u8; HOST_MAX], host_len: u64, hblinder: [u8; 16],
}

/// The notary's side: commit, build the tree, sign the header.
fn notarise(sk: &SigningKey, host: &str, stays: &[(u64, u64, u64); N], seed: u8) -> Attested {
    let bytes = encode_stays(stays);
    let blinder = [seed; 16];
    let (hbuf, hlen) = host_buf(host);
    let hblinder = [seed ^ 0xff; 16];

    // leaves: the notary receives only these hashes from the MPC
    let data_leaf = sha(&[&bytes[..], &blinder[..]].concat());
    let host_leaf = sha(&[&hbuf[..], &hblinder[..]].concat());
    let cert_leaf = sha(b"cert-commitment-opaque");
    let mut leaves = [[0u8; 32]; 8];
    leaves[0] = host_leaf;
    leaves[1] = cert_leaf;
    leaves[2] = data_leaf;
    let tree = Tree::build(leaves);

    let mut header = [0u8; 52];
    header[..16].copy_from_slice(&[seed; 16]);           // Uid
    header[16..20].copy_from_slice(&1u32.to_le_bytes()); // Version
    header[20..].copy_from_slice(&tree.root());
    let sig: Signature = sk.sign(&header);

    let (path, dirs) = tree.path(2);
    let (hpath, hdirs) = tree.path(0);
    let mut hdr_rows = [[0u8; 32]; 2];
    hdr_rows[0].copy_from_slice(&header[..32]);
    hdr_rows[1][..20].copy_from_slice(&header[32..]);
    let mut rows = [[0u8; 32]; DATA_ROWS];
    for (i, b) in bytes.iter().enumerate() { rows[i / 32][i % 32] = *b; }
    Attested {
        header: hdr_rows,
        r: be_to_limbs(&sig.r().to_bytes()), s: be_to_limbs(&sig.s().to_bytes()),
        path, dirs, hpath, hdirs,
        bytes: rows, blinder, host: hbuf, host_len: hlen, hblinder,
    }
}

fn main() {
    tracing_subscriber::fmt::init();

    // Booking: 10 stays; 17 nights above $150 and $15,650 total (below $20k) —
    // same shape as jmpr-elite-1sig so the result is comparable. Days ≈ 2025.
    let stays_a: [(u64, u64, u64); N] = [
        (120_000, 4, 20_300), (105_000, 3, 20_310), (96_000, 3, 20_320), (68_000, 2, 20_330),
        (90_000, 3, 20_340), (40_000, 2, 20_350),
        (28_000, 4, 20_360), (18_000, 3, 20_370),
        (0, 0, 0), (0, 0, 0),
    ];
    // Airbnb: $10,000 across 3 stays, all cheap per night — counts to spend only.
    let stays_b: [(u64, u64, u64); N] = [
        (400_000, 10, 20_400), (350_000, 9, 20_410), (250_000, 8, 20_420),
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),
    ];
    // One stay OUTSIDE the window, to prove the in-circuit filter does something:
    // same stay set, but day 19_000 (2022) must be excluded from the total.
    let window_start_day: u64 = 20_089; // 2025-01-01
    let window_end_day: u64 = 20_454;   // 2026-01-01

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let pt = sk.verifying_key().to_encoded_point(false);
    let mut q = [0u64; 8];
    q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
    q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));

    let tamper = std::env::var("TAMPER").unwrap_or_default();
    let mut a = notarise(&sk, if tamper == "host" { "evil.example.com" } else { "www.booking.com" }, &stays_a, 0x11);
    if tamper == "byte" { a.bytes[0][0] = b'9'; } // commitment no longer opens
    let b = notarise(&sk, "www.airbnb.com", &stays_b, 0x22);

    let holder_secret = [9u8; 32];
    let subject_root = sha(&[&[0x01u8][..], &holder_secret[..]].concat());
    let partner_id = [0x4au8; 32];
    let (exp_a, _) = host_buf("www.booking.com");
    let (exp_b, _) = host_buf("www.airbnb.com");

    let in_window: u64 = stays_a.iter().chain(stays_b.iter())
        .filter(|(_, _, d)| *d >= window_start_day && *d < window_end_day)
        .map(|(c, _, _)| c).sum();
    println!("вход: 2 аттестации НОТАРИЯ (не REP), {DATA_BYTES} B коммитнутых цифр на каждую, сумма в окне ${:.2}", in_window as f64 / 100.0);

    let mut program = guest::compile_jmpr_elite_tlsn("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_jmpr_elite_tlsn(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_tlsn(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_tlsn(shared, verifier_setup, Some(prover_pp.blindfold_setup()));

    macro_rules! advice { ($x:expr) => { TrustedAdvice::new($x) }; }
    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_jmpr_elite_tlsn(
        advice!(a.r), advice!(a.s), advice!(a.bytes), advice!(a.blinder), advice!(a.host), advice!(a.hblinder),
        advice!(b.r), advice!(b.s), advice!(b.bytes), advice!(b.blinder), advice!(b.host), advice!(b.hblinder),
        advice!(holder_secret), advice!(subject_root),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(<PCS as ProofCommitmentScheme<F>>::commitment_into_verifier);

    let prove = guest::build_prover_jmpr_elite_tlsn(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_elite_tlsn(verifier_pp);

    let now = Instant::now();
    let (out, proof, io) = prove(
        a.header, a.path, a.dirs, a.hpath, a.hdirs, advice!(a.r), advice!(a.s), advice!(a.bytes), advice!(a.blinder), advice!(a.host), a.host_len, advice!(a.hblinder),
        b.header, b.path, b.dirs, b.hpath, b.hdirs, advice!(b.r), advice!(b.s), advice!(b.bytes), advice!(b.blinder), advice!(b.host), b.host_len, advice!(b.hblinder),
        q, exp_a, exp_b, advice!(holder_secret), advice!(subject_root), partner_id,
        window_start_day, window_end_day,
        2_000_000, 15_000, 15,
        ta_commitment, ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();

    let expected = sha(&[&[0x02u8][..], &holder_secret[..], &partner_id[..]].concat());
    assert_eq!(out, expected, "pairwise subject: guest disagrees with host");
    println!("qualifies: true (assertion held)  panicked={}", io.panic);
    println!("prove: {elapsed:.2} s");

    let proof_bytes = bincode::serde::encode_to_vec(&proof, bincode_config()).expect("proof serializes");
    println!("proof: {} B ({:.1} KiB)", proof_bytes.len(), proof_bytes.len() as f64 / 1024.0);

    let t = Instant::now();
    let ok = verify(
        a.header, a.path, a.dirs, a.hpath, a.hdirs, a.host_len,
        b.header, b.path, b.dirs, b.hpath, b.hdirs, b.host_len,
        q, exp_a, exp_b, partner_id, window_start_day, window_end_day,
        2_000_000, 15_000, 15,
        out, io.panic, verifier_ta_commitment, proof,
    );
    println!("verify: {:.3} s  valid={ok}", t.elapsed().as_secs_f64());
}
