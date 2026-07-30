//! Deterministic, nothing-up-my-sleeve Dory URS.
//!
//! # Why this exists
//!
//! `dory-pcs` samples its generators from `OsRng` and caches them per machine.
//! Two parties therefore end up with different reference strings and a perfectly
//! valid proof fails to verify across machines — measured: same bundle, cleared
//! cache, `DENIED` in 8 ms. Shipping our URS to the verifier would fix interop
//! but destroy soundness: Dory's binding rests on nobody knowing discrete-log
//! relations among the generators, so a verifier accepting the prover's
//! generators is checking a signature against a public key that arrived in the
//! same envelope.
//!
//! Jolt's own book already specifies the correct behaviour — "This URS is
//! *transparent*: it is generated deterministically from a seed (using a
//! hash-based PRG) with no trusted setup ceremony" — the shipped implementation
//! simply does not do it.
//!
//! # Why no fork is needed
//!
//! `dory_pcs::setup()` is load-from-cache-or-generate and every field of
//! `ProverSetup` is public, so the generators can be derived here, assembled,
//! and written to the cache with the crate's own `save_setup`. Stock `dory-pcs`
//! then loads them. Nothing in the dependency tree is patched — the phone and
//! the partner each call [`ensure_cached`] and independently arrive at identical
//! generators.
//!
//! # The rule
//!
//! Every generator is an INDEPENDENT function of its index:
//!
//! ```text
//! G1[i] = try_and_increment(SHA256(DOMAIN ‖ "G1" ‖ i ‖ ctr))
//! G2[i] = same, over Fq2 (two field elements per candidate)
//! h1    = try_and_increment(DOMAIN ‖ "h1" ‖ 0)
//! h2    = try_and_increment(DOMAIN ‖ "h2" ‖ 0)
//! ht    = e(h1, h2)
//! ```
//!
//! `try_and_increment` hashes to a candidate x-coordinate and retries with a
//! counter until a point exists on the curve. **No scalar is ever formed**, so no
//! discrete log is knowable — by us or anyone; that is what makes a deterministic
//! derivation safe here rather than catastrophic. (Deriving a point as
//! `hash(s)·G` would publish its discrete log and destroy binding.)
//!
//! Being indexed rather than a replayed RNG stream means each generator is
//! checkable on its own, the rule is a self-contained spec instead of a
//! description of how arkworks happens to consume randomness, and a smaller URS
//! is a prefix of a larger one.
//!
//! Reducing a 256-bit digest mod p is very slightly biased. Irrelevant here: bias
//! does not help anyone solve a discrete log, and these points carry no secret.

use ark_bn254::{Bn254, Fq, Fq2, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_ff::PrimeField;
use dory::backends::{ArkG1, ArkG2, ArkGT, BN254};
use dory::setup::{load_setup, save_setup, ProverSetup};
use sha2::{Digest, Sha256};

/// Public domain separation. FROZEN: changing it changes every generator and
/// invalidates every proof made under the old ones. Version by appending (`/v2`),
/// never by editing.
pub const DOMAIN: &[u8] = b"REP/dory-urs/v1";

/// Trace bound 2^18 needs this URS size; see `#[jolt::provable(max_trace_length)]`.
pub const DEFAULT_MAX_LOG_N: usize = 24;

fn digest(label: &[u8], index: u64, ctr: u32, part: u8) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(label);
    h.update(index.to_le_bytes());
    h.update(ctr.to_le_bytes());
    h.update([part]);
    h.finalize().into()
}

fn g1_at(label: &[u8], index: u64) -> G1Projective {
    for ctr in 0u32..10_000 {
        let x = Fq::from_le_bytes_mod_order(&digest(label, index, ctr, 0));
        if let Some(p) = G1Affine::get_point_from_x_unchecked(x, false) {
            return p.mul_by_cofactor_to_group();
        }
    }
    panic!("urs: no G1 point for {}/{index}", String::from_utf8_lossy(label))
}

fn g2_at(label: &[u8], index: u64) -> G2Projective {
    for ctr in 0u32..10_000 {
        // G2 is over Fq2, so a candidate x needs two field elements.
        let c0 = Fq::from_le_bytes_mod_order(&digest(label, index, ctr, 0));
        let c1 = Fq::from_le_bytes_mod_order(&digest(label, index, ctr, 1));
        if let Some(p) = G2Affine::get_point_from_x_unchecked(Fq2::new(c0, c1), false) {
            return p.mul_by_cofactor_to_group();
        }
    }
    panic!("urs: no G2 point for {}/{index}", String::from_utf8_lossy(label))
}

/// Derive the full setup for a given size. Same shape `dory-pcs` uses: square
/// matrices, `n = 2^ceil(max_log_n/2)`.
pub fn build(max_log_n: usize) -> ProverSetup<BN254> {
    let n = 1usize << max_log_n.div_ceil(2);
    let g1_vec = (0..n as u64).map(|i| ArkG1(g1_at(b"G1", i))).collect();
    let g2_vec = (0..n as u64).map(|i| ArkG2(g2_at(b"G2", i))).collect();
    let h1 = ArkG1(g1_at(b"h1", 0));
    let h2 = ArkG2(g2_at(b"h2", 0));
    let ht = ArkGT(Bn254::pairing(h1.0.into_affine(), h2.0.into_affine()));
    ProverSetup { g1_vec, g2_vec, h1, h2, ht }
}

/// Make sure the deterministic URS is the one `dory-pcs` will pick up.
///
/// Must run BEFORE any preprocessing. If a URS is already cached this is a
/// no-op — including the case where it is a *stale random* one from before this
/// code existed, which is why [`force`] exists.
///
/// Returns `true` if it derived and wrote a fresh one.
pub fn ensure_cached(max_log_n: usize) -> bool {
    if let Ok((ps, _)) = load_setup::<BN254>(max_log_n) {
        if is_ours(&ps, max_log_n) {
            return false;
        }
        // A cached URS exists but is NOT ours — almost certainly a random one
        // left by an earlier Jolt run on this machine. Accepting it silently is
        // the worst outcome: proofs would be produced under generators nobody
        // else can reproduce, and the failure would surface at the verifier as
        // an opaque "proof invalid".
    }
    force(max_log_n);
    true
}

/// Cheap fingerprint: derive three generators and compare. Catches both a stale
/// random URS and a size mismatch, without re-deriving all 2n points.
fn is_ours(ps: &ProverSetup<BN254>, max_log_n: usize) -> bool {
    let n = 1usize << max_log_n.div_ceil(2);
    ps.g1_vec.len() == n
        && ps.g2_vec.len() == n
        && ps.g1_vec[0].0 == g1_at(b"G1", 0)
        && ps.g1_vec[n - 1].0 == g1_at(b"G1", (n - 1) as u64)
        && ps.h1.0 == g1_at(b"h1", 0)
}

/// Derive and overwrite the cached URS unconditionally.
pub fn force(max_log_n: usize) {
    let ps = build(max_log_n);
    let vs = ps.to_verifier_setup();
    save_setup(&ps, &vs, max_log_n);
}
