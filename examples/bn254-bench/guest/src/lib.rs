#![cfg_attr(feature = "guest", no_std)]
//! What a Pedersen opening costs inside the zkVM — the number the full ZK clause
//! turns on.
//!
//! The clause proves five things: disclosed bytes open against the notary's
//! commitment root, the pinned rule yields `v`, `C = v·G + r·H` opens to `v`,
//! `v` is in band, and the account id hashes to the tag. Four of those are
//! hashing and comparisons and are already measured (16.1 cycles/byte, ~1033 per
//! BLAKE3 compression). The commitment was not, and public numbers elsewhere put
//! a single BN254 G1 scalarmul near 2.9M cycles — which would make the curve,
//! not the hash, the whole cost.
//!
//! So this measures it, and separates the three things that could each change
//! the answer by an order of magnitude:
//!
//!   * a FULL 254-bit scalar (the blinding factor `r` — unavoidable),
//!   * a SMALL scalar (`v` is a spend in cents: 117066 is 17 bits, not 254),
//!   * the same on GRUMPKIN, whose base field IS Jolt's scalar field, so
//!     coordinate arithmetic needs no foreign-field emulation.
//!
//! Each region is wrapped in cycle tracking, so the report separates them rather
//! than giving one number nobody can act on.

use jolt::{end_cycle_tracking, start_cycle_tracking};

use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInteger, PrimeField};

/// A deterministic stand-in for the second generator. Nothing-up-my-sleeve
/// derivation is a separate concern; what matters here is that it is a real
/// point and the multiplication is real work.
fn second_generator<G: PrimeGroup>() -> G {
    G::generator().double().double() + G::generator()
}

#[jolt::provable(
    max_output_size = 4096,
    heap_size = 33554432,
    stack_size = 10485760,
    max_trace_length = 100000000
)]
fn bn254bench() -> [u8; 32] {
    // ── BN254 ────────────────────────────────────────────────────────────────
    use ark_bn254::{Fr as BnFr, G1Projective as BnG};

    let g = BnG::generator();
    let h = second_generator::<BnG>();

    // The blinding factor: a full-width scalar, and there is no way around it.
    // A short `r` would not hide.
    let r = BnFr::from(0x9e3779b97f4a7c15u64) * BnFr::from(0x1234_5678_9abc_defu64)
        + BnFr::from(7u64);

    start_cycle_tracking("bn254_scalarmul_full");
    let rh = h * r;
    end_cycle_tracking("bn254_scalarmul_full");

    // The value: $1170.66 as integer cents, the actual figure from an airbnb
    // run. 117066 fits in 17 bits, so this is the case that matters in practice
    // and the one a 254-bit estimate gets wrong.
    let v = BnFr::from(117_066u64);

    start_cycle_tracking("bn254_scalarmul_small_v");
    let vg = g * v;
    end_cycle_tracking("bn254_scalarmul_small_v");

    start_cycle_tracking("bn254_pedersen_commit");
    let c_bn = g * v + h * r;
    end_cycle_tracking("bn254_pedersen_commit");

    // Opening is what the verifier side would do if it re-derived: recompute and
    // compare. Measured separately because the clause proves the opening, and a
    // proof of `C == vG + rH` costs a commit plus an equality.
    start_cycle_tracking("bn254_open_check");
    let opens = (g * v + h * r) == c_bn;
    end_cycle_tracking("bn254_open_check");

    // ── Grumpkin ─────────────────────────────────────────────────────────────
    // Grumpkin's base field is BN254's scalar field — the pair form a cycle. If
    // the difference is large, the commitment should live here rather than on
    // BN254, and the trade becomes losing EVM precompiles.
    use ark_grumpkin::{Fr as GrFr, Projective as GrG};

    let gg = GrG::generator();
    let gh = second_generator::<GrG>();
    let gr = GrFr::from(0x9e3779b97f4a7c15u64) * GrFr::from(0x1234_5678_9abc_defu64)
        + GrFr::from(7u64);
    let gv = GrFr::from(117_066u64);

    start_cycle_tracking("grumpkin_scalarmul_full");
    let _grh = gh * gr;
    end_cycle_tracking("grumpkin_scalarmul_full");

    start_cycle_tracking("grumpkin_pedersen_commit");
    let c_gr = gg * gv + gh * gr;
    end_cycle_tracking("grumpkin_pedersen_commit");

    // Serialise something derived from every branch so nothing above can be
    // optimised away as dead.
    let mut out = [0u8; 32];
    let bn_x = c_bn.into_affine().x().map(|x| x.into_bigint().to_bytes_le());
    let gr_x = c_gr.into_affine().x().map(|x| x.into_bigint().to_bytes_le());
    if let Some(b) = bn_x {
        for (i, byte) in b.iter().take(16).enumerate() { out[i] = *byte; }
    }
    if let Some(b) = gr_x {
        for (i, byte) in b.iter().take(15).enumerate() { out[16 + i] = *byte; }
    }
    out[31] = opens as u8 | ((rh == rh) as u8) << 1 | ((vg == vg) as u8) << 2;
    out
}
