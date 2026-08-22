//! Batch verification of k = 2 ECDSA signatures under ONE public key, in-circuit.
//!
//! Plain ECDSA cannot be batched because the verifier only has r = R.x. In a
//! SNARK the prover simply supplies R_i = (r_i, y_i) as advice; the circuit
//! checks it is on the curve and that x ≡ r_i. Then both verification
//! equations fold into one (0xPARC "Batch ECDSA in SNARKs", Bellare–Garay–Rabin
//! small-exponents test):
//!
//!     t·R₁ + R₂  ==  (t·u1₁ + u1₂)·G  +  (t·u2₁ + u2₂)·Q
//!
//! where u1 = z/s, u2 = r/s and t is a 128-bit Fiat–Shamir challenge derived by
//! hashing EVERY input including the advised R_i — so a prover cannot choose
//! R_i after seeing t. Soundness is Schwartz–Zippel over the random t: a pair
//! where one signature is invalid satisfies the folded equation with
//! probability ≤ 2⁻¹²⁸.
//!
//! Cost: the right-hand side is ONE 4×128 Straus loop (same as a single
//! verify, the scalars are just sums in Fr); the left-hand side is t·R₁ + R₂,
//! a 128-bit scalar mult on an advised point. Against two independent
//! verifies that is roughly 1.4× one verify instead of 2×.

use jolt_inlines_secp256k1::{Secp256k1Fr, Secp256k1Point, Secp256k1PointExt, UnwrapOrSpoilProof};
use jolt_inlines_sha2::Sha256;
use jolt::{end_cycle_tracking, start_cycle_tracking};

/// Verify two signatures (z_i, r_i, s_i) under `q`, given advised full points
/// `R_i = (r_i, y_i)`. Spoils the proof on any failure.
pub fn batch2_verify(
    z: [&Secp256k1Fr; 2], r: [&Secp256k1Fr; 2], s: [&Secp256k1Fr; 2],
    ry: [&[u64; 4]; 2],          // advised y-coordinates of R_1, R_2
    q: &Secp256k1Point,
) {
    start_cycle_tracking("b_advised_R");
    // ── advised R_i: on curve, x == r_i (mod p — r_i < n < p so direct) ──
    let mut rp = [Secp256k1Point::infinity(), Secp256k1Point::infinity()];
    let mut i = 0usize;
    while i < 2 {
        let rx = jolt_inlines_secp256k1::Secp256k1Fq::from_u64_arr(&r[i].e()).unwrap_or_spoil_proof();
        let ryf = jolt_inlines_secp256k1::Secp256k1Fq::from_u64_arr(ry[i]).unwrap_or_spoil_proof();
        let p = Secp256k1Point::new(rx, ryf).unwrap_or_spoil_proof(); // checks on-curve
        if p.is_infinity() { panic!("R at infinity"); }
        rp[i] = p;
        i += 1;
    }

    end_cycle_tracking("b_advised_R");
    start_cycle_tracking("b_challenge");
    // ── challenge t = SHA256(z1‖r1‖s1‖y1‖z2‖r2‖s2‖y2‖Qx‖Qy)[..16], as 128 bits ──
    let mut tr = [0u8; 10 * 32];
    let mut o = 0usize;
    let mut push = |v: &[u64; 4], tr: &mut [u8; 320], o: &mut usize| {
        let mut k = 0usize;
        while k < 4 { tr[*o..*o + 8].copy_from_slice(&v[k].to_le_bytes()); *o += 8; k += 1; }
    };
    push(&z[0].e(), &mut tr, &mut o); push(&r[0].e(), &mut tr, &mut o); push(&s[0].e(), &mut tr, &mut o); push(ry[0], &mut tr, &mut o);
    push(&z[1].e(), &mut tr, &mut o); push(&r[1].e(), &mut tr, &mut o); push(&s[1].e(), &mut tr, &mut o); push(ry[1], &mut tr, &mut o);
    push(&q.x().e(), &mut tr, &mut o); push(&q.y().e(), &mut tr, &mut o);
    let h = Sha256::digest(&tr);
    let mut tl = [0u8; 8]; tl.copy_from_slice(&h[0..8]);
    let mut th = [0u8; 8]; th.copy_from_slice(&h[8..16]);
    // t as an Fr element with only the low 128 bits set (nonzero w.h.p.)
    let t = Secp256k1Fr::from_u64_arr(&[u64::from_le_bytes(tl), u64::from_le_bytes(th), 0, 0]).unwrap_or_spoil_proof();

    end_cycle_tracking("b_challenge");
    start_cycle_tracking("b_fold_scalars");
    // ── fold scalars in Fr: U1 = t·u1₁ + u1₂, U2 = t·u2₁ + u2₂ ──
    let u1_1 = z[0].div(s[0]); let u2_1 = r[0].div(s[0]);
    let u1_2 = z[1].div(s[1]); let u2_2 = r[1].div(s[1]);
    let u1 = t.mul(&u1_1).add(&u1_2);
    let u2 = t.mul(&u2_1).add(&u2_2);

    end_cycle_tracking("b_fold_scalars");
    start_cycle_tracking("b_rhs_straus");
    // ── ONE Straus loop over 5 × 128-bit scalars: u1·G (lo,hi) + u2·Q (GLV) + t·(−R₁) ──
    //    and compare the result to R₂. Folding R₁ into the table is what makes
    //    this cheaper than two verifies: a bare 128-bit scalar-mult on an
    //    untabled point cost 161k on its own.
    end_cycle_tracking("b_fold_scalars");
    start_cycle_tracking("b_straus5");
    let du = u1.as_u128_pair();
    let dv = u2.glv_decompose();
    let (t_lo, _t_hi) = t.as_u128_pair();
    let scalars = [du.0, du.1, dv[0].1, dv[1].1, t_lo];
    let points = [cneg(q.clone(), dv[0].0), cneg(q.endomorphism(), dv[1].0), rp[0].neg()];
    let lhs_minus = straus_5x128(scalars, points);      // = u1·G + u2·Q − t·R₁
    end_cycle_tracking("b_straus5");
    let rhs = rp[1].clone();                              // must equal R₂
    let lhs = lhs_minus;
    if lhs.x().e() != rhs.x().e() || lhs.y().e() != rhs.y().e() {
        panic!("batch verify failed");
    }
}

fn cneg(x: Secp256k1Point, c: bool) -> Secp256k1Point { if c { x.neg() } else { x } }

fn idx4(sc: &[u128; 4], bit: usize) -> usize {
    let mut i = 0usize; let mut j = 0usize;
    while j < 4 { if (sc[j] >> bit) & 1 == 1 { i |= 1 << j; } j += 1; }
    i
}

fn idx5(sc: &[u128; 5], bit: usize) -> usize {
    let mut i = 0usize; let mut j = 0usize;
    while j < 5 { if (sc[j] >> bit) & 1 == 1 { i |= 1 << j; } j += 1; }
    i
}

/// 5-scalar Straus: table over G, 2^128·G, Q, λQ, P (32 entries), 128 rounds.
fn straus_5x128(sc: [u128; 5], pts: [Secp256k1Point; 3]) -> Secp256k1Point {
    let mut lk: [Secp256k1Point; 32] = core::array::from_fn(|_| Secp256k1Point::infinity());
    lk[1] = Secp256k1Point::generator();
    lk[2] = Secp256k1Point::generator_times_2_pow_128();
    lk[3] = Secp256k1Point::generator_times_2_pow_128_plus_1();
    lk[4] = pts[0].clone();
    lk[5] = lk[1].add(&lk[4]); lk[6] = lk[2].add(&lk[4]); lk[7] = lk[1].add(&lk[6]);
    lk[8] = pts[1].clone();
    let mut i = 1usize;
    while i < 8 { lk[8 + i] = lk[i].add(&lk[8]); i += 1; }
    lk[16] = pts[2].clone();
    i = 1;
    while i < 16 { lk[16 + i] = lk[i].add(&lk[16]); i += 1; }
    let mut res = lk[idx5(&sc, 127)].clone();
    let mut b = 127i32;
    while b > 0 {
        b -= 1;
        let ix = idx5(&sc, b as usize);
        res = if ix != 0 { res.double_and_add(&lk[ix]) } else { res.double() };
    }
    res
}

/// Copy of the inline SDK's private Straus loop: G, 2^128·G, Q, λQ with a 16-entry table.
fn straus_4x128(sc: [u128; 4], pts: [Secp256k1Point; 2]) -> Secp256k1Point {
    let mut lk: [Secp256k1Point; 16] = core::array::from_fn(|_| Secp256k1Point::infinity());
    lk[1] = Secp256k1Point::generator();
    lk[2] = Secp256k1Point::generator_times_2_pow_128();
    lk[3] = Secp256k1Point::generator_times_2_pow_128_plus_1();
    lk[4] = pts[0].clone();
    lk[5] = lk[1].add(&lk[4]); lk[6] = lk[2].add(&lk[4]); lk[7] = lk[1].add(&lk[6]);
    lk[8] = pts[1].clone();
    let mut i = 1usize;
    while i < 8 { lk[8 + i] = lk[i].add(&lk[8]); i += 1; }
    let mut res = lk[idx4(&sc, 127)].clone();
    let mut b = 127i32;
    while b > 0 {
        b -= 1;
        let ix = idx4(&sc, b as usize);
        res = if ix != 0 { res.double_and_add(&lk[ix]) } else { res.double() };
    }
    res
}
