//! REP × Jolt — booking-spend predicate, host driver.
//!
//! Signs a compact booking claim with the Notary key, then produces + verifies a
//! Jolt zk proof that the Notary-signed spend exceeds a public threshold ($300).
//! The amount used here is the real value extracted from the verified TLSNotary
//! presentation of secure.booking.com/payment_transactions.html ($323.69).

use std::time::Instant;
use tracing::info;

use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;

/// The local REP Notary secp256k1 signing key (dev). Its public key is the
/// `03ce95…` the app pins and that signed the booking presentation.
const NOTARY_PRIV: &str = "8578c853bb4c3869df05defeeec0b0bca33ceed56cc028915c706d921b7af894";

/// 32 big-endian bytes → `[u64; 4]` in `from_u64_arr`'s little-endian limb order
/// (limb[0] = least significant, each limb decoded big-endian).
fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&b[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    out
}

pub fn main() {
    tracing_subscriber::fmt::init();

    // ---- The claim (from the verified booking presentation) ----
    let amount_cents: u64 = std::env::var("AMOUNT_CENTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32369); // $323.69, real, from payment_transactions.html
    let threshold_cents: u64 = std::env::var("THRESHOLD_CENTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30000); // $300.00
    let subject: [u8; 20] = hex::decode("00112233445566778899aabbccddeeff00112233")
        .unwrap()
        .try_into()
        .unwrap();
    let server_tag: [u8; 8] = *b"booking\0";

    // ---- Notary signs the 36-byte claim ----
    let mut claim = [0u8; 36];
    claim[0..8].copy_from_slice(&amount_cents.to_le_bytes());
    claim[8..28].copy_from_slice(&subject);
    claim[28..36].copy_from_slice(&server_tag);

    let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
    let sig: Signature = sk.sign(&claim);
    let sig_bytes = sig.to_bytes(); // 64 bytes: r(32 BE) || s(32 BE)
    let r = be_to_limbs(&sig_bytes[0..32]);
    let s = be_to_limbs(&sig_bytes[32..64]);

    let vk = sk.verifying_key();
    let ep = vk.to_encoded_point(false); // 0x04 || X(32) || Y(32)
    let mut q = [0u64; 8];
    q[0..4].copy_from_slice(&be_to_limbs(ep.x().unwrap()));
    q[4..8].copy_from_slice(&be_to_limbs(ep.y().unwrap()));

    info!(
        "claim: amount={}c  threshold={}c  server=booking  subject=0x{}",
        amount_cents,
        threshold_cents,
        hex::encode(subject)
    );
    info!(
        "notary pubkey (compressed): {}",
        hex::encode(vk.to_encoded_point(true).as_bytes())
    );

    // ---- Jolt: compile guest, preprocess, prove, verify ----
    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_booking_spend_over(target_dir);
    let shared = guest::preprocess_shared_booking_spend_over(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_booking_spend_over(shared.clone());
    let verifier_pp = guest::preprocess_verifier_booking_spend_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        None,
    );
    let prove = guest::build_prover_booking_spend_over(program, prover_pp);
    let verify = guest::build_verifier_booking_spend_over(verifier_pp);

    let now = Instant::now();
    let (output, proof, program_io) =
        prove(amount_cents, threshold_cents, subject, server_tag, r, s, q);
    info!("Prover runtime: {:.2} s", now.elapsed().as_secs_f64());

    let is_valid = verify(
        amount_cents,
        threshold_cents,
        subject,
        server_tag,
        r,
        s,
        q,
        output,
        program_io.panic,
        proof,
    );

    info!("guest panicked (bad sig / predicate false): {}", program_io.panic);
    info!("PROOF VALID: {}", is_valid);
    if is_valid && !program_io.panic {
        info!(
            "==> PROVEN in zk: notary-signed booking spend > ${}.00  (amount stays inside the proof)",
            threshold_cents / 100
        );
    }
}
