//! Host for the single-signature JMPR Elite measurement.
//!
//! Same synthetic year as `jmpr-elite-zk` so the two numbers compare directly.
//! SYNTHETIC deliberately: per-stay amounts and nights are exactly what this
//! proof exists to hide, so real ones must never sit in a public source file.

use std::time::Instant;

use jolt_sdk::TrustedAdvice;
use k256::ecdsa::{signature::Signer, Signature, SigningKey};
use k256::elliptic_curve::sec1::ToEncodedPoint;
#[allow(unused_imports)]
use jolt_sdk::{ProofCommitmentScheme, PCS, F};
use rep_bundle::{bincode_config, sha256, Envelope, ProgramDescriptor, ProofBundle, PublicInputs, BUNDLE_VERSION};

const N: usize = 24;
// Demo notary key — PLACEHOLDER (scalar = 1). Never commit a real key.
const NOTARY_PRIV: &str = "0000000000000000000000000000000000000000000000000000000000000001";

/// Peak resident set size. On macOS ru_maxrss is BYTES; on Linux it is KILOBYTES.
/// The prover's memory footprint is the binding constraint on phones, not its
/// speed — a device that cannot hold the witness does not run slowly, it dies.
fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) != 0 { return 0; }
        let v = ru.ru_maxrss as u64;
        if cfg!(target_os = "macos") { v } else { v * 1024 }
    }
}

fn sha256_of(b: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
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

fn main() {
    tracing_subscriber::fmt::init();

    let mut amounts = [0u64; N];
    let mut nights = [0u64; N];
    let stays: [(u64, u64); 8] = [
        (120_000, 4), (105_000, 3), (96_000, 3), (68_000, 2),
        (90_000, 3), (40_000, 2),      // 17 nights above the bar
        (28_000, 4), (18_000, 3),      // below it, must not count
    ];
    for (i, (a, n)) in stays.iter().enumerate() {
        amounts[i] = *a;
        nights[i] = *n;
    }
    // Deliberately BELOW the spend bar: total lands at $15,650 < $20,000, so the
    // proof can only come out true via the nights clause. Under the old AND this
    // same input was false — which is what makes it a real test of the OR.
    let mut total_b: u64 = 1_000_000; // $10,000 on the second source

    // DEMO holder secret. In the app this is
    //   identity_secret → kdf("REP/zk-subject/v1") → holder_secret
    // derived from the passkey PRF, never stored, zeroized after the prove.
    let holder_secret = [9u8; 32];
    let mut subject_root = sha256_of(&[&[0x01u8][..], &holder_secret[..]].concat());
    // Whom we are presenting to. Public, and NOT in the signed blob.
    let partner_id = [0x4au8; 32];   // demo: "JMPR"
    let mut tag_a = *b"booking\0";
    let mut tag_b = *b"airbnb\0\0";
    // The attested window. Both sessions fall inside it; they need not be close
    // to each other in time, and here they are not.
    let mut window_start: u64 = 1_754_006_400;
    let mut window_end: u64 = 1_785_542_400;

    // ── ONE signature over BOTH sources ──────────────────────────────────────
    // Two ways to get it. Default: sign locally with the placeholder key, as the
    // measurement always has. REP_CLAIM_JSON=<path>: take amounts, nights,
    // total_b, window, signature AND public key from a blob rep-claim produced
    // — so this run proves that the SERVER's signature verifies in the guest,
    // which is the P0 acceptance test. Nothing below this block changes.
    let (q, r, s, blob_len) = if let Ok(path) = std::env::var("REP_CLAIM_JSON") {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("REP_CLAIM_JSON {path}: {e}"))).expect("claim json");
        let arr = |k: &str| -> [u64; N] {
            let v = j[k].as_array().expect(k);
            assert_eq!(v.len(), N, "{k}: rep-claim N must equal the guest N");
            let mut o = [0u64; N];
            for (i, x) in v.iter().enumerate() { o[i] = x.as_u64().expect(k); }
            o
        };
        amounts = arr("amounts_cents");
        nights = arr("nights");
        total_b = j["total_b"].as_u64().expect("total_b");
        subject_root = hex::decode(j["subject_root_hex"].as_str().unwrap()).unwrap().try_into().unwrap();
        tag_a = hex::decode(j["tag_a_hex"].as_str().unwrap()).unwrap().try_into().unwrap();
        tag_b = hex::decode(j["tag_b_hex"].as_str().unwrap()).unwrap().try_into().unwrap();
        window_start = j["window_start"].as_u64().unwrap();
        window_end = j["window_end"].as_u64().unwrap();
        let sig = Signature::from_slice(&hex::decode(j["sig_hex"].as_str().unwrap()).unwrap()).expect("sig");
        let xy = hex::decode(j["pubkey_xy_hex"].as_str().unwrap()).unwrap();
        assert_eq!(xy.len(), 64);
        let mut q = [0u64; 8];
        q[..4].copy_from_slice(&be_to_limbs(&xy[..32]));
        q[4..].copy_from_slice(&be_to_limbs(&xy[32..]));
        println!("ВНЕШНИЙ блоб из {path}: подпись и ключ от rep-claim, хост НЕ подписывает");
        (q, be_to_limbs(&sig.r().to_bytes()), be_to_limbs(&sig.s().to_bytes()), N * 8 + N * 8 + 8 + 32 + 8 + 8 + 8 + 8)
    } else {
        let sk = SigningKey::from_slice(&hex::decode(NOTARY_PRIV).unwrap()).unwrap();
        let mut blob = Vec::new();
        for a in &amounts { blob.extend_from_slice(&a.to_le_bytes()); }
        for n in &nights { blob.extend_from_slice(&n.to_le_bytes()); }
        blob.extend_from_slice(&total_b.to_le_bytes());
        blob.extend_from_slice(&subject_root);
        blob.extend_from_slice(&tag_a);
        blob.extend_from_slice(&tag_b);
        blob.extend_from_slice(&window_start.to_le_bytes());
        blob.extend_from_slice(&window_end.to_le_bytes());
        assert_eq!(blob.len(), N * 8 + N * 8 + 8 + 32 + 8 + 8 + 8 + 8, "blob layout must match the guest");
        let sig: Signature = sk.sign(&blob);
        let pt = sk.verifying_key().to_encoded_point(false);
        let mut q = [0u64; 8];
        q[..4].copy_from_slice(&be_to_limbs(&pt.as_bytes()[1..33]));
        q[4..].copy_from_slice(&be_to_limbs(&pt.as_bytes()[33..65]));
        (q, be_to_limbs(&sig.r().to_bytes()), be_to_limbs(&sig.s().to_bytes()), blob.len())
    };

    let expected = amounts.iter().sum::<u64>() + total_b;
    println!("вход (приватный): сумма ${:.2} (НИЖЕ порога $20k), qualifying nights = 17, блоб {} B, подпись ОДНА",
             expected as f64 / 100.0, blob_len);

    let mut program = guest::compile_jmpr_elite_1sig("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_jmpr_elite_1sig(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_1sig(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_1sig(shared, verifier_setup, Some(prover_pp.blindfold_setup()));

    let (ta_commitment, ta_hint) = guest::commit_trusted_advice_jmpr_elite_1sig(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        TrustedAdvice::new(holder_secret),
        TrustedAdvice::new(subject_root),
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        &prover_pp,
    );
    let verifier_ta_commitment = ta_commitment.map(
        <jolt_sdk::PCS as jolt_sdk::ProofCommitmentScheme<jolt_sdk::F>>::commitment_into_verifier,
    );

    let prove = guest::build_prover_jmpr_elite_1sig(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_elite_1sig(verifier_pp);

    let rss_before = peak_rss_bytes();
    let now = Instant::now();
    let (out, proof, io) = prove(
        TrustedAdvice::new(amounts),
        TrustedAdvice::new(nights),
        TrustedAdvice::new([total_b]),
        TrustedAdvice::new(holder_secret),
        TrustedAdvice::new(subject_root),
        partner_id, tag_a, tag_b, window_start, window_end, q,
        2_000_000, // $20,000
        15_000,    // $150 a night
        15,        // nights
        TrustedAdvice::new(r),
        TrustedAdvice::new(s),
        ta_commitment,
        ta_hint,
    );
    let elapsed = now.elapsed().as_secs_f64();
    let rss_peak = peak_rss_bytes();
    println!("RSS: пик {:.0} МБ, до prove {:.0} МБ, прирост {:.0} МБ",
             rss_peak as f64 / 1048576.0, rss_before as f64 / 1048576.0,
             rss_peak.saturating_sub(rss_before) as f64 / 1048576.0);

    // MANDATORY cross-check: the guest's SHA must agree with the host's, or the
    // notary signs a root the circuit can never match and the failure surfaces
    // as "the proof will not build" — the worst thing to debug.
    let expected = sha256_of(&[&[0x02u8][..], &holder_secret[..], &partner_id[..]].concat());
    assert_eq!(out, expected, "pairwise subject: guest disagrees with host");
    println!("qualifies: true (assertion held)");
    println!("subject_pairwise: {}", out.iter().take(8).map(|b| format!("{b:02x}")).collect::<String>());
    println!("prove: {elapsed:.2} s");

    // Serialise BEFORE verify(), which consumes `proof`. This is what actually
    // travels phone -> partner, so its size is an integration constraint, not a
    // curiosity.
    let proof_bytes = bincode::serde::encode_to_vec(&proof, bincode_config()).expect("proof serializes");
    let tac_bytes = bincode::serde::encode_to_vec(&verifier_ta_commitment, bincode_config()).expect("commitment serializes");
    println!("proof: {} B ({:.1} KiB), ta_commitment: {} B",
             proof_bytes.len(), proof_bytes.len() as f64 / 1024.0, tac_bytes.len());

    // ── bundle v3: the artifact that travels device → REP → partner ──────────
    // Emitted BEFORE verify() consumes `proof`. BUNDLE_OUT=<path> to write it;
    // the partner verifier (`partner-verify-jmpr`) reads nothing else.
    if let Ok(out_path) = std::env::var("BUNDLE_OUT") {
        let elf_path = "/tmp/jolt-guest-targets/jmpr-elite-1sig-guest-jmpr_elite_1sig/riscv64imac-unknown-none-elf/release/jmpr-elite-1sig-guest";
        let elf = std::fs::read(elf_path).expect("guest ELF — run once without BUNDLE_OUT first");
        let program_desc = ProgramDescriptor {
            elf_sha256: sha256(&elf),
            max_input_size: 4096, max_trusted_advice_size: 4096, max_untrusted_advice_size: 0,
            max_output_size: 4096, stack_size: 65536, heap_size: 262144, max_trace_length: 524288,
            toolchain: "rust-1.95".into(),
            predicate: "jmpr-elite/v1".into(),
        };
        let mut px = [0u8; 32]; let mut py = [0u8; 32];
        for (i, limb) in q.iter().enumerate() {
            let (arr, k) = if i < 4 { (&mut px, i) } else { (&mut py, i - 4) };
            arr[(3 - k) * 8..(4 - k) * 8].copy_from_slice(&limb.to_be_bytes());
        }
        let b = ProofBundle {
            version: BUNDLE_VERSION,
            program: program_desc.clone(),
            inputs: PublicInputs::JmprElite {
                subject_pairwise: out, partner_id, tag_a, tag_b, window_start, window_end,
                min_total_cents: 2_000_000, nightly_bar_cents: 15_000, min_nights: 15,
            },
            q,
            envelope: Envelope {
                signer_pubkey_x: px, signer_pubkey_y: py,
                issued_at: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
                nonce: { let mut n = [0u8; 16]; n.copy_from_slice(&sha256(&proof_bytes)[..16]); n },
            },
            panicked: io.panic,
            ta_commitment_bytes: tac_bytes.clone(),
            proof_bytes: proof_bytes.clone(),
        };
        let enc = bincode::serde::encode_to_vec(&b, bincode_config()).expect("bundle serializes");
        std::fs::write(&out_path, &enc).expect("write bundle");
        println!("BUNDLE -> {out_path} ({} B)  program_id={}  elf_sha256={}",
                 enc.len(), hex::encode(program_desc.program_id()), hex::encode(program_desc.elf_sha256));
    }
    let t = Instant::now();
    let ok = verify(
        partner_id, tag_a, tag_b, window_start, window_end, q,
        2_000_000, 15_000, 15,
        out, io.panic, verifier_ta_commitment, proof,
    );
    println!("verify: {:.3} s  valid={ok}", t.elapsed().as_secs_f64());
}
