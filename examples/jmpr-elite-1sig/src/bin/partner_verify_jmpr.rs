//! PARTNER-SIDE verifier for `jmpr-elite/v1` — JMPR deciding whether to grant Elite.
//!
//! Run:  BUNDLE_IN=<bundle> cargo run --release -p jmpr-elite-1sig --bin partner-verify-jmpr
//!
//! It receives ONLY the bundle and the guest ELF. Per-stay amounts, nights and
//! dates exist solely as private witnesses inside the proof; this binary never
//! sees them and cannot.
//!
//! A valid Jolt proof is necessary but NOT sufficient: the prover controls the
//! public inputs, so `verify() == true` alone can be a proof of a $0 bar or of a
//! different program. The checks run in the order that actually protects the
//! benefit, and any failure before step 5 means the cryptography is never run:
//!
//!   1. PIN the guest ELF + memory config  — else the predicate may check nothing
//!   2. PIN the signer key `q`             — else the prover signed their own set
//!      (and the envelope's snapshot must equal `q`: that is what lets a bundle
//!      outlive a key rotation — the partner pins retired keys too)
//!   3. PIN the thresholds and the window  — else the bar was lowered to pass
//!   4. PIN partner_id                     — a proof made for another partner has
//!      a different `subject_pairwise`, and the guest's OUTPUT is that value, so
//!      passing OUR partner_id makes a foreign proof fail at verify()
//!   5. THEN verify the proof, with `panicked == false` as a public input
//!
//! Not covered here, deliberately: the replay registry (one bundle, one grant)
//! and revocation live in the grant service, keyed on `subject_pairwise`.

use rep_bundle::{bincode_config, sha256, ProgramDescriptor, ProofBundle, PublicInputs};

// ---- JMPR's OWN policy. The bundle is not allowed to tell us these. ----
const POLICY_MIN_TOTAL_CENTS: u64 = 2_000_000; // $20,000
const POLICY_NIGHTLY_BAR_CENTS: u64 = 15_000;  // $150 / night
const POLICY_MIN_NIGHTS: u64 = 15;
const POLICY_TAG_A: [u8; 8] = *b"booking\0";
const POLICY_TAG_B: [u8; 8] = *b"airbnb\0\0";
/// This partner's identity, as it appears in `subject_pairwise`'s preimage.
/// Demo value; production is JMPR's registered 32-byte id.
const POLICY_PARTNER_ID: [u8; 32] = [0x4au8; 32];
/// Longest window JMPR accepts. A prover choosing a ten-year window proves a
/// ten-year spend as if annual; the server filters stays to the window, but
/// the partner must still refuse a window wider than its policy.
const POLICY_MAX_WINDOW_SECS: u64 = 400 * 86_400;

/// The audited program, pinned by the PARTNER — from the trust manifest, not
/// from the prover's crate.
fn audited_program(elf_sha256: [u8; 32]) -> ProgramDescriptor {
    ProgramDescriptor {
        elf_sha256,
        max_input_size: 4096,
        max_trusted_advice_size: 4096,
        max_untrusted_advice_size: 0,
        max_output_size: 4096,
        stack_size: 65536,
        heap_size: 262144,
        max_trace_length: 524288,
        toolchain: "rust-1.95".into(),
        predicate: "jmpr-elite/v1".into(),
    }
}

/// Signer keys JMPR trusts, current AND retired. In production a registry; here
/// the demo key's point so the end-to-end run closes. A key rotation ADDS to
/// this list, never replaces — old bundles keep verifying.
fn trusted_signer_points() -> Vec<[u64; 8]> {
    std::env::var("TRUSTED_Q")
        .ok()
        .map(|hex| {
            let xy = hex::decode(hex.trim()).expect("TRUSTED_Q hex");
            assert_eq!(xy.len(), 64, "TRUSTED_Q must be x‖y, 64 bytes");
            let mut q = [0u64; 8];
            q[..4].copy_from_slice(&be_to_limbs(&xy[..32]));
            q[4..].copy_from_slice(&be_to_limbs(&xy[32..]));
            vec![q]
        })
        .unwrap_or_default()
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
    let bundle_path = std::env::var("BUNDLE_IN").unwrap_or_else(|_| "/tmp/rep-jmpr-bundle.bin".into());
    let elf_path = "/tmp/jolt-guest-targets/jmpr-elite-1sig-guest-jmpr_elite_1sig/riscv64imac-unknown-none-elf/release/jmpr-elite-1sig-guest";

    let raw = std::fs::read(&bundle_path).expect("read bundle");
    let b: ProofBundle = match ProofBundle::decode(&raw) {
        Ok(b) => b,
        Err(e) => {
            println!("  [FAIL] bundle decode: {e}");
            println!("\n==> ELITE DENIED — not a bundle this verifier understands.");
            std::process::exit(2);
        }
    };
    let PublicInputs::JmprElite {
        subject_pairwise, partner_id, tag_a, tag_b, window_start, window_end,
        min_total_cents, nightly_bar_cents, min_nights,
    } = b.inputs.clone() else {
        println!("  [FAIL] predicate: bundle carries {:?}, this verifier checks jmpr-elite/v1", b.program.predicate);
        println!("\n==> ELITE DENIED — wrong predicate for this policy.");
        std::process::exit(2);
    };

    println!("bundle      : {bundle_path} ({} bytes)", raw.len());
    println!("  program_id : {}", hex::encode(b.program.program_id()));
    println!("  predicate  : {}", b.predicate_text());
    println!("  subject_pw : {}…", &hex::encode(subject_pairwise)[..16]);
    println!("  issued_at  : {}", b.envelope.issued_at);

    let elf = std::fs::read(elf_path).expect("read guest ELF — build the host once first");
    let expected = audited_program(sha256(&elf));

    let mut failed = false;
    let mut check = |name: &str, ok: bool, detail: String| {
        println!("  [{}] {name}{}", if ok { "PASS" } else { "FAIL" }, detail);
        if !ok {
            failed = true;
        }
    };

    println!("\n-- policy checks (before any cryptography) --");

    // 1. program identity
    let drift = expected.diff(&b.program);
    check(
        "program identity (ELF + memory config)",
        b.program.program_id() == expected.program_id(),
        if drift.is_empty() { String::new() } else { format!(" — drift: {}", drift.join("; ")) },
    );

    // 2. signer key: pinned, AND the envelope's snapshot agrees with q
    let trusted = trusted_signer_points();
    check(
        "signer key in JMPR's trusted set (TRUSTED_Q)",
        trusted.contains(&b.q),
        if trusted.is_empty() { " — TRUSTED_Q not set: nothing is trusted".into() } else { String::new() },
    );
    let mut snap = [0u64; 8];
    snap[..4].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_x));
    snap[4..].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_y));
    check("envelope key snapshot equals q", snap == b.q, String::new());

    // 3. thresholds and window
    check("tag_a", tag_a == POLICY_TAG_A, format!(" — got {:?}", String::from_utf8_lossy(&tag_a)));
    check("tag_b", tag_b == POLICY_TAG_B, format!(" — got {:?}", String::from_utf8_lossy(&tag_b)));
    check("min_total", min_total_cents == POLICY_MIN_TOTAL_CENTS, format!(" — got ${:.0}, policy ${:.0}", min_total_cents as f64 / 100.0, POLICY_MIN_TOTAL_CENTS as f64 / 100.0));
    check("nightly_bar", nightly_bar_cents == POLICY_NIGHTLY_BAR_CENTS, format!(" — got ${:.0}, policy ${:.0}", nightly_bar_cents as f64 / 100.0, POLICY_NIGHTLY_BAR_CENTS as f64 / 100.0));
    check("min_nights", min_nights == POLICY_MIN_NIGHTS, format!(" — got {min_nights}, policy {POLICY_MIN_NIGHTS}"));
    check(
        "window is at most a year",
        window_end > window_start && window_end - window_start <= POLICY_MAX_WINDOW_SECS,
        format!(" — [{window_start}, {window_end}) = {} days", (window_end.saturating_sub(window_start)) / 86_400),
    );

    // 4. partner_id — ours, not whatever the bundle says
    check(
        "partner_id is this partner",
        partner_id == POLICY_PARTNER_ID,
        format!(" — got {}…", &hex::encode(partner_id)[..8]),
    );

    // 5. the guest did not panic
    check("guest did not panic", !b.panicked, String::new());

    if failed {
        println!("\n==> ELITE DENIED — a policy check failed; the proof was not evaluated.");
        std::process::exit(1);
    }

    println!("\n-- cryptographic verification --");
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    let mem = jolt_sdk::MemoryConfig {
        heap_size: expected.heap_size,
        stack_size: expected.stack_size,
        max_input_size: expected.max_input_size,
        max_output_size: expected.max_output_size,
        max_trusted_advice_size: expected.max_trusted_advice_size,
        max_untrusted_advice_size: expected.max_untrusted_advice_size,
        ..Default::default()
    };
    let mut program = jolt_sdk::guest::program::Program::new(&elf, &mem);
    let shared = guest::preprocess_shared_jmpr_elite_1sig(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_1sig(shared.clone());
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_1sig(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );
    let verify = guest::build_verifier_jmpr_elite_1sig(verifier_pp);

    let ta_commitment = match bincode::serde::decode_from_slice(&b.ta_commitment_bytes, bincode_config()) {
        Ok((v, _)) => v,
        Err(e) => {
            println!("  [FAIL] commitment decode: {e}");
            println!("\n==> ELITE DENIED — proof material is corrupt or tampered.");
            std::process::exit(1);
        }
    };
    let proof = match bincode::serde::decode_from_slice(&b.proof_bytes, bincode_config()) {
        Ok((v, _)) => v,
        Err(e) => {
            println!("  [FAIL] proof decode: {e}");
            println!("\n==> ELITE DENIED — proof material is corrupt or tampered.");
            std::process::exit(1);
        }
    };

    let t0 = std::time::Instant::now();
    // POLICY_PARTNER_ID, not the bundle's: a proof built for another partner
    // has a different pairwise subject as its output and fails here.
    let ok = verify(
        POLICY_PARTNER_ID, tag_a, tag_b, window_start, window_end, b.q,
        min_total_cents, nightly_bar_cents, min_nights,
        subject_pairwise, b.panicked, ta_commitment, proof,
    );
    let ms = t0.elapsed().as_millis();

    println!("  [{}] zk proof valid ({ms} ms)", if ok { "PASS" } else { "FAIL" });
    if ok {
        println!("\n==> ELITE GRANTED");
        println!("    Proven: {}", b.predicate_text());
        println!("    Grant key (dedupe/revoke on this): {}", hex::encode(subject_pairwise));
        println!("    Learned about the member's spend: nothing.");
    } else {
        println!("\n==> ELITE DENIED — proof invalid.");
        std::process::exit(1);
    }
}
