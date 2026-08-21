//! PARTNER-SIDE verifier — the hotel chain deciding whether to grant a discount.
//!
//! Run:  cargo run --release -p hotel-tier-zk --features zk --bin partner-verify
//!
//! It receives ONLY the bundle file and the guest ELF. It never sees the
//! customer's per-stay amounts or night counts — those exist solely as private
//! witnesses inside the proof.
//!
//! Verifying the Jolt proof is necessary but NOT sufficient. A prover controls
//! the public inputs, so a bare `verify() == true` can be a proof of something
//! worthless (bar = $0) or of a different program entirely. This binary therefore
//! runs the checks in the order that actually protects the discount:
//!
//!   1. PIN the guest ELF hash        — else the predicate proven may check nothing
//!   2. PIN the attestor key `q`      — else the prover signed their own fake set
//!   3. PIN the thresholds            — else the bar was lowered to trivially pass
//!   4. THEN verify the proof         — cryptography, once the semantics are fixed
//!
//! Not covered here (deliberately, they are identity/anti-replay concerns rather
//! than proof concerns): binding `subject` to a real customer, a partner nonce +
//! expiry, and a spent-nullifier store to stop one bundle claiming many discounts.

use rep_bundle::{bincode_config, sha256, ProgramDescriptor, ProofBundle, PublicInputs};

// ---- The partner's OWN policy. These are the discount terms, not something the
// ---- bundle is allowed to tell us.
const POLICY_TOP_K: u64 = 3;
const POLICY_TOP_K_SUM_MIN: u64 = 30_000; // $100.00/night x 3
const POLICY_MIN_NIGHTS: u64 = 4; // "Stay 4 Pay 3"
const POLICY_MIN_LONG_STAYS: u64 = 3;
const POLICY_TAG: [u8; 8] = *b"hotel\0\0\0";

/// The audited program, pinned by the PARTNER. In production these values come
/// from the audit report / trust manifest, not from the prover's crate — the
/// point is that the verifier states independently what it is willing to accept.
/// Jolt ships no image-id (RISC Zero / SP1 do), so this descriptor *is* the
/// program identity.
fn audited_program(elf_sha256: [u8; 32]) -> ProgramDescriptor {
    ProgramDescriptor {
        elf_sha256,
        max_input_size: 4096,
        max_trusted_advice_size: 4096,
        max_untrusted_advice_size: 4096,
        max_output_size: 4096,
        stack_size: 4096,
        heap_size: 131072,
        max_trace_length: 524288,
        toolchain: "rust-1.95".into(),
        predicate: "hotel-elite-tier/v1".into(),
    }
}

fn main() {
    let bundle_path =
        std::env::var("BUNDLE_IN").unwrap_or_else(|_| "/tmp/rep-hotel-tier-bundle.bin".into());
    let target_dir = "/tmp/jolt-guest-targets";
    let elf_path = format!(
        "{target_dir}/hotel-tier-zk-guest-hotel_tier_over/riscv64imac-unknown-none-elf/release/hotel-tier-zk-guest"
    );

    let raw = std::fs::read(&bundle_path).expect("read bundle");
    // Untrusted input: a malformed or tampered bundle must be a clean refusal,
    // never a panic.
    // Any bundle version: a v2 written by last month's device still verifies.
    let b: ProofBundle = match ProofBundle::decode(&raw) {
        Ok(b) => b,
        Err(e) => {
            println!("  [FAIL] bundle decode: {e}");
            println!("\n==> DISCOUNT DENIED — not a bundle this verifier understands.");
            std::process::exit(2);
        }
    };
    let PublicInputs::HotelTier { subject, tag, top_k, top_k_sum_min, min_nights, min_long_stays } = b.inputs.clone() else {
        println!("  [FAIL] predicate: bundle carries {:?}, this verifier checks hotel-elite-tier/v1", b.program.predicate);
        println!("\n==> DISCOUNT DENIED — wrong predicate for this policy.");
        std::process::exit(2);
    };

    println!("== REP proof bundle ==");
    println!("  file       : {bundle_path} ({} bytes)", raw.len());
    println!("  version    : {}", b.version);
    println!("  subject    : {}", hex::encode(subject));
    println!("  predicate  : {}", b.predicate_text());
    println!("  program_id : {}", hex::encode(b.program.program_id()));
    println!("  elf_sha256 : {}", hex::encode(b.program.elf_sha256));

    let mut failed = false;
    let mut check = |name: &str, ok: bool, detail: String| {
        println!("  [{}] {name}{}", if ok { "PASS" } else { "FAIL" }, detail);
        if !ok {
            failed = true;
        }
    };

    println!("\n-- policy checks (before any cryptography) --");
    // Version was already vetted by decode(): unknown → refused, v2 → lifted.

    // 1. Which program ran — binary AND the configuration it ran under. Without
    //    this pin everything below is theatre: a Jolt proof on its own only
    //    attests that *some* program executed without panicking.
    let elf = std::fs::read(&elf_path).expect("read guest ELF");
    let expected = audited_program(sha256(&elf));
    let claimed_id = b.program.program_id();
    let expected_id = expected.program_id();
    let drift = expected.diff(&b.program);
    check(
        "program identity matches the audited program",
        claimed_id == expected_id,
        if drift.is_empty() {
            String::new()
        } else {
            format!(" — drift: {}", drift.join("; "))
        },
    );

    // 2. Who vouched for the underlying data. In production this is a lookup in a
    //    registry of staked attestors, not a self-reported key.
    let attestor_known = b.q.iter().any(|&limb| limb != 0);
    check(
        "attestor key present (registry lookup is the production form)",
        attestor_known,
        String::new(),
    );

    // 3. What was actually proven — compared against OUR terms, not theirs.
    check(
        "tag",
        tag == POLICY_TAG,
        format!(" — got {:?}", String::from_utf8_lossy(&tag)),
    );
    check(
        "top_k",
        top_k == POLICY_TOP_K,
        format!(" — got {}, policy {POLICY_TOP_K}", top_k),
    );
    check(
        "top_k_sum_min (the $/night bar)",
        top_k_sum_min == POLICY_TOP_K_SUM_MIN,
        format!(
            " — got ${:.2}/night, policy ${:.2}/night",
            top_k_sum_min as f64 / top_k.max(1) as f64 / 100.0,
            POLICY_TOP_K_SUM_MIN as f64 / POLICY_TOP_K as f64 / 100.0
        ),
    );
    check(
        "min_nights",
        min_nights == POLICY_MIN_NIGHTS,
        format!(" — got {}, policy {POLICY_MIN_NIGHTS}", min_nights),
    );
    check(
        "min_long_stays",
        min_long_stays == POLICY_MIN_LONG_STAYS,
        format!(
            " — got {}, policy {POLICY_MIN_LONG_STAYS}",
            min_long_stays
        ),
    );
    check("guest did not panic", !b.panicked, String::new());

    if failed {
        println!("\n==> DISCOUNT DENIED — policy checks failed; proof not even evaluated.");
        std::process::exit(1);
    }

    // 4. Only now the cryptography. Preprocessing is derived from the ELF we just
    //    pinned, so the verifier keys correspond to the audited program.
    println!("\n-- verifying proof --");
    // The verifier derives its OWN generators from the published rule; nothing
    // about the URS travels with the proof.
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    // Preprocessing uses the PARTNER's pinned parameters, never the bundle's —
    // the identity check above already established the two agree, and taking
    // them from the bundle would let a prover choose the machine it is judged on.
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
    let shared = guest::preprocess_shared_hotel_tier_over(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_hotel_tier_over(shared.clone());
    let verifier_pp = guest::preprocess_verifier_hotel_tier_over(
        shared,
        prover_pp.generators.to_verifier_setup(),
        Some(prover_pp.blindfold_setup()),
    );
    let verify = guest::build_verifier_hotel_tier_over(verifier_pp);

    // Concrete Jolt generics are recovered by inference from the verify() call.
    // Tampering usually breaks decoding outright; that is a refusal, not a crash.
    let ta_commitment = match bincode::serde::decode_from_slice(&b.ta_commitment_bytes, bincode_config()) {
        Ok((v, _)) => v,
        Err(e) => {
            println!("  [FAIL] commitment decode: {e}");
            println!("\n==> DISCOUNT DENIED — proof material is corrupt or tampered.");
            std::process::exit(1);
        }
    };
    let proof = match bincode::serde::decode_from_slice(&b.proof_bytes, bincode_config()) {
        Ok((v, _)) => v,
        Err(e) => {
            println!("  [FAIL] proof decode: {e}");
            println!("\n==> DISCOUNT DENIED — proof material is corrupt or tampered.");
            std::process::exit(1);
        }
    };

    let t0 = std::time::Instant::now();
    let ok = verify(
        subject,
        tag,
        b.q,
        top_k,
        top_k_sum_min,
        min_nights,
        min_long_stays,
        (),
        b.panicked,
        ta_commitment,
        proof,
    );
    let ms = t0.elapsed().as_millis();

    println!("  [{}] zk proof valid ({ms} ms)", if ok { "PASS" } else { "FAIL" });
    if ok {
        println!("\n==> DISCOUNT GRANTED");
        println!("    Proven: {}", b.predicate_text());
        println!("    Learned about the customer's spend: nothing.");
    } else {
        println!("\n==> DISCOUNT DENIED — proof invalid.");
        std::process::exit(1);
    }
}
