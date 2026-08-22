//! PARTNER-SIDE verifier for `jmpr-elite/v2` — the notary-anchored gate.
//!
//! Run:  BUNDLE_IN=<bundle> TRUSTED_NOTARY=<x‖y hex> [REPLAY_DB=<path>] \
//!         cargo run --release -p jmpr-elite-tlsn-real --bin partner-verify-v2
//!
//! What changed from v1: the partner no longer trusts a REP signing key. It pins
//! the NOTARY's key, the guest ELF, and — per source — the exact bytes of the
//! `rep.host` extension it expects, with its length. REP is not a party this
//! verifier has to believe about the data.
//!
//! Order, as before: every policy check runs before any cryptography, and a
//! failed check means verify() is never called:
//!
//!   1. PIN the guest ELF + memory config
//!   2. PIN the notary key — against TRUSTED_NOTARY and the envelope snapshot
//!   3. PIN the thresholds; the window must be ≤400 days AND end no later than
//!      now (the prover chooses the bounds; a window ending in 2031 admits every stay)
//!   4. PIN the expected host bytes + length per source
//!   5. PIN partner_id — a proof for another partner has a different output
//!   6. guest did not panic; stays ≤ N_MAX
//!   7. both attestation Uids unseen — the replay registry lives HERE now
//!   8. THEN verify

use rep_bundle::{bincode_config, sha256, AttestedSource, ProgramDescriptor, ProofBundle, PublicInputs};
use std::collections::HashSet;
use std::io::{Read, Write};

const POLICY_MIN_TOTAL_CENTS: u64 = 2_000_000;
const POLICY_NIGHTLY_BAR_CENTS: u64 = 15_000;
const POLICY_MIN_NIGHTS: u64 = 15;
const POLICY_PARTNER_ID: [u8; 32] = [0x4au8; 32];
const POLICY_MAX_WINDOW_DAYS: u64 = 400;
const POLICY_N_MAX: u64 = guest::N_MAX as u64;
/// bcs(Extension{ id: "rep.host", value: host }) — what the partner expects,
/// byte for byte, for each source. Pinned here; never taken from the bundle.
fn expected_ext(host: &str) -> ([u8; 32], u64) {
    let mut b = vec![8u8]; b.extend_from_slice(b"rep.host");
    b.push(host.len() as u8); b.extend_from_slice(host.as_bytes());
    let mut o = [0u8; 32]; o[..b.len()].copy_from_slice(&b);
    (o, b.len() as u64)
}

fn audited_program(elf_sha256: [u8; 32]) -> ProgramDescriptor {
    ProgramDescriptor {
        elf_sha256, max_input_size: 4096, max_trusted_advice_size: 4096, max_untrusted_advice_size: 0,
        max_output_size: 4096, stack_size: 65536, heap_size: 262144, max_trace_length: 1048576,
        toolchain: "rust-1.95".into(), predicate: "jmpr-elite/v2".into(),
    }
}

fn be_to_limbs(b: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 { let mut l = [0u8; 8]; l.copy_from_slice(&b[i * 8..i * 8 + 8]); out[3 - i] = u64::from_be_bytes(l); }
    out
}

/// Trusted notary keys, current and retired. A rotation ADDS, never replaces.
fn trusted_notaries() -> Vec<[u64; 8]> {
    std::env::var("TRUSTED_NOTARY").ok().map(|h| {
        let xy = hex::decode(h.trim()).expect("TRUSTED_NOTARY hex");
        assert_eq!(xy.len(), 64);
        let mut q = [0u64; 8];
        q[..4].copy_from_slice(&be_to_limbs(&xy[..32])); q[4..].copy_from_slice(&be_to_limbs(&xy[32..]));
        vec![q]
    }).unwrap_or_default()
}

/// Replay registry on attestation Uid: append-only file, survives restart.
struct Replay { seen: HashSet<[u8; 16]>, file: Option<std::fs::File> }
impl Replay {
    fn open() -> Self {
        let Some(p) = std::env::var("REPLAY_DB").ok() else { return Self { seen: HashSet::new(), file: None } };
        let mut seen = HashSet::new();
        if let Ok(mut f) = std::fs::File::open(&p) {
            let mut buf = Vec::new(); f.read_to_end(&mut buf).ok();
            for c in buf.chunks_exact(16) { let mut k = [0u8; 16]; k.copy_from_slice(c); seen.insert(k); }
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&p).ok();
        Self { seen, file }
    }
    fn fresh(&self, uid: &[u8; 16]) -> bool { !self.seen.contains(uid) }
    fn record(&mut self, uid: [u8; 16]) {
        if self.seen.insert(uid) { if let Some(f) = &mut self.file { f.write_all(&uid).ok(); f.sync_data().ok(); } }
    }
}

fn to_arrays(src: &AttestedSource) -> ([[u8; 32]; guest::TC_ROWS], [[u8; 32]; guest::DEPTH], [u8; guest::DEPTH], [[u8; 32]; guest::DEPTH], [u8; guest::DEPTH]) {
    let mut tc = [[0u8; 32]; guest::TC_ROWS]; for (i, r) in src.tc_bcs_rows.iter().take(guest::TC_ROWS).enumerate() { tc[i] = *r; }
    let mut tp = [[0u8; 32]; guest::DEPTH]; for (i, r) in src.tc_path.iter().take(guest::DEPTH).enumerate() { tp[i] = *r; }
    let mut td = [0u8; guest::DEPTH]; for (i, d) in src.tc_dirs.iter().take(guest::DEPTH).enumerate() { td[i] = *d; }
    let mut ep = [[0u8; 32]; guest::DEPTH]; for (i, r) in src.ext_path.iter().take(guest::DEPTH).enumerate() { ep[i] = *r; }
    let mut ed = [0u8; guest::DEPTH]; for (i, d) in src.ext_dirs.iter().take(guest::DEPTH).enumerate() { ed[i] = *d; }
    (tc, tp, td, ep, ed)
}

fn main() {
    let bundle_path = std::env::var("BUNDLE_IN").unwrap_or_else(|_| "/tmp/rep-jmpr-v2-bundle.bin".into());
    let elf_path = "/tmp/jolt-guest-targets/jmpr-elite-tlsn-real-guest-jmpr_elite_tlsn_real/riscv64imac-unknown-none-elf/release/jmpr-elite-tlsn-real-guest";
    let now_day = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() / 86_400;

    let raw = std::fs::read(&bundle_path).expect("read bundle");
    let b = match ProofBundle::decode(&raw) {
        Ok(b) => b,
        Err(e) => { println!("  [FAIL] bundle decode: {e}\n\n==> ELITE DENIED — not a bundle this verifier understands."); std::process::exit(2); }
    };
    let PublicInputs::JmprEliteV2 { subject_pairwise, partner_id, a, b: bb, notary_q, window_start_day, window_end_day, min_total_cents, nightly_bar_cents, min_nights } = b.inputs.clone() else {
        println!("  [FAIL] predicate: bundle carries {:?}, this verifier checks jmpr-elite/v2\n\n==> ELITE DENIED — wrong predicate.", b.program.predicate); std::process::exit(2);
    };

    println!("bundle      : {bundle_path} ({} bytes)", raw.len());
    println!("  program_id : {}", hex::encode(b.program.program_id()));
    println!("  predicate  : {}", b.predicate_text());
    println!("  subject_pw : {}…   uid_a {}… uid_b {}…", &hex::encode(subject_pairwise)[..16], &hex::encode(a.uid)[..8], &hex::encode(bb.uid)[..8]);

    let elf = std::fs::read(elf_path).expect("guest ELF — build the host once first");
    let expected = audited_program(sha256(&elf));
    let mut failed = false;
    let mut check = |name: &str, ok: bool, detail: String| { println!("  [{}] {name}{}", if ok { "PASS" } else { "FAIL" }, detail); if !ok { failed = true; } };

    println!("\n-- policy checks (before any cryptography) --");
    let drift = expected.diff(&b.program);
    check("program identity (ELF + memory config)", b.program.program_id() == expected.program_id(), if drift.is_empty() { String::new() } else { format!(" — drift: {}", drift.join("; ")) });

    let trusted = trusted_notaries();
    check("NOTARY key in the partner's trusted set (TRUSTED_NOTARY)", trusted.contains(&notary_q), if trusted.is_empty() { " — TRUSTED_NOTARY not set: nothing is trusted".into() } else { String::new() });
    check("bundle q equals inputs.notary_q", b.q == notary_q, String::new());
    let mut snap = [0u64; 8]; snap[..4].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_x)); snap[4..].copy_from_slice(&be_to_limbs(&b.envelope.signer_pubkey_y));
    check("envelope key snapshot equals notary_q", snap == notary_q, String::new());

    check("min_total", min_total_cents == POLICY_MIN_TOTAL_CENTS, format!(" — got ${:.0}", min_total_cents as f64 / 100.0));
    check("nightly_bar", nightly_bar_cents == POLICY_NIGHTLY_BAR_CENTS, format!(" — got ${:.0}", nightly_bar_cents as f64 / 100.0));
    check("min_nights", min_nights == POLICY_MIN_NIGHTS, format!(" — got {min_nights}"));
    check("window ≤ 400 days", window_end_day > window_start_day && window_end_day - window_start_day <= POLICY_MAX_WINDOW_DAYS, format!(" — {} days", window_end_day.saturating_sub(window_start_day)));
    check("window ends no later than today", window_end_day <= now_day + 1, format!(" — ends day {window_end_day}, today {now_day}"));

    let (exp_a, len_a) = expected_ext("www.booking.com");
    let (exp_b, len_b) = expected_ext("www.airbnb.com");
    check("source A host is www.booking.com (bytes + length pinned)", a.ext_bcs == exp_a && a.ext_len == len_a, String::new());
    check("source B host is www.airbnb.com (bytes + length pinned)", bb.ext_bcs == exp_b && bb.ext_len == len_b, String::new());
    check("stays within N_MAX", (1..=POLICY_N_MAX).contains(&a.stays) && (1..=POLICY_N_MAX).contains(&bb.stays), format!(" — {} + {}", a.stays, bb.stays));

    check("partner_id is this partner", partner_id == POLICY_PARTNER_ID, format!(" — got {}…", &hex::encode(partner_id)[..8]));
    check("guest did not panic", !b.panicked, String::new());

    let mut replay = Replay::open();
    check("attestation A not seen before (Uid)", replay.fresh(&a.uid), if replay.file.is_none() { " — REPLAY_DB not set: not persisted".into() } else { String::new() });
    check("attestation B not seen before (Uid)", replay.fresh(&bb.uid) && a.uid != bb.uid, String::new());

    if failed { println!("\n==> ELITE DENIED — a policy check failed; the proof was not evaluated."); std::process::exit(1); }

    println!("\n-- cryptographic verification --");
    rep_bundle::urs::ensure_cached(rep_bundle::urs::DEFAULT_MAX_LOG_N);
    let mem = jolt_sdk::MemoryConfig { heap_size: expected.heap_size, stack_size: expected.stack_size, max_input_size: expected.max_input_size, max_output_size: expected.max_output_size, max_trusted_advice_size: expected.max_trusted_advice_size, max_untrusted_advice_size: expected.max_untrusted_advice_size, ..Default::default() };
    let mut program = jolt_sdk::guest::program::Program::new(&elf, &mem);
    let shared = guest::preprocess_shared_jmpr_elite_tlsn_real(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_tlsn_real(shared.clone());
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_tlsn_real(shared, prover_pp.generators.to_verifier_setup(), Some(prover_pp.blindfold_setup()));
    let verify = guest::build_verifier_jmpr_elite_tlsn_real(verifier_pp);

    let ta_commitment = match bincode::serde::decode_from_slice(&b.ta_commitment_bytes, bincode_config()) { Ok((v, _)) => v, Err(e) => { println!("  [FAIL] commitment decode: {e}\n\n==> ELITE DENIED — proof material corrupt."); std::process::exit(1); } };
    let proof = match bincode::serde::decode_from_slice(&b.proof_bytes, bincode_config()) { Ok((v, _)) => v, Err(e) => { println!("  [FAIL] proof decode: {e}\n\n==> ELITE DENIED — proof material corrupt."); std::process::exit(1); } };

    // domain separators are protocol constants — computed here, never taken from the bundle
    let dom = |name: &str| -> [u8; 16] { let h: [u8; 32] = blake3::hash(name.as_bytes()).into(); let mut o = [0u8; 16]; o.copy_from_slice(&h[..16]); o };
    let dom_tc = dom("tlsn_core::transcript::TranscriptCommitment");
    let dom_ext = dom("Extension");
    let (tca, tpa, tda, epa, eda) = to_arrays(&a);
    let (tcb, tpb, tdb, epb, edb) = to_arrays(&bb);

    let t0 = std::time::Instant::now();
    // POLICY values and EXPECTED host bytes, never the bundle's — the pins above
    // established equality, and passing ours means a tampered bundle cannot win.
    let ok = verify(
        a.header_rows, tca, tpa, tda, a.ext_bcs, a.ext_len, epa, eda, a.stays,
        bb.header_rows, tcb, tpb, tdb, bb.ext_bcs, bb.ext_len, epb, edb, bb.stays,
        notary_q, dom_tc, dom_ext, exp_a, exp_b, len_a, len_b, POLICY_PARTNER_ID,
        window_start_day, window_end_day, POLICY_MIN_TOTAL_CENTS, POLICY_NIGHTLY_BAR_CENTS, POLICY_MIN_NIGHTS,
        subject_pairwise, b.panicked, ta_commitment, proof,
    );
    let ms = t0.elapsed().as_millis();
    println!("  [{}] zk proof valid ({ms} ms)", if ok { "PASS" } else { "FAIL" });
    if ok {
        replay.record(a.uid); replay.record(bb.uid);
        println!("\n==> ELITE GRANTED");
        println!("    Proven: {}", b.predicate_text());
        println!("    Grant key (dedupe/revoke): {}", hex::encode(subject_pairwise));
        println!("    Trusted for this verdict: the notary's key, the guest ELF. Not REP.");
        println!("    Learned about the member's spend: nothing.");
    } else {
        println!("\n==> ELITE DENIED — proof invalid."); std::process::exit(1);
    }
}
