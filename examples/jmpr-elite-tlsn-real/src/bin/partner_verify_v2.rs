//! PARTNER-SIDE verifier CLI for `jmpr-elite/v2` — the notary-anchored gate.
//!
//! A thin wrapper over the reusable `verify_jmpr_elite_v2()` SDK function. All
//! the trust logic lives in the library (`src/lib.rs`); this binary only wires
//! config, the replay registry, and output format, so a partner can either link
//! the library or run this static binary out-of-process.
//!
//! Run (human):
//!   BUNDLE_IN=<bundle> TRUSTED_NOTARY=<x‖y hex> [REPLAY_DB=<path>] [ELF_PATH=<path>] \
//!     cargo run --release -p jmpr-elite-tlsn-real --bin partner-verify-v2
//!
//! Run (machine, for a non-Rust service such as JMPR's MCP/JSON-RPC server):
//!   … partner-verify-v2 --json
//! prints a single JSON object (the Verdict) to stdout. Exit codes:
//!   0 = ELITE GRANTED, 1 = ELITE DENIED, 2 = malformed input / wrong predicate.

use jmpr_elite_tlsn_real::{notary_from_hex, verify_jmpr_elite_v2, Policy};
use std::io::{Read, Write};

/// Default location of the audited guest ELF (in-tree build). Override with
/// ELF_PATH; a partner runs against the exact ELF REP shipped and pins its
/// program_id (printed in the verdict) to the value REP published.
const DEFAULT_ELF: &str = "/tmp/jolt-guest-targets/jmpr-elite-tlsn-real-guest-jmpr_elite_tlsn_real/riscv64imac-unknown-none-elf/release/jmpr-elite-tlsn-real-guest";

/// Replay registry on attestation Uid: append-only file, survives restart.
struct Replay { seen: std::collections::HashSet<[u8; 16]>, file: Option<std::fs::File> }
impl Replay {
    fn open() -> Self {
        let Some(p) = std::env::var("REPLAY_DB").ok() else { return Self { seen: Default::default(), file: None } };
        let mut seen = std::collections::HashSet::new();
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

fn main() {
    let json = std::env::args().any(|a| a == "--json") || std::env::var("JSON").ok().as_deref() == Some("1");
    let bundle_path = std::env::var("BUNDLE_IN").unwrap_or_else(|_| "/tmp/rep-jmpr-v2-bundle.bin".into());
    let elf_path = std::env::var("ELF_PATH").unwrap_or_else(|_| DEFAULT_ELF.into());
    let now_day = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() / 86_400;

    let fail = |msg: String, code: i32| -> ! {
        if json { println!("{}", serde_json::json!({"granted": false, "error": msg})); }
        else { println!("  [FAIL] {msg}\n\n==> ELITE DENIED — {msg}."); }
        std::process::exit(code);
    };

    let bundle = match std::fs::read(&bundle_path) { Ok(b) => b, Err(e) => fail(format!("read bundle: {e}"), 2) };
    let elf = match std::fs::read(&elf_path) { Ok(e) => e, Err(e) => fail(format!("read guest ELF ({elf_path}): {e}"), 2) };

    // Trusted notary registry: current + retired keys. A rotation ADDS, never
    // replaces. Comma-separated x‖y hex in TRUSTED_NOTARY.
    let trusted: Vec<[u64; 8]> = std::env::var("TRUSTED_NOTARY").ok()
        .map(|s| s.split(',').filter_map(notary_from_hex).collect())
        .unwrap_or_default();

    let policy = Policy::jmpr_elite_v2();
    let mut replay = Replay::open();

    let verdict = match verify_jmpr_elite_v2(&bundle, &elf, &policy, &trusted, now_day, |uid| replay.fresh(uid)) {
        Ok(v) => v,
        Err(e) => fail(e, 2),
    };

    if verdict.granted {
        // record only after a granted verdict, exactly the previous behaviour
        let u = uids_from(&bundle);
        replay.record(u.0); replay.record(u.1);
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&verdict).unwrap());
    } else {
        print_human(&verdict, &bundle_path, bundle.len());
    }
    std::process::exit(if verdict.granted { 0 } else { 1 });
}

/// Re-decode the two Uids from the bundle for the replay write. Kept tiny so the
/// verifier library stays free of replay side effects.
fn uids_from(bundle: &[u8]) -> ([u8; 16], [u8; 16]) {
    use rep_bundle::{ProofBundle, PublicInputs};
    let b = ProofBundle::decode(bundle).expect("already decoded once");
    let PublicInputs::JmprEliteV2 { a, b: bb, .. } = b.inputs else { unreachable!() };
    (a.uid, bb.uid)
}

fn print_human(v: &jmpr_elite_tlsn_real::Verdict, bundle_path: &str, len: usize) {
    println!("bundle      : {bundle_path} ({len} bytes)");
    println!("  program_id : {}", v.program_id);
    println!("  predicate  : {}", v.predicate);
    println!("  uid_a {}… uid_b {}…", &v.uid_a[..8.min(v.uid_a.len())], &v.uid_b[..8.min(v.uid_b.len())]);
    println!("\n-- policy checks (before any cryptography) --");
    for c in &v.checks {
        if c.name == "zk proof valid" { println!("\n-- cryptographic verification --"); }
        println!("  [{}] {}{}", if c.pass { "PASS" } else { "FAIL" }, c.name, if c.detail.is_empty() { String::new() } else { format!(" — {}", c.detail) });
    }
    if v.granted {
        println!("\n==> ELITE GRANTED");
        println!("    Proven: {}", v.predicate);
        println!("    Grant key (dedupe/revoke): {}", v.grant_key.as_deref().unwrap_or(""));
        println!("    Trusted for this verdict: the notary's key, the guest ELF. Not REP.");
        println!("    Learned about the member's spend: nothing.");
    } else if v.crypto_verified.is_none() {
        println!("\n==> ELITE DENIED — a policy check failed ({}); the proof was not evaluated.", v.reason.as_deref().unwrap_or("policy"));
    } else {
        println!("\n==> ELITE DENIED — proof invalid.");
    }
}
