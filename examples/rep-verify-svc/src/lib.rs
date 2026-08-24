//! Shared plumbing for the two verify services. The verify itself is the
//! `jmpr-elite-tlsn-real` core (`verify_jmpr_elite_v2`); this crate only adds
//! (1) a client for the `rep-bundles` blob store, (2) an append-only JSONL
//! verdict log that doubles as the replay registry, and (3) config from env.
//!
//! Trust model is unchanged: the notary key and the audited ELF are pinned via
//! env (TRUSTED_NOTARY, ELF_PATH); REP is not a party the verdict believes.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;

pub use verify_core::{notary_from_hex, verify_jmpr_elite_v2, Policy, Verdict};

/// Everything both services need, read once from the environment.
pub struct Config {
    pub elf: Vec<u8>,
    pub trusted: Vec<[u64; 8]>,
    pub policy: Policy,
    pub store_url: String,
    pub store_token: String,
    pub log_path: PathBuf,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let elf_path = std::env::var("ELF_PATH").context("ELF_PATH")?;
        let elf = std::fs::read(&elf_path).with_context(|| format!("read guest ELF {elf_path}"))?;
        let trusted: Vec<[u64; 8]> = std::env::var("TRUSTED_NOTARY").context("TRUSTED_NOTARY")?
            .split(',').filter_map(notary_from_hex).collect();
        if trusted.is_empty() { return Err(anyhow!("TRUSTED_NOTARY holds no valid x‖y hex key")); }
        Ok(Config {
            elf, trusted,
            policy: Policy::jmpr_elite_v2(),
            store_url: std::env::var("BUNDLE_STORE_URL").unwrap_or_else(|_| "https://rep-bundles.fly.dev".into()),
            store_token: std::env::var("BUNDLE_TOKEN").context("BUNDLE_TOKEN")?,
            log_path: std::env::var("VERDICT_LOG").unwrap_or_else(|_| "./data/verdicts.jsonl".into()).into(),
        })
    }
    pub fn now_day() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) / 86_400
    }
}

/// Client for the rep-bundles blob store (Bearer-authed).
pub struct Store { http: reqwest::Client, base: String, token: String }

#[derive(Deserialize, Debug, Clone)]
pub struct IndexEntry { pub bundle_id: String, pub size: u64, pub received_at: u64 }

impl Store {
    pub fn new(base: &str, token: &str) -> Self {
        Self { http: reqwest::Client::new(), base: base.trim_end_matches('/').into(), token: token.into() }
    }
    pub async fn index(&self) -> Result<Vec<IndexEntry>> {
        #[derive(Deserialize)] struct Idx { bundles: Vec<IndexEntry> }
        let r = self.http.get(format!("{}/v2/bundles", self.base)).bearer_auth(&self.token).send().await?
            .error_for_status()?.json::<Idx>().await?;
        Ok(r.bundles)
    }
    pub async fn fetch(&self, id: &str) -> Result<Vec<u8>> {
        Ok(self.http.get(format!("{}/v2/bundles/{id}", self.base)).bearer_auth(&self.token).send().await?
            .error_for_status()?.bytes().await?.to_vec())
    }
    /// Store a bundle we received directly (grant path) so the audit corpus is complete.
    pub async fn put(&self, bytes: &[u8]) -> Result<String> {
        #[derive(Deserialize)] struct Stored { bundle_id: String }
        let r = self.http.post(format!("{}/v2/bundles", self.base)).bearer_auth(&self.token)
            .header("content-type", "application/octet-stream").body(bytes.to_vec()).send().await?
            .error_for_status()?.json::<Stored>().await?;
        Ok(r.bundle_id)
    }
}

/// One line per verified bundle. Append-only: the file is the audit trail AND
/// the replay registry (a Uid seen in any granted line is spent).
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerdictRecord {
    pub at: u64,
    pub source: String,          // "audit" | "grant"
    pub bundle_id: String,
    pub granted: bool,
    pub program_id: String,
    pub uid_a: String,
    pub uid_b: String,
    pub grant_key: Option<String>,
    pub reason: Option<String>,
    pub verify_ms: Option<u64>,
}

pub struct VerdictLog { path: PathBuf, seen_bundles: HashSet<String>, spent_uids: HashSet<[u8; 16]> }

impl VerdictLog {
    pub fn open(path: &PathBuf) -> Result<Self> {
        if let Some(d) = path.parent() { std::fs::create_dir_all(d).ok(); }
        let mut me = Self { path: path.clone(), seen_bundles: HashSet::new(), spent_uids: HashSet::new() };
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines() {
                if let Ok(r) = serde_json::from_str::<VerdictRecord>(line) {
                    me.seen_bundles.insert(r.bundle_id.clone());
                    if r.granted { for u in [&r.uid_a, &r.uid_b] { if let Some(k) = uid16(u) { me.spent_uids.insert(k); } } }
                }
            }
        }
        Ok(me)
    }
    pub fn already_verified(&self, bundle_id: &str) -> bool { self.seen_bundles.contains(bundle_id) }
    pub fn uid_fresh(&self, uid: &[u8; 16]) -> bool { !self.spent_uids.contains(uid) }
    /// Snapshot of spent Uids, to hand to `verify` as its replay registry.
    pub fn spent(&self) -> HashSet<[u8; 16]> { self.spent_uids.clone() }
    pub fn append(&mut self, r: &VerdictRecord) -> Result<()> {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(r)?)?; f.sync_data().ok();
        self.seen_bundles.insert(r.bundle_id.clone());
        if r.granted { for u in [&r.uid_a, &r.uid_b] { if let Some(k) = uid16(u) { self.spent_uids.insert(k); } } }
        Ok(())
    }
}

fn uid16(h: &str) -> Option<[u8; 16]> {
    let b = hex::decode(h).ok()?; if b.len() != 16 { return None; }
    let mut o = [0u8; 16]; o.copy_from_slice(&b); Some(o)
}

pub fn record(source: &str, bundle_id: &str, v: &Verdict) -> VerdictRecord {
    VerdictRecord {
        at: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: source.into(), bundle_id: bundle_id.into(), granted: v.granted, program_id: v.program_id.clone(),
        uid_a: v.uid_a.clone(), uid_b: v.uid_b.clone(), grant_key: v.grant_key.clone(),
        reason: v.reason.clone(), verify_ms: v.verify_ms,
    }
}

/// Run the (CPU-heavy, ~0.3 s) verify off the async runtime.
pub async fn verify_blocking(cfg: &'static Config, bytes: Vec<u8>, fresh: HashSet<[u8; 16]>) -> Result<Verdict> {
    tokio::task::spawn_blocking(move || {
        verify_jmpr_elite_v2(&bytes, &cfg.elf, &cfg.policy, &cfg.trusted, Config::now_day(), |u| !fresh.contains(u))
            .map_err(|e| anyhow!(e))
    }).await?
}
