//! `rep-audit` — batch re-verification of the whole proof-bundle corpus.
//!
//! Off the grant path by design (least privilege: it holds NO grant credentials,
//! only read access to the store + the verdict log). Every AUDIT_INTERVAL_SECS it
//! lists the store index, verifies every bundle it has not seen, and appends a
//! verdict line. Re-running is idempotent (seen bundles are skipped); set
//! AUDIT_REVERIFY=1 to re-check everything (e.g. after a guest ELF change).
//! This is the same verify core JMPR/Dunia get for their own independent check.

use rep_verify_svc::*;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).init();
    let cfg: &'static Config = Box::leak(Box::new(Config::from_env()?));
    let store = Store::new(&cfg.store_url, &cfg.store_token);
    let interval = std::env::var("AUDIT_INTERVAL_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(300u64);
    let once = std::env::var("AUDIT_ONCE").is_ok();
    let reverify = std::env::var("AUDIT_REVERIFY").is_ok();
    tracing::info!("rep-audit: store={} log={} interval={}s", cfg.store_url, cfg.log_path.display(), interval);

    loop {
        let mut log = VerdictLog::open(&cfg.log_path)?;
        match store.index().await {
            Err(e) => tracing::warn!("index: {e}"),
            Ok(idx) => {
                let todo: Vec<_> = idx.into_iter().filter(|e| reverify || !log.already_verified(&e.bundle_id)).collect();
                tracing::info!("audit pass: {} bundle(s) to verify", todo.len());
                let (mut g, mut d) = (0, 0);
                for e in todo {
                    let bytes = match store.fetch(&e.bundle_id).await { Ok(b) => b, Err(err) => { tracing::warn!("fetch {}: {err}", e.bundle_id); continue } };
                    // audit reports replay against the SAME registry the grant path uses
                    let v = match tokio::task::spawn_blocking({
                        let bytes = bytes.clone();
                        let spent = log.spent();
                        move || verify_jmpr_elite_v2(&bytes, &cfg.elf, &cfg.policy, &cfg.trusted, Config::now_day(), |u| !spent.contains(u))
                    }).await? {
                        Ok(v) => v,
                        Err(err) => { tracing::warn!("verify {}: {err}", e.bundle_id); continue }
                    };
                    if v.granted { g += 1 } else { d += 1 }
                    tracing::info!("{} → {} {}", &e.bundle_id[..12], if v.granted { "GRANTED" } else { "DENIED" }, v.reason.clone().unwrap_or_default());
                    log.append(&record("audit", &e.bundle_id, &v))?;
                }
                tracing::info!("audit pass done: {g} granted, {d} denied");
            }
        }
        if once { break }
        tokio::time::sleep(std::time::Duration::from_secs(interval)).await;
    }
    Ok(())
}

