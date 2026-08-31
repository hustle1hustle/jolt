//! `rep-grant` — the grant issuer, ON the grant path.
//!
//!   POST /grant   body = raw ProofBundle bytes
//!     → inline verify (~0.3 s, same core as audit)   → if not granted: 403 + verdict
//!     → store the bundle in rep-bundles (audit corpus)
//!     → call the partner grant                       → append grant log
//!     → 200 { granted, grant_key, bundle_id, partner: … }
//!
//! Verification is mandatory here: "produced by the REP app" proves nothing, the
//! phone is the user's. The verdict trusts the notary key + audited ELF only.
//!
//! The partner call sits behind `PartnerGrant`. JMPR's MCP currently exposes no
//! grant/discount tool (only booking), and the attribution method is "confirm
//! prior to build" per the Operating Agreement (cl. 11) — so the default adapter
//! is an explicit, logged NO-OP that still records the grant locally. Set
//! PARTNER_GRANT_URL (+ PARTNER_GRANT_TOKEN) once the method is agreed and the
//! HTTP adapter posts { grant_key, bundle_id, program_id } there.

use axum::{body::Bytes, extract::State, http::{header, HeaderMap, StatusCode}, response::{IntoResponse, Json}, routing::{get, post}, Router};
use rep_verify_svc::*;
use serde_json::json;
use std::sync::Arc;
use tokio::sync::Mutex;

struct App { cfg: &'static Config, store: Store, log: Mutex<VerdictLog>, partner: PartnerGrant, api_token: Option<String> }

enum PartnerGrant { Noop, Http { url: String, token: Option<String>, http: reqwest::Client } }

impl PartnerGrant {
    fn from_env() -> Self {
        match std::env::var("PARTNER_GRANT_URL") {
            Ok(url) if !url.is_empty() => PartnerGrant::Http { url, token: std::env::var("PARTNER_GRANT_TOKEN").ok(), http: reqwest::Client::new() },
            _ => PartnerGrant::Noop,
        }
    }
    async fn grant(&self, grant_key: &str, bundle_id: &str, program_id: &str) -> anyhow::Result<serde_json::Value> {
        match self {
            PartnerGrant::Noop => {
                tracing::warn!("partner grant NO-OP (PARTNER_GRANT_URL unset): grant_key={grant_key} recorded locally only");
                Ok(json!({"mode": "noop", "note": "partner grant method not yet agreed; recorded locally"}))
            }
            PartnerGrant::Http { url, token, http } => {
                let mut req = http.post(url).json(&json!({"grant_key": grant_key, "bundle_id": bundle_id, "program_id": program_id}));
                if let Some(t) = token { req = req.bearer_auth(t); }
                let r = req.send().await?.error_for_status()?;
                Ok(json!({"mode": "http", "status": r.status().as_u16(), "body": r.json::<serde_json::Value>().await.unwrap_or(json!(null))}))
            }
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).init();
    let cfg: &'static Config = Box::leak(Box::new(Config::from_env()?));
    let app = Arc::new(App {
        cfg, store: Store::new(&cfg.store_url, &cfg.store_token),
        log: Mutex::new(VerdictLog::open(&cfg.log_path)?),
        partner: PartnerGrant::from_env(),
        api_token: std::env::var("GRANT_API_TOKEN").ok().filter(|t| !t.is_empty()),
    });
    if app.api_token.is_none() { tracing::warn!("GRANT_API_TOKEN unset — /grant refuses all requests (fail-closed)"); }
    let router = Router::new().route("/health", get(|| async { "ok" })).route("/grant", post(grant)).with_state(app);
    let port: u16 = std::env::var("PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8080);
    let host = if std::env::var("PORT").is_ok() { "0.0.0.0" } else { "127.0.0.1" };
    let addr: std::net::SocketAddr = format!("{host}:{port}").parse()?;
    tracing::info!("rep-grant listening on {addr}");
    axum::serve(tokio::net::TcpListener::bind(addr).await?, router).await?;
    Ok(())
}

async fn grant(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> impl IntoResponse {
    // caller auth (the REP app / MCP surface), fail-closed
    let ok = app.api_token.as_deref().map(|want| headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer ")).map(|got| got == want).unwrap_or(false)).unwrap_or(false);
    if !ok { return (StatusCode::UNAUTHORIZED, Json(json!({"error": "missing or invalid Bearer token"}))); }
    if body.is_empty() || body.len() > 512 * 1024 { return (StatusCode::BAD_REQUEST, Json(json!({"error": "bundle must be 1..512 KiB"}))); }

    // 1. inline verify — replay freshness comes from the verdict log
    let spent = app.log.lock().await.spent();
    let verdict = match verify_blocking(app.cfg, body.to_vec(), spent).await {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))),
    };
    // 2. store regardless of outcome — denied bundles are audit evidence too
    let bundle_id = match app.store.put(&body).await { Ok(id) => id, Err(e) => { tracing::warn!("store put: {e}"); hex::encode(rep_bundle::sha256(&body)) } };
    let mut log = app.log.lock().await;
    // replay gate against the log (second line of defence to the in-verify check)
    let uids_ok = [&verdict.uid_a, &verdict.uid_b].iter().all(|u| hex::decode(u).ok().and_then(|b| <[u8;16]>::try_from(b).ok()).map(|k| log.uid_fresh(&k)).unwrap_or(false));
    if !verdict.granted || !uids_ok {
        let _ = log.append(&record("grant", &bundle_id, &verdict));
        let reason = if !uids_ok { "attestation already redeemed".to_string() } else { verdict.reason.clone().unwrap_or_default() };
        return (StatusCode::FORBIDDEN, Json(json!({"granted": false, "reason": reason, "bundle_id": bundle_id, "verdict": verdict})));
    }
    // 3. partner grant, then log (log only after the partner call so a failed call is retryable)
    let gk = verdict.grant_key.clone().unwrap_or_default();
    let partner = match app.partner.grant(&gk, &bundle_id, &verdict.program_id).await {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"granted": false, "reason": format!("partner grant failed: {e}"), "bundle_id": bundle_id}))),
    };
    let _ = log.append(&record("grant", &bundle_id, &verdict));
    // `predicate` rides along on SUCCESS too, not only on a denial: the caller has
    // to be able to say WHAT was granted (which cohort's thresholds, which window),
    // and the verifier's own wording is the only trustworthy source for it.
    (StatusCode::OK, Json(json!({"granted": true, "grant_key": gk, "bundle_id": bundle_id, "program_id": verdict.program_id, "predicate": verdict.predicate, "partner": partner, "verify_ms": verdict.verify_ms})))
}
