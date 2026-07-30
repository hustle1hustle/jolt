//! Derive the deterministic Dory URS into the local cache.
//!
//! A partner runs this ONCE; stock `dory-pcs` then loads the result. Nothing is
//! patched and no file is transferred — the rule lives in `rep_bundle::urs` and
//! both sides arrive at identical generators independently.

fn main() {
    let sizes: Vec<usize> = std::env::var("URS_SIZES")
        .unwrap_or_else(|_| rep_bundle::urs::DEFAULT_MAX_LOG_N.to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    println!("domain: {}", String::from_utf8_lossy(rep_bundle::urs::DOMAIN));
    for n in sizes {
        rep_bundle::urs::force(n);
        println!("  dory_{n}.urs written");
    }
}
