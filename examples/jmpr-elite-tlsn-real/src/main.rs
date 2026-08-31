//! Host: feed two REAL tlsn attestations (emitted by the tlsn crates themselves)
//! to the v3 guest. This host signs nothing and builds no tree — every byte the
//! guest checks came out of `tlsn-attestation` at rev a49dd637, over a
//! real-shaped provider body (rep/REP_JMPR_REAL_LAYOUT_SPEC.md).
//!
//!   ATT_A=att_booking_v3.json ATT_B=att_airbnb_v3.json cargo run --release -p jmpr-elite-tlsn-real
//!   FX='[["USD",1000000],["EUR",1080000]]'  policy FX table (default: USD only)
use std::time::Instant;
use jolt_sdk::{ProofCommitmentScheme, TrustedAdvice, F, PCS};
use rep_bundle::{bincode_config, sha256 as bsha, Envelope, ProgramDescriptor, ProofBundle, PublicInputs, BUNDLE_VERSION};
use jmpr_elite_tlsn_real::att::{be_to_limbs, fx_table, load, to_source, Att};
use guest::{DataRows, ranges_per_stay, tc_len};

fn main() {
    tracing_subscriber::fmt::init();
    let a = load(&std::env::var("ATT_A").expect("ATT_A"));
    let b = load(&std::env::var("ATT_B").expect("ATT_B"));
    assert_eq!(a.q, b.q, "both attestations must be from the same notary");
    assert_eq!(a.dom_tc, b.dom_tc); assert_eq!(a.dom_ext, b.dom_ext);
    // TAMPER=host: tell the guest to expect airbnb where the attestation says booking
    let tamper = std::env::var("TAMPER").unwrap_or_default();
    let expected_a = if tamper == "host" || tamper == "extlen" { b.ext_bcs } else { a.ext_bcs };
    let ext_len_a = if tamper == "extlen" { 0u64 } else { a.ext_len };
    let expected_b = b.ext_bcs;
    let (expected_len_a, expected_len_b) = (if tamper == "host" || tamper == "extlen" { b.ext_len } else { a.ext_len }, b.ext_len);
    let mut bytes_a = a.bytes;
    if tamper == "byte" { bytes_a[0][0][0] = b'9'; }
    // TAMPER=profile: claim the Airbnb profile for Booking bytes (host pin still says booking)
    let profile_a = if tamper == "profile" { 3 - a.profile } else { a.profile };
    // TAMPER=ry: advise -R_b (same x, negated y: still on-curve, x == r).
    let stays_a = if tamper == "stays" { a.stays - 1 } else { a.stays };
    let mut ry_b = b.ry;
    if tamper == "ry" {
        let p = hex::decode("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f").unwrap();
        let pl = be_to_limbs(&p);
        let mut borrow = 0u128; let mut out = [0u64; 4];
        for i in 0..4 { let d = (pl[i] as u128).wrapping_sub(ry_b[i] as u128).wrapping_sub(borrow); out[i] = d as u64; borrow = (d >> 127) & 1; }
        ry_b = out;
    }
    let holder_secret = [9u8; 32];
    let subject_root: [u8; 32] = { use sha2::Digest; let mut h = sha2::Sha256::new(); h.update([1u8]); h.update(holder_secret); h.finalize().into() };
    let partner_id = [0x4au8; 32];
    let (ws, we) = (std::env::var("WINDOW_START").ok().and_then(|s| s.parse().ok()).unwrap_or(20_089u64),
                    std::env::var("WINDOW_END").ok().and_then(|s| s.parse().ok()).unwrap_or(20_454u64));
    // Policy: contract by default (cl. 3.1(a) ii+iii), overridable for a pilot cohort.
    // Public inputs, so a different policy keeps the same program_id.
    let envu = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (min_total, premium_min) = (envu("MIN_TOTAL_CENTS", 1_500_000), envu("PREMIUM_MIN_CENTS", 200_000));
    let (fx_codes, fx_micro) = fx_table();
    println!("input: 2 REAL tlsn a49dd637 attestations ({} p{} / {} p{}), records {} + {}, bcs {} + {} B, window [{ws}, {we})",
        a.host, a.profile, b.host, b.profile, a.stays, b.stays, tc_len(ranges_per_stay(a.profile) * a.stays as usize), tc_len(ranges_per_stay(b.profile) * b.stays as usize));

    if let Ok(ip) = std::env::var("INPUTS_OUT") {
        use guest::inputs::{Src, V3Inputs};
        let mk = |att: &Att, ry: [u64; 4], bytes: DataRows, profile: u64| Src {
            hdr: att.hdr, r: att.r, s: att.s, ry,
            tc_bcs: att.tc_bcs, tc_path: att.tc_path, tc_dirs: att.tc_dirs,
            ext_bcs: att.ext_bcs, ext_len: att.ext_len, ext_path: att.ext_path, ext_dirs: att.ext_dirs,
            stays: att.stays, profile, bytes, blinder: att.blinder,
        };
        let v = V3Inputs {
            a: mk(&a, a.ry, bytes_a, profile_a), b: mk(&b, b.ry, b.bytes, b.profile),
            q: a.q, dom_tc: a.dom_tc, dom_ext: a.dom_ext,
            expected_ext_a: expected_a, expected_ext_b: expected_b, expected_len_a, expected_len_b,
            holder_secret, subject_root, partner_id,
            window_start_day: ws, window_end_day: we, min_total, premium_min, fx_codes, fx_micro,
        };
        std::fs::write(&ip, bincode::serde::encode_to_vec(&v, bincode_config()).unwrap()).unwrap();
        println!("INPUTS -> {ip}"); return;
    }

    let mut program = guest::compile_jmpr_elite_tlsn_real("/tmp/jolt-guest-targets");
    let shared = guest::preprocess_shared_jmpr_elite_tlsn_real(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_jmpr_elite_tlsn_real(shared.clone());
    let verifier_pp = guest::preprocess_verifier_jmpr_elite_tlsn_real(shared, prover_pp.generators.to_verifier_setup(), Some(prover_pp.blindfold_setup()));
    macro_rules! ta { ($x:expr) => { TrustedAdvice::new($x) }; }
    let (tac, hint) = guest::commit_trusted_advice_jmpr_elite_tlsn_real(
        ta!(a.r), ta!(a.s), ta!(bytes_a), ta!(a.blinder), ta!(a.ry),
        ta!(b.r), ta!(b.s), ta!(b.bytes), ta!(b.blinder), ta!(ry_b),
        ta!(holder_secret), ta!(subject_root), &prover_pp);
    let vtac = tac.map(<PCS as ProofCommitmentScheme<F>>::commitment_into_verifier);
    let vtac_for_verify = vtac.clone();
    let prove = guest::build_prover_jmpr_elite_tlsn_real(program, prover_pp.clone());
    let verify = guest::build_verifier_jmpr_elite_tlsn_real(verifier_pp);

    let t = Instant::now();
    let (out, proof, io) = prove(
        a.hdr, ta!(a.r), ta!(a.s), a.tc_bcs, a.tc_path, a.tc_dirs, a.ext_bcs, ext_len_a, a.ext_path, a.ext_dirs, stays_a, profile_a, ta!(bytes_a), ta!(a.blinder), ta!(a.ry),
        b.hdr, ta!(b.r), ta!(b.s), b.tc_bcs, b.tc_path, b.tc_dirs, b.ext_bcs, b.ext_len, b.ext_path, b.ext_dirs, b.stays, b.profile, ta!(b.bytes), ta!(b.blinder), ta!(ry_b),
        a.q, a.dom_tc, a.dom_ext, expected_a, expected_b, expected_len_a, expected_len_b, ta!(holder_secret), ta!(subject_root), partner_id,
        ws, we, min_total, premium_min, fx_codes, fx_micro, tac, hint);
    println!("prove: {:.2} s  panicked={}", t.elapsed().as_secs_f64(), io.panic);
    let pb = bincode::serde::encode_to_vec(&proof, bincode_config()).unwrap();
    println!("proof: {} B", pb.len());

    // ── bundle (JmprEliteV3): everything the partner verifies against, and
    //    nothing the phone keeps private. BUNDLE_OUT=<path> to write it.
    if let Ok(out_path) = std::env::var("BUNDLE_OUT") {
        let elf_path = "/tmp/jolt-guest-targets/jmpr-elite-tlsn-real-guest-jmpr_elite_tlsn_real/riscv64imac-unknown-none-elf/release/jmpr-elite-tlsn-real-guest";
        let elf = std::fs::read(elf_path).expect("guest ELF");
        let program_desc = ProgramDescriptor {
            elf_sha256: bsha(&elf),
            max_input_size: 8192, max_trusted_advice_size: 16384, max_untrusted_advice_size: 0,
            max_output_size: 4096, stack_size: 65536, heap_size: 262144, max_trace_length: 1048576,
            toolchain: "rust-1.95".into(), predicate: "jmpr-elite/v3".into(),
        };
        let mut px = [0u8; 32]; let mut py = [0u8; 32];
        for (i, limb) in a.q.iter().enumerate() {
            let (arr, k) = if i < 4 { (&mut px, i) } else { (&mut py, i - 4) };
            arr[(3 - k) * 8..(4 - k) * 8].copy_from_slice(&limb.to_be_bytes());
        }
        let tac_bytes = bincode::serde::encode_to_vec(&vtac, bincode_config()).unwrap();
        let bundle = ProofBundle {
            version: BUNDLE_VERSION, program: program_desc.clone(),
            inputs: PublicInputs::JmprEliteV3 {
                subject_pairwise: out, partner_id,
                a: to_source(&a, expected_len_a), b: to_source(&b, expected_len_b),
                profile_a, profile_b: b.profile,
                notary_q: a.q, window_start_day: ws, window_end_day: we,
                min_total_cents: min_total, premium_min_cents: premium_min, fx_codes, fx_micro,
            },
            q: a.q,
            envelope: Envelope { signer_pubkey_x: px, signer_pubkey_y: py,
                issued_at: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
                nonce: { let mut n = [0u8; 16]; n.copy_from_slice(&bsha(&pb)[..16]); n } },
            panicked: io.panic, ta_commitment_bytes: tac_bytes, proof_bytes: pb.clone(),
        };
        let enc = bincode::serde::encode_to_vec(&bundle, bincode_config()).unwrap();
        std::fs::write(&out_path, &enc).unwrap();
        println!("BUNDLE -> {out_path} ({} B) program_id={}", enc.len(), hex::encode(program_desc.program_id()));
    }

    let t = Instant::now();
    let ok = verify(
        a.hdr, a.tc_bcs, a.tc_path, a.tc_dirs, a.ext_bcs, ext_len_a, a.ext_path, a.ext_dirs, stays_a, profile_a,
        b.hdr, b.tc_bcs, b.tc_path, b.tc_dirs, b.ext_bcs, b.ext_len, b.ext_path, b.ext_dirs, b.stays, b.profile,
        a.q, a.dom_tc, a.dom_ext, expected_a, expected_b, expected_len_a, expected_len_b, partner_id, ws, we, min_total, premium_min, fx_codes, fx_micro,
        out, io.panic, vtac_for_verify, proof);
    println!("verify: {:.2} s  valid={ok}  panicked={}  → ELITE {}", t.elapsed().as_secs_f64(), io.panic,
        if ok && !io.panic { "GRANTED" } else { "DENIED" });
}
