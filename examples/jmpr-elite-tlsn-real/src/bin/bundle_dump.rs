//! `bundle-dump` — print EVERY public field of a ProofBundle, no verification.
//! What it cannot print is what is not there: amounts, hotels, nights, dates and
//! the holder secret are TrustedAdvice on the phone; the bundle carries only a
//! commitment to them (`ta_commitment_bytes`). Usage: bundle-dump <bundle.bin>
use rep_bundle::{ProofBundle, PublicInputs};
fn hx(b: &[u8]) -> String { hex::encode(b) }
fn main() {
    let path = std::env::args().nth(1).expect("bundle path");
    let raw = std::fs::read(&path).expect("read");
    let b = ProofBundle::decode(&raw).expect("decode");
    println!("bundle        {} ({} B, sha256 {})", path, raw.len(), hx(&rep_bundle::sha256(&raw)));
    println!("version       {}", b.version);
    println!("program_id    {}", hx(&b.program.program_id()));
    println!("  elf_sha256  {}", hx(&b.program.elf_sha256));
    println!("  predicate   {}  toolchain {}", b.program.predicate, b.program.toolchain);
    println!("  memory      heap {} stack {} trace {} in {} ta {} out {}", b.program.heap_size, b.program.stack_size, b.program.max_trace_length, b.program.max_input_size, b.program.max_trusted_advice_size, b.program.max_output_size);
    println!("panicked      {}", b.panicked);
    println!("envelope      issued_at {}  nonce {}", b.envelope.issued_at, hx(&b.envelope.nonce));
    println!("  notary_x    {}", hx(&b.envelope.signer_pubkey_x));
    println!("  notary_y    {}", hx(&b.envelope.signer_pubkey_y));
    println!("q (limbs)     {:?}", b.q);
    println!("ta_commitment {} B  (Dory commitment to the PRIVATE inputs — not decodable)", b.ta_commitment_bytes.len());
    println!("proof_bytes   {} B  (Jolt proof)", b.proof_bytes.len());
    if let PublicInputs::JmprEliteV2 { subject_pairwise, partner_id, a, b: bb, notary_q, window_start_day, window_end_day, min_total_cents, premium_min_cents } = &b.inputs {
        println!("inputs.JmprEliteV2");
        println!("  subject_pairwise {}", hx(subject_pairwise));
        println!("  partner_id       {}", hx(partner_id));
        println!("  notary_q (limbs) {:?}", notary_q);
        println!("  window           days [{}, {})   min_total ${:.2}  premium_min ${:.2}", window_start_day, window_end_day, *min_total_cents as f64/100.0, *premium_min_cents as f64/100.0);
        for (tag, s) in [("A", a), ("B", bb)] {
            println!("  source {tag}");
            println!("    uid         {}", hx(&s.uid));
            println!("    header      {}{}", hx(&s.header_rows[0]), hx(&s.header_rows[1][..22]));
            println!("    sig_r       {:?}", s.sig_r);
            println!("    sig_s       {:?}", s.sig_s);
            println!("    stays       {}   (count only — amounts/nights/dates are NOT in the bundle)", s.stays);
            println!("    rep.host    {:?} ({} B)", String::from_utf8_lossy(&s.ext_bcs[..s.ext_len as usize]), s.ext_len);
            println!("    ext_path    {} nodes  dirs {:?}", s.ext_path.len(), s.ext_dirs);
            println!("    tc_bcs      {} rows ({} B)  — commitment bcs incl. its 32-B hash", s.tc_bcs_rows.len(), s.tc_bcs_rows.len()*32);
            println!("    tc_path     {} nodes  dirs {:?}", s.tc_path.len(), s.tc_dirs);
        }
    } else { println!("inputs        {:?}", b.program.predicate); }
}
