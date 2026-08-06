use std::time::Instant;

pub fn main() {
    tracing_subscriber::fmt::init();

    let target_dir = "/tmp/jolt-guest-targets";
    let mut program = guest::compile_bn254bench(target_dir);

    let shared = guest::preprocess_shared_bn254bench(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_bn254bench(shared.clone());
    let verifier_setup = prover_pp.generators.to_verifier_setup();
    let verifier_pp = guest::preprocess_verifier_bn254bench(shared, verifier_setup, None);

    let prove = guest::build_prover_bn254bench(program, prover_pp);
    let verify = guest::build_verifier_bn254bench(verifier_pp);

    let now = Instant::now();
    let (output, proof, io) = prove();
    println!("Prover runtime: {} s", now.elapsed().as_secs_f64());
    println!("valid: {}", verify(output, io.panic, proof));
    println!("output: {}", hex::encode(output));
}
