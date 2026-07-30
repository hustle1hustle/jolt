//! The artifact that travels device → REP server → business partner.
//!
//! Everything here is PUBLIC by construction: per-stay amounts and night counts
//! live only in the proof's private witnesses, never in this struct. A partner
//! who receives a bundle learns the thresholds that were proven, who attested the
//! underlying data, and which program was executed — and nothing about the
//! customer's actual spend.
//!
//! `proof_bytes` / `ta_commitment_bytes` are opaque bincode blobs on purpose: the
//! concrete Jolt generic types (`JoltProof<DoryScheme, Pedersen<Bn254G1>, …>`) are
//! a mouthful, and on the verifying side type inference recovers them from the
//! `verify(...)` call, so nobody has to spell them out.

use serde::{Deserialize, Serialize};

pub const BUNDLE_VERSION: u32 = 2;

/// Everything that defines **which program was proven**.
///
/// A Jolt proof on its own only says "*some* program executed and did not panic".
/// Jolt ships no image-id / verification-key the way RISC Zero and SP1 do, so the
/// identity has to be defined here and pinned by the verifier.
///
/// The guest ELF hash is the load-bearing field — it is the compiled artifact, so
/// it transitively covers the source *and* the toolchain that produced it. The
/// memory/trace parameters are separate because they are supplied at
/// preprocessing time rather than baked into the binary, so a proof can be
/// produced under a configuration that differs from the audited one while the ELF
/// hash stays equal. `toolchain` is declarative (a prover can write anything in
/// it) and is included so a mismatch is legible in the failure message rather
/// than surfacing as an opaque hash difference.
///
/// **Drift trap** (named in the REP verifier spec): raise the heap and the
/// identity of an otherwise identical program changes. That is intended — the
/// audited artifact is the *pair* (binary, configuration), not the binary alone.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct ProgramDescriptor {
    pub elf_sha256: [u8; 32],
    // MemoryConfig, in declaration order
    pub max_input_size: u64,
    pub max_trusted_advice_size: u64,
    pub max_untrusted_advice_size: u64,
    pub max_output_size: u64,
    pub stack_size: u64,
    pub heap_size: u64,
    /// Trace bound from `#[jolt::provable(max_trace_length = …)]`.
    pub max_trace_length: u64,
    /// Toolchain revision, e.g. `"rust-1.95"`. Declarative; the ELF hash is what
    /// actually binds the compiled output.
    pub toolchain: String,
    /// Predicate/ABI name+version — guards against a same-shaped bundle from a
    /// different claim being accepted.
    pub predicate: String,
}

impl ProgramDescriptor {
    /// Domain-separated hash over every field. Length-prefixing the strings keeps
    /// `("ab","c")` from colliding with `("a","bc")`.
    pub fn program_id(&self) -> [u8; 32] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"REP/jolt-program-id/v1");
        buf.extend_from_slice(&self.elf_sha256);
        for v in [
            self.max_input_size,
            self.max_trusted_advice_size,
            self.max_untrusted_advice_size,
            self.max_output_size,
            self.stack_size,
            self.heap_size,
            self.max_trace_length,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for s in [&self.toolchain, &self.predicate] {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        sha256(&buf)
    }

    /// Field-level diff, so a rejection says *what* drifted instead of just
    /// printing two unequal hashes.
    pub fn diff(&self, other: &Self) -> Vec<String> {
        let mut d = Vec::new();
        macro_rules! cmp {
            ($f:ident) => {
                if self.$f != other.$f {
                    d.push(format!("{}: {:?} != {:?}", stringify!($f), self.$f, other.$f));
                }
            };
        }
        if self.elf_sha256 != other.elf_sha256 {
            d.push(format!(
                "elf_sha256: {} != {}",
                hex::encode(self.elf_sha256),
                hex::encode(other.elf_sha256)
            ));
        }
        cmp!(max_input_size);
        cmp!(max_trusted_advice_size);
        cmp!(max_untrusted_advice_size);
        cmp!(max_output_size);
        cmp!(stack_size);
        cmp!(heap_size);
        cmp!(max_trace_length);
        cmp!(toolchain);
        cmp!(predicate);
        d
    }
}

#[derive(Serialize, Deserialize)]
pub struct ProofBundle {
    pub version: u32,

    /// Which program ran. The partner MUST pin `program_id()` against its own
    /// audited descriptor: a prover who can swap the program — or merely its
    /// memory configuration — can prove a predicate that checks nothing.
    pub program: ProgramDescriptor,

    // ---- public inputs (must equal the partner's own policy) ----
    pub subject: [u8; 20],
    pub tag: [u8; 8],
    /// Attestor/notary public key the data was signed under. The partner MUST
    /// pin this against a registry of attestors it trusts, else the prover can
    /// sign a fabricated stay set with a key of their own.
    pub q: [u64; 8],
    pub top_k: u64,
    pub top_k_sum_min: u64,
    pub min_nights: u64,
    pub min_long_stays: u64,

    // ---- proof material ----
    pub panicked: bool,
    pub ta_commitment_bytes: Vec<u8>,
    pub proof_bytes: Vec<u8>,
}

impl ProofBundle {
    /// Human-readable summary of WHAT was proven — the partner reads this to
    /// decide whether the claim is the one their discount policy requires.
    pub fn predicate_text(&self) -> String {
        format!(
            "top-{} stays average > ${:.2}/night AND >= {} stays of >= {} nights",
            self.top_k,
            self.top_k_sum_min as f64 / self.top_k.max(1) as f64 / 100.0,
            self.min_long_stays,
            self.min_nights,
        )
    }
}

pub fn bincode_config() -> bincode::config::Configuration {
    bincode::config::standard()
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}
