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

pub const BUNDLE_VERSION: u32 = 3;
/// Kept so a v2 bundle on disk still decodes. A partner that stored hotel-tier
/// bundles must be able to verify them after this crate moved on — that
/// property is the entire point of deferred verification.
pub const BUNDLE_VERSION_V2: u32 = 2;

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

#[derive(Serialize, Deserialize, Debug)]
pub struct ProofBundleV2 {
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

impl ProofBundleV2 {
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


/// Public inputs, keyed on the predicate. A new predicate is a new variant —
/// never a new set of loose fields on the bundle — so a same-shaped bundle from
/// a different claim cannot be mistaken for this one, and old variants stay
/// decodable forever.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub enum PublicInputs {
    /// `hotel-elite-tier/v1` — the on-device demo predicate.
    HotelTier {
        subject: [u8; 20],
        tag: [u8; 8],
        top_k: u64,
        top_k_sum_min: u64,
        min_nights: u64,
        min_long_stays: u64,
    },
    /// `jmpr-elite/v2` — anchored to the NOTARY's attestations, no REP signature.
    /// The partner pins the notary's key; REP is not a trusted party for the data.
    JmprEliteV2 {
        subject_pairwise: [u8; 32],
        partner_id: [u8; 32],
        a: AttestedSource,
        b: AttestedSource,
        /// Notary's public point as limbs, the shape the guest consumes. Equal to
        /// the envelope's snapshot; carried here so the verifier pins one value.
        notary_q: [u64; 8],
        window_start_day: u64,
        window_end_day: u64,
        min_total_cents: u64,
        premium_min_cents: u64,
    },
    /// `jmpr-elite/v3` — same anchoring as v2, over the providers' REAL response
    /// bytes (rep/REP_JMPR_REAL_LAYOUT_SPEC.md): a profile per source and a
    /// policy-pinned FX table are public inputs.
    JmprEliteV3 {
        subject_pairwise: [u8; 32],
        partner_id: [u8; 32],
        a: AttestedSource,
        b: AttestedSource,
        /// 1 = Booking MyTrips window, 2 = Airbnb payment-history node.
        profile_a: u64,
        profile_b: u64,
        notary_q: [u64; 8],
        window_start_day: u64,
        window_end_day: u64,
        min_total_cents: u64,
        premium_min_cents: u64,
        /// `usd_cents = cents · micro / 1_000_000`; 3 ASCII letters ‖ 0 per row.
        fx_codes: [[u8; 4]; 8],
        fx_micro: [u64; 8],
    },
    /// `jmpr-elite/v1` — one signature over booking ‖ airbnb; pairwise subject.
    JmprElite {
        /// SHA256(0x02 ‖ holder_secret ‖ partner_id): the guest's output, and
        /// the only identity that leaves the phone. Different per partner.
        subject_pairwise: [u8; 32],
        /// Who this was presented to. Public, bound in the circuit, NOT in the
        /// signed blob (a per-partner blob would force a re-sign per partner).
        partner_id: [u8; 32],
        tag_a: [u8; 8],
        tag_b: [u8; 8],
        window_start: u64,
        window_end: u64,
        min_total_cents: u64,
        nightly_bar_cents: u64,
        min_nights: u64,
    },
}

/// One notarised source as the v2 guest takes it. Everything here is public:
/// the header and paths are what the notary signed and the tree it signed over;
/// the committed digits and blinder are NOT here — they never leave the phone.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct AttestedSource {
    /// The attestation `Uid` — bytes 0..16 of the header, surfaced as its own
    /// field so the replay registry at the grant keys on it without parsing bcs.
    pub uid: [u8; 16],
    /// bcs(Header), 54 bytes, as two 32-byte rows (serde stops at 32).
    pub header_rows: [[u8; 32]; 2],
    pub sig_r: [u64; 4],
    pub sig_s: [u64; 4],
    /// Number of stays committed (≤ N_MAX in the guest). Derives the bcs and
    /// data lengths; the guest cross-checks it against the bcs range count.
    pub stays: u64,
    /// bcs(TranscriptCommitment::Hash(..)) padded to 17 rows; first tc_len(stays) bytes used.
    pub tc_bcs_rows: Vec<[u8; 32]>,
    pub tc_path: Vec<[u8; 32]>,
    pub tc_dirs: Vec<u8>,
    /// bcs(Extension{rep.host, host}) padded to 32; `ext_len` is the real length
    /// and is the PARTNER's pinned value, never the prover's.
    pub ext_bcs: [u8; 32],
    pub ext_len: u64,
    pub ext_path: Vec<[u8; 32]>,
    pub ext_dirs: Vec<u8>,
}

/// What makes a bundle verifiable years later, when nothing it refers to is
/// still online. Captured at issuance; never reconstructed.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct Envelope {
    /// The signer's secp256k1 public point AS IT WAS at signing, split as
    /// (x, y) because serde derives stop at 32-byte arrays. With no JWKS to
    /// consult, this is how a bundle outlives a key rotation: the partner checks
    /// this point against its pinned registry of REP signing keys (current and
    /// retired), not against "whatever is live".
    pub signer_pubkey_x: [u8; 32],
    pub signer_pubkey_y: [u8; 32],
    /// Unix seconds at issuance.
    pub issued_at: u64,
    /// Per-issuance randomness so two bundles for the same holder and partner
    /// are distinguishable in a log without revealing anything else.
    pub nonce: [u8; 16],
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ProofBundle {
    pub version: u32,
    pub program: ProgramDescriptor,
    pub inputs: PublicInputs,
    /// Attestor/signer public key the data was signed under, as the guest
    /// consumes it (8 × u64 limbs). The partner MUST pin this.
    pub q: [u64; 8],
    pub envelope: Envelope,

    // ---- proof material ----
    pub panicked: bool,
    pub ta_commitment_bytes: Vec<u8>,
    pub proof_bytes: Vec<u8>,
}

impl ProofBundle {
    pub fn predicate_text(&self) -> String {
        match &self.inputs {
            PublicInputs::HotelTier { top_k, top_k_sum_min, min_nights, min_long_stays, .. } => format!(
                "top-{} stays average > ${:.2}/night AND >= {} stays of >= {} nights",
                top_k, *top_k_sum_min as f64 / (*top_k).max(1) as f64 / 100.0, min_long_stays, min_nights,
            ),
            PublicInputs::JmprEliteV2 { min_total_cents, premium_min_cents, window_start_day, window_end_day, a, b, .. } => format!(
                "[notary-anchored · {}+{} stays] annual spend in days [{}, {}) >= ${:.0} AND a booking >= ${:.0}",
                a.stays, b.stays, window_start_day, window_end_day, *min_total_cents as f64 / 100.0, *premium_min_cents as f64 / 100.0,
            ),
            PublicInputs::JmprEliteV3 { min_total_cents, premium_min_cents, window_start_day, window_end_day, a, b, fx_codes, fx_micro, .. } => format!(
                "[notary-anchored · real layout · {}+{} records · fx {}] annual spend in days [{}, {}) >= ${:.0} AND a booking >= ${:.0}",
                a.stays, b.stays,
                fx_codes.iter().zip(fx_micro).filter(|(c, m)| c[0] != 0 && **m != 0)
                    .map(|(c, m)| format!("{}={:.4}", String::from_utf8_lossy(&c[..3]), *m as f64 / 1e6)).collect::<Vec<_>>().join(","),
                window_start_day, window_end_day, *min_total_cents as f64 / 100.0, *premium_min_cents as f64 / 100.0,
            ),
            PublicInputs::JmprElite { min_total_cents, nightly_bar_cents, min_nights, window_start, window_end, .. } => format!(
                "spend in [{}, {}) >= ${:.0} OR >= {} nights at > ${:.0}/night",
                window_start, window_end, *min_total_cents as f64 / 100.0, min_nights, *nightly_bar_cents as f64 / 100.0,
            ),
        }
    }

    /// Lift a v2 bundle into the v3 shape so one verifier serves both. The v2
    /// envelope is synthesised from what v2 carried: `q` re-encoded as the
    /// signer point, `issued_at` unknown (0), nonce zero. A partner verifying a
    /// v2 bundle must therefore pin `q` directly — which it always had to.
    pub fn from_v2(b: ProofBundleV2) -> Self {
        let (mut x, mut y) = ([0u8; 32], [0u8; 32]);
        for (i, limb) in b.q.iter().enumerate() {
            // q limbs: x as 4 little-endian u64 words least-significant first,
            // then y likewise; the point is big-endian bytes.
            let (arr, k) = if i < 4 { (&mut x, i) } else { (&mut y, i - 4) };
            arr[(3 - k) * 8..(4 - k) * 8].copy_from_slice(&limb.to_be_bytes());
        }
        ProofBundle {
            version: BUNDLE_VERSION,
            program: b.program,
            inputs: PublicInputs::HotelTier {
                subject: b.subject, tag: b.tag,
                top_k: b.top_k, top_k_sum_min: b.top_k_sum_min,
                min_nights: b.min_nights, min_long_stays: b.min_long_stays,
            },
            q: b.q,
            envelope: Envelope { signer_pubkey_x: x, signer_pubkey_y: y, issued_at: 0, nonce: [0u8; 16] },
            panicked: b.panicked,
            ta_commitment_bytes: b.ta_commitment_bytes,
            proof_bytes: b.proof_bytes,
        }
    }

    /// Decode either version. The version tag is the first u32 of the stream
    /// in both layouts, so it is peeked before choosing a shape.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let (version, _): (u32, usize) = bincode::serde::decode_from_slice(bytes, bincode_config())
            .map_err(|e| format!("version peek: {e}"))?;
        match version {
            BUNDLE_VERSION_V2 => bincode::serde::decode_from_slice::<ProofBundleV2, _>(bytes, bincode_config())
                .map(|(b, _)| Self::from_v2(b)).map_err(|e| format!("v2 decode: {e}")),
            BUNDLE_VERSION => bincode::serde::decode_from_slice::<ProofBundle, _>(bytes, bincode_config())
                .map(|(b, _)| b).map_err(|e| format!("v3 decode: {e}")),
            v => Err(format!("unknown bundle version {v}")),
        }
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

#[cfg(test)]
mod v3_tests {
    use super::*;

    fn desc() -> ProgramDescriptor {
        ProgramDescriptor {
            elf_sha256: [1u8; 32], max_input_size: 4096, max_trusted_advice_size: 4096,
            max_untrusted_advice_size: 0, max_output_size: 4096, stack_size: 65536,
            heap_size: 262144, max_trace_length: 262144, toolchain: "rust-1.95".into(),
            predicate: "hotel-elite-tier/v1".into(),
        }
    }

    /// A v2 bundle written by last month's code must still decode under v3 —
    /// the property deferred verification depends on.
    #[test]
    fn v2_bytes_decode_under_v3() {
        let v2 = ProofBundleV2 {
            version: BUNDLE_VERSION_V2, program: desc(),
            subject: [7u8; 20], tag: *b"hotel\0\0\0",
            q: [0x0102030405060708, 2, 3, 4, 5, 6, 7, 0x1112131415161718],
            top_k: 3, top_k_sum_min: 30_000, min_nights: 4, min_long_stays: 3,
            panicked: false, ta_commitment_bytes: vec![9], proof_bytes: vec![8, 8],
        };
        let bytes = bincode::serde::encode_to_vec(&v2, bincode_config()).unwrap();
        let b = ProofBundle::decode(&bytes).expect("v2 decodes");
        assert_eq!(b.version, BUNDLE_VERSION);
        match b.inputs {
            PublicInputs::HotelTier { top_k, subject, .. } => { assert_eq!(top_k, 3); assert_eq!(subject, [7u8; 20]); }
            _ => panic!("wrong variant"),
        }
        // limb 0 is the least-significant word of x → last 8 bytes of x, big-endian
        assert_eq!(&b.envelope.signer_pubkey_x[24..32], &0x0102030405060708u64.to_be_bytes());
        // limb 7 is the most-significant word of y → first 8 bytes of y
        assert_eq!(&b.envelope.signer_pubkey_y[0..8], &0x1112131415161718u64.to_be_bytes());
        assert_eq!(b.proof_bytes, vec![8, 8]);
    }

    #[test]
    fn v3_roundtrips_and_unknown_version_is_refused() {
        let b = ProofBundle {
            version: BUNDLE_VERSION, program: desc(),
            inputs: PublicInputs::JmprElite {
                subject_pairwise: [1u8; 32], partner_id: [2u8; 32],
                tag_a: *b"booking\0", tag_b: *b"airbnb\0\0",
                window_start: 1, window_end: 2, min_total_cents: 2_000_000,
                nightly_bar_cents: 15_000, min_nights: 15,
            },
            q: [0; 8],
            envelope: Envelope { signer_pubkey_x: [3; 32], signer_pubkey_y: [4; 32], issued_at: 5, nonce: [6; 16] },
            panicked: false, ta_commitment_bytes: vec![], proof_bytes: vec![],
        };
        let bytes = bincode::serde::encode_to_vec(&b, bincode_config()).unwrap();
        let d = ProofBundle::decode(&bytes).unwrap();
        assert!(matches!(d.inputs, PublicInputs::JmprElite { min_nights: 15, .. }));
        assert!(d.predicate_text().contains("15 nights"));

        let bogus = bincode::serde::encode_to_vec(&(99u32,), bincode_config()).unwrap();
        assert!(ProofBundle::decode(&bogus).unwrap_err().contains("unknown bundle version 99"));
    }
}
