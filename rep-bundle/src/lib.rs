//! Shared REP↔Jolt artifacts: the proof bundle format and the deterministic
//! URS derivation. Both the on-device prover and the partner verifier depend on
//! this crate so the format and the generator rule cannot drift apart.

pub mod bundle;
pub mod urs;

pub use bundle::{bincode_config, sha256, AttestedSource, Envelope, ProgramDescriptor, ProofBundle, ProofBundleV2, PublicInputs, BUNDLE_VERSION, BUNDLE_VERSION_V2};
