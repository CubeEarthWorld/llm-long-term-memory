//! **LLM One Memory** (`llm-one-memory`): formally verified, O(1) cold-open, dual-process
//! Int8 hybrid memory engine for LLMs.
//!
//! - **Dual-Process Encoding**: zero-LLM unconscious stream capture (`observe`) + conscious save (`remember_explicit`).
//! - **4-Perspective Source Monitoring**: `User` / `Assistant` / `Thought` / `Affect` with presets
//!   (`Config::factual()`, `Config::companion()`, `Config::default()`) and anti-autophagy guards.
//! - **Human Finite Decay**: ALL memory kinds obey `R(t) = 2^(-max(0, dt)/S) -> 0`; conscious and
//!   invariant memories start stronger and resist premature eviction, yet naturally fade and can be evicted.
//! - **Anti-Intrusion Hybrid Retrieval**: Model-agnostic Signal-to-Noise calibrated Int8 Split-SoA +
//!   Cauchy-Schwarz exact pruning + language-agnostic saturated BM25 + 1-hop Entity Graph.
//! - **O(1) Cold-Open Persistence (`MemoryStore`)**: Sectioned `LOM1` snapshot with pre-built Flat CSR
//!   indexes, lazy Cold Tail & Cold Arena seeks, and append-only CRC32 WAL (`LMW1`), supporting arbitrary
//!   embedding dimensions (`1..=16_384` + Matryoshka cross-dimension prefix compatibility).

pub mod dream;
pub mod engine;
pub mod index;
pub mod quant;
pub mod store;
pub mod time;

pub use dream::{DREAM_SYSTEM_PROMPT, DreamAction, DreamDecision, DreamMember, DreamRequest};
pub use engine::{
    Config, ConsolidationReport, DAY, DEFAULT_THOUGHT_CAP, DefaultPolicy, DenseStats, EncodingMode,
    MemoryKind, MemoryPolicy, ObserveOutcome, Perspective, Recall, Recalled, Stats, Trace, YEAR,
    can_supersede, clean_text, compute_dense_stats, epistemic_rank, hash_text, hybrid_relevance,
    log_strength, retrievability_finite,
};
pub use index::{FlatCsrIndex, HybridIndex, fnv1a_64, normalize_entities, tokenize_hashes};
pub use quant::{FlatInt8Slab, MAX_VEC_DIM, QuantVec, choose_head_dim, dot_i8_i32, norm_i8};
pub use store::MemoryStore;
pub use time::{fmt_local, format_utc_offset, parse_utc_offset_secs, system_now};
