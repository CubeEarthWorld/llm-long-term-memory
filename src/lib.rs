//! **LLM One Memory** (`llm-one-memory`): formally verified, O(1) cold-open, dual-process
//! Int8 hybrid memory engine for LLMs.
//!
//! - **Dual-Process Encoding**: zero-LLM unconscious stream capture (`observe`) + conscious save (`remember_explicit`).
//! - **4-Perspective Source Monitoring**: `User` / `Assistant` / `Thought` / `Affect` with presets
//!   (`Config::factual()`, `Config::companion()`, `Config::default()`) and anti-autophagy guards.
//! - **Human Finite Decay**: ALL memory kinds obey `R(t) = 2^(-max(0, dt)/S) -> 0`; conscious and
//!   invariant memories start stronger and resist premature eviction, yet naturally fade and can be evicted.
//! - **Anti-Intrusion Hybrid Retrieval**: Signal-to-Noise calibrated Int8 Split-SoA + Cauchy-Schwarz
//!   exact pruning + saturated query-coverage BM25 + 1-hop Entity Graph + Conflict-Freshness Dominance.
//! - **O(1) Cold-Open Persistence** (feature `store`, pure stdlib): Sectioned `LOM1` snapshot with
//!   pre-built Flat CSR indexes, lazy Cold Tail & Cold Arena seeks, and append-only CRC32 WAL (`LMW1`).
//! - **WASM & Bring-Your-Own-DB Ready**: compile with `default-features = false` (sole dependency: `serde_json`).

pub mod dream;
pub mod engine;
pub mod index;
pub mod quant;
#[cfg(feature = "store")]
pub mod store;
pub mod time;

pub use dream::{DREAM_SYSTEM_PROMPT, DreamAction, DreamDecision, DreamMember, DreamRequest};
pub use engine::{
    Config, ConsolidationReport, DAY, DEFAULT_THOUGHT_CAP, DefaultPolicy, DenseStats, EncodingMode,
    MemoryKind, MemoryPolicy, ObserveOutcome, OneMemory, Perspective, Recall, Recalled, Stats,
    Trace, YEAR, can_supersede, clean_text, compute_dense_stats, default_is_update,
    default_salience, epistemic_rank, hash_ns_text, hybrid_relevance, log_strength, normalize_ns,
    retrievability_finite,
};
pub use index::{FlatCsrIndex, HybridIndex, extract_entities, fnv1a_64, tokenize_hashes};
pub use quant::{FlatInt8Slab, MAX_VEC_DIM, QuantVec, choose_head_dim, dot_i8_i32, norm_i8};
#[cfg(feature = "store")]
pub use store::MemoryStore;
pub use time::{fmt_local, format_utc_offset, parse_utc_offset_secs};
#[cfg(not(target_arch = "wasm32"))]
pub use time::system_now;
