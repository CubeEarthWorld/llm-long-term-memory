# LLM One Memory (v0.1)

[日本語](README.ja.md) | [中文](README.zh.md) | [Specification (SPEC.md)](SPEC.md)

**LLM One Memory** (`llm-one-memory`) is a formally verified, O(1) cold-open, dual-process Int8 hybrid memory engine for LLMs — written in pure Rust with **`serde_json` as its sole dependency** (zero external database required, `wasm32`-ready).

---

## Features

- **Zero-LLM Dual-Process Encoding**: Unconscious stream capture (`observe`) filters chatter with a zero-LLM 3-band salience gate, while conscious explicit saves (`remember_explicit`) record durable facts and rules.
- **Anti-Intrusion Multi-Memory Recall**: Returns `0..=inject_n` (default up to 5) relevant memories ranked by Signal-to-Noise calibrated dense similarity + saturated query-coverage BM25 + 1-hop Entity Graph + MMR diversity, while staying **silent (~0% intrusion)** during unrelated small talk (preventing unrelated hobby/work memories from hijacking casual chat).
- **Human Finite Decay**: Every memory kind — including explicit and `Invariant` memories — follows `R(t) = 2^(-max(0, dt)/S) -> 0`. Important or frequently used memories grow multi-year stability through spaced repetition, while unused memories naturally fade and can be evicted.
- **4-Perspective Source Monitoring & Anti-Autophagy**: Separates `User`, `Assistant`, `Thought`, and `Affect` with built-in presets (`Config::factual()` 2-perspective, `Config::companion()` 3-perspective, `Config::default()` 4-perspective). Speculative thoughts or emotions can never silently overwrite user facts or invariants.
- **O(1) Cold-Open Persistence (`store` feature)**: Sectioned binary snapshot (`LOM1`) with pre-built Flat CSR lexical/graph indexes, lazy Cold Tail / Cold Arena seeks, and append-only CRC32 WAL (`LMW1`). Opens 10,000 × 768d memories in **< 1 ms**.
- **Reversible Sleep Consolidation (`dream`)**: Merges fragmented episodes/updates with a confabulation cosine guard and complete `undo()` / `undo_all()` rollback.
- **WASM & Bring-Your-Own-DB Ready**: Compile with `default-features = false` to embed `OneMemory` and its scoring/index primitives inside `wasm32` or custom SQLite/cloud backends.

---

## Architecture & Concepts

### 1. Dual-Process Memory & 4 Perspectives
Human memory does not call a heavy reasoning pass on every sentence. `observe()` filters low-salience chatter in microseconds, reinforces near-duplicates (`cos >= 0.96`), detects updates via semantic/entity proximity, and stores salient events automatically. Epistemic hierarchy (`Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)`) guarantees lower-trust reflections never overwrite verified facts.

### 2. Human Finite Decay & Log-Space Eviction
All traces obey `R(t) = 2^(-max(0, dt)/S)` with no artificial immortal floor. Rehearsed memories strengthen via spacing gain `S' = S * (1 + g * (1 - R))` (up to `max_stability`), while unreferenced memories fade below `forget_below_r` and vanish naturally. Under capacity pressure, soft dual-tier eviction compares exact log-space strength `log2(S) - dt/S` (zero `exp2()`, underflow-proof).

### 3. Anti-Intrusion Hybrid Retrieval (Zero Small-Talk Leakage)
Dense embedding spaces are anisotropic: even unrelated sentences share a non-zero cosine cone (`~0.40–0.65`), causing naive cosine thresholds or min-max normalization to inject random memories during casual chat.
LLM One Memory solves this structurally:
1. **Signal-to-Noise Dense Gate (`DenseStats`)**: Estimates per-query background distribution `(mu_bg, sigma_bg)` from the lower half of Top-64 candidates; suppresses noise-band candidates (`margin < min_dense_margin` or `z < min_dense_z`) to exact `0.0`.
2. **Saturated Query-Coverage BM25**: Skips pure-hiragana function bigrams, downweights particle boundaries, saturates scores via `raw / (raw + 4.5)`, and scales by query coverage (while keeping exact rare-ID lookup like `ERR_I2C_NACK_0x48` unpenalized).
3. **Int8 Split-SoA + Cauchy-Schwarz Exact Pruning**: Quantizes vectors to Int8 Split-SoA (`Head 192d` / `Tail 576d`) and skips >75% of tails mathematically with zero recall loss.

### 4. First-Principles O(1) Cold-Open Storage (`LOM1` + `LMW1`)
- `open()` reads only a 128-byte CRC32 header + bounded WAL delta -> **O(1)** regardless of total memory count.
- `stats()` answers directly from header + WAL -> **O(1)** (~0.007 ms).
- `peek()` / `recall()` lazily load contiguous binary sections (zero `HashMap` build, zero re-tokenization) and read Cold Arena text only for the Top-K winners.

---

## Comparison: Mem0 vs LLM One Memory (v0.1)

| Dimension | Naive Vector RAG | Mem0 (OSS / Standard) | **LLM One Memory (v0.1)** |
| :--- | :--- | :--- | :--- |
| **Runtime & Dependencies** | Vector DB + Python/JS | Python + Vector DB + Graph DB + LLM API | **Single Rust crate (`serde_json` only, zero DB, `wasm32`-ready)** |
| **Write Path LLM Cost** | 0 LLM calls | 1–2 LLM calls per turn (extract + update) | **0 LLM calls (`observe` / `remember_explicit`)**; optional batch `dream` |
| **Cold Open (10k × 768d)** | ~45 ms+ (DB/index load) | External DB / network round-trip | **0.7–0.9 ms (O(1) 128B header + WAL)** |
| **Warm Recall (10k × 768d)** | ~5.9 ms (f32 scan) | ~50–300 ms (DB + rerank / network) | **1.1–6.5 ms (Int8 Split-SoA + Cauchy-Schwarz + Flat CSR)** |
| **Disk Footprint (10k × 768d)** | ~35–50 MB (f32 + JSON) | External DB managed | **10.7 MB (Int8 + Flat CSR + Cold Arena)** |
| **Off-Topic Small-Talk Intrusion (OIR)** | 10%–95% (anisotropy-sensitive) | Depends on static score threshold | **0.0%–5.0% across low/med/high anisotropy (SNR gate + coverage BM25)** |
| **Multi-Memory Recall (`0..inject_n`)** | Top-K fixed (pads junk on small talk) | Top-K | **Dynamic `0..5` (100% multi-hit on-topic, 0 hits on small talk)** |
| **Forgetting / Decay Model** | None (FIFO/unbounded bloat) | Manual delete / LLM consolidation | **Human finite decay `R(t) = 2^(-Δt/S)` for ALL kinds + log-space eviction** |
| **Update & Contradiction Handling** | Stale & new collide (0% freshness) | LLM conflict resolution per write | **Zero-LLM Conflict-Freshness Dominance (100%) + reversible `dream`** |
| **Epistemic / Anti-Autophagy Guard** | None (0%) | None (single-stream facts) | **4-Perspective rank hierarchy (`Thought`/`Affect` cannot overwrite `User`)** |
| **Formal Verification** | None | None | **Why3 formal specs (`formal/one_memory_verify.mlw`)** |

*Measured numbers come from the reproducible Rust benchmark suites (`cargo test --release -- --nocapture`, [full_benchmark_suite.rs](tests/full_benchmark_suite.rs) and [one_memory.rs](tests/one_memory.rs)).*

---

## Usage

Add `llm-one-memory` to `Cargo.toml`:

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-long-term-memory", tag = "v0.1" }
```

### Quickstart (Persistent O(1) Store)

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;

// Conscious explicit save (zero LLM calls)
store.remember_explicit(
    "coding",
    "Auth uses Ed25519 signatures",
    MemoryKind::Invariant,
    1.0,
    &["Auth".into()],
    &vec_f32,
    now,
)?;

// Unconscious stream capture (chatter is filtered out automatically)
store.observe("daily", "Kyoto trip next Saturday at 9:00", Perspective::User, &[], &vec2_f32, now)?;

// Anti-intrusion hybrid recall (returns 0..=inject_n relevant memories; silent on unrelated small talk)
let recalled = store.recall("coding", "Ed25519 auth", &q_vec, now, false)?;
```

### In-Memory / WASM / Bring-Your-Own-DB

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-long-term-memory", tag = "v0.1", default-features = false }
```

```rust
use llm_one_memory::{Config, OneMemory};

let mut mem = OneMemory::new(Config::companion())?;
```

### Module Layout

```text
src/
├── lib.rs      # Public API facade
├── engine.rs   # Dual-process, 4-perspective, finite-decay, SNR hybrid retrieval & Phase 1+2 dream
├── store.rs    # O(1) cold-open LOM1 sectioned snapshot + LMW1 CRC32 WAL (feature = "store")
├── quant.rs    # Symmetric Int8 Split-SoA Head/Tail + 32-lane i32 SIMD + Cauchy-Schwarz exact Top-K
├── index.rs    # Zero-String 64-bit FNV-1a saturated query-coverage BM25 + 1-hop Entity Graph + Flat CSR
├── dream.rs    # Dream prompt contract + lenient JSON verdict parser
└── time.rs     # Zero-dependency civil calendar & timezone offset formatter
```

## License

[MIT](LICENSE)
