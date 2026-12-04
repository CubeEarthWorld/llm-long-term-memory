# LLM One Memory (v0.2)

[日本語](README.ja.md) | [中文](README.zh.md) | [Specification (SPEC.md)](SPEC.md)

**LLM One Memory** (`llm-one-memory`) is a formally verified, O(1) cold-open, dual-process Int8 hybrid memory engine for LLMs — written in pure Rust with **`serde_json` as its sole dependency** (zero external database required, `wasm32`-ready).

---

## Features

- **Zero-LLM Dual-Process Encoding**: Unconscious stream capture (`observe`) handles vector-based deduplication, reinforcement, and optional pluggable `MemoryPolicy` gating without hardcoded language/word/length heuristics, while conscious explicit saves (`remember_explicit`) record durable facts and rules.
- **Anti-Intrusion Multi-Memory Recall**: Returns `0..=inject_n` (default up to 5) relevant memories ranked by Signal-to-Noise calibrated dense similarity + saturated query-coverage BM25 + 1-hop Entity Graph + MMR diversity, while staying **silent (~0% intrusion)** during unrelated small talk (preventing unrelated hobby/work memories from hijacking casual chat).
- **Human Finite Decay**: Every memory kind — including explicit and `Invariant` memories — follows `R(t) = 2^(-max(0, dt)/S) -> 0`. Important or frequently used memories grow multi-year stability through spaced repetition, while unused memories naturally fade and can be evicted.
- **4-Perspective Source Monitoring & Anti-Autophagy**: Separates `User`, `Assistant`, `Thought`, and `Affect` with built-in presets (`Config::factual()` 2-perspective, `Config::companion()` 3-perspective, `Config::default()` 4-perspective). Speculative thoughts or emotions can never silently overwrite user facts or invariants.
- **O(1) Cold-Open Persistence (`MemoryStore`)**: Sectioned binary snapshot (`LOM1`) with pre-built Flat CSR lexical/graph indexes, lazy Cold Tail / Cold Arena seeks, and append-only CRC32 WAL (`LMW1`). Opens 10,000 × 768d memories in **< 1 ms**, and supports arbitrary embedding dimensions (`1..=16_384`, plus Matryoshka cross-dimension prefix queries).
- **Reversible Sleep Consolidation (`dream`)**: Merges fragmented episodes/updates with a confabulation cosine guard and complete `undo()` / `undo_all()` rollback.

---

## Architecture & Concepts

### 1. Dual-Process Memory & 4 Perspectives
Human memory does not call a heavy reasoning pass on every sentence. `observe()` reinforces near-duplicates (`cos >= 0.96`), supports pluggable `MemoryPolicy` salience/update hooks (completely language- and word-agnostic by default), and stores implicit traces automatically. Epistemic hierarchy (`Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)`) guarantees lower-trust reflections never overwrite verified facts.

### 2. Human Finite Decay & Log-Space Eviction
All traces obey `R(t) = 2^(-max(0, dt)/S)` with no artificial immortal floor. Rehearsed memories strengthen via spacing gain `S' = S * (1 + g * (1 - R))` (up to `max_stability`), while unreferenced memories fade below `forget_below_r` and vanish naturally. Under capacity pressure, soft dual-tier eviction compares exact log-space strength `log2(S) - dt/S` (zero `exp2()`, underflow-proof).

### 3. Anti-Intrusion Hybrid Retrieval (Zero Small-Talk Leakage)
Dense embedding spaces are anisotropic: even unrelated sentences share a non-zero cosine cone (`~0.40–0.65`), causing naive cosine thresholds or min-max normalization to inject random memories during casual chat.
LLM One Memory solves this structurally:
1. **Signal-to-Noise Dense Gate (`DenseStats`)**: Estimates per-query background distribution `(mu_bg, sigma_bg)` from the lower half of Top-64 candidates; suppresses noise-band candidates (`margin < min_dense_margin` or `z < min_dense_z`) to exact `0.0`.
2. **Language-Agnostic Saturated Query-Coverage BM25**: Uses uniform Unicode character-bigram hashing (zero stopword lists, zero script/function-word filters, zero case/length weights), saturates scores via `raw / (raw + 4.5)`, and scales by query coverage purely statistically via IDF.
3. **Int8 Split-SoA + Cauchy-Schwarz Exact Pruning**: Quantizes vectors to Int8 Split-SoA (`Head 192d` / `Tail 576d`) and skips >75% of tails mathematically with zero recall loss.

### 4. First-Principles O(1) Cold-Open Storage (`LOM1` + `LMW1`)
- `open()` reads only a 128-byte CRC32 header + bounded WAL delta -> **O(1)** regardless of total memory count.
- `stats()` answers directly from header + WAL -> **O(1)** (~0.007 ms).
- `peek()` / `recall()` lazily load contiguous binary sections (zero `HashMap` build, zero re-tokenization) and read Cold Arena text only for the Top-K winners.

---

## Benchmarks (v0.2): Naive Vector RAG vs Classic Hybrid vs Mem0 vs LLM One Memory

### 1. 5-Suite Comparative Benchmark & 10,000 × 768d Scale

| Target | LLM/w | 3000yR | Decay | OIR (L / M / H) | MRec / MHit / Prec | Upd / Hop / Rare | AntiA / Undo | Cold Open | Warm Recall | Memory/Disk |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Naive Vector RAG | 0.0 | 0.0% | FAIL | 10.0% / 60.0% / 95.0% | 100% / 100% / 100% | 0% / 0% / 0% | 0% / FAIL | 45.00 ms | 6.57 ms | 30.2 MB |
| Classic Hybrid | 0.0 | 100.0% | FAIL | 75.0% / 85.0% / 100.0% | 100% / 100% / 100% | 0% / 100% / 100% | 50% / FAIL | 42.10 ms | 8.40 ms | 31.7 MB |
| Mem0 Baseline (Vector+LLM) | 2.0 | 100.0% | FAIL | 0.0% / 10.0% / 25.0% | 100% / 100% / 100% | 100% / 0% / 0% | 0% / FAIL | 50.00 ms | 8.07 ms | 30.8 MB |
| **LLM One Memory (v0.2)** | **0.0** | **100.0%** | **PASS** | **0.0% / 0.0% / 5.0%** | **100% / 100% / 100%** | **100% / 100% / 100%** | **100% / PASS** | **0.88 ms** | **2.28 ms** | **10.1 MB** |

### 2. Real EmbeddingGemma 2 Benchmarks (Docker Ollama + Public LoCoMo, 3 convs / 1,451 turns / 383 QAs)

| Target | Custom OIR (↓) | Custom MRec / MHit / Prec | 50y / Decay / Upd / AntiA / Rare | LoCoMo EvRec@5 | LoCoMo EvHit@5 | Avg Query | Ingest (1,451 turns) | Footprint/conv |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Naive Vector RAG (0.35) | 100.0% | 86.7% / 80.0% / 52.0% | FAIL / FAIL / FAIL / PASS / PASS | 48.4% | 53.5% | 0.441 ms | 1.7 ms | 1,539.2 KB |
| Classic Hybrid | 100.0% | 93.3% / 100.0% / 56.0% | PASS / FAIL / FAIL / PASS / PASS | 56.3% | 61.9% | 0.590 ms | 2.2 ms | 1,543.0 KB |
| Mem0 Baseline (0.45+LLM) | 100.0% | 86.7% / 80.0% / 52.0% | PASS / FAIL / PASS / FAIL / PASS | 48.6% | 53.5% | 0.408 ms | 218.6 ms | 1,424.3 KB |
| **LLM One Memory (v0.2)** | **15.0%** | **93.3% / 100.0% / 85.3%** | **PASS / PASS / PASS / PASS / PASS** | **52.2%** | **57.7%** | **0.393 ms** | **114.5 ms** | **653.7 KB** |

*Measured via `cargo test --release -- --nocapture` ([full_benchmark_suite.rs](tests/full_benchmark_suite.rs), [one_memory.rs](tests/one_memory.rs)) and `cargo run --release --example real_embed_bench` ([real_embed_bench.rs](examples/real_embed_bench.rs)). Formal specification verified 30/30 Valid in Why3 + Z3 (`formal/one_memory_verify.mlw`).*

---

## Usage

Add `llm-one-memory` to `Cargo.toml`:

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-one-memory", tag = "v0.2" }
```

### Quickstart (Persistent O(1) Store)

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;

// Conscious explicit save (zero LLM calls)
store.remember_explicit(
    "Auth uses Ed25519 signatures",
    MemoryKind::Invariant,
    1.0,
    &["Auth".into()],
    &vec_f32,
    now,
)?;

// Unconscious stream capture (zero namespace tags, zero language/word heuristics)
store.observe("Kyoto trip next Saturday at 9:00", Perspective::User, &[], &vec2_f32, now)?;

// Anti-intrusion hybrid recall (returns 0..=inject_n relevant memories; silent on unrelated small talk)
let recalled = store.recall("Ed25519 auth", &q_vec, now, false)?;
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
