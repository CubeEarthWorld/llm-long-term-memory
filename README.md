# LLM Long-Term Memory (ENGRAM v2.3)

A formally verified, O(1) cold-open, dual-process long-term memory engine for LLMs (`engram` crate, pure Rust, sole dependency: `serde_json`).

## Core Design

- **Dual-Process Encoding**: Zero-LLM unconscious stream capture (`observe`) with a 3-band salience gate + conscious explicit saves (`remember_explicit`).
- **4-Perspective Source Monitoring**: Separates `User`, `Assistant`, `Thought`, and `Affect` with ready-made presets (`Config::factual()` 2-perspective, `Config::companion()` 3-perspective, `Config::default()` 4-perspective) and Why3-verified anti-autophagy guards.
- **Human Finite Decay**: Every memory kind (including conscious and `Invariant` traces) obeys `R(t) = 2^(-max(0, dt)/S) -> 0` — stronger memories last far longer, yet naturally fade under prolonged disuse and can be evicted when capacity is full.
- **Contrastive ACT-R Hybrid Retrieval**: Query-Adaptive Contrastive Int8 Split-SoA (Head 192d / Tail 576d) with Why3-verified Cauchy-Schwarz exact pruning + zero-String 64-bit FNV-1a BM25 + 1-hop Entity Graph + Conflict-Freshness Dominance.
- **O(1) Cold-Open Persistence** (`store` feature, pure stdlib — zero external DB): Sectioned binary snapshot (`ENG3`) with pre-built Flat CSR indexes, Cold Text Arena, and append-only CRC32 WAL (`ENW3`).
- **WASM & Custom-DB Ready**: Compile with `default-features = false` for `wasm32` or bring-your-own-database hosts.

## Usage

```rust
use engram::{Config, EngramStore, MemoryKind, Perspective};

let mut store = EngramStore::open("memory.engram".as_ref(), Config::factual())?;
store.remember_explicit("coding", "Auth uses Ed25519", MemoryKind::Invariant, 1.0, &["Auth".into()], &vec_f32, now)?;
store.observe("daily", "Kyoto trip next Saturday at 9:00", Perspective::User, &[], &vec2_f32, now)?;
let recalled = store.recall("coding", "Ed25519 auth", &q_vec, now, false)?;
```

## Features & Layout

- `default = ["store"]`: Includes `EngramStore` (O(1) cold-open snapshot + CRC32 WAL + cross-process lock).
- `default-features = false`: Pure in-memory `Engram` engine + Int8 quantization + CSR index + dream contract (`wasm32`-compatible).

```text
src/
├── lib.rs      # Public API facade
├── engine.rs   # Dual-process, 4-perspective, finite-decay, Contrastive ACT-R & Phase 1+2 dream
├── store.rs    # O(1) cold-open ENG3 sectioned snapshot + ENW3 CRC32 WAL (feature = "store")
├── quant.rs    # Symmetric Int8 Split-SoA Head/Tail + 32-lane i32 SIMD + Cauchy-Schwarz exact Top-K
├── index.rs    # Zero-String 64-bit FNV-1a BM25 + 1-hop Entity Graph + pre-built Flat CSR
├── dream.rs    # Dream prompt contract + lenient JSON verdict parser
└── time.rs     # Zero-dependency civil calendar & timezone offset formatter
```

## License

[MIT](LICENSE)
