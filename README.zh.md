# LLM One Memory (v0.2)

[English](README.md) | [日本語](README.ja.md) | [Specification (SPEC.md)](SPEC.md)

**LLM One Memory**（`llm-one-memory`）是一个经过形式化验证、O(1) 冷启动、双过程 Int8 混合 LLM 记忆引擎。纯 Rust 实现，唯一依赖为 `serde_json`（零外部数据库，支持 `wasm32`）。

## 核心特性与机制

- **零 LLM 双过程编码**: `observe` 不依赖任何特定语言、关键词或字数启发式，基于向量去重强化与可插拔 `MemoryPolicy` 工作；`remember_explicit` 用于显式保存重要规则与知识。
- **防误混入多记忆检索**: 相关查询按分数与 MMR 多样性返回 `0..=5` 条记忆；无关闲聊时由信噪比（SNR）背景门控与饱和查询覆盖率 BM25 保持静默（**误混入率 ~0%**）。
- **类人有限遗忘**: 所有类型记忆（含显式与 `Invariant`）均遵循 $R(t) = 2^{-\max(0,\Delta t)/S} \to 0$，常用记忆经间隔重复长期留存，长期未用记忆自然衰减并可按对数强度淘汰。
- **四视角来源监控**: 分离 `User` / `Assistant` / `Thought` / `Affect`，提供 `Config::factual()` / `Config::companion()` / `Config::default()` 预设，防止推测覆盖事实。
- **O(1) 冷启动持久化（`LOM1` + `LMW1` WAL）**: 10,000 × 768d 冷启动仅 **0.7–0.9 ms**，磁盘占用 **10.7 MB**，热检索 **1.1–6.5 ms**。

## 基准测试对比（v0.2：Naive Vector RAG / Classic Hybrid / Mem0 / LLM One Memory）

| 维度 | Naive Vector RAG | Classic Hybrid | Mem0（标准版） | **LLM One Memory (v0.2)** |
| :--- | :---: | :---: | :---: | :---: |
| **写入 LLM 开销** | 0 次 | 0 次 | 2 次/轮 | **0 次（`observe`/`remember_explicit`）** |
| **1万×768d 冷启动 / 热检索 / 占用** | 45.0ms / 6.57ms / 30.2MB | 42.1ms / 8.40ms / 31.7MB | 50.0ms / 8.07ms / 30.8MB | **0.88ms / 2.28ms / 10.1MB** |
| **EmbeddingGemma 2 闲聊误混入率 (OIR)** | 100.0% | 100.0% | 100.0% | **15.0%（精确率 85.3%）** |
| **LoCoMo EvRec@5 / EvHit@5 / 平均延迟** | 48.4% / 53.5% / 0.441ms | 56.3% / 61.9% / 0.590ms | 48.6% / 53.5% / 0.408ms | **52.2% / 57.7% / 0.393ms（653.7KB）** |
| **50年留存 / 有限衰减 / 更新 / 防自噬 / 稀有ID** | 2/5 | 3/5 | 3/5 | **5/5 PASS + Why3 30/30 Valid** |

## 使用示例

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;
store.remember_explicit("Auth uses Ed25519", MemoryKind::Invariant, 1.0, &["Auth".into()], &vec_f32, now)?;
store.observe("Kyoto trip next Saturday at 9:00", Perspective::User, &[], &vec2_f32, now)?;
let recalled = store.recall("Ed25519 auth", &q_vec, now, false)?;
```

## 许可证

[MIT](LICENSE)
