# LLM One Memory (v0.1)

[English](README.md) | [日本語](README.ja.md) | [Specification (SPEC.md)](SPEC.md)

**LLM One Memory**（`llm-one-memory`）是一个经过形式化验证、O(1) 冷启动、双过程 Int8 混合 LLM 记忆引擎。纯 Rust 实现，唯一依赖为 `serde_json`（零外部数据库，支持 `wasm32`）。

## 核心特性与机制

- **零 LLM 双过程编码**: `observe` 通过三带显著性门控自动过滤闲聊并捕获事实，`remember_explicit` 用于显式保存重要规则与知识。
- **防误混入多记忆检索**: 相关查询按分数与 MMR 多样性返回 `0..=5` 条记忆；无关闲聊时由信噪比（SNR）背景门控与饱和查询覆盖率 BM25 保持静默（**误混入率 ~0%**）。
- **类人有限遗忘**: 所有类型记忆（含显式与 `Invariant`）均遵循 $R(t) = 2^{-\max(0,\Delta t)/S} \to 0$，常用记忆经间隔重复长期留存，长期未用记忆自然衰减并可按对数强度淘汰。
- **四视角来源监控**: 分离 `User` / `Assistant` / `Thought` / `Affect`，提供 `Config::factual()` / `Config::companion()` / `Config::default()` 预设，防止推测覆盖事实。
- **O(1) 冷启动持久化（`LOM1` + `LMW1` WAL）**: 10,000 × 768d 冷启动仅 **0.7–0.9 ms**，磁盘占用 **10.7 MB**，热检索 **1.1–6.5 ms**。

## 与 Mem0 的对比（v0.1）

| 维度 | Naive Vector RAG | Mem0（标准版） | **LLM One Memory (v0.1)** |
| :--- | :--- | :--- | :--- |
| **依赖与部署** | 向量库 + Python/JS | Python + 向量库 + 图库 + LLM API | **单一 Rust crate（仅 `serde_json`，零数据库，支持 WASM）** |
| **写入 LLM 开销** | 0 次 | 1–2 次 / 轮 | **0 次（`observe` / `remember_explicit`）**；可选批量 `dream` |
| **冷启动（1万×768d）** | ~45 ms+ | 外部数据库 / 网络连接 | **0.7–0.9 ms（O(1) 128B 文件头 + WAL）** |
| **闲聊误混入率 (OIR)** | 10%–95% | 依赖静态阈值 | **0.0%–5.0%（低/中/高各向异性下均有效抑制）** |
| **有限遗忘与防自噬** | 无 | 无四视角防自噬 | **全类型有限衰减 + 四视角信任层级 + 可逆 `dream`** |

## 使用示例

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;
store.remember_explicit("coding", "Auth uses Ed25519", MemoryKind::Invariant, 1.0, &["Auth".into()], &vec_f32, now)?;
store.observe("daily", "Kyoto trip next Saturday at 9:00", Perspective::User, &[], &vec2_f32, now)?;
let recalled = store.recall("coding", "Ed25519 auth", &q_vec, now, false)?;
```

## 许可证

[MIT](LICENSE)
