# LLM Long-Term Memory (ENGRAM v2.3)

经过形式化验证、O(1) 冷启动、双过程 Int8 混合 LLM 长期记忆引擎（纯 Rust `engram` crate，唯一依赖 `serde_json`）。

- **双过程编码**: 零 LLM 无意识三带显著性门控（`observe`）+ 显式有意识保存（`remember_explicit`）。
- **四视角来源监控**: 分离管理 `User` / `Assistant` / `Thought` / `Affect`，内置预设（`Config::factual()` / `Config::companion()` / `Config::default()`）与防自噬（Anti-Autophagy）保护。
- **类人有限遗忘**: 所有记忆（含显式与 `Invariant`）均遵循 `R(t) = 2^(-max(0, dt)/S) -> 0` 有限衰减，重要记忆具有更高初始稳定性但长期未用仍可自然消退或按容量淘汰。
- **对比激活 ACT-R 混合检索**: 查询自适应对比 Int8 Split-SoA + Cauchy-Schwarz 精确剪枝 + 零 String BM25 + 1-hop 实体图 + 冲突新近优先。
- **O(1) 冷启动持久化**（`store` 特性，零外部数据库）: 分段二进制快照（`ENG3`）+ 预构建 Flat CSR 索引 + Cold Text Arena + 追加式 CRC32 WAL（`ENW3`）。
- **WASM / 自定义存储**: 使用 `default-features = false` 即可用于 `wasm32` 或外部数据库宿主。

## 许可证

[MIT](LICENSE)
