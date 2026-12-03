# LLM Long-Term Memory (ENGRAM v2.3)

形式検証済み・O(1) コールドオープン・二重過程 Int8 ハイブリッド LLM 長期記憶エンジン（Rust クレート `engram`、依存は `serde_json` のみ）。

## 主な特徴

- **二段階記憶（無意識＋意識）**: ゼロ LLM の 3 帯域顕著性ゲートによる自動捕捉（`observe`）と、明示保存（`remember_explicit`）。
- **4 視点ソースモニタリング**: `User` / `Assistant` / `Thought` / `Affect` を分離管理。用途別プリセット（`Config::factual()` 2視点 / `Config::companion()` 3視点 / `Config::default()` 4視点）と Why3 証明済み自己食作用防止ガードを内蔵。
- **人間的な有限減衰**: 意識的記憶・不変記憶（`Invariant`）も含め、全記憶が `R(t) = 2^(-max(0, dt)/S) -> 0` で有限減衰。重要記憶は高い初期安定性で長期保持されつつ、長期未使用での自然消滅や容量超過時の退去に対応。
- **対比活性化 ACT-R ハイブリッド検索**: クエリ適応型対比活性化＋Int8 Split-SoA（Head 192d / Tail 576d）＋Cauchy-Schwarz 厳密枝刈り＋ゼロ String ハッシュ化 BM25＋1-hop エンティティグラフ＋矛盾即時優越。
- **O(1) コールドオープン永続化**（`store` feature、外部 DB 不要）: セクション分割バイナリスナップショット（`ENG3`）＋事前構築 Flat CSR 索引＋Cold Text Arena＋追記型 CRC32 WAL（`ENW3`）。
- **WASM / 外部 DB 対応**: `default-features = false` で `wasm32` や任意 DB 上のアルゴリズム層として利用可能。

## ライセンス

[MIT](LICENSE)
