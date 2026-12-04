# LLM One Memory (v0.1)

[English](README.md) | [中文](README.zh.md) | [詳細仕様 (SPEC.md)](SPEC.md)

**LLM One Memory**（`llm-one-memory`）は、形式検証済み・O(1) コールドオープン・二重過程 Int8 ハイブリッド記憶エンジンです。外部データベース不要の純 Rust 製（依存は `serde_json` のみ）で、`wasm32` でも同一コアが動作します。

---

## 主な特徴

- **ゼロ LLM の二段階符号化**: 無意識ストリーム捕捉（`observe`）は 3 帯域顕著性ゲートで雑談を即遮断しつつ重要な事実・予定を自動保存。明示保存（`remember_explicit`）と組み合わせて、通常会話の書き込みコストをゼロに抑えます。
- **雑談混入を防ぐマルチ記憶想起**: 関連記憶がある質問ではスコア順＋MMR 多様性で複数件（既定 `0`〜`5` 件）を想起し、無関係な雑談では **完全沈黙（混入率 ~0%）** を維持します（普段電子工作をしている人の雑談に電子工作の記憶が割り込む現象を構造的に抑止）。
- **人間的な有限忘却（全記憶種別対象）**: 意識的記憶や `Invariant`（重要ルール）も含め、全記憶が $R(t) = 2^{-\max(0,\Delta t)/S} \to 0$ で有限減衰。繰り返し使う記憶は間隔反復で数年〜数十年保持され、長期未使用の記憶は自然に薄れて消滅・退去できます。
- **4 視点ソースモニタリング & 自己汚染防止**: `User` / `Assistant` / `Thought` / `Affect` を分離管理。用途別プリセット（`Config::factual()` 2 視点 / `Config::companion()` 3 視点 / `Config::default()` 4 視点）を提供し、推測（`Thought`）や感情（`Affect`）がユーザーの事実を上書きすることを防ぎます。
- **O(1) コールドオープン永続化（`store` feature）**: セクション分割バイナリスナップショット（`LOM1`）＋事前構築 Flat CSR 索引＋追記型 CRC32 WAL（`LMW1`）。10,000 件 × 768 次元でも **1 ms 未満**で起動します。
- **完全可逆な睡眠統合（`dream`）**: 断片化した予定や更新履歴を統合しつつ、作話ガード（`gist_min_cosine`）と `undo()` / `undo_all()` による完全復元を保証します。

---

## 仕組み・概念

1. **二重過程と認識論的階層（Dual-Process & Source Monitoring）**
   - 毎ターン LLM を呼ばずに、`observe()` が顕著性・重複（`cos >= 0.96`）・近傍更新を高速判定します。
   - 信頼ランク `Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)` により、下位視点による上位事実の上書きを禁止します。
2. **有限減衰と対数空間ソフト二層退去**
   - 想起可能性 $R(t) = 2^{-\max(0,\Delta t)/S}$ に不死下限を置かず、想起・引用ごとの間隔効果で安定度 $S$ が伸長します。
   - 容量超過時は `log2(S) - dt/S` の厳密な対数空間比較で、無意識記憶や減衰済み記憶から順に退去します。
3. **無関係記憶の混入を絶つハイブリッド検索（SNR ゲート＋飽和被覆率 BM25）**
   - 実埋め込みモデル（EmbeddingGemma 等）の異方性による「無関係でもコサイン 0.5〜0.6 になる現象」に対し、上位 64 件の下位半分からクエリごとの背景分布 $(\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}})$ を推定し、ノイズ帯（`margin < 0.12` または `z < 3.0`）を厳密に `0.0` に遮断します。
   - 語彙検索はひらがな機能語バイグラムを除外し、飽和型 BM25 $\frac{r}{r+4.5}$ とクエリ被覆率減衰を適用（「ルール」等の 1 語偶然一致による誤混入を防止しつつ、`ERR_I2C_NACK_0x48` 等のレア識別子は 100% 救出）。
4. **第一原理の O(1) コールドオープン（`LOM1` + `LMW1`）**
   - 起動時は 128B ヘッダと有限 WAL のみ読み込み、検索時に必要なバイナリセクション（Int8 Split-SoA Head 192d / Tail 576d＋事前構築 Flat CSR）だけを遅延ロード。Cauchy-Schwarz 厳密枝刈りで 75% 以上の Tail 計算をスキップし、テキスト本文（Cold Arena）は最終 Top-K 当選分のみ読み込みます。

---

## Mem0 との比較（最新 v0.1）

| 比較項目 | Naive Vector RAG | Mem0（標準構成） | **LLM One Memory (v0.1)** |
| :--- | :--- | :--- | :--- |
| **実行環境・依存** | ベクトル DB + Python/JS | Python + ベクトル DB + グラフ DB + LLM API | **単一 Rust クレート（依存は `serde_json` のみ・外部 DB 不要・WASM 対応）** |
| **書き込み時の LLM 消費** | 0 回 | 1〜2 回 / ターン（抽出＋統合判定） | **0 回（`observe` / `remember_explicit`）**・任意バッチで `dream` |
| **コールドオープン（1万件×768d）** | 約 45 ms 以上 | 外部 DB / ネットワーク接続待ち | **0.7〜0.9 ms（O(1)・128B ヘッダ＋WAL）** |
| **ウォーム検索（1万件×768d）** | 約 5.9 ms（f32 全走査） | 約 50〜300 ms（DB＋通信） | **1.1〜6.5 ms（Int8 Split-SoA＋Cauchy-Schwarz＋Flat CSR）** |
| **ディスク容量（1万件×768d）** | 約 35〜50 MB | 外部 DB 管理 | **10.7 MB（Int8＋Flat CSR＋Cold Arena）** |
| **雑談への無関係記憶混入率 (OIR)** | 10%〜95%（異方性に脆弱） | 固定閾値依存 | **0.0%〜5.0%（低〜高異方性すべてで SNR ゲート＋被覆率 BM25 が抑止）** |
| **複数記憶想起（`0..inject_n`）** | 固定 Top-K（雑談にも詰める） | Top-K | **動的 `0..5` 件（関連質問は複数想起 100%、雑談は 0 件）** |
| **忘却・減衰モデル** | なし（肥大化・FIFO 削除） | 手動削除 / LLM 統合 | **全種別有限減衰 $R(t)=2^{-\Delta t/S}$ ＋対数空間退去** |
| **知識更新・矛盾処理** | 新旧衝突（更新鮮度 0%） | 書込ごとの LLM 判定 | **ゼロ LLM 矛盾即時優越（100%）＋可逆 `dream`** |
| **自己汚染（Anti-Autophagy）防御** | なし（0%） | なし（単一ストリーム） | **4 視点信頼階層（推測・感情が事実を上書き不可・100%）** |
| **形式検証** | なし | なし | **Why3 形式仕様（`formal/one_memory_verify.mlw`）** |

*数値は本リポジトリの再現ベンチマーク（`cargo test --release -- --nocapture`、[full_benchmark_suite.rs](tests/full_benchmark_suite.rs) / [one_memory.rs](tests/one_memory.rs)）の実測値です。*

---

## 使い方

`Cargo.toml` に追加します：

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-long-term-memory", tag = "v0.1" }
```

### 基本例（O(1) 永続ストア）

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;

// 意識的な明示保存（LLM 呼び出し不要）
store.remember_explicit(
    "coding",
    "認証には Ed25519 署名を使う",
    MemoryKind::Invariant,
    1.0,
    &["Auth".into()],
    &vec_f32,
    now,
)?;

// 無意識ストリーム捕捉（雑談は自動フィルタ、重要な予定や事実のみ記録）
store.observe("daily", "来週土曜9時に京都旅行", Perspective::User, &[], &vec2_f32, now)?;

// ハイブリッド想起（関連記憶を 0〜5 件返却。無関係な雑談には 0 件を返す）
let recalled = store.recall("coding", "Ed25519 認証", &q_vec, now, false)?;
```

### WASM / 外部 DB 向け（`default-features = false`）

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-long-term-memory", tag = "v0.1", default-features = false }
```

```rust
use llm_one_memory::{Config, OneMemory};

let mut mem = OneMemory::new(Config::companion())?;
```

## ライセンス

[MIT](LICENSE)
