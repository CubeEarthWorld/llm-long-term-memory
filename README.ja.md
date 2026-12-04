# LLM One Memory (v0.2)

[English](README.md) | [中文](README.zh.md) | [詳細仕様 (SPEC.md)](SPEC.md)

**LLM One Memory**（`llm-one-memory`）は、形式検証済み・O(1) コールドオープン・二重過程 Int8 ハイブリッド記憶エンジンです。外部データベース不要の純 Rust 製（依存は `serde_json` のみ）で、`wasm32` でも同一コアが動作します。

---

## 主な特徴

- **ゼロ LLM の二段階符号化**: 無意識ストリーム捕捉（`observe`）は特定言語・キーワード・文字数に依存せず、ベクトル重複強化と差し替え可能な `MemoryPolicy` で動作します。明示保存（`remember_explicit`）と組み合わせて、通常会話の書き込みコストをゼロに抑えます。
- **雑談混入を防ぐマルチ記憶想起**: 関連記憶がある質問ではスコア順＋MMR 多様性で複数件（既定 `0`〜`5` 件）を想起し、無関係な雑談では **完全沈黙（混入率 ~0%）** を維持します（普段電子工作をしている人の雑談に電子工作の記憶が割り込む現象を構造的に抑止）。
- **人間的な有限忘却（全記憶種別対象）**: 意識的記憶や `Invariant`（重要ルール）も含め、全記憶が $R(t) = 2^{-\max(0,\Delta t)/S} \to 0$ で有限減衰。繰り返し使う記憶は間隔反復で数年〜数十年保持され、長期未使用の記憶は自然に薄れて消滅・退去できます。
- **4 視点ソースモニタリング & 自己汚染防止**: `User` / `Assistant` / `Thought` / `Affect` を分離管理。用途別プリセット（`Config::factual()` 2 視点 / `Config::companion()` 3 視点 / `Config::default()` 4 視点）を提供し、推測（`Thought`）や感情（`Affect`）がユーザーの事実を上書きすることを防ぎます。
- **O(1) コールドオープン永続化（`MemoryStore`）**: セクション分割バイナリスナップショット（`LOM1`）＋事前構築 Flat CSR 索引＋追記型 CRC32 WAL（`LMW1`）。10,000 件 × 768 次元でも **1 ms 未満**で起動し、任意の埋め込み次元数（`1..=16_384` および Matryoshka 異次元プレフィックス検索）に対応します。
- **完全可逆な睡眠統合（`dream`）**: 断片化した予定や更新履歴を統合しつつ、作話ガード（`gist_min_cosine`）と `undo()` / `undo_all()` による完全復元を保証します。

---

## 仕組み・概念

1. **二重過程と認識論的階層（Dual-Process & Source Monitoring）**
   - 毎ターン LLM を呼ばずに、`observe()` が重複強化（`cos >= 0.96`）・裏付け昇格・差し替え可能な `MemoryPolicy` ゲートを高速実行します（デフォルトは完全に言語・単語非依存）。
   - 信頼ランク `Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)` により、下位視点による上位事実の上書きを禁止します。
2. **有限減衰と対数空間ソフト二層退去**
   - 想起可能性 $R(t) = 2^{-\max(0,\Delta t)/S}$ に不死下限を置かず、想起・引用ごとの間隔効果で安定度 $S$ が伸長します。
   - 容量超過時は `log2(S) - dt/S` の厳密な対数空間比較で、無意識記憶や減衰済み記憶から順に退去します。
3. **無関係記憶の混入を絶つハイブリッド検索（SNR ゲート＋飽和被覆率 BM25）**
   - 実埋め込みモデル（EmbeddingGemma 等）の異方性による「無関係でもコサイン 0.5〜0.6 になる現象」に対し、上位 64 件の下位半分からクエリごとの背景分布 $(\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}})$ を推定し、ノイズ帯（`margin < 0.12` または `z < 3.0`）を厳密に `0.0` に遮断します。
   - 語彙検索は言語非依存の一様 Unicode 文字バイグラムと飽和型 BM25 $\frac{r}{r+4.5}$・クエリ被覆率減衰のみで構成し、機能語リスト・ひらがな判定・文字種別重み付けを一切持たず IDF の統計的性質のみで動作します。
4. **第一原理の O(1) コールドオープン（`LOM1` + `LMW1`）**
   - 起動時は 128B ヘッダと有限 WAL のみ読み込み、検索時に必要なバイナリセクション（Int8 Split-SoA Head 192d / Tail 576d＋事前構築 Flat CSR）だけを遅延ロード。Cauchy-Schwarz 厳密枝刈りで 75% 以上の Tail 計算をスキップし、テキスト本文（Cold Arena）は最終 Top-K 当選分のみ読み込みます。

---

## ベンチマーク比較（最新 v0.2）

### 1. 5 スイート総合比較 & 10,000 件 × 768 次元スケール

| 対象 | LLM/書込 | 3000年想起 | 有限減衰 | 雑談混入率 (L / M / H) | 複数想起 / 適合率 | 更新 / 多段 / 希少ID | 自己汚染 / Undo | コールド起動 | ウォーム検索 | メモリ/容量 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Naive Vector RAG | 0.0 | 0.0% | FAIL | 10.0% / 60.0% / 95.0% | 100% / 100% / 100% | 0% / 0% / 0% | 0% / FAIL | 45.00 ms | 6.57 ms | 30.2 MB |
| Classic Hybrid | 0.0 | 100.0% | FAIL | 75.0% / 85.0% / 100.0% | 100% / 100% / 100% | 0% / 100% / 100% | 50% / FAIL | 42.10 ms | 8.40 ms | 31.7 MB |
| Mem0 Baseline (Vector+LLM) | 2.0 | 100.0% | FAIL | 0.0% / 10.0% / 25.0% | 100% / 100% / 100% | 100% / 0% / 0% | 0% / FAIL | 50.00 ms | 8.07 ms | 30.8 MB |
| **LLM One Memory (v0.2)** | **0.0** | **100.0%** | **PASS** | **0.0% / 0.0% / 5.0%** | **100% / 100% / 100%** | **100% / 100% / 100%** | **100% / PASS** | **0.88 ms** | **2.28 ms** | **10.1 MB** |

### 2. 実埋め込みモデル（EmbeddingGemma 2 / Docker Ollama）自作ベンチマーク & 公開 LoCoMo（3 会話 / 1,451 ターン / 383 QA）

| 対象 | 自作 OIR (↓) | 自作 MRec / MHit / Prec | 50年 / 減衰 / 更新 / 自己汚染 / 希少ID | LoCoMo EvRec@5 | LoCoMo EvHit@5 | 平均検索 | 書込 (1,451件) | 容量/会話 |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Naive Vector RAG (0.35) | 100.0% | 86.7% / 80.0% / 52.0% | FAIL / FAIL / FAIL / PASS / PASS | 48.4% | 53.5% | 0.441 ms | 1.7 ms | 1,539.2 KB |
| Classic Hybrid | 100.0% | 93.3% / 100.0% / 56.0% | PASS / FAIL / FAIL / PASS / PASS | 56.3% | 61.9% | 0.590 ms | 2.2 ms | 1,543.0 KB |
| Mem0 Baseline (0.45+LLM) | 100.0% | 86.7% / 80.0% / 52.0% | PASS / FAIL / PASS / FAIL / PASS | 48.6% | 53.5% | 0.408 ms | 218.6 ms | 1,424.3 KB |
| **LLM One Memory (v0.2)** | **15.0%** | **93.3% / 100.0% / 85.3%** | **PASS / PASS / PASS / PASS / PASS** | **52.2%** | **57.7%** | **0.393 ms** | **114.5 ms** | **653.7 KB** |

*数値は本リポジトリの再現ベンチマーク（`cargo test --release -- --nocapture`、[full_benchmark_suite.rs](tests/full_benchmark_suite.rs) / [one_memory.rs](tests/one_memory.rs)）および [real_embed_bench.rs](examples/real_embed_bench.rs) の実測値です。形式仕様（`formal/one_memory_verify.mlw`）は Why3 + Z3 にて 30/30 Valid 検証済みです。*

---

## 使い方

`Cargo.toml` に追加します：

```toml
[dependencies]
llm-one-memory = { git = "https://github.com/CubeEarthWorld/llm-one-memory", tag = "v0.2" }
```

### 基本例（O(1) 永続ストア）

```rust
use llm_one_memory::{Config, MemoryKind, MemoryStore, Perspective};

let mut store = MemoryStore::open("memory.lom".as_ref(), Config::factual())?;

// 意識的な明示保存（LLM 呼び出し不要）
store.remember_explicit(
    "認証には Ed25519 署名を使う",
    MemoryKind::Invariant,
    1.0,
    &["Auth".into()],
    &vec_f32,
    now,
)?;

// 無意識ストリーム捕捉（名前空間タグなし・言語・単語ヒューリスティックなし）
store.observe("来週土曜9時に京都旅行", Perspective::User, &[], &vec2_f32, now)?;

// ハイブリッド想起（関連記憶を 0〜5 件返却。無関係な雑談には 0 件を返す）
let recalled = store.recall("Ed25519 認証", &q_vec, now, false)?;
```

## ライセンス

[MIT](LICENSE)
