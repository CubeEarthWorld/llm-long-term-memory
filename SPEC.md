# LLM One Memory (v0.2) 仕様書

**二重過程・有限減衰・防混入 SNR ハイブリッド・O(1) コールドオープン LLM 記憶エンジン**（Rust パッケージ `llm-one-memory`、ライブラリ `llm_one_memory`、依存クレートは `serde_json` のみ）。

## 1. 原理と数式

- **有限減衰（全記憶種別共通・不死下限なし）**:
  - $R(t) = 2^{-\max(0, \Delta t) / S} \in (0, 1]$（クロック逆行時は $R = 1.0$）。
  - 意識的記憶・不変記憶（`Invariant`）も含め、すべての記憶は長期未使用で有限減衰し、`forget_below_r`（既定 `1e-4` ≒ 13.3 半減期）を下回ると自然消滅対象となる。
  - 初期安定度倍率: `Invariant = 90*S0`、`Semantic = 14*S0`、`Episodic = 14*S0`（`sal=0.5` 時 7 日半減期・約 93 日で自然消滅）、`Assistant = 7*S0`、`Affect = 4*S0`、`Thought = 3*S0`。
- **二段階符号化（無意識＋意識）**:
  - `observe()`: ゼロ LLM の無意識捕捉（重複・裏付け `cos >= 0.96` / 近傍予測誤差 `0.65..0.96` / 差し替え可能な `MemoryPolicy`、デフォルトは言語・単語・文字数非依存）。
  - `remember_explicit()`: 意識的明示保存（`EncodingMode::Explicit`）。
- **4 視点ソースモニタリングと自己汚染防止**:
  - `Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)`。
  - 下位ランクによる上位事実の上書き禁止、`Thought`/`Affect` の安定度上限 `thought_affect_max_stability`（既定 7 日）。用途別に `Config::factual()`（2 視点）・`Config::companion()`（3 視点）・`Config::default()`（4 視点）を提供。
- **防混入 SNR ハイブリッド検索（マルチ記憶想起 `0..=inject_n`）**:
  - **背景分布推定 (`DenseStats`)**: 上位 64 件の下位半分から $(\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}})$ を推定し、`eff_bg = max(mu_bg, cosine_floor)` に対して `margin < min_dense_margin (0.12)` または `z < min_dense_z (3.0)`（`cos < 0.85`）のノイズ帯を `0.0` に遮断。
  - **言語非依存・飽和型クエリ被覆率 BM25**: ストップワード・機能語判定・文字種重み付けを一切持たない一様 Unicode 文字バイグラムに対して、$\frac{r}{r + 4.5}$ による飽和とクエリ被覆率減衰を適用。
  - **ハイブリッド結合**: $\mathrm{rel} = \max(0.60 d + 0.30 l + 0.10 g,\ \mathbf{1}_{l \ge 0.50} \cdot 0.55 l)$、$\mathrm{score} = \mathrm{rel} \cdot w_{\mathrm{persp}} \cdot (\alpha + (1-\alpha)R) \cdot \mathrm{damp}$。既定 `min_score = 0.22`、`relative_score = 0.38`、`inject_n = 5`。
- **対数空間ソフト二層退去**:
  - 残存強度比較は `log2(S) - dt/S`（`exp2()` 不要・アンダーフロー耐性）。無意識上限 `implicit_cap` を先に維持し、全体上限 `capacity` 超過時は減衰済み意識記憶（`R < explicit_decay_evict_r`）や不変記憶も含めて最弱順に退去する。
- **睡眠統合（`dream`）**:
  - Phase 1（未統合の更新記憶）＋ Phase 2（同 `perspective` の密な断片クラスタ `>= dream_cluster_min_size`）を統合。作話ガード（`gist_min_cosine`）と完全可逆 `undo()`/`undo_all()` を保証。

## 2. 物理レイアウト（O(1) コールドオープン `LOM1` + `LMW1` WAL）

- **スナップショット (`LOM1`)**: 固定 128B ヘッダ（CRC32 付）→ 固定幅 `PackedMeta[N]` → `scales[N]` → `tail_norms[N]` → `head_data[N*192]` → `tail_data[N*576]` → `Cold Arena`（テキスト・エンティティ）→ 事前構築 `FlatCsrIndex`（ソート済み 64bit ハッシュ配列、HashMap・再トークン化ゼロ）。
- **追記型 WAL (`LMW1`)**: CRC32 付フレーム追記（O(1) 書込、クラッシュ時の不完全末尾は安全に無視）。`wal_compact_threshold` 超過時に原子的リネームでコンパクション。
- **`open()`**: 128B ヘッダと有限 WAL のみ読込（件数に依存しない **O(1)**）。

## 3. 形式検証（`formal/one_memory_verify.mlw`）

Why3（Z3 / CVC5）にて、有限減衰・クロック逆行耐性・対数空間退去等価性・認識論的階層・自己汚染防止・SNR 防混入ゲート・飽和 BM25 境界・矛盾即時優越・`i32` 内積無オーバーフロー・Cauchy-Schwarz 厳密枝刈り・統合 Undo 恒等性を仕様化・検証する。
