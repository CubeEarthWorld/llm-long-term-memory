# ENGRAM v2.3 仕様書

**二重過程・有限減衰・O(1) コールドオープン LLM 長期記憶エンジン**（Rust パッケージ `llm-long-term-memory`、ライブラリ `engram`、依存クレートは `serde_json` のみ）。

## 1. 原理と数式

- **有限減衰（全記憶種別共通・不死下限なし）**:
  - $R(t) = 2^{-\max(0, \Delta t) / S} \in (0, 1]$（クロック逆行時は $R = 1.0$）。
  - 意識的記憶・不変記憶（`Invariant`）も含め、すべての記憶は長期未使用で有限減衰し、`forget_below_r`（既定 `1e-4` ≒ 13.3 半減期）を下回ると自然消滅対象となる。
  - 初期安定度倍率: `Invariant = 90*S0`、`Semantic = 14*S0`、`Assistant = 7*S0`、`Affect = 4*S0`、`Thought = 3*S0`、`Episodic = 2–3*S0`。
- **二段階符号化（無意識＋意識）**:
  - `observe()`: ゼロ LLM の 3 帯域顕著性ゲート（ノイズ即遮断 / 重複・裏付け `cos >= 0.96` / 近傍予測誤差 `0.65..0.96`）。
  - `remember_explicit()`: 意識的明示保存（`EncodingMode::Explicit`）。
- **4 視点ソースモニタリングと自己食作用防止**:
  - `Thought(0) < Affect(1) < Assistant(2) < ImplicitUser(3) < Explicit(4) < Invariant(5)`。
  - 下位ランクによる上位事実の上書き禁止、`Thought`/`Affect` の安定度上限 `thought_affect_max_stability`（既定 7 日）。用途別に `Config::factual()`（2 視点）・`Config::companion()`（3 視点）・`Config::default()`（4 視点）を提供。
- **対比活性化 ACT-R ハイブリッド検索**:
  - クエリ適応型対比活性化 $d_c = \mathrm{clamp}((\cos - \cos_{\mathrm{bg}}) / \max(0.05, \cos_{\mathrm{top}} - \cos_{\mathrm{bg}}), 0, 1)$
  - 非クリップ凸結合 $\mathrm{rel} = 0.60 d_c + 0.30 l_{\mathrm{BM25}} + 0.10 g_{\mathrm{graph}}$
  - 節度ある ACT-R 変調＋矛盾減衰 $\mathrm{score} = \mathrm{rel} \cdot w_{\mathrm{ns}} \cdot w_{\mathrm{persp}} \cdot (\alpha + (1-\alpha)R) \cdot \mathrm{damp}$
- **対数空間ソフト二層退去**:
  - 残存強度比較は `log2(S) - dt/S`（`exp2()` 不要・アンダーフロー耐性）。無意識上限 `implicit_cap` を先に維持し、全体上限 `capacity` 超過時は減衰済み意識記憶（`R < explicit_decay_evict_r`）や不変記憶も含めて最弱順に退去する。
- **睡眠統合（`dream`）**:
  - Phase 1（未統合の更新記憶）＋ Phase 2（同 `(namespace, perspective)` の密な断片クラスタ `>= dream_cluster_min_size`）を統合。作話ガード（`gist_min_cosine`）と完全可逆 `undo()`/`undo_all()` を保証。

## 2. 物理レイアウト（O(1) コールドオープン `ENG3` + `ENW3` WAL）

- **スナップショット (`ENG3`)**: 固定 128B ヘッダ（CRC32 付）→ 固定幅 `PackedMeta[N]` → `scales[N]` → `tail_norms[N]` → `head_data[N*192]` → `tail_data[N*576]` → `Cold Arena`（テキスト・エンティティ）→ 事前構築 `FlatCsrIndex`（ソート済み 64bit ハッシュ配列、HashMap・再トークン化ゼロ）。
- **追記型 WAL (`ENW3`)**: CRC32 付フレーム追記（O(1) 書込、クラッシュ時の不完全末尾は安全に無視）。`wal_compact_threshold` 超過時に原子的リネームでコンパクション。
- **`open()`**: 128B ヘッダと有限 WAL のみ読込（件数に依存しない **O(1)**）。

## 3. 形式検証（`formal/engram_v23_verify.mlw`）

Docker Why3 1.8.0（Z3 / CVC5）にて、有限減衰・クロック逆行耐性・対数空間退去等価性・認識論的階層・自己食作用防止・対比活性化・矛盾即時優越・`i32` 内積無オーバーフロー・Cauchy-Schwarz 厳密枝刈り・統合 Undo 恒等性を機械証明する。
