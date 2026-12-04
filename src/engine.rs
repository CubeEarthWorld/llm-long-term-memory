//! Core LLM One Memory engine:
//! - Dual-process encoding: zero-LLM unconscious `observe()` + conscious `remember_explicit()`.
//! - 4-perspective source monitoring (`User` / `Assistant` / `Thought` / `Affect`) with presets &
//!   Why3-verified `EpistemicHierarchy` + `GroundedPromotion` (anti-autophagy).
//! - Human finite decay for ALL memory kinds (`R(t) = 2^(-max(0, dt)/S) -> 0`, NO immortal floor):
//!   conscious/invariant traces start far stronger and resist premature eviction, yet naturally fade
//!   under prolonged disuse and can be evicted when capacity is truly exhausted.
//! - Query-Adaptive Contrastive Activation + Zero-String BM25 + 1-hop Entity Graph + Gentle ACT-R
//!   (`0.88 + 0.12*R`) + Conflict-Freshness Dominance.
//! - Phase 1 (labile update) + Phase 2 (dense topic/schedule fragment) `dream()` with confabulation
//!   guard & exact `undo()`/`undo_all()`.

use crate::dream::{DreamAction, DreamDecision, DreamMember, DreamRequest};
use crate::index::{HybridIndex, extract_entities, fnv1a_64};
use crate::quant::{FlatInt8Slab, QuantVec};
use crate::time::fmt_local;
use std::collections::{HashMap, HashSet};

pub const DAY: f64 = 86_400.0;
pub const YEAR: f64 = 365.0 * DAY;
pub const DEFAULT_THOUGHT_CAP: f64 = 7.0 * DAY;

/// Memory kind determines initial stability multiplier and eviction resilience.
/// Unlike older rigid designs, ALL kinds obey finite human decay `R(t) = 2^(-dt/S) -> 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemoryKind {
    /// Everyday episode/event: decays naturally.
    Episodic = 0,
    /// Consolidated / semantic knowledge: decays slowly.
    Semantic = 1,
    /// Core rule / allergy / critical constraint: starts with very high stability (90d half-life)
    /// and strong eviction resilience, yet still decays naturally under multi-year total disuse.
    Invariant = 2,
}

impl MemoryKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Semantic,
            2 => Self::Invariant,
            _ => Self::Episodic,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Invariant => "invariant",
        }
    }
}

/// Cognitive source perspective (prevents source-monitoring confusion / self-hallucination).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Perspective {
    /// Internal AI reasoning, hypotheses, open questions.
    Thought = 0,
    /// Emotional / affective / relational state.
    Affect = 1,
    /// What the AI said, explained, recommended, or promised.
    Assistant = 2,
    /// What the user stated, decided, or experienced.
    User = 3,
}

impl Perspective {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Thought,
            1 => Self::Affect,
            2 => Self::Assistant,
            _ => Self::User,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Thought => "thought",
            Self::Affect => "affect",
            Self::Assistant => "said",
            Self::User => "user",
        }
    }
}

/// Dual-process encoding mode (unconscious stream capture vs conscious explicit save).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EncodingMode {
    Implicit = 0,
    Explicit = 1,
}

impl EncodingMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Explicit,
            _ => Self::Implicit,
        }
    }
}

/// Why3 `EpistemicHierarchy` trust rank (`0..=5`).
#[inline]
pub fn epistemic_rank(p: Perspective, mode: EncodingMode, kind: MemoryKind) -> u8 {
    if kind == MemoryKind::Invariant {
        return 5;
    }
    if mode == EncodingMode::Explicit {
        return 4;
    }
    match p {
        Perspective::Thought => 0,
        Perspective::Affect => 1,
        Perspective::Assistant => 2,
        Perspective::User => 3,
    }
}

/// Lower rank never auto-supersedes higher rank; `Thought`/`Affect` never auto-supersede.
#[inline]
pub fn can_supersede(new_rank: u8, old_rank: u8) -> bool {
    new_rank >= old_rank && new_rank >= 2
}

/// Pluggable domain policy for unconscious salience, update detection, and perspective gating.
pub trait MemoryPolicy: Send + Sync {
    fn accept_perspective(&self, _perspective: Perspective) -> bool {
        true
    }

    fn salience(&self, text: &str, perspective: Perspective, entities: &[String]) -> f64 {
        default_salience(text, perspective, entities)
    }

    fn is_update(&self, text: &str) -> bool {
        default_is_update(text)
    }
}

/// Built-in zero-dependency Japanese + English heuristic policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultPolicy;

impl MemoryPolicy for DefaultPolicy {}

/// Configuration for LLM One Memory (validated against all Why3 preconditions).
#[derive(Clone, Debug)]
pub struct Config {
    pub capacity: usize,
    /// Soft cap on unconscious (`Implicit`) traces before implicit-tier eviction triggers.
    pub implicit_cap: usize,
    pub initial_stability: f64,
    pub spacing_gain: f64,
    pub max_stability: f64,
    /// Stability cap for `Thought` / `Affect` traces (Why3 `GroundedPromotion`, default 7 days).
    pub thought_affect_max_stability: f64,
    pub grace_period: f64,
    /// Retrievability threshold below which ANY trace (including conscious/invariant) naturally vanishes
    /// during `prune_decayed()` / compaction (`0.0` disables natural auto-prune; default `1e-4` ≈ 13.3 half-lives).
    pub forget_below_r: f64,
    /// Retrievability threshold below which conscious/invariant traces lose eviction shielding against
    /// incoming writes when capacity is full (default `0.05` ≈ 4.3 half-lives of disuse).
    pub explicit_decay_evict_r: f64,
    pub cosine_floor: f64,
    /// Minimum cosine excess above background noise mean required for dense activation (anti-intrusion gate).
    pub min_dense_margin: f64,
    /// Minimum z-score `(cos - eff_bg) / sigma_bg` above background spread required for dense activation.
    pub min_dense_z: f64,
    pub alpha: f64,
    pub w_dense: f64,
    pub w_lexical: f64,
    pub w_graph: f64,
    pub cross_ns_weight: f64,
    pub theta_supersede: f64,
    pub theta_supersede_entity: f64,
    pub conflict_damp: f64,
    pub gate_dup_cos: f64,
    pub gate_update_cos: f64,
    pub gate_min_salience: f64,
    pub gate_novel_salience: f64,
    pub gate_semantic_salience: f64,
    pub dream_cluster_cos: f64,
    pub dream_cluster_min_size: usize,
    pub dream_budget: usize,
    pub gist_min_cosine: f64,
    pub inject_n: usize,
    pub max_thought_affect_per_recall: usize,
    pub enabled_perspectives: [bool; 4],
    pub perspective_weights: [f64; 4],
    pub mmr_lambda: f64,
    pub min_score: f64,
    pub relative_score: f64,
    pub text_max: usize,
    pub budget_chars: usize,
    /// WAL delta entries before `MemoryStore` auto-compacts into the flat snapshot.
    pub wal_compact_threshold: usize,
    pub ns_quotas: HashMap<String, usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            capacity: 100_000,
            implicit_cap: 35_000,
            initial_stability: DAY,
            spacing_gain: 3.0,
            max_stability: 10.0 * YEAR,
            thought_affect_max_stability: DEFAULT_THOUGHT_CAP,
            grace_period: 3.0 * DAY,
            forget_below_r: 1e-4,
            explicit_decay_evict_r: 0.05,
            cosine_floor: 0.35,
            min_dense_margin: 0.12,
            min_dense_z: 3.0,
            alpha: 0.88,
            w_dense: 0.60,
            w_lexical: 0.30,
            w_graph: 0.10,
            cross_ns_weight: 0.70,
            theta_supersede: 0.66,
            theta_supersede_entity: 0.56,
            conflict_damp: 0.35,
            gate_dup_cos: 0.96,
            gate_update_cos: 0.65,
            gate_min_salience: 0.30,
            gate_novel_salience: 0.45,
            gate_semantic_salience: 0.85,
            dream_cluster_cos: 0.65,
            dream_cluster_min_size: 3,
            dream_budget: 5,
            gist_min_cosine: 0.50,
            inject_n: 5,
            max_thought_affect_per_recall: 2,
            enabled_perspectives: [true, true, true, true],
            perspective_weights: [0.85, 0.90, 0.92, 1.00],
            mmr_lambda: 0.08,
            min_score: 0.22,
            relative_score: 0.45,
            text_max: 512,
            budget_chars: 2048,
            wal_compact_threshold: 256,
            ns_quotas: HashMap::new(),
        }
    }
}

impl Config {
    /// 2-perspective preset (`User` + `Assistant`): coding, scheduling, factual QA.
    pub fn factual() -> Self {
        Self {
            enabled_perspectives: [false, false, true, true],
            max_thought_affect_per_recall: 0,
            ..Self::default()
        }
    }

    /// 3-perspective preset (`User` + `Assistant` + `Affect`): companion / daily assistant.
    pub fn companion() -> Self {
        Self {
            enabled_perspectives: [false, true, true, true],
            ..Self::default()
        }
    }

    pub fn to_json(&self) -> Result<String, String> {
        let val = serde_json::json!({
            "capacity": self.capacity,
            "implicit_cap": self.implicit_cap,
            "initial_stability": self.initial_stability,
            "spacing_gain": self.spacing_gain,
            "max_stability": self.max_stability,
            "thought_affect_max_stability": self.thought_affect_max_stability,
            "grace_period": self.grace_period,
            "forget_below_r": self.forget_below_r,
            "explicit_decay_evict_r": self.explicit_decay_evict_r,
            "cosine_floor": self.cosine_floor,
            "alpha": self.alpha,
            "w_dense": self.w_dense,
            "w_lexical": self.w_lexical,
            "w_graph": self.w_graph,
            "cross_ns_weight": self.cross_ns_weight,
            "theta_supersede": self.theta_supersede,
            "theta_supersede_entity": self.theta_supersede_entity,
            "conflict_damp": self.conflict_damp,
            "gate_dup_cos": self.gate_dup_cos,
            "gate_update_cos": self.gate_update_cos,
            "gate_min_salience": self.gate_min_salience,
            "gate_novel_salience": self.gate_novel_salience,
            "gate_semantic_salience": self.gate_semantic_salience,
            "dream_cluster_cos": self.dream_cluster_cos,
            "dream_cluster_min_size": self.dream_cluster_min_size,
            "dream_budget": self.dream_budget,
            "gist_min_cosine": self.gist_min_cosine,
            "inject_n": self.inject_n,
            "max_thought_affect_per_recall": self.max_thought_affect_per_recall,
            "enabled_perspectives": self.enabled_perspectives,
            "perspective_weights": self.perspective_weights,
            "mmr_lambda": self.mmr_lambda,
            "min_score": self.min_score,
            "relative_score": self.relative_score,
            "text_max": self.text_max,
            "budget_chars": self.budget_chars,
            "wal_compact_threshold": self.wal_compact_threshold,
            "ns_quotas": self.ns_quotas,
        });
        serde_json::to_string_pretty(&val).map_err(|e| e.to_string())
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let obj = v.as_object().ok_or("config JSON must be an object")?;
        let mut cfg = Self::default();
        let get_u = |k: &str, dst: &mut usize| -> Result<(), String> {
            if let Some(x) = obj.get(k) {
                *dst = x.as_u64().ok_or_else(|| format!("{k} must be an integer"))? as usize;
            }
            Ok(())
        };
        let get_f = |k: &str, dst: &mut f64| -> Result<(), String> {
            if let Some(x) = obj.get(k) {
                *dst = x.as_f64().ok_or_else(|| format!("{k} must be a number"))?;
            }
            Ok(())
        };
        get_u("capacity", &mut cfg.capacity)?;
        get_u("implicit_cap", &mut cfg.implicit_cap)?;
        if obj.contains_key("capacity") && !obj.contains_key("implicit_cap") && cfg.implicit_cap >= cfg.capacity {
            cfg.implicit_cap = (cfg.capacity / 2).max(1);
        }
        get_f("initial_stability", &mut cfg.initial_stability)?;
        get_f("spacing_gain", &mut cfg.spacing_gain)?;
        get_f("max_stability", &mut cfg.max_stability)?;
        get_f("thought_affect_max_stability", &mut cfg.thought_affect_max_stability)?;
        get_f("grace_period", &mut cfg.grace_period)?;
        get_f("forget_below_r", &mut cfg.forget_below_r)?;
        get_f("explicit_decay_evict_r", &mut cfg.explicit_decay_evict_r)?;
        get_f("cosine_floor", &mut cfg.cosine_floor)?;
        get_f("min_dense_margin", &mut cfg.min_dense_margin)?;
        get_f("min_dense_z", &mut cfg.min_dense_z)?;
        get_f("alpha", &mut cfg.alpha)?;
        get_f("w_dense", &mut cfg.w_dense)?;
        get_f("w_lexical", &mut cfg.w_lexical)?;
        get_f("w_graph", &mut cfg.w_graph)?;
        get_f("cross_ns_weight", &mut cfg.cross_ns_weight)?;
        get_f("theta_supersede", &mut cfg.theta_supersede)?;
        get_f("theta_supersede_entity", &mut cfg.theta_supersede_entity)?;
        get_f("conflict_damp", &mut cfg.conflict_damp)?;
        get_f("gate_dup_cos", &mut cfg.gate_dup_cos)?;
        get_f("gate_update_cos", &mut cfg.gate_update_cos)?;
        get_f("gate_min_salience", &mut cfg.gate_min_salience)?;
        get_f("gate_novel_salience", &mut cfg.gate_novel_salience)?;
        get_f("gate_semantic_salience", &mut cfg.gate_semantic_salience)?;
        get_f("dream_cluster_cos", &mut cfg.dream_cluster_cos)?;
        get_u("dream_cluster_min_size", &mut cfg.dream_cluster_min_size)?;
        get_u("dream_budget", &mut cfg.dream_budget)?;
        get_f("gist_min_cosine", &mut cfg.gist_min_cosine)?;
        get_u("inject_n", &mut cfg.inject_n)?;
        get_u("max_thought_affect_per_recall", &mut cfg.max_thought_affect_per_recall)?;
        get_f("mmr_lambda", &mut cfg.mmr_lambda)?;
        get_f("min_score", &mut cfg.min_score)?;
        get_f("relative_score", &mut cfg.relative_score)?;
        get_u("text_max", &mut cfg.text_max)?;
        get_u("budget_chars", &mut cfg.budget_chars)?;
        get_u("wal_compact_threshold", &mut cfg.wal_compact_threshold)?;
        if let Some(arr) = obj.get("enabled_perspectives") {
            let a = arr.as_array().ok_or("enabled_perspectives must be a 4-bool array")?;
            if a.len() != 4 {
                return Err("enabled_perspectives must have length 4".into());
            }
            for (i, item) in a.iter().enumerate() {
                cfg.enabled_perspectives[i] = item.as_bool().ok_or("enabled_perspectives entries must be bool")?;
            }
        }
        if let Some(arr) = obj.get("perspective_weights") {
            let a = arr.as_array().ok_or("perspective_weights must be a 4-number array")?;
            if a.len() != 4 {
                return Err("perspective_weights must have length 4".into());
            }
            for (i, item) in a.iter().enumerate() {
                cfg.perspective_weights[i] = item.as_f64().ok_or("perspective_weights entries must be number")?;
            }
        }
        if let Some(q) = obj.get("ns_quotas") {
            let qo = q.as_object().ok_or("ns_quotas must be an object")?;
            for (k, val) in qo {
                let n = val.as_u64().ok_or_else(|| format!("ns_quotas.{k} must be an integer"))? as usize;
                cfg.ns_quotas.insert(k.clone(), n);
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.capacity < 2 {
            return Err("capacity must be >= 2".into());
        }
        if self.implicit_cap == 0 || self.implicit_cap >= self.capacity {
            return Err("implicit_cap must be in 1..capacity".into());
        }
        let reals = [
            self.initial_stability,
            self.spacing_gain,
            self.max_stability,
            self.thought_affect_max_stability,
            self.grace_period,
            self.forget_below_r,
            self.explicit_decay_evict_r,
            self.cosine_floor,
            self.min_dense_margin,
            self.min_dense_z,
            self.alpha,
            self.w_dense,
            self.w_lexical,
            self.w_graph,
            self.cross_ns_weight,
            self.theta_supersede,
            self.theta_supersede_entity,
            self.conflict_damp,
            self.gate_dup_cos,
            self.gate_update_cos,
            self.gate_min_salience,
            self.gate_novel_salience,
            self.gate_semantic_salience,
            self.dream_cluster_cos,
            self.gist_min_cosine,
            self.mmr_lambda,
            self.min_score,
            self.relative_score,
            self.perspective_weights[0],
            self.perspective_weights[1],
            self.perspective_weights[2],
            self.perspective_weights[3],
        ];
        if reals.iter().any(|x| !x.is_finite()) {
            return Err("all real config parameters must be finite".into());
        }
        if !(0.0..1.0).contains(&self.cosine_floor) {
            return Err("cosine_floor must be in [0, 1)".into());
        }
        if !(0.0..1.0).contains(&self.min_dense_margin) || self.min_dense_z < 0.0 {
            return Err("min_dense_margin must be in [0, 1) and min_dense_z >= 0".into());
        }
        if !(0.0..=1.0).contains(&self.alpha) || !(0.0..=1.0).contains(&self.cross_ns_weight) {
            return Err("alpha and cross_ns_weight must be in [0, 1]".into());
        }
        if !(0.0..1.0).contains(&self.forget_below_r) || !(0.0..=1.0).contains(&self.explicit_decay_evict_r) {
            return Err("decay thresholds must be in [0, 1)".into());
        }
        if self.max_stability < 1.0 || self.initial_stability <= 0.0 || self.initial_stability > self.max_stability {
            return Err("invalid stability bounds".into());
        }
        if self.thought_affect_max_stability < 1.0 || self.thought_affect_max_stability > self.max_stability {
            return Err("thought_affect_max_stability must be in [1.0, max_stability]".into());
        }
        if self.perspective_weights.iter().any(|&w| !(0.0..=1.0).contains(&w)) {
            return Err("perspective_weights must each be in [0.0, 1.0]".into());
        }
        if !(0.0..=1.0).contains(&self.theta_supersede)
            || !(0.0..=1.0).contains(&self.theta_supersede_entity)
            || !(0.0..=1.0).contains(&self.dream_cluster_cos)
        {
            return Err("supersede and dream cluster cosine thresholds must be in [0.0, 1.0]".into());
        }
        if !(0.0..=1.0).contains(&self.gate_min_salience)
            || !(0.0..=1.0).contains(&self.gate_novel_salience)
            || !(0.0..=1.0).contains(&self.gate_semantic_salience)
        {
            return Err("salience gate thresholds must be in [0.0, 1.0]".into());
        }
        let w_sum = self.w_dense + self.w_lexical + self.w_graph;
        if (w_sum - 1.0).abs() > 1e-6 || self.w_dense < 0.0 || self.w_lexical < 0.0 || self.w_graph < 0.0 {
            return Err("hybrid weights must be non-negative and sum to 1.0".into());
        }
        if !(0.0..=0.45).contains(&self.conflict_damp) {
            return Err("conflict_damp must be in [0, 0.45]".into());
        }
        let quota_sum: usize = self.ns_quotas.values().sum();
        if quota_sum > self.capacity {
            return Err(format!("sum of namespace quotas ({quota_sum}) exceeds capacity ({})", self.capacity));
        }
        Ok(())
    }
}

/// One memory trace record (vector stored separately in the Int8 Split-SoA slab).
#[derive(Clone, Debug)]
pub struct Trace {
    pub id: u64,
    pub namespace: String,
    pub text: String,
    pub perspective: Perspective,
    pub encoding: EncodingMode,
    pub kind: MemoryKind,
    pub created_at: i64,
    pub tz: String,
    pub last_recall: i64,
    pub stability: f64,
    pub consolidated: bool,
    pub entities: Vec<String>,
    pub supersedes: Option<u64>,
    pub model_id: String,
}

#[derive(Clone, Debug)]
pub enum ObserveOutcome {
    FilteredOut,
    Reinforced { id: u64, promoted: bool },
    Encoded { id: u64, superseded: Option<u64>, evicted: Vec<u64> },
}

#[derive(Clone, Debug)]
pub struct Recalled {
    pub id: u64,
    pub namespace: String,
    pub perspective: Perspective,
    pub encoding: EncodingMode,
    pub kind: MemoryKind,
    pub text: String,
    pub score: f64,
    pub dense: f64,
    pub lexical: f64,
    pub graph: f64,
    pub retrievability: f64,
    pub damped: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Recall {
    pub pack_text: String,
    pub items: Vec<Recalled>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub records: usize,
    pub implicit: usize,
    pub labile: usize,
    pub stale: usize,
}

/// Complete reversible consolidation record (including Int8 vectors & incoming supersede edges).
#[derive(Clone, Debug)]
pub struct ConsolidationReport {
    pub action: DreamAction,
    pub absorbed: Vec<(Trace, QuantVec)>,
    pub incoming_supersedes: Vec<(u64, u64)>,
    pub gists: Vec<u64>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct Exposure {
    activation: f64,
    retrievability: f64,
}

/// Calibrated background cosine distribution for Signal-to-Noise Contrastive Activation.
/// Prevents anisotropic dense embeddings from inflating off-topic noise to 1.0 during small talk.
#[derive(Clone, Copy, Debug)]
pub struct DenseStats {
    pub cosine_floor: f64,
    pub eff_bg: f64,
    pub sigma_bg: f64,
    pub adaptive_bg: bool,
}

/// Estimates query-specific background anisotropy `(mu_bg, sigma_bg)` from the lower half of sorted
/// descending dense scores (`ranks m/2..m`) when `m >= 16`, so up to `m/2` relevant hits never
/// pollute the background estimate.
pub fn compute_dense_stats(desc_cosines: &[f64], cosine_floor: f64) -> DenseStats {
    if desc_cosines.len() < 16 {
        return DenseStats {
            cosine_floor,
            eff_bg: cosine_floor,
            sigma_bg: 0.015,
            adaptive_bg: false,
        };
    }
    let tail = &desc_cosines[desc_cosines.len() / 2..];
    let n = tail.len() as f64;
    let mu = tail.iter().copied().sum::<f64>() / n;
    let var = tail.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / n;
    let sigma = var.sqrt().max(0.015);
    DenseStats {
        cosine_floor,
        eff_bg: mu.max(cosine_floor),
        sigma_bg: sigma,
        adaptive_bg: true,
    }
}

impl DenseStats {
    /// Signal-to-Noise calibrated dense activation in `[0, 1]` (Why3 verified):
    /// - Rejects random background-cone noise (`margin < min_margin || z < min_z`) to exact `0.0`
    ///   unless cosine is overwhelmingly strong (`>= 0.85`, e.g. homogeneous single-topic store).
    /// - Scales genuine outliers by excess over `eff_bg` relative to `(1 - eff_bg)` so multiple
    ///   relevant memories (`#1..#5`) all stay active without noise inflation.
    #[inline]
    pub fn activate(&self, cos: f64, min_margin: f64, min_z: f64) -> f64 {
        if !cos.is_finite() || cos <= self.eff_bg {
            return 0.0;
        }
        let c = cos.min(1.0);
        if !self.adaptive_bg {
            return (((c - self.eff_bg) / (1.0 - self.eff_bg).max(0.10)) * 1.55).clamp(0.0, 1.0);
        }
        let margin = c - self.eff_bg;
        let z = margin / self.sigma_bg;
        let strong_abs = c >= 0.85;
        if !strong_abs && (margin < min_margin || z < min_z) {
            return 0.0;
        }
        let excess = (margin / (1.0 - self.eff_bg).max(0.10)).clamp(0.0, 1.0);
        let z_conf = ((z - (min_z - 1.0).max(0.0)) / 2.5).clamp(0.0, 1.0);
        let snr = (excess * (0.45 + 0.55 * z_conf) * 1.65).clamp(0.0, 1.0);
        if strong_abs {
            let abs_sig = ((c - self.cosine_floor) / (1.0 - self.cosine_floor).max(0.10)).clamp(0.0, 1.0);
            snr.max(abs_sig)
        } else {
            snr
        }
    }
}

/// Monotone bounded hybrid relevance combining dense, saturated BM25, and saturated 1-hop graph.
/// Strong exact/rare lexical matches (`l >= 0.50`) retain a `0.55 * l` rescue path even if dense
/// cosine is noisy under high anisotropy (e.g. exact error code lookup), while single weak
/// accidental token overlaps (`l < 0.50`) cannot override zero dense similarity.
#[inline]
pub fn hybrid_relevance(w_dense: f64, w_lexical: f64, w_graph: f64, d: f64, l: f64, g: f64) -> f64 {
    let base = w_dense * d + w_lexical * l + w_graph * g;
    let rescue = if l >= 0.50 { 0.55 * l } else { 0.0 };
    base.max(rescue).clamp(0.0, 1.0)
}

/// Finite human retrievability curve `R(t) = 2^(-max(0, dt)/S) ∈ (0, 1]` (Why3 verified).
/// Applies uniformly to ALL memory kinds — no memory is mathematically immortal.
#[inline]
pub fn retrievability_finite(stability: f64, last_recall: i64, now: f64) -> f64 {
    let s = if stability.is_finite() && stability >= 1.0 { stability } else { 1.0 };
    let dt = (now - last_recall as f64).max(0.0);
    (-dt / s).exp2()
}

/// Exact log2-space remaining strength `log2(S * R(t)) = log2(S) - dt/S` (zero `exp2()`, underflow-proof).
#[inline]
pub fn log_strength(stability: f64, last_recall: i64, now: f64) -> f64 {
    let s = if stability.is_finite() && stability >= 1.0 { stability } else { 1.0 };
    let dt = (now - last_recall as f64).max(0.0);
    s.log2() - dt / s
}

/// In-memory LLM One Memory engine (runs identically on native and `wasm32`).
pub struct OneMemory {
    pub(crate) cfg: Config,
    pub(crate) policy: Box<dyn MemoryPolicy>,
    pub(crate) next_id: u64,
    pub(crate) traces: HashMap<u64, Trace>,
    pub(crate) slab: FlatInt8Slab,
    exact_hash: HashMap<u64, Vec<u64>>,
    pub(crate) superseded_by: HashMap<u64, HashSet<u64>>,
    ns_counts: HashMap<String, usize>,
    implicit_count: usize,
    pub(crate) index: HybridIndex,
    exposures: HashMap<u64, Exposure>,
    default_tz: String,
    default_model_id: String,
}

impl OneMemory {
    pub fn new(cfg: Config) -> Result<Self, String> {
        Self::with_policy(cfg, Box::new(DefaultPolicy))
    }

    pub fn with_policy(cfg: Config, policy: Box<dyn MemoryPolicy>) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            policy,
            next_id: 1,
            traces: HashMap::new(),
            slab: FlatInt8Slab::default(),
            exact_hash: HashMap::new(),
            superseded_by: HashMap::new(),
            ns_counts: HashMap::new(),
            implicit_count: 0,
            index: HybridIndex::default(),
            exposures: HashMap::new(),
            default_tz: "UTC".to_owned(),
            default_model_id: String::new(),
        })
    }

    pub fn set_defaults(&mut self, tz: impl Into<String>, model_id: impl Into<String>) {
        self.default_tz = tz.into();
        self.default_model_id = model_id.into();
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn set_config(&mut self, cfg: Config) -> Result<(), String> {
        cfg.validate()?;
        self.cfg = cfg;
        Ok(())
    }

    pub fn set_policy(&mut self, policy: Box<dyn MemoryPolicy>) {
        self.policy = policy;
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    pub fn implicit_len(&self) -> usize {
        self.implicit_count
    }

    pub fn get(&self, id: u64) -> Option<&Trace> {
        self.traces.get(&id)
    }

    pub fn get_quant(&self, id: u64) -> Option<QuantVec> {
        self.slab.get_quant(id)
    }

    pub fn traces(&self) -> impl Iterator<Item = &Trace> {
        self.traces.values()
    }

    pub fn namespace_counts(&self) -> &HashMap<String, usize> {
        &self.ns_counts
    }

    pub fn stats(&self, active_model_id: &str) -> Stats {
        let mut labile = 0usize;
        let mut stale = 0usize;
        for t in self.traces.values() {
            if !t.consolidated {
                labile += 1;
            }
            if !active_model_id.is_empty() && t.model_id != active_model_id {
                stale += 1;
            }
        }
        Stats {
            records: self.traces.len(),
            implicit: self.implicit_count,
            labile,
            stale,
        }
    }

    #[inline]
    pub fn retrievability(&self, t: &Trace, now: f64) -> f64 {
        let s = self.clamp_stability(t.stability, t.perspective);
        retrievability_finite(s, t.last_recall, now)
    }

    #[inline]
    pub fn strength(&self, t: &Trace, now: f64) -> f64 {
        let s = self.clamp_stability(t.stability, t.perspective);
        s * retrievability_finite(s, t.last_recall, now)
    }

    #[inline]
    pub(crate) fn clamp_stability(&self, s: f64, p: Perspective) -> f64 {
        let s = if s.is_finite() { s } else { 1.0 };
        let cap = if matches!(p, Perspective::Thought | Perspective::Affect) {
            self.cfg.thought_affect_max_stability.min(self.cfg.max_stability)
        } else {
            self.cfg.max_stability
        };
        s.clamp(1.0, cap)
    }

    fn find_exact(&self, ns: &str, text: &str) -> Option<u64> {
        let h = hash_ns_text(ns, text);
        self.exact_hash.get(&h)?.iter().copied().find(|&id| {
            self.traces.get(&id).is_some_and(|t| t.namespace == ns && t.text == text)
        })
    }

    /// Conscious / Explicit encoding (bypasses unconscious salience gate).
    #[allow(clippy::too_many_arguments)]
    pub fn remember_explicit(
        &mut self,
        namespace: &str,
        text: &str,
        kind: MemoryKind,
        salience: f64,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> ObserveOutcome {
        self.encode_internal(
            namespace,
            text,
            Perspective::User,
            EncodingMode::Explicit,
            kind,
            salience,
            explicit_entities,
            vec_f32,
            now,
        )
    }

    /// Unconscious / Implicit stream observation (zero-LLM 3-band salience gate).
    pub fn observe(
        &mut self,
        namespace: &str,
        text: &str,
        perspective: Perspective,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> ObserveOutcome {
        if !self.cfg.enabled_perspectives[perspective as usize] || !self.policy.accept_perspective(perspective) {
            return ObserveOutcome::FilteredOut;
        }
        let clean = clean_text(text, self.cfg.text_max);
        if clean.is_empty() {
            return ObserveOutcome::FilteredOut;
        }
        let ns = normalize_ns(namespace);
        let entities = extract_entities(&clean, explicit_entities);
        let salience = self.policy.salience(&clean, perspective, &entities);
        let salience = if salience.is_finite() { salience.clamp(0.0, 1.0) } else { 0.0 };
        if salience < self.cfg.gate_min_salience {
            return ObserveOutcome::FilteredOut;
        }
        let qvec = QuantVec::from_f32(vec_f32);

        let mut best_match: Option<(u64, f64)> = None;
        for (slot, &id) in self.slab.ids.iter().enumerate() {
            let Some(t) = self.traces.get(&id) else { continue };
            if t.namespace != ns {
                continue;
            }
            let cos = self.slab.dot_at(slot, &qvec);
            if best_match.is_none_or(|(_, b)| cos > b) {
                best_match = Some((id, cos));
            }
        }

        if let Some((hit_id, cos)) = best_match {
            if cos >= self.cfg.gate_dup_cos {
                let same_or_higher = self.traces.get(&hit_id).is_some_and(|t| {
                    perspective == t.perspective || perspective == Perspective::User
                });
                if same_or_higher {
                    let promoted = self.reinforce_and_ground(hit_id, perspective, now);
                    return ObserveOutcome::Reinforced { id: hit_id, promoted };
                }
            }
            // Synaptic Tagging & Capture: User corroborates a prior Thought/Assistant trace.
            if perspective == Perspective::User
                && cos >= 0.72
                && let Some(t) = self.traces.get(&hit_id)
                && matches!(t.perspective, Perspective::Thought | Perspective::Assistant)
                && t.kind == MemoryKind::Episodic
            {
                self.reinforce_and_ground(hit_id, Perspective::User, now);
            }
        }

        let in_update_band = best_match.is_some_and(|(_, cos)| cos >= self.cfg.gate_update_cos);
        if !in_update_band && salience < self.cfg.gate_novel_salience {
            return ObserveOutcome::FilteredOut;
        }
        let kind = if perspective == Perspective::User && salience >= self.cfg.gate_semantic_salience {
            MemoryKind::Semantic
        } else {
            MemoryKind::Episodic
        };
        self.encode_internal(ns, &clean, perspective, EncodingMode::Implicit, kind, salience, explicit_entities, vec_f32, now)
    }

    fn reinforce_and_ground(&mut self, id: u64, incoming: Perspective, now: f64) -> bool {
        let Some(snap) = self.traces.get(&id).cloned() else { return false };
        let r = self.retrievability(&snap, now);
        let mut promoted = false;
        let new_persp = if incoming == Perspective::User
            && matches!(snap.perspective, Perspective::Thought | Perspective::Assistant)
        {
            promoted = true;
            Perspective::User
        } else {
            snap.perspective
        };
        let new_kind = if promoted && snap.kind == MemoryKind::Episodic {
            MemoryKind::Semantic
        } else {
            snap.kind
        };
        let grown = self.clamp_stability(snap.stability * (1.0 + self.cfg.spacing_gain * (1.0 - r)), new_persp);
        if let Some(tm) = self.traces.get_mut(&id) {
            tm.perspective = new_persp;
            tm.kind = new_kind;
            tm.stability = grown;
            tm.last_recall = now as i64;
        }
        promoted
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_internal(
        &mut self,
        namespace: &str,
        text: &str,
        perspective: Perspective,
        encoding: EncodingMode,
        kind: MemoryKind,
        salience: f64,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> ObserveOutcome {
        let clean = clean_text(text, self.cfg.text_max);
        if clean.is_empty() {
            return ObserveOutcome::FilteredOut;
        }
        let ns = normalize_ns(namespace).to_owned();
        let new_rank = epistemic_rank(perspective, encoding, kind);

        if let Some(existing_id) = self.find_exact(&ns, &clean) {
            let mut promoted = false;
            if let Some(old) = self.traces.get(&existing_id).cloned() {
                let old_rank = epistemic_rank(old.perspective, old.encoding, old.kind);
                let r = self.retrievability(&old, now);
                let target_p = if new_rank > old_rank { promoted = true; perspective } else { old.perspective };
                let target_enc = if new_rank > old_rank { encoding } else { old.encoding };
                let target_kind = if new_rank > old_rank { kind } else { old.kind };
                let grown = self.clamp_stability(old.stability * (1.0 + self.cfg.spacing_gain * (1.0 - r)), target_p);
                if let Some(tm) = self.traces.get_mut(&existing_id) {
                    if tm.encoding == EncodingMode::Implicit && target_enc == EncodingMode::Explicit {
                        self.implicit_count = self.implicit_count.saturating_sub(1);
                    }
                    tm.perspective = target_p;
                    tm.encoding = target_enc;
                    tm.kind = target_kind;
                    tm.stability = grown;
                    tm.last_recall = now as i64;
                }
            }
            return ObserveOutcome::Reinforced { id: existing_id, promoted };
        }

        let qvec = QuantVec::from_f32(vec_f32);
        let entities = extract_entities(&clean, explicit_entities);
        let ent_set: HashSet<&str> = entities.iter().map(String::as_str).collect();

        let has_update_cue = self.policy.is_update(&clean);
        let mut best_old: Option<(u64, f64, f64)> = None;
        if has_update_cue && !qvec.data.is_empty() {
            for (slot, &old_id) in self.slab.ids.iter().enumerate() {
                let Some(t) = self.traces.get(&old_id) else { continue };
                if t.namespace != ns {
                    continue;
                }
                let old_rank = epistemic_rank(t.perspective, t.encoding, t.kind);
                if !can_supersede(new_rank, old_rank) {
                    continue;
                }
                let cos = self.slab.dot_at(slot, &qvec);
                let shared_ent = !ent_set.is_empty() && t.entities.iter().any(|e| ent_set.contains(e.as_str()));
                let thresh = if shared_ent { self.cfg.theta_supersede_entity } else { self.cfg.theta_supersede };
                if cos >= thresh && best_old.is_none_or(|(_, b, _)| cos > b) {
                    best_old = Some((old_id, cos, t.stability));
                }
            }
        }
        let supersedes = best_old.map(|(id, _, _)| id);

        let id = self.next_id;
        self.next_id += 1;
        let sal = if salience.is_finite() { salience.clamp(0.25, 10.0) } else { 1.0 };
        let base_s = match (encoding, kind, perspective) {
            // Invariant starts with 90-day half-life (strong, yet finite & naturally decaying!)
            (_, MemoryKind::Invariant, _) => self.cfg.initial_stability * 90.0 * sal,
            (EncodingMode::Explicit, MemoryKind::Semantic, _) => self.cfg.initial_stability * 14.0 * sal,
            (EncodingMode::Implicit, MemoryKind::Semantic, _) => self.cfg.initial_stability * 14.0 * sal,
            (_, _, Perspective::Affect) => self.cfg.initial_stability * 4.0 * sal,
            (_, _, Perspective::Thought) => self.cfg.initial_stability * 3.0 * sal,
            (_, _, Perspective::Assistant) => self.cfg.initial_stability * 7.0 * sal,
            (EncodingMode::Explicit, MemoryKind::Episodic, _) => self.cfg.initial_stability * 3.0 * sal,
            (EncodingMode::Implicit, MemoryKind::Episodic, _) => self.cfg.initial_stability * 2.0 * sal,
        };
        let stability = if let Some((_, _, old_s)) = best_old {
            let kind_cap = match (encoding, kind) {
                (EncodingMode::Implicit, MemoryKind::Episodic) => 7.0 * DAY,
                (EncodingMode::Implicit, MemoryKind::Semantic) => 30.0 * DAY,
                _ => self.cfg.max_stability,
            };
            let inherited = (0.5 * old_s).max(base_s).min(kind_cap);
            self.clamp_stability(inherited, perspective)
        } else {
            self.clamp_stability(base_s, perspective)
        };

        let trace = Trace {
            id,
            namespace: ns,
            text: clean,
            perspective,
            encoding,
            kind,
            created_at: now as i64,
            tz: self.default_tz.clone(),
            last_recall: now as i64,
            stability,
            consolidated: supersedes.is_none(),
            entities,
            supersedes,
            model_id: if qvec.data.is_empty() { String::new() } else { self.default_model_id.clone() },
        };
        self.insert_trace(trace, &qvec);
        let evicted = self.evict_soft_dual_tier(id, encoding, now);
        ObserveOutcome::Encoded { id, superseded: supersedes, evicted }
    }

    pub(crate) fn insert_trace(&mut self, t: Trace, qvec: &QuantVec) {
        let id = t.id;
        if id >= self.next_id {
            self.next_id = id + 1;
        }
        if !qvec.data.is_empty() {
            self.slab.insert(id, qvec);
        }
        let h = hash_ns_text(&t.namespace, &t.text);
        self.exact_hash.entry(h).or_default().push(id);
        *self.ns_counts.entry(t.namespace.clone()).or_insert(0) += 1;
        if t.encoding == EncodingMode::Implicit {
            self.implicit_count += 1;
        }
        self.index.add(id, &t.text, &t.entities);
        if let Some(old_id) = t.supersedes {
            self.superseded_by.entry(old_id).or_default().insert(id);
        }
        self.traces.insert(id, t);
    }

    pub(crate) fn remove_trace(&mut self, id: u64) -> Option<(Trace, QuantVec, Vec<u64>)> {
        let t = self.traces.remove(&id)?;
        let qvec = self.slab.remove(id).unwrap_or(QuantVec { scale: 1.0, data: Vec::new() });
        let h = hash_ns_text(&t.namespace, &t.text);
        if let Some(bucket) = self.exact_hash.get_mut(&h) {
            bucket.retain(|&x| x != id);
            if bucket.is_empty() {
                self.exact_hash.remove(&h);
            }
        }
        if let Some(c) = self.ns_counts.get_mut(&t.namespace) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.ns_counts.remove(&t.namespace);
            }
        }
        if t.encoding == EncodingMode::Implicit {
            self.implicit_count = self.implicit_count.saturating_sub(1);
        }
        self.index.remove(id);
        self.exposures.remove(&id);
        if let Some(old_id) = t.supersedes
            && let Some(set) = self.superseded_by.get_mut(&old_id)
        {
            set.remove(&id);
            if set.is_empty() {
                self.superseded_by.remove(&old_id);
            }
        }
        let incoming: Vec<u64> = self
            .superseded_by
            .remove(&id)
            .map(|s| s.into_iter().collect())
            .unwrap_or_default();
        Some((t, qvec, incoming))
    }

    /// Updates a trace's embedding vector (e.g. after switching embedding model via `/memory reindex`).
    pub fn update_vector(&mut self, id: u64, model_id: &str, vec_f32: &[f32]) -> bool {
        let Some(t) = self.traces.get_mut(&id) else { return false };
        let q = QuantVec::from_f32(vec_f32);
        if q.data.is_empty() {
            return false;
        }
        t.model_id = model_id.to_owned();
        self.slab.insert(id, &q);
        true
    }

    pub fn forget(&mut self, id: u64) -> bool {
        self.remove_trace(id).is_some()
    }

    pub fn forget_namespace(&mut self, namespace: &str) -> usize {
        let ns = normalize_ns(namespace);
        let ids: Vec<u64> = self
            .traces
            .values()
            .filter(|t| t.namespace == ns)
            .map(|t| t.id)
            .collect();
        let n = ids.len();
        for id in ids {
            self.remove_trace(id);
        }
        n
    }

    /// Naturally fades out ANY trace (including `Explicit` & `Invariant`) whose retrievability has
    /// decayed below `cfg.forget_below_r` (default `1e-4` ≈ 13.3 half-lives of total disuse).
    pub fn prune_decayed(&mut self, now: f64) -> Vec<u64> {
        if self.cfg.forget_below_r <= 0.0 {
            return Vec::new();
        }
        let cutoff = (now - self.cfg.grace_period) as i64;
        let ids: Vec<u64> = self
            .traces
            .values()
            .filter(|t| t.created_at <= cutoff && self.retrievability(t, now) < self.cfg.forget_below_r)
            .map(|t| t.id)
            .collect();
        for &id in &ids {
            self.remove_trace(id);
        }
        ids
    }

    /// Soft dual-tier + namespace-quota eviction (Why3 verified):
    /// 1. Unconscious (`Implicit`) traces above `implicit_cap` are evicted first.
    /// 2. When total `capacity` is exceeded, implicit traces and *decayed* explicit/invariant traces
    ///    (`R(t) < explicit_decay_evict_r`) are eligible before healthy explicit/invariant traces;
    ///    if capacity is still exceeded, even healthy explicit/invariant traces are evicted in strict
    ///    log-strength order `log2(S) - dt/S`.
    fn evict_soft_dual_tier(&mut self, just_inserted: u64, inserted_mode: EncodingMode, now: f64) -> Vec<u64> {
        let mut evicted = Vec::new();
        let cutoff = (now - self.cfg.grace_period) as i64;

        let pick = |eng: &Self, only_implicit_or_decayed: bool, allow_young: bool, allow_healthy_invariant: bool| -> Option<u64> {
            let mut best: Option<(u64, f64)> = None;
            for t in eng.traces.values() {
                if t.id == just_inserted && eng.traces.len() > 1 {
                    continue;
                }
                let s = eng.clamp_stability(t.stability, t.perspective);
                let r = retrievability_finite(s, t.last_recall, now);
                let is_decayed_explicit = t.encoding == EncodingMode::Explicit && r < eng.cfg.explicit_decay_evict_r;

                if only_implicit_or_decayed && t.encoding != EncodingMode::Implicit && !is_decayed_explicit {
                    continue;
                }
                if !only_implicit_or_decayed {
                    let ns_c = *eng.ns_counts.get(&t.namespace).unwrap_or(&0);
                    let quota = *eng.cfg.ns_quotas.get(&t.namespace).unwrap_or(&0);
                    if ns_c <= quota && !is_decayed_explicit {
                        continue;
                    }
                }
                if !allow_young && t.created_at > cutoff {
                    continue;
                }
                if !allow_healthy_invariant && t.kind == MemoryKind::Invariant && !is_decayed_explicit {
                    continue;
                }
                let rank_key = log_strength(s, t.last_recall, now);
                if best.is_none_or(|(bid, bs)| rank_key < bs || ((rank_key - bs).abs() < 1e-12 && t.id < bid)) {
                    best = Some((t.id, rank_key));
                }
            }
            best.map(|(id, _)| id)
        };

        while self.implicit_count > self.cfg.implicit_cap {
            let victim = pick(self, true, false, false)
                .or_else(|| pick(self, true, true, false))
                .unwrap_or(just_inserted);
            self.remove_trace(victim);
            evicted.push(victim);
        }

        while self.traces.len() > self.cfg.capacity {
            let victim = if inserted_mode == EncodingMode::Implicit {
                pick(self, true, false, false)
                    .or_else(|| pick(self, true, true, false))
                    .or_else(|| pick(self, false, false, false))
                    .or_else(|| pick(self, false, true, true))
                    .unwrap_or(just_inserted)
            } else {
                pick(self, false, false, false)
                    .or_else(|| pick(self, false, true, false))
                    .or_else(|| pick(self, false, true, true))
                    .unwrap_or(just_inserted)
            };
            self.remove_trace(victim);
            evicted.push(victim);
        }
        evicted
    }

    pub fn recall(
        &mut self,
        namespace: &str,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
    ) -> Recall {
        self.recall_filtered(namespace, query, query_vec_f32, now, historical, |_| true)
    }

    pub fn recall_filtered<P>(
        &mut self,
        namespace: &str,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
        predicate: P,
    ) -> Recall
    where
        P: Fn(&Trace) -> bool,
    {
        self.exposures.clear();
        let res = self.peek_filtered(namespace, query, query_vec_f32, now, historical, predicate);
        for item in &res.items {
            if let Some(t) = self.traces.get(&item.id).cloned() {
                let act = item.score.clamp(0.0, 1.0);
                let new_s = self.clamp_stability(
                    t.stability * (1.0 + self.cfg.spacing_gain * 0.5 * act * (1.0 - item.retrievability)),
                    t.perspective,
                );
                if let Some(tm) = self.traces.get_mut(&item.id) {
                    tm.stability = new_s;
                    tm.last_recall = now as i64;
                }
                self.exposures.insert(item.id, Exposure { activation: act, retrievability: item.retrievability });
            }
        }
        res
    }

    pub fn peek(
        &self,
        namespace: &str,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
    ) -> Recall {
        self.peek_filtered(namespace, query, query_vec_f32, now, historical, |_| true)
    }

    pub fn peek_filtered<P>(
        &self,
        namespace: &str,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
        predicate: P,
    ) -> Recall
    where
        P: Fn(&Trace) -> bool,
    {
        if self.traces.is_empty() {
            return Recall::default();
        }
        let qvec = QuantVec::from_f32(query_vec_f32);
        let bm25 = self.index.search_bm25(query);
        let q_ents = extract_entities(query, &[]);

        let raw_dense = self.slab.top_k_exact(&qvec, 64);
        let desc_cos: Vec<f64> = raw_dense.iter().map(|x| x.1).collect();
        let dstats = compute_dense_stats(&desc_cos, self.cfg.cosine_floor);
        let contrastive = |cos: f64| -> f64 {
            dstats.activate(cos, self.cfg.min_dense_margin, self.cfg.min_dense_z)
        };

        let mut base_map: HashMap<u64, (f64, f64)> = HashMap::with_capacity(128);
        for &(id, cos) in &raw_dense {
            let dc = contrastive(cos);
            let l = *bm25.get(&id).unwrap_or(&0.0);
            base_map.insert(id, (dc, l));
        }
        if !bm25.is_empty() {
            let mut lex_top: Vec<(u64, f64)> = bm25.iter().map(|(&id, &l)| (id, l)).collect();
            let lk = 64.min(lex_top.len());
            if lex_top.len() > lk {
                lex_top.select_nth_unstable_by(lk - 1, |a, b| b.1.total_cmp(&a.1));
                lex_top.truncate(lk);
            }
            for (id, l) in lex_top {
                base_map.entry(id).or_insert_with(|| (contrastive(self.slab.dot_id(id, &qvec)), l));
            }
        }
        let mut base_scores: Vec<(u64, f64, f64)> = base_map.into_iter().map(|(id, (dc, l))| (id, dc, l)).collect();
        base_scores.sort_unstable_by(|a, b| {
            (self.cfg.w_dense * b.1 + self.cfg.w_lexical * b.2)
                .total_cmp(&(self.cfg.w_dense * a.1 + self.cfg.w_lexical * a.2))
        });
        let dense_map: HashMap<u64, f64> = base_scores.iter().map(|&(id, dc, _)| (id, dc)).collect();
        let seeds: Vec<(u64, f64)> = base_scores
            .iter()
            .take(8)
            .map(|&(id, dc, l)| (id, (self.cfg.w_dense * dc + self.cfg.w_lexical * l).clamp(0.0, 1.0)))
            .collect();
        let graph_act = self.index.spread_graph(&q_ents, &seeds);

        let mut candidates: Vec<Recalled> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        for id in base_scores.iter().map(|x| x.0).chain(graph_act.keys().copied()) {
            if !seen.insert(id) {
                continue;
            }
            let Some(t) = self.traces.get(&id) else { continue };
            if !predicate(t) {
                continue;
            }
            let r = self.retrievability(t, now);
            if !historical && self.cfg.forget_below_r > 0.0 && r < self.cfg.forget_below_r {
                continue;
            }
            let d = match dense_map.get(&id) {
                Some(&v) => v,
                None => contrastive(self.slab.dot_id(id, &qvec)),
            };
            let l = *bm25.get(&id).unwrap_or(&0.0);
            let g = *graph_act.get(&id).unwrap_or(&0.0);
            let rel = hybrid_relevance(self.cfg.w_dense, self.cfg.w_lexical, self.cfg.w_graph, d, l, g);
            let ns_w = if namespace.is_empty() || t.namespace == namespace || t.namespace == "global" {
                1.0
            } else {
                self.cfg.cross_ns_weight
            };
            let is_superseded = !historical && self.superseded_by.get(&id).is_some_and(|s| !s.is_empty());
            let damp = if is_superseded { self.cfg.conflict_damp } else { 1.0 };
            let persp_w = self.cfg.perspective_weights[t.perspective as usize];
            let score = rel * ns_w * persp_w * (self.cfg.alpha + (1.0 - self.cfg.alpha) * r) * damp;
            if score >= self.cfg.min_score {
                candidates.push(Recalled {
                    id,
                    namespace: t.namespace.clone(),
                    perspective: t.perspective,
                    encoding: t.encoding,
                    kind: t.kind,
                    text: t.text.clone(),
                    score,
                    dense: d,
                    lexical: l,
                    graph: g,
                    retrievability: r,
                    damped: is_superseded,
                });
            }
        }
        select_mmr_pack(&self.cfg, candidates, |a, b| self.slab.dot_ids(a, b))
    }

    pub fn cite(&mut self, ids: &[u64]) -> Vec<u64> {
        let mut boosted = Vec::new();
        for &id in ids {
            let Some(exp) = self.exposures.remove(&id) else { continue };
            if let Some(t) = self.traces.get(&id).cloned() {
                let partial = 1.0 + self.cfg.spacing_gain * 0.5 * exp.activation * (1.0 - exp.retrievability);
                let full = 1.0 + self.cfg.spacing_gain * (1.0 - exp.retrievability);
                let new_s = self.clamp_stability(t.stability * (full / partial), t.perspective);
                if let Some(tm) = self.traces.get_mut(&id) {
                    tm.stability = new_s;
                }
                boosted.push(id);
            }
        }
        boosted
    }

    /// Returns candidate clusters (each a `Vec<Trace>` sharing `(namespace, perspective)`) for interactive
    /// or batch `dream()` adjudication (Phase 1 labile + Phase 2 dense schedule/topic clusters).
    pub fn clusters(&self, budget: usize) -> Vec<Vec<Trace>> {
        let mut out = Vec::new();
        let mut visited: HashSet<u64> = HashSet::new();

        // Phase 1: labile (!consolidated) seeds in FIFO order
        let mut labile: Vec<u64> = self.traces.values().filter(|t| !t.consolidated).map(|t| t.id).collect();
        labile.sort_unstable();
        for seed_id in labile {
            if out.len() >= budget {
                return out;
            }
            if !visited.insert(seed_id) {
                continue;
            }
            let Some(seed) = self.traces.get(&seed_id).cloned() else { continue };
            let Some(seed_q) = self.slab.get_quant(seed_id) else { continue };
            let mut related = self.find_cluster_members(&seed, &seed_q, &visited, true);
            if related.is_empty() {
                continue;
            }
            related.truncate(7);
            let mut cluster = Vec::with_capacity(1 + related.len());
            cluster.push(seed);
            for (_, t) in related {
                visited.insert(t.id);
                cluster.push(t);
            }
            out.push(cluster);
        }

        // Phase 2: dense same-(namespace, perspective) fragment clusters
        let min_c = self.cfg.dream_cluster_min_size;
        if min_c >= 2 && out.len() < budget {
            let mut all_ids: Vec<u64> = self.traces.keys().copied().collect();
            all_ids.sort_unstable_by(|a, b| b.cmp(a));
            for seed_id in all_ids {
                if out.len() >= budget {
                    break;
                }
                if !visited.insert(seed_id) {
                    continue;
                }
                let Some(seed) = self.traces.get(&seed_id).cloned() else { continue };
                let Some(seed_q) = self.slab.get_quant(seed_id) else { continue };
                let mut related = self.find_cluster_members(&seed, &seed_q, &visited, false);
                if 1 + related.len() < min_c {
                    continue;
                }
                related.truncate(7);
                let mut cluster = Vec::with_capacity(1 + related.len());
                cluster.push(seed);
                for (_, t) in related {
                    visited.insert(t.id);
                    cluster.push(t);
                }
                out.push(cluster);
            }
        }
        out
    }

    fn find_cluster_members(
        &self,
        seed: &Trace,
        seed_q: &QuantVec,
        visited: &HashSet<u64>,
        older_only: bool,
    ) -> Vec<(f64, Trace)> {
        let mut related = Vec::new();
        for (slot, &oid) in self.slab.ids.iter().enumerate() {
            if oid == seed.id || visited.contains(&oid) {
                continue;
            }
            let Some(ot) = self.traces.get(&oid) else { continue };
            if ot.namespace != seed.namespace || ot.perspective != seed.perspective {
                continue;
            }
            if older_only && ot.created_at > seed.created_at {
                continue;
            }
            let cos = self.slab.dot_at(slot, seed_q);
            if cos >= self.cfg.dream_cluster_cos {
                related.push((cos, ot.clone()));
            }
        }
        related.sort_by(|a, b| b.0.total_cmp(&a.0));
        related
    }

    /// Formats a cluster as a `DreamRequest` for an LLM adjudicator.
    pub fn build_dream_request(&self, cluster: &[Trace], now: f64) -> DreamRequest {
        DreamRequest {
            current_time: fmt_local(now as i64, &self.default_tz),
            members: cluster
                .iter()
                .map(|t| DreamMember {
                    id: t.id.to_string(),
                    namespace: t.namespace.clone(),
                    perspective: t.perspective.tag().to_owned(),
                    text: t.text.clone(),
                    local_time: fmt_local(t.created_at, &t.tz),
                    timezone: t.tz.clone(),
                    retrievability: self.retrievability(t, now),
                })
                .collect(),
        }
    }

    /// Applies one verified consolidation batch with confabulation guard & exact Undo record.
    pub fn apply_consolidation(
        &mut self,
        absorbed_ids: &[u64],
        gists: &[(String, Vec<f32>)],
        now: f64,
    ) -> Result<ConsolidationReport, String> {
        let unique: HashSet<u64> = absorbed_ids.iter().copied().collect();
        if unique.len() != absorbed_ids.len() || absorbed_ids.is_empty() {
            return Err("absorbed_ids must be non-empty and unique".into());
        }
        let mut absorbed_meta = Vec::with_capacity(absorbed_ids.len());
        let mut absorbed_vecs = Vec::with_capacity(absorbed_ids.len());
        for &id in absorbed_ids {
            let t = self.traces.get(&id).ok_or_else(|| format!("missing trace {id}"))?.clone();
            let q = self.slab.get_quant(id).ok_or_else(|| format!("missing vector {id}"))?;
            absorbed_meta.push(t);
            absorbed_vecs.push(q);
        }
        let ns = absorbed_meta[0].namespace.clone();
        let persp = absorbed_meta[0].perspective;
        if absorbed_meta.iter().any(|t| t.namespace != ns || t.perspective != persp) {
            return Err("consolidation batch must share namespace and perspective".into());
        }
        let qgists: Vec<(String, QuantVec)> = gists
            .iter()
            .map(|(s, v)| (clean_text(s, self.cfg.text_max), QuantVec::from_f32(v)))
            .collect();
        for (_, qg) in &qgists {
            let best = absorbed_vecs.iter().map(|q| q.dot(qg)).fold(f64::NEG_INFINITY, f64::max);
            if best < self.cfg.gist_min_cosine {
                return Err(format!("confabulation guard rejected gist (max cos {best:.3})"));
            }
        }
        let max_s = absorbed_meta.iter().map(|t| t.stability).fold(1.0f64, f64::max);
        let newest = absorbed_meta.iter().max_by_key(|t| t.created_at).unwrap().clone();
        let kind = if absorbed_meta.iter().any(|t| t.kind == MemoryKind::Invariant) {
            MemoryKind::Invariant
        } else if matches!(persp, Perspective::Thought | Perspective::Affect) {
            MemoryKind::Episodic
        } else {
            MemoryKind::Semantic
        };
        let mut absorbed_full = Vec::with_capacity(absorbed_ids.len());
        let mut incoming_supersedes = Vec::new();
        for &id in absorbed_ids {
            if let Some((t, q, inc)) = self.remove_trace(id) {
                for src in inc {
                    incoming_supersedes.push((src, id));
                }
                absorbed_full.push((t, q));
            }
        }
        let mut gist_ids = Vec::with_capacity(qgists.len());
        for (text, qvec) in qgists {
            let id = self.next_id;
            self.next_id += 1;
            let ents = extract_entities(&text, &[]);
            let trace = Trace {
                id,
                namespace: ns.clone(),
                text,
                perspective: persp,
                encoding: EncodingMode::Explicit,
                kind,
                created_at: newest.created_at,
                tz: newest.tz.clone(),
                last_recall: now as i64,
                stability: self.clamp_stability(max_s * 1.2, persp),
                consolidated: true,
                entities: ents,
                supersedes: None,
                model_id: newest.model_id.clone(),
            };
            self.insert_trace(trace, &qvec);
            gist_ids.push(id);
        }
        if let Some(&last_g) = gist_ids.last() {
            self.evict_soft_dual_tier(last_g, EncodingMode::Explicit, now);
        }
        Ok(ConsolidationReport {
            action: DreamAction::Replace,
            absorbed: absorbed_full,
            incoming_supersedes,
            gists: gist_ids,
            error: None,
        })
    }

    /// Exact reversible Undo restoring traces, Int8 vectors, and incoming supersede edges.
    pub fn undo(&mut self, report: &ConsolidationReport) {
        for &gid in &report.gists {
            self.remove_trace(gid);
        }
        for (old, qvec) in &report.absorbed {
            self.insert_trace(old.clone(), qvec);
        }
        for &(src, dst) in &report.incoming_supersedes {
            if self.traces.contains_key(&src) && self.traces.contains_key(&dst) {
                self.superseded_by.entry(dst).or_default().insert(src);
            }
        }
    }

    pub fn undo_all(&mut self, reports: &[ConsolidationReport]) {
        for r in reports.iter().rev() {
            self.undo(r);
        }
    }

    /// Runs offline consolidation (Phase 1 labile + Phase 2 dense topic/schedule clusters) + natural decay pruning.
    pub fn dream<F>(&mut self, mut adjudicator: F, budget: usize, now: f64) -> Vec<ConsolidationReport>
    where
        F: FnMut(&[Trace]) -> Option<Vec<(String, Vec<f32>)>>,
    {
        self.prune_decayed(now);
        let clusters = self.clusters(budget);
        let mut reports = Vec::new();
        for cluster in clusters {
            if cluster.iter().any(|t| !self.traces.contains_key(&t.id)) {
                continue;
            }
            let seed_id = cluster[0].id;
            match adjudicator(&cluster) {
                Some(gists) if !gists.is_empty() => {
                    let ids: Vec<u64> = cluster.iter().map(|t| t.id).collect();
                    match self.apply_consolidation(&ids, &gists, now) {
                        Ok(rep) => reports.push(rep),
                        Err(e) => reports.push(ConsolidationReport {
                            action: DreamAction::Error,
                            absorbed: Vec::new(),
                            incoming_supersedes: Vec::new(),
                            gists: Vec::new(),
                            error: Some(e),
                        }),
                    }
                }
                _ => {
                    if let Some(t) = self.traces.get_mut(&seed_id) {
                        t.consolidated = true;
                    }
                    reports.push(ConsolidationReport {
                        action: DreamAction::Keep,
                        absorbed: Vec::new(),
                        incoming_supersedes: Vec::new(),
                        gists: Vec::new(),
                        error: None,
                    });
                }
            }
        }
        reports
    }

    /// Applies an interactive `DreamDecision` to one specific cluster (used by `log10-agent` `/memory-dream`).
    pub fn apply_dream_decision<E>(
        &mut self,
        cluster_ids: &[u64],
        decision: &DreamDecision,
        mut embed: E,
        now: f64,
    ) -> Result<ConsolidationReport, String>
    where
        E: FnMut(&[&str]) -> Result<Vec<Vec<f32>>, String>,
    {
        if decision.is_keep() {
            if let Some(&seed) = cluster_ids.first()
                && let Some(t) = self.traces.get_mut(&seed)
            {
                t.consolidated = true;
            }
            return Ok(ConsolidationReport {
                action: DreamAction::Keep,
                absorbed: Vec::new(),
                incoming_supersedes: Vec::new(),
                gists: Vec::new(),
                error: None,
            });
        }
        let target_ids: Vec<u64> = if decision.absorbed_ids.is_empty() {
            cluster_ids.to_vec()
        } else {
            decision
                .absorbed_ids
                .iter()
                .filter_map(|s| s.parse::<u64>().ok())
                .filter(|id| cluster_ids.contains(id))
                .collect()
        };
        let target_ids = if target_ids.is_empty() { cluster_ids.to_vec() } else { target_ids };
        let refs: Vec<&str> = decision.memories.iter().map(String::as_str).collect();
        let vecs = embed(&refs)?;
        if vecs.len() != decision.memories.len() {
            return Err("embedder returned wrong vector count".into());
        }
        let gists: Vec<(String, Vec<f32>)> = decision.memories.iter().cloned().zip(vecs).collect();
        self.apply_consolidation(&target_ids, &gists, now)
    }

    pub fn approx_ram_bytes(&self) -> usize {
        let meta: usize = self
            .traces
            .values()
            .map(|t| {
                std::mem::size_of::<Trace>()
                    + t.namespace.len()
                    + t.text.len()
                    + t.tz.len()
                    + t.model_id.len()
                    + t.entities.len() * 24
            })
            .sum();
        meta + self.slab.approx_ram_bytes() + self.index.approx_ram_bytes()
    }
}

/// Shared MMR diversity selector + character-budget pack formatter (used by both `OneMemory` and `MemoryStore`).
pub(crate) fn select_mmr_pack<F>(cfg: &Config, mut candidates: Vec<Recalled>, mut sim_fn: F) -> Recall
where
    F: FnMut(u64, u64) -> f64,
{
    if candidates.is_empty() {
        return Recall::default();
    }
    let top = candidates.iter().map(|c| c.score).fold(0.0f64, f64::max);
    let floor = cfg.min_score.max(cfg.relative_score * top);
    candidates.retain(|c| c.score >= floor);

    let mut alive = vec![true; candidates.len()];
    let mut max_sim = vec![0.0f64; candidates.len()];
    let mut selected: Vec<Recalled> = Vec::new();
    let mut ta_used = 0usize;
    while selected.len() < cfg.inject_n {
        let best = (0..candidates.len())
            .filter(|&i| {
                alive[i]
                    && (!matches!(candidates[i].perspective, Perspective::Thought | Perspective::Affect)
                        || ta_used < cfg.max_thought_affect_per_recall)
            })
            .fold(None, |b: Option<(usize, f64)>, i| {
                let val = candidates[i].score - cfg.mmr_lambda * max_sim[i];
                if b.is_none_or(|(_, v)| val > v) { Some((i, val)) } else { b }
            });
        let Some((b, _)) = best else { break };
        alive[b] = false;
        if matches!(candidates[b].perspective, Perspective::Thought | Perspective::Affect) {
            ta_used += 1;
        }
        let bid = candidates[b].id;
        for i in (0..candidates.len()).filter(|&i| alive[i]) {
            max_sim[i] = max_sim[i].max(sim_fn(candidates[i].id, bid));
        }
        selected.push(candidates[b].clone());
    }

    let mut out = Recall::default();
    let mut used = 0usize;
    for item in selected {
        let line = format!("[{}|{} #{}] {}\n", item.namespace, item.perspective.tag(), item.id, item.text);
        let cost = line.chars().count();
        if !out.pack_text.is_empty() && used + cost > cfg.budget_chars {
            continue;
        }
        out.pack_text.push_str(&line);
        used += cost;
        out.items.push(item);
    }
    out
}

pub fn normalize_ns(ns: &str) -> &str {
    let t = ns.trim();
    if t.is_empty() { "general" } else { t }
}

pub fn hash_ns_text(ns: &str, text: &str) -> u64 {
    let mut buf = Vec::with_capacity(ns.len() + 1 + text.len());
    buf.extend_from_slice(ns.as_bytes());
    buf.push(0xFF);
    buf.extend_from_slice(text.as_bytes());
    fnv1a_64(&buf)
}

pub fn default_is_update(text: &str) -> bool {
    let cues = [
        "引っ越し", "移行", "廃止", "更新", "修正", "変更", "変わっ", "代わりに", "現在は", "新しく",
        "延期", "中止", "キャンセル", "リスケ",
        "moved to", "migrated", "switched to", "updated", "changed to", "replaced", "no longer",
        "instead of", "rescheduled", "canceled", "cancelled", "postponed",
    ];
    let lower = text.to_ascii_lowercase();
    cues.iter().any(|kw| text.contains(kw) || lower.contains(kw))
}

pub fn default_salience(text: &str, perspective: Perspective, entities: &[String]) -> f64 {
    let mut s = 0.0f64;
    if !entities.is_empty() {
        s += 0.45 + (entities.len().min(3) as f64) * 0.08;
    }
    if text.chars().any(|c| c.is_ascii_digit()) {
        let stripped = text.trim_start_matches(|c: char| c.is_ascii_alphabetic() || c == ' ');
        if stripped.contains('.') || stripped.contains('=') || stripped.contains('%') || stripped.contains(':') || stripped.contains("202") {
            s += 0.30;
        }
    }
    let high_cues = [
        "アレルギー", "禁止", "絶対", "引っ越し", "移行", "廃止", "採用", "発散", "原因",
        "修正", "約束", "次回", "提案", "推奨", "仮説", "検証", "好き", "飼い始め", "予定", "会議", "旅行",
        "疲れ", "落ち込", "嬉し", "不安", "感謝", "ストレス", "励まし",
        "allergy", "never", "migrated", "promised", "recommend", "hypothesis", "root cause", "burnt out",
        "went to", "moved", "adopted", "painted", "started", "decided", "favorite", "prefer",
        "love", "family", "school", "college", "career", "job", "group", "book", "trip", "meeting", "schedule",
        "yesterday", "last week", "next week", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november", "december",
    ];
    let lower = text.to_ascii_lowercase();
    if high_cues.iter().any(|kw| text.contains(kw) || lower.contains(kw)) {
        s += 0.50;
    }
    if text.chars().count() >= 65 && !text.starts_with("Day ") {
        s += 0.35;
    }
    if perspective == Perspective::Affect {
        s += 0.35;
    }
    s.clamp(0.0, 1.0)
}

pub fn clean_text(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars * 2));
    let mut space = false;
    let mut count = 0usize;
    for c in text.chars() {
        if c.is_control() && !c.is_whitespace() {
            continue;
        }
        if c.is_whitespace() {
            space = true;
        } else {
            if space && !out.is_empty() {
                if count >= max_chars {
                    break;
                }
                out.push(' ');
                count += 1;
            }
            if count >= max_chars {
                break;
            }
            space = false;
            out.push(c);
            count += 1;
        }
    }
    out
}
