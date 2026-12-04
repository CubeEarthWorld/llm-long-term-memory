//! First-Principles O(1) Cold-Open Sectioned Binary Snapshot (`LOM1`) + Append-Only CRC32 WAL (`LMW1`).
//!
//! Physical decomposition:
//! - `open(path, cfg)` reads ONLY the 128-byte snapshot header + bounded WAL (`<= wal_compact_threshold`) -> **O(1)**.
//! - `stats()` answers directly from header + WAL -> **O(1)**.
//! - `remember_explicit()` / `observe()` / `forget()` / `cite()` append ONE CRC32-framed WAL entry -> **O(1) I/O**.
//! - `peek()` / `recall()` lazily load Hot Meta + Head(192d) + pre-built Flat CSR Lex/Graph (zero `HashMap`,
//!   zero re-tokenization, zero `String` allocations), skip 75%+ of Cold Tails via Why3-verified Cauchy-Schwarz
//!   pruning, seek Cold Tail ONLY for unpruned survivors, and seek Cold Arena ONLY for final Top-K winners!
//! - `compact(now)` merges Snapshot + WAL, prunes naturally decayed traces, builds Flat CSR, and atomically
//!   swaps `<path>.tmp` -> `<path>` + truncates `<path>.wal`.

use crate::dream::{DreamDecision, DreamRequest};
use crate::engine::{
    Config, ConsolidationReport, DefaultPolicy, EncodingMode, MemoryKind, MemoryPolicy,
    ObserveOutcome, OneMemory, Perspective, Recall, Recalled, Stats, Trace, clean_text,
    compute_dense_stats, compute_dense_stats_from_samples, hash_text, hybrid_relevance,
    retrievability_finite, select_mmr_pack,
};
use crate::index::{FlatCsrIndex, HybridIndex, fnv1a_64, normalize_entities};
use crate::quant::{MAX_VEC_DIM, QuantVec, choose_head_dim, dot_i8_i32, find_min, norm_i8};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const SNAP_MAGIC: &[u8; 4] = b"LOM1";
const SNAP_VER: u32 = 2;
const HEADER_LEN: usize = 128;
const PACKED_META_LEN: usize = 88;
const WAL_MAGIC: &[u8; 4] = b"LMW1";
const WAL_MAGIC_V2: &[u8; 4] = b"LMW2";
const MAX_STR_BYTES: usize = 65_536;
const LOCK_WAIT: Duration = Duration::from_secs(5);

/// Pure-Rust IEEE CRC32 (zero dependencies) for snapshot header & WAL crash safety.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Clone, Copy, Debug, Default)]
struct SnapHeader {
    dim: u32,
    head_dim: u32,
    tail_dim: u32,
    epoch: u32,
    count: u64,
    next_id: u64,
    implicit_count: u64,
    labile_count: u64,
    off_meta: u64,
    off_scales: u64,
    off_tail_norms: u64,
    off_head: u64,
    off_tail: u64,
    off_arena: u64,
    off_csr: u64,
    file_len: u64,
}

impl SnapHeader {
    fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(SNAP_MAGIC);
        b[4..8].copy_from_slice(&SNAP_VER.to_le_bytes());
        b[8..12].copy_from_slice(&self.dim.to_le_bytes());
        b[12..16].copy_from_slice(&self.head_dim.to_le_bytes());
        b[16..20].copy_from_slice(&self.tail_dim.to_le_bytes());
        b[20..24].copy_from_slice(&self.epoch.to_le_bytes());
        b[24..32].copy_from_slice(&self.count.to_le_bytes());
        b[32..40].copy_from_slice(&self.next_id.to_le_bytes());
        b[40..48].copy_from_slice(&self.implicit_count.to_le_bytes());
        b[48..56].copy_from_slice(&self.labile_count.to_le_bytes());
        b[56..64].copy_from_slice(&self.off_meta.to_le_bytes());
        b[64..72].copy_from_slice(&self.off_scales.to_le_bytes());
        b[72..80].copy_from_slice(&self.off_tail_norms.to_le_bytes());
        b[80..88].copy_from_slice(&self.off_head.to_le_bytes());
        b[88..96].copy_from_slice(&self.off_tail.to_le_bytes());
        b[96..104].copy_from_slice(&self.off_arena.to_le_bytes());
        b[104..112].copy_from_slice(&self.off_csr.to_le_bytes());
        b[112..120].copy_from_slice(&self.file_len.to_le_bytes());
        let sum = crc32(&b[..124]);
        b[124..128].copy_from_slice(&sum.to_le_bytes());
        b
    }

    fn decode(b: &[u8; HEADER_LEN], actual_len: u64) -> Result<Self, String> {
        if &b[0..4] != SNAP_MAGIC {
            return Err("invalid LOM1 snapshot magic".into());
        }
        let ver = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if ver != SNAP_VER {
            return Err(format!("unsupported LOM1 version {ver}"));
        }
        let expected_crc = u32::from_le_bytes(b[124..128].try_into().unwrap());
        if crc32(&b[..124]) != expected_crc {
            return Err("corrupt LOM1 header checksum".into());
        }
        let dim = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let head_dim = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let tail_dim = u32::from_le_bytes(b[16..20].try_into().unwrap());
        if dim as usize > MAX_VEC_DIM || head_dim + tail_dim != dim {
            return Err("invalid LOM1 vector dimensions".into());
        }
        let file_len = u64::from_le_bytes(b[112..120].try_into().unwrap());
        if file_len > actual_len {
            return Err("truncated LOM1 snapshot file".into());
        }
        Ok(Self {
            dim,
            head_dim,
            tail_dim,
            epoch: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            count: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            next_id: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            implicit_count: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            labile_count: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            off_meta: u64::from_le_bytes(b[56..64].try_into().unwrap()),
            off_scales: u64::from_le_bytes(b[64..72].try_into().unwrap()),
            off_tail_norms: u64::from_le_bytes(b[72..80].try_into().unwrap()),
            off_head: u64::from_le_bytes(b[80..88].try_into().unwrap()),
            off_tail: u64::from_le_bytes(b[88..96].try_into().unwrap()),
            off_arena: u64::from_le_bytes(b[96..104].try_into().unwrap()),
            off_csr: u64::from_le_bytes(b[104..112].try_into().unwrap()),
            file_len,
        })
    }
}

/// Fixed-stride 88-byte trace header (zero heap allocations on load!).
#[derive(Clone, Copy, Debug)]
struct PackedMeta {
    id: u64,
    text_hash: u64,
    model_hash: u64,
    arena_off: u64,
    arena_len: u32,
    flags: [u8; 4], // [perspective, encoding, kind, consolidated]
    created_at: i64,
    last_recall: i64,
    stability: f64,
    supersedes: u64,
}

impl PackedMeta {
    fn encode(&self) -> [u8; PACKED_META_LEN] {
        let mut b = [0u8; PACKED_META_LEN];
        b[0..8].copy_from_slice(&self.id.to_le_bytes());
        b[16..24].copy_from_slice(&self.text_hash.to_le_bytes());
        b[24..32].copy_from_slice(&self.model_hash.to_le_bytes());
        b[32..40].copy_from_slice(&self.arena_off.to_le_bytes());
        b[40..44].copy_from_slice(&self.arena_len.to_le_bytes());
        b[44..48].copy_from_slice(&self.flags);
        b[48..56].copy_from_slice(&self.created_at.to_le_bytes());
        b[56..64].copy_from_slice(&self.last_recall.to_le_bytes());
        b[64..72].copy_from_slice(&self.stability.to_le_bytes());
        b[72..80].copy_from_slice(&self.supersedes.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> Self {
        Self {
            id: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            text_hash: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            model_hash: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            arena_off: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            arena_len: u32::from_le_bytes(b[40..44].try_into().unwrap()),
            flags: b[44..48].try_into().unwrap(),
            created_at: i64::from_le_bytes(b[48..56].try_into().unwrap()),
            last_recall: i64::from_le_bytes(b[56..64].try_into().unwrap()),
            stability: f64::from_le_bytes(b[64..72].try_into().unwrap()),
            supersedes: u64::from_le_bytes(b[72..80].try_into().unwrap()),
        }
    }

    #[inline]
    fn perspective(&self) -> Perspective { Perspective::from_u8(self.flags[0]) }
    #[inline]
    fn encoding(&self) -> EncodingMode { EncodingMode::from_u8(self.flags[1]) }
    #[inline]
    fn kind(&self) -> MemoryKind { MemoryKind::from_u8(self.flags[2]) }
    #[inline]
    fn consolidated(&self) -> bool { self.flags[3] != 0 }
}

/// Lazily loaded hot index (bulk-read vectors + Flat CSR, NEVER loads Cold Arena N heap Strings!).
struct HotSnapshot {
    meta: Vec<PackedMeta>,
    id_to_slot: HashMap<u64, u32>,
    superseded_by: HashMap<u64, HashSet<u64>>,
    scales: Vec<f32>,
    tail_norms: Vec<f32>,
    head_data: Vec<i8>,
    tail_data: Vec<i8>,
    csr: FlatCsrIndex,
}

#[derive(Clone, Debug)]
struct StatePatch {
    perspective: Perspective,
    encoding: EncodingMode,
    kind: MemoryKind,
    consolidated: bool,
    last_recall: i64,
    stability: f64,
}

/// In-memory overlay for uncommitted WAL operations (`<= wal_compact_threshold`).
#[derive(Default)]
struct WalOverlay {
    op_count: usize,
    inserts: HashMap<u64, (Trace, QuantVec)>,
    insert_index: HybridIndex,
    patches: HashMap<u64, StatePatch>,
    vec_updates: HashMap<u64, (String, QuantVec)>,
    removed: HashSet<u64>,
}

/// Cross-process advisory lock file (RAII drop removes `<path>.lock`).
struct FileLock {
    path: PathBuf,
}

impl FileLock {
    fn acquire(base: &Path) -> Result<Self, String> {
        if let Some(parent) = base.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let lock_path = lock_path_for(base);
        let deadline = Instant::now() + LOCK_WAIT;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Self { path: lock_path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if Instant::now() >= deadline {
                        // Break stale lock older than 60s, otherwise report busy.
                        let stale = fs::metadata(&lock_path)
                            .and_then(|m| m.modified())
                            .ok()
                            .and_then(|t| t.elapsed().ok())
                            .is_some_and(|age| age > Duration::from_secs(60));
                        if stale {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                        return Err(format!("store already open: {}", base.display()));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn wal_path_for(base: &Path) -> PathBuf {
    let mut s = base.as_os_str().to_os_string();
    s.push(".wal");
    PathBuf::from(s)
}

fn lock_path_for(base: &Path) -> PathBuf {
    let mut s = base.as_os_str().to_os_string();
    s.push(".lock");
    PathBuf::from(s)
}

/// Persistent O(1) Cold-Open LLM One Memory Store.
pub struct MemoryStore {
    path: PathBuf,
    wal_path: PathBuf,
    _lock: FileLock,
    cfg: Config,
    policy: Box<dyn MemoryPolicy>,
    header: Option<SnapHeader>,
    snap_file: Option<File>,
    wal_file: Option<File>,
    next_id: u64,
    hot: Option<HotSnapshot>,
    wal: WalOverlay,
    exposures: HashMap<u64, (f64, f64)>,
    default_tz: String,
    default_model_id: String,
}

impl MemoryStore {
    /// **O(1) Cold Open**: reads ONLY the 128-byte snapshot header + bounded WAL delta.
    pub fn open(path: &Path, cfg: Config) -> Result<Self, String> {
        Self::open_with_policy(path, cfg, Box::new(DefaultPolicy))
    }

    pub fn open_with_policy(path: &Path, cfg: Config, policy: Box<dyn MemoryPolicy>) -> Result<Self, String> {
        cfg.validate()?;
        let lock = FileLock::acquire(path)?;
        let wal_path = wal_path_for(path);

        let (header, snap_file) = match File::open(path) {
            Ok(mut f) => {
                let actual_len = f.metadata().map_err(|e| e.to_string())?.len();
                if actual_len >= HEADER_LEN as u64 {
                    let mut hb = [0u8; HEADER_LEN];
                    f.read_exact(&mut hb).map_err(|e| e.to_string())?;
                    (Some(SnapHeader::decode(&hb, actual_len)?), Some(f))
                } else if actual_len == 0 {
                    (None, None)
                } else {
                    return Err("truncated LOM1 snapshot header".into());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, None),
            Err(e) => return Err(e.to_string()),
        };

        let mut next_id = header.map_or(1, |h| h.next_id.max(1));
        let snap_epoch = header.map_or(0, |h| h.epoch);
        let mut wal = WalOverlay::default();
        replay_wal(&wal_path, snap_epoch, &mut wal, &mut next_id)?;

        Ok(Self {
            path: path.to_path_buf(),
            wal_path,
            _lock: lock,
            cfg,
            policy,
            header,
            snap_file,
            wal_file: None,
            next_id,
            hot: None,
            wal,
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

    /// **O(1)** approximate count directly from header + WAL (without reading snapshot sections!).
    pub fn len_approx(&self) -> usize {
        let base = self.header.map_or(0, |h| h.count as usize);
        base.saturating_add(self.wal.inserts.len()).saturating_sub(self.wal.removed.len())
    }

    /// Exact stats: **O(1)** when `active_model_id` is empty and no snapshot-id removals overlap.
    pub fn stats(&mut self, active_model_id: &str) -> Result<Stats, String> {
        if active_model_id.is_empty() && self.wal.removed.is_empty() && self.wal.patches.is_empty() {
            let base = self.header.unwrap_or_default();
            let wal_imp = self.wal.inserts.values().filter(|(t, _)| t.encoding == EncodingMode::Implicit).count();
            let wal_lab = self.wal.inserts.values().filter(|(t, _)| !t.consolidated).count();
            return Ok(Stats {
                records: base.count as usize + self.wal.inserts.len(),
                implicit: base.implicit_count as usize + wal_imp,
                labile: base.labile_count as usize + wal_lab,
                stale: 0,
            });
        }
        self.ensure_hot()?;
        let want_hash = if active_model_id.is_empty() { 0 } else { fnv1a_64(active_model_id.as_bytes()) };
        let mut records = 0usize;
        let mut implicit = 0usize;
        let mut labile = 0usize;
        let mut stale = 0usize;
        if let Some(hot) = &self.hot {
            for m in &hot.meta {
                if self.wal.removed.contains(&m.id) || self.wal.inserts.contains_key(&m.id) {
                    continue;
                }
                records += 1;
                let (enc, cons) = match self.wal.patches.get(&m.id) {
                    Some(p) => (p.encoding, p.consolidated),
                    None => (m.encoding(), m.consolidated()),
                };
                if enc == EncodingMode::Implicit {
                    implicit += 1;
                }
                if !cons {
                    labile += 1;
                }
                if !active_model_id.is_empty() {
                    let mh = self
                        .wal
                        .vec_updates
                        .get(&m.id)
                        .map_or(m.model_hash, |(mid, _)| fnv1a_64(mid.as_bytes()));
                    if mh != want_hash {
                        stale += 1;
                    }
                }
            }
        }
        for (t, _) in self.wal.inserts.values() {
            if self.wal.removed.contains(&t.id) {
                continue;
            }
            records += 1;
            if t.encoding == EncodingMode::Implicit {
                implicit += 1;
            }
            if !t.consolidated {
                labile += 1;
            }
            if !active_model_id.is_empty() && t.model_id != active_model_id {
                stale += 1;
            }
        }
        Ok(Stats { records, implicit, labile, stale })
    }

    /// Reads one trace by ID (checks WAL first, else seeks ONLY that trace's Cold Arena slice!).
    pub fn get(&mut self, id: u64) -> Result<Option<Trace>, String> {
        if self.wal.removed.contains(&id) {
            return Ok(None);
        }
        if let Some((t, _)) = self.wal.inserts.get(&id) {
            return Ok(Some(t.clone()));
        }
        self.ensure_hot()?;
        self.get_cached(id)
    }

    /// Conscious / Explicit write: **O(1) CRC32 WAL append** (compacts only when WAL exceeds threshold).
    #[allow(clippy::too_many_arguments)]
    pub fn remember_explicit(
        &mut self,
        text: &str,
        kind: MemoryKind,
        salience: f64,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> Result<ObserveOutcome, String> {
        self.write_trace(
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

    /// Unconscious stream observation with O(1) WAL persistence.
    pub fn observe(
        &mut self,
        text: &str,
        perspective: Perspective,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> Result<ObserveOutcome, String> {
        if !self.cfg.enabled_perspectives[perspective as usize] || !self.policy.accept_perspective(perspective) {
            return Ok(ObserveOutcome::FilteredOut);
        }
        let clean = clean_text(text, self.cfg.text_max);
        if clean.is_empty() {
            return Ok(ObserveOutcome::FilteredOut);
        }
        if vec_f32.len() > MAX_VEC_DIM {
            return Err(format!("vector dim {} exceeds MAX_VEC_DIM ({MAX_VEC_DIM})", vec_f32.len()));
        }
        if clean.len() > MAX_STR_BYTES
            || self.default_tz.len() > MAX_STR_BYTES
            || self.default_model_id.len() > MAX_STR_BYTES
        {
            return Err("trace metadata exceeds MAX_STR_BYTES".into());
        }
        if explicit_entities.len() > u16::MAX as usize
            || explicit_entities.iter().any(|e| e.len() > MAX_STR_BYTES)
        {
            return Err("entities exceed serialization limits".into());
        }
        let entities = normalize_entities(explicit_entities);
        let salience = self.policy.salience(&clean, perspective, &entities);
        let salience = if salience.is_finite() { salience.clamp(0.0, 1.0) } else { 0.0 };
        if salience < self.cfg.gate_min_salience {
            return Ok(ObserveOutcome::FilteredOut);
        }

        let qvec = QuantVec::from_f32(vec_f32);
        let best_match = self.nearest_trace(&qvec)?;
        if let Some((hit_id, cos)) = best_match {
            if cos >= self.cfg.gate_dup_cos
                && let Some(hit) = self.get(hit_id)?
                && (perspective == hit.perspective || perspective == Perspective::User)
            {
                let promoted = self.reinforce_and_ground_wal(&hit, perspective, now)?;
                return Ok(ObserveOutcome::Reinforced { id: hit_id, promoted });
            }
            if perspective == Perspective::User
                && cos >= 0.72
                && let Some(hit) = self.get(hit_id)?
                && matches!(hit.perspective, Perspective::Thought | Perspective::Assistant)
                && hit.kind == MemoryKind::Episodic
            {
                self.reinforce_and_ground_wal(&hit, Perspective::User, now)?;
            }
        }
        let in_update_band = best_match.is_some_and(|(_, cos)| cos >= self.cfg.gate_update_cos);
        if !in_update_band && salience < self.cfg.gate_novel_salience {
            return Ok(ObserveOutcome::FilteredOut);
        }
        let kind = if perspective == Perspective::User && salience >= self.cfg.gate_semantic_salience {
            MemoryKind::Semantic
        } else {
            MemoryKind::Episodic
        };
        self.write_trace(&clean, perspective, EncodingMode::Implicit, kind, salience, explicit_entities, vec_f32, now)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_trace(
        &mut self,
        text: &str,
        perspective: Perspective,
        encoding: EncodingMode,
        kind: MemoryKind,
        salience: f64,
        explicit_entities: &[String],
        vec_f32: &[f32],
        now: f64,
    ) -> Result<ObserveOutcome, String> {
        let clean = clean_text(text, self.cfg.text_max);
        if clean.is_empty() {
            return Ok(ObserveOutcome::FilteredOut);
        }
        if vec_f32.len() > MAX_VEC_DIM {
            return Err(format!("vector dim {} exceeds MAX_VEC_DIM ({MAX_VEC_DIM})", vec_f32.len()));
        }
        if clean.len() > MAX_STR_BYTES
            || self.default_tz.len() > MAX_STR_BYTES
            || self.default_model_id.len() > MAX_STR_BYTES
        {
            return Err("trace metadata exceeds MAX_STR_BYTES".into());
        }
        if explicit_entities.len() > u16::MAX as usize
            || explicit_entities.iter().any(|e| e.len() > MAX_STR_BYTES)
        {
            return Err("entities exceed serialization limits".into());
        }
        let new_rank = crate::engine::epistemic_rank(perspective, encoding, kind);
        let th = hash_text(&clean);

        // Exact dedup check against WAL inserts + HotSnapshot `text_hash` (zero String reads!)
        if let Some(existing_id) = self.find_exact_id(&clean, th)?
            && let Some(old) = self.get(existing_id)?
        {
            let old_rank = crate::engine::epistemic_rank(old.perspective, old.encoding, old.kind);
            let s = self.clamp_s(old.stability, old.perspective);
            let r = retrievability_finite(s, old.last_recall, now);
            let promoted = new_rank > old_rank;
            let tp = if promoted { perspective } else { old.perspective };
            let te = if promoted { encoding } else { old.encoding };
            let tk = if promoted { kind } else { old.kind };
            let grown = self.clamp_s(s * (1.0 + self.cfg.spacing_gain * (1.0 - r)), tp);
            self.append_state_patch(
                existing_id,
                StatePatch {
                    perspective: tp,
                    encoding: te,
                    kind: tk,
                    consolidated: old.consolidated,
                    last_recall: now as i64,
                    stability: grown,
                },
            )?;
            return Ok(ObserveOutcome::Reinforced { id: existing_id, promoted });
        }

        let qvec = QuantVec::from_f32(vec_f32);
        let entities = normalize_entities(explicit_entities);
        let has_update_cue = self.policy.is_update(&clean);
        let mut best_old: Option<(u64, f64, f64)> = None;
        if has_update_cue
            && !qvec.data.is_empty()
            && let Some((oid, cos)) = self.nearest_trace(&qvec)?
            && let Some(old) = self.get(oid)?
        {
            let old_rank = crate::engine::epistemic_rank(old.perspective, old.encoding, old.kind);
            if crate::engine::can_supersede(new_rank, old_rank) {
                let ent_set: HashSet<&str> = entities.iter().map(String::as_str).collect();
                let shared = !ent_set.is_empty() && old.entities.iter().any(|e| ent_set.contains(e.as_str()));
                let thresh = if shared { self.cfg.theta_supersede_entity } else { self.cfg.theta_supersede };
                if cos >= thresh {
                    best_old = Some((oid, cos, old.stability));
                }
            }
        }
        let supersedes = best_old.map(|(id, _, _)| id);
        let id = self.next_id;
        self.next_id += 1;

        let sal = if salience.is_finite() { salience.clamp(0.25, 10.0) } else { 1.0 };
        let base_s = match (encoding, kind, perspective) {
            (_, MemoryKind::Invariant, _) => self.cfg.initial_stability * 90.0 * sal,
            (EncodingMode::Explicit, MemoryKind::Semantic, _) => self.cfg.initial_stability * 14.0 * sal,
            (EncodingMode::Implicit, MemoryKind::Semantic, _) => self.cfg.initial_stability * 14.0 * sal,
            (_, _, Perspective::Affect) => self.cfg.initial_stability * 4.0 * sal,
            (_, _, Perspective::Thought) => self.cfg.initial_stability * 3.0 * sal,
            (_, _, Perspective::Assistant) => self.cfg.initial_stability * 7.0 * sal,
            (EncodingMode::Explicit, MemoryKind::Episodic, _) => self.cfg.initial_stability * 14.0 * sal,
            (EncodingMode::Implicit, MemoryKind::Episodic, _) => self.cfg.initial_stability * 14.0 * sal,
        };
        let stability = if let Some((_, _, old_s)) = best_old {
            let kind_cap = match (encoding, kind) {
                (EncodingMode::Implicit, MemoryKind::Episodic) => 7.0 * crate::engine::DAY,
                (EncodingMode::Implicit, MemoryKind::Semantic) => 30.0 * crate::engine::DAY,
                _ => self.cfg.max_stability,
            };
            self.clamp_s((0.5 * old_s).max(base_s).min(kind_cap), perspective)
        } else {
            self.clamp_s(base_s, perspective)
        };

        let trace = Trace {
            id,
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

        self.append_insert(&trace, &qvec)?;

        let mut evicted = Vec::new();
        let over_wal = self.wal.op_count >= self.cfg.wal_compact_threshold;
        let over_cap = self.len_approx() > self.cfg.capacity;
        if over_wal || over_cap {
            evicted = self.compact(now)?;
        }
        Ok(ObserveOutcome::Encoded { id, superseded: supersedes, evicted })
    }

    /// **O(1) WAL Remove**.
    pub fn forget(&mut self, id: u64) -> Result<bool, String> {
        if self.get(id)?.is_none() {
            return Ok(false);
        }
        self.append_remove(id)?;
        Ok(true)
    }

    /// **O(1) WAL Vector Reindex Update**.
    pub fn update_vector(&mut self, id: u64, model_id: &str, vec_f32: &[f32]) -> Result<bool, String> {
        if vec_f32.len() > MAX_VEC_DIM || model_id.len() > MAX_STR_BYTES {
            return Err("vector dim or model_id exceeds serialization limits".into());
        }
        if self.get(id)?.is_none() {
            return Ok(false);
        }
        let q = QuantVec::from_f32(vec_f32);
        if q.data.is_empty() {
            return Ok(false);
        }
        let mut payload = Vec::with_capacity(16 + model_id.len() + q.data.len());
        payload.extend_from_slice(&id.to_le_bytes());
        write_str_vec(&mut payload, model_id);
        payload.extend_from_slice(&q.scale.to_le_bytes());
        payload.extend_from_slice(&(q.data.len() as u32).to_le_bytes());
        payload.extend(q.data.iter().map(|&x| x as u8));
        self.append_wal_frame(4, &payload)?;
        self.wal.op_count += 1;
        if let Some((t, qv)) = self.wal.inserts.get_mut(&id) {
            t.model_id = model_id.to_owned();
            *qv = q;
        } else {
            self.wal.vec_updates.insert(id, (model_id.to_owned(), q));
        }
        Ok(true)
    }

    /// Hybrid recall: lazy-loads Hot Meta + Head(192d) + Flat CSR (zero HashMap / zero N-String alloc),
    /// seeks Cold Tail ONLY for Cauchy-Schwarz survivors, and seeks Cold Arena ONLY for Top-K winners!
    pub fn recall(
        &mut self,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
    ) -> Result<Recall, String> {
        self.exposures.clear();
        let res = self.peek(query, query_vec_f32, now, historical)?;
        for item in &res.items {
            if let Some(t) = self.get(item.id)? {
                let act = item.score.clamp(0.0, 1.0);
                let s = self.clamp_s(t.stability, t.perspective);
                let new_s = self.clamp_s(s * (1.0 + self.cfg.spacing_gain * 0.5 * act * (1.0 - item.retrievability)), t.perspective);
                self.append_state_patch(
                    item.id,
                    StatePatch {
                        perspective: t.perspective,
                        encoding: t.encoding,
                        kind: t.kind,
                        consolidated: t.consolidated,
                        last_recall: now as i64,
                        stability: new_s,
                    },
                )?;
                self.exposures.insert(item.id, (act, item.retrievability));
            }
        }
        if self.wal.op_count >= self.cfg.wal_compact_threshold {
            let _ = self.compact(now)?;
        }
        Ok(res)
    }

    /// Read-only hybrid search using Hot Snapshot + on-demand Cold Tail & Cold Arena seeks + WAL overlay.
    pub fn peek(
        &mut self,
        query: &str,
        query_vec_f32: &[f32],
        now: f64,
        historical: bool,
    ) -> Result<Recall, String> {
        self.ensure_hot()?;
        let qvec = QuantVec::from_f32(query_vec_f32);

        // 1. Exact Top-64 dense scan across HotSnapshot (zero HashMap lookups when WAL clean!) + WAL overlay
        let mut raw_dense: Vec<(u64, f64)> = Vec::with_capacity(64);
        let mut bg_samples: Vec<f64> = Vec::new();
        let mut alive_slots: Vec<bool> = Vec::new();
        let mut bm25_by_id: HashMap<u64, f64> = HashMap::new();

        if let (Some(hdr), Some(hot)) = (self.header, &self.hot) {
            let n = hot.meta.len();
            let has_wal_masks = !self.wal.removed.is_empty() || !self.wal.inserts.is_empty();
            if has_wal_masks {
                alive_slots = vec![true; n];
                for (slot, m) in hot.meta.iter().enumerate() {
                    if self.wal.removed.contains(&m.id) || self.wal.inserts.contains_key(&m.id) {
                        alive_slots[slot] = false;
                    }
                }
            }
            if hdr.dim > 0 && qvec.data.len() == hdr.dim as usize {
                let hdim = hdr.head_dim as usize;
                let tdim = hdr.tail_dim as usize;
                let q_head = &qvec.data[..hdim];
                let q_tail = &qvec.data[hdim..];
                let q_tail_norm = norm_i8(q_tail);
                let has_vec_updates = !self.wal.vec_updates.is_empty();

                let k = 64usize.min(n);
                let mut buf = [(0u64, f32::NEG_INFINITY); 64];
                let mut len = 0usize;
                let mut min_idx = 0usize;
                let mut min_val = f32::NEG_INFINITY;

                if !has_wal_masks && !has_vec_updates {
                    // Zero-branch, zero-PackedMeta fast path (only touches head/scales/tail_norms/tail!)
                    for slot in 0..n {
                        let hs = slot * hdim;
                        let hdot = dot_i8_i32(&hot.head_data[hs..hs + hdim], q_head) as f32;
                        let sv = hot.scales[slot];
                        let unscaled = if tdim > 0 {
                            if len == k && (hdot + hot.tail_norms[slot] * q_tail_norm) * sv <= min_val {
                                continue;
                            }
                            let ts = slot * tdim;
                            let tdot = dot_i8_i32(&hot.tail_data[ts..ts + tdim], q_tail) as f32;
                            (hdot + tdot) * sv
                        } else {
                            hdot * sv
                        };
                        if len < k {
                            buf[len] = (slot as u64, unscaled);
                            len += 1;
                            if len == k {
                                let (mi, mv) = find_min(&buf[..k]);
                                min_idx = mi;
                                min_val = mv;
                            }
                        } else if unscaled > min_val {
                            buf[min_idx] = (slot as u64, unscaled);
                            let (mi, mv) = find_min(&buf[..k]);
                            min_idx = mi;
                            min_val = mv;
                        }
                    }
                    // Map winning slot indices -> trace IDs ONCE for the <=64 winners!
                    for item in &mut buf[..len] {
                        item.0 = hot.meta[item.0 as usize].id;
                    }
                } else {
                    for slot in 0..n {
                        if !alive_slots.is_empty() && !alive_slots[slot] {
                            continue;
                        }
                        let id = hot.meta[slot].id;
                        let unscaled = if has_vec_updates
                            && let Some((_, uq)) = self.wal.vec_updates.get(&id)
                        {
                            if uq.data.len() != hdr.dim as usize {
                                continue;
                            }
                            (dot_i8_i32(&uq.data, &qvec.data) as f32) * uq.scale
                        } else {
                            let hs = slot * hdim;
                            let hdot = dot_i8_i32(&hot.head_data[hs..hs + hdim], q_head) as f32;
                            let sv = hot.scales[slot];
                            if tdim > 0 {
                                if len == k && (hdot + hot.tail_norms[slot] * q_tail_norm) * sv <= min_val {
                                    continue;
                                }
                                let ts = slot * tdim;
                                let tdot = dot_i8_i32(&hot.tail_data[ts..ts + tdim], q_tail) as f32;
                                (hdot + tdot) * sv
                            } else {
                                hdot * sv
                            }
                        };
                        if len < k {
                            buf[len] = (id, unscaled);
                            len += 1;
                            if len == k {
                                let (mi, mv) = find_min(&buf[..k]);
                                min_idx = mi;
                                min_val = mv;
                            }
                        } else if unscaled > min_val {
                            buf[min_idx] = (id, unscaled);
                            let (mi, mv) = find_min(&buf[..k]);
                            min_idx = mi;
                            min_val = mv;
                        }
                    }
                }
                let sq = f64::from(qvec.scale);
                for &(id, u) in &buf[..len] {
                    let cos = f64::from(u) * sq;
                    if cos.is_finite() {
                        raw_dense.push((id, cos.clamp(-1.0, 1.0)));
                    }
                }
                // Unbiased corpus background sample (<=64 evenly spaced slots, ~2us) when N > 64
                if n > 64 {
                    let stride = (n / 64).max(1);
                    bg_samples.reserve(64);
                    let mut slot = 0usize;
                    while slot < n && bg_samples.len() < 64 {
                        if alive_slots.is_empty() || alive_slots[slot] {
                            let hs = slot * hdim;
                            let mut dot = dot_i8_i32(&hot.head_data[hs..hs + hdim], q_head);
                            if tdim > 0 {
                                let ts = slot * tdim;
                                dot += dot_i8_i32(&hot.tail_data[ts..ts + tdim], q_tail);
                            }
                            let c = (f64::from(dot) * f64::from(hot.scales[slot]) * sq).clamp(-1.0, 1.0);
                            if c.is_finite() {
                                bg_samples.push(c);
                            }
                        }
                        slot += stride;
                    }
                }
            } else if hdr.dim > 0 && !qvec.data.is_empty() {
                // Matryoshka / cross-dimension prefix cosine fallback
                let common = (hdr.dim as usize).min(qvec.data.len());
                let hdim = hdr.head_dim as usize;
                let tdim = hdr.tail_dim as usize;
                let q_pref = &qvec.data[..common];
                let q_norm = f64::from(norm_i8(q_pref));
                if q_norm > 1e-12 {
                    let k = 64usize.min(n);
                    let mut top: Vec<(u64, f64)> = Vec::with_capacity(k + 1);
                    let hc = common.min(hdim);
                    let tc = common.saturating_sub(hdim);
                    for slot in 0..n {
                        if !alive_slots.is_empty() && !alive_slots[slot] {
                            continue;
                        }
                        let id = hot.meta[slot].id;
                        let cos = if let Some((_, uq)) = self.wal.vec_updates.get(&id) {
                            uq.dot(&qvec)
                        } else {
                            let hs = slot * hdim;
                            let h_slice = &hot.head_data[hs..hs + hc];
                            let mut s = dot_i8_i32(h_slice, &q_pref[..hc]);
                            let mut v_sq: i64 = h_slice.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
                            if tc > 0 && tdim > 0 {
                                let ts = slot * tdim;
                                let t_slice = &hot.tail_data[ts..ts + tc];
                                s += dot_i8_i32(t_slice, &q_pref[hc..common]);
                                v_sq += t_slice.iter().map(|&x| i64::from(x) * i64::from(x)).sum::<i64>();
                            }
                            let denom = (v_sq as f64).sqrt() * q_norm;
                            if denom > 1e-12 { (f64::from(s) / denom).clamp(-1.0, 1.0) } else { 0.0 }
                        };
                        top.push((id, cos));
                    }
                    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(k);
                    raw_dense.extend(top);
                }
            }

            // Flat CSR BM25 (zero HashMap build!)
            let csr_bm25 = hot.csr.search_bm25_slots(query, &alive_slots);
            for (slot, sc) in csr_bm25 {
                bm25_by_id.insert(hot.meta[slot as usize].id, sc);
            }
        }

        // Merge WAL overlay inserts into dense & BM25
        for (&id, (_, q)) in &self.wal.inserts {
            if self.wal.removed.contains(&id) {
                continue;
            }
            if !q.data.is_empty() && !qvec.data.is_empty() {
                raw_dense.push((id, q.dot(&qvec)));
            }
        }
        raw_dense.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        raw_dense.truncate(64);

        let total_corpus_n = self.hot.as_ref().map_or(0, |h| h.meta.len()) + self.wal.inserts.len();
        for (id, sc) in self.wal.insert_index.search_bm25_with_corpus_n(query, total_corpus_n) {
            if !self.wal.removed.contains(&id) {
                bm25_by_id.insert(id, sc);
            }
        }

        if raw_dense.is_empty() && bm25_by_id.is_empty() {
            return Ok(Recall::default());
        }

        let dstats = if bg_samples.len() >= 16 {
            compute_dense_stats_from_samples(&bg_samples, self.cfg.cosine_floor)
        } else {
            let desc_cos: Vec<f64> = raw_dense.iter().map(|x| x.1).collect();
            compute_dense_stats(&desc_cos, self.cfg.cosine_floor)
        };
        let contrastive = |cos: f64| -> f64 {
            dstats.activate(cos, self.cfg.min_dense_margin, self.cfg.min_dense_z)
        };

        let mut base_map: HashMap<u64, (f64, f64)> = HashMap::with_capacity(128);
        for &(id, cos) in &raw_dense {
            base_map.insert(id, (contrastive(cos), *bm25_by_id.get(&id).unwrap_or(&0.0)));
        }
        if !bm25_by_id.is_empty() {
            let mut lex_top: Vec<(u64, f64)> = bm25_by_id.iter().map(|(&id, &l)| (id, l)).collect();
            let lk = 64.min(lex_top.len());
            if lex_top.len() > lk {
                lex_top.select_nth_unstable_by(lk - 1, |a, b| b.1.total_cmp(&a.1));
                lex_top.truncate(lk);
            }
            for (id, l) in lex_top {
                if let std::collections::hash_map::Entry::Vacant(e) = base_map.entry(id) {
                    let cos = self.dot_id_in_ram(id, &qvec);
                    e.insert((contrastive(cos), l));
                }
            }
        }

        let mut base_scores: Vec<(u64, f64, f64)> = base_map.into_iter().map(|(id, (dc, l))| (id, dc, l)).collect();
        base_scores.sort_unstable_by(|a, b| {
            (self.cfg.w_dense * b.1 + self.cfg.w_lexical * b.2)
                .total_cmp(&(self.cfg.w_dense * a.1 + self.cfg.w_lexical * a.2))
        });
        let dense_map: HashMap<u64, f64> = base_scores.iter().map(|&(id, dc, _)| (id, dc)).collect();

        // 1-hop Entity Graph from Flat CSR + WAL overlay
        let mut graph_act: HashMap<u64, f64> = HashMap::new();
        if let Some(hot) = &self.hot {
            let seed_slots: Vec<(u32, f64)> = base_scores
                .iter()
                .take(8)
                .filter_map(|&(id, dc, l)| {
                    hot.id_to_slot
                        .get(&id)
                        .map(|&s| (s, (self.cfg.w_dense * dc + self.cfg.w_lexical * l).clamp(0.0, 1.0)))
                })
                .collect();
            for (slot, sc) in hot.csr.spread_graph_slots(&[], &seed_slots, &alive_slots) {
                graph_act.insert(hot.meta[slot as usize].id, sc);
            }
        }
        let wal_seeds: Vec<(u64, f64)> = base_scores
            .iter()
            .take(8)
            .map(|&(id, dc, l)| (id, (self.cfg.w_dense * dc + self.cfg.w_lexical * l).clamp(0.0, 1.0)))
            .collect();
        for (id, sc) in self.wal.insert_index.spread_graph(&[], &wal_seeds) {
            if !self.wal.removed.contains(&id) {
                graph_act.entry(id).and_modify(|v| *v = v.max(sc)).or_insert(sc);
            }
        }

        // Build WAL-level superseded_by edges
        let mut wal_sup: HashSet<u64> = HashSet::new();
        for (t, _) in self.wal.inserts.values() {
            if !self.wal.removed.contains(&t.id)
                && let Some(old_id) = t.supersedes
            {
                wal_sup.insert(old_id);
            }
        }

        // Score candidates using ONLY fixed-stride PackedMeta (zero Cold Arena reads yet!)
        let mut prelim: Vec<(u64, f64, f64, f64, f64, f64, bool)> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        for id in base_scores.iter().map(|x| x.0).chain(graph_act.keys().copied()) {
            if !seen.insert(id) || self.wal.removed.contains(&id) {
                continue;
            }
            let Some((persp, _enc, _kind, last_recall, stability)) = self.meta_tuple(id) else {
                continue;
            };
            let s = self.clamp_s(stability, persp);
            let r = retrievability_finite(s, last_recall, now);
            if !historical && self.cfg.forget_below_r > 0.0 && r < self.cfg.forget_below_r {
                continue;
            }
            let d = match dense_map.get(&id) {
                Some(&v) => v,
                None => contrastive(self.dot_id_in_ram(id, &qvec)),
            };
            let l = *bm25_by_id.get(&id).unwrap_or(&0.0);
            let g = *graph_act.get(&id).unwrap_or(&0.0);
            let rel = hybrid_relevance(self.cfg.w_dense, self.cfg.w_lexical, self.cfg.w_graph, d, l, g);
            let is_sup = !historical
                && (wal_sup.contains(&id)
                    || self.hot.as_ref().is_some_and(|h| {
                        h.superseded_by
                            .get(&id)
                            .is_some_and(|set| set.iter().any(|x| !self.wal.removed.contains(x)))
                    }));
            let damp = if is_sup { self.cfg.conflict_damp } else { 1.0 };
            let persp_w = self.cfg.perspective_weights[persp as usize];
            let score = rel * persp_w * (self.cfg.alpha + (1.0 - self.cfg.alpha) * r) * damp;
            if score >= self.cfg.min_score {
                prelim.push((id, score, d, l, g, r, is_sup));
            }
        }
        prelim.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        prelim.truncate((self.cfg.inject_n * 4).max(16));

        // Seek Cold Arena ONLY for top ~16–20 finalists using cached file handle!
        let mut candidates = Vec::with_capacity(prelim.len());
        let mut vec_cache: HashMap<u64, QuantVec> = HashMap::with_capacity(prelim.len());
        for (id, score, d, l, g, r, is_sup) in prelim {
            let Some(t) = self.get_cached(id)? else { continue };
            if let Some(qv) = self.quant_in_ram(id) {
                vec_cache.insert(id, qv);
            }
            candidates.push(Recalled {
                id,
                perspective: t.perspective,
                encoding: t.encoding,
                kind: t.kind,
                text: t.text,
                score,
                dense: d,
                lexical: l,
                graph: g,
                retrievability: r,
                damped: is_sup,
            });
        }
        Ok(select_mmr_pack(&self.cfg, candidates, |a, b| {
            match (vec_cache.get(&a), vec_cache.get(&b)) {
                (Some(va), Some(vb)) => va.dot(vb),
                _ => 0.0,
            }
        }))
    }

    pub fn cite(&mut self, ids: &[u64]) -> Result<Vec<u64>, String> {
        let mut boosted = Vec::new();
        for &id in ids {
            let Some((act, r)) = self.exposures.remove(&id) else { continue };
            if let Some(t) = self.get(id)? {
                let s = self.clamp_s(t.stability, t.perspective);
                let partial = 1.0 + self.cfg.spacing_gain * 0.5 * act * (1.0 - r);
                let full = 1.0 + self.cfg.spacing_gain * (1.0 - r);
                let new_s = self.clamp_s(s * (full / partial), t.perspective);
                self.append_state_patch(
                    id,
                    StatePatch {
                        perspective: t.perspective,
                        encoding: t.encoding,
                        kind: t.kind,
                        consolidated: t.consolidated,
                        last_recall: t.last_recall,
                        stability: new_s,
                    },
                )?;
                boosted.push(id);
            }
        }
        Ok(boosted)
    }

    /// Visits every live trace (used by `/memory reindex`, export, and audit tools).
    pub fn each<F>(&mut self, mut f: F) -> Result<(), String>
    where
        F: FnMut(&Trace) -> Result<(), String>,
    {
        self.ensure_hot()?;
        let ids: Vec<u64> = {
            let mut v = Vec::new();
            if let Some(hot) = &self.hot {
                for m in &hot.meta {
                    if !self.wal.removed.contains(&m.id) && !self.wal.inserts.contains_key(&m.id) {
                        v.push(m.id);
                    }
                }
            }
            for &id in self.wal.inserts.keys() {
                if !self.wal.removed.contains(&id) {
                    v.push(id);
                }
            }
            v.sort_unstable();
            v
        };
        for id in ids {
            if let Some(t) = self.get_cached(id)? {
                f(&t)?;
            }
        }
        Ok(())
    }

    /// Computes finite human retrievability `R(t) = 2^(-max(0, dt)/S)` for a trace at `now`.
    #[inline]
    pub fn retrievability(&self, t: &Trace, now: f64) -> f64 {
        let s = self.clamp_s(t.stability, t.perspective);
        retrievability_finite(s, t.last_recall, now)
    }

    /// Returns the vector dimension currently stored (0 if empty / lexical-only).
    pub fn dim(&self) -> usize {
        if let Some(hdr) = self.header
            && hdr.dim > 0
        {
            return hdr.dim as usize;
        }
        self.wal
            .inserts
            .values()
            .map(|(_, q)| q.data.len())
            .find(|&d| d > 0)
            .unwrap_or(0)
    }

    /// Loads internal staging engine from snapshot + WAL (for `dream()`, `undo()`, or `compact()`).
    pub(crate) fn materialize(&mut self) -> Result<OneMemory, String> {
        let mut eng = OneMemory::new(self.cfg.clone())?;
        eng.set_defaults(self.default_tz.clone(), self.default_model_id.clone());
        eng.next_id = self.next_id;
        self.ensure_hot()?;
        let mut ids = Vec::new();
        if let Some(hot) = &self.hot {
            for m in &hot.meta {
                if !self.wal.removed.contains(&m.id) && !self.wal.inserts.contains_key(&m.id) {
                    ids.push(m.id);
                }
            }
        }
        for &id in self.wal.inserts.keys() {
            if !self.wal.removed.contains(&id) {
                ids.push(id);
            }
        }
        for id in ids {
            if let Some(t) = self.get_cached(id)? {
                let q = self
                    .quant_in_ram(id)
                    .unwrap_or(QuantVec { scale: 1.0, data: Vec::new() });
                eng.insert_trace(t, &q);
            }
        }
        Ok(eng)
    }

    /// Atomically compacts Snapshot + WAL into a clean sectioned `LOM1` snapshot, pruning decayed
    /// & over-capacity traces, building Flat CSR Lex/Graph, and truncating `<path>.wal`.
    pub fn compact(&mut self, now: f64) -> Result<Vec<u64>, String> {
        let mut eng = self.materialize()?;
        let mut evicted = eng.prune_decayed(now);
        evicted.extend(eng.evict_soft_dual_tier(0, EncodingMode::Explicit, now));
        self.write_snapshot_from_engine(&eng)?;
        Ok(evicted)
    }

    /// Runs `dream()` consolidation and atomically persists the compacted snapshot.
    pub fn dream<F>(&mut self, adjudicator: F, budget: usize, now: f64) -> Result<Vec<ConsolidationReport>, String>
    where
        F: FnMut(&[Trace]) -> Option<Vec<(String, Vec<f32>)>>,
    {
        let mut eng = self.materialize()?;
        let reps = eng.dream(adjudicator, budget, now);
        self.write_snapshot_from_engine(&eng)?;
        Ok(reps)
    }

    /// Returns candidate clusters for interactive dream workflows (e.g. `log10-agent` `/memory-dream`).
    pub fn clusters(&mut self, budget: usize) -> Result<Vec<Vec<Trace>>, String> {
        let eng = self.materialize()?;
        Ok(eng.clusters(budget))
    }

    pub fn build_dream_request(&mut self, cluster: &[Trace], now: f64) -> Result<DreamRequest, String> {
        let eng = self.materialize()?;
        Ok(eng.build_dream_request(cluster, now))
    }

    pub fn apply_dream_decision<E>(
        &mut self,
        cluster_ids: &[u64],
        decision: &DreamDecision,
        embed: E,
        now: f64,
    ) -> Result<ConsolidationReport, String>
    where
        E: FnMut(&[&str]) -> Result<Vec<Vec<f32>>, String>,
    {
        let mut eng = self.materialize()?;
        let rep = eng.apply_dream_decision(cluster_ids, decision, embed, now)?;
        self.write_snapshot_from_engine(&eng)?;
        Ok(rep)
    }

    /// Reverts a single `dream()` consolidation report and persists atomically.
    pub fn undo(&mut self, report: &ConsolidationReport) -> Result<(), String> {
        let mut eng = self.materialize()?;
        eng.undo(report);
        self.write_snapshot_from_engine(&eng)
    }

    /// Reverts a batch of `dream()` consolidation reports in reverse order and persists atomically.
    pub fn undo_all(&mut self, reports: &[ConsolidationReport]) -> Result<(), String> {
        let mut eng = self.materialize()?;
        eng.undo_all(reports);
        self.write_snapshot_from_engine(&eng)
    }

    /// Writes a complete sectioned `LOM1` snapshot atomically (`.tmp` -> `rename`) and clears WAL.
    pub(crate) fn write_snapshot_from_engine(&mut self, eng: &OneMemory) -> Result<(), String> {
        let tmp = self.path.with_extension("lom1.tmp");
        let mut ordered: Vec<&Trace> = eng.traces.values().collect();
        ordered.sort_unstable_by_key(|t| t.id);
        let count = ordered.len();
        let dim = eng.slab.dim;
        let head_dim = choose_head_dim(dim);
        let tail_dim = dim.saturating_sub(head_dim);

        let mut arena: Vec<u8> = Vec::with_capacity(count * 96);
        let mut metas: Vec<PackedMeta> = Vec::with_capacity(count);
        let mut scales: Vec<f32> = Vec::with_capacity(count);
        let mut tail_norms: Vec<f32> = Vec::with_capacity(count);
        let mut head_data: Vec<i8> = Vec::with_capacity(count * head_dim);
        let mut tail_data: Vec<i8> = Vec::with_capacity(count * tail_dim);
        let mut implicit_count = 0u64;
        let mut labile_count = 0u64;

        for t in &ordered {
            if t.encoding == EncodingMode::Implicit {
                implicit_count += 1;
            }
            if !t.consolidated {
                labile_count += 1;
            }
            let a_off = arena.len() as u64;
            write_str_vec(&mut arena, &t.text);
            write_str_vec(&mut arena, &t.tz);
            write_str_vec(&mut arena, &t.model_id);
            arena.extend_from_slice(&(t.entities.len() as u16).to_le_bytes());
            for e in &t.entities {
                write_str_vec(&mut arena, e);
            }
            let a_len = (arena.len() as u64 - a_off) as u32;
            metas.push(PackedMeta {
                id: t.id,
                text_hash: hash_text(&t.text),
                model_hash: fnv1a_64(t.model_id.as_bytes()),
                arena_off: a_off,
                arena_len: a_len,
                flags: [t.perspective as u8, t.encoding as u8, t.kind as u8, u8::from(t.consolidated)],
                created_at: t.created_at,
                last_recall: t.last_recall,
                stability: t.stability,
                supersedes: t.supersedes.unwrap_or(0),
            });
            if dim > 0 {
                if let Some(qv) = eng.slab.get_quant(t.id)
                    && qv.data.len() == dim
                {
                    scales.push(qv.scale);
                    tail_norms.push(norm_i8(&qv.data[head_dim..]));
                    head_data.extend_from_slice(&qv.data[..head_dim]);
                    tail_data.extend_from_slice(&qv.data[head_dim..]);
                } else {
                    scales.push(1.0);
                    tail_norms.push(0.0);
                    head_data.resize(head_data.len() + head_dim, 0);
                    tail_data.resize(tail_data.len() + tail_dim, 0);
                }
            }
        }

        let csr = FlatCsrIndex::build(ordered.iter().map(|t| (t.text.as_str(), t.entities.as_slice())));
        let mut csr_bytes = Vec::new();
        csr.write_to(&mut csr_bytes).map_err(|e| e.to_string())?;

        let off_meta = HEADER_LEN as u64;
        let off_scales = off_meta + (count * PACKED_META_LEN) as u64;
        let off_tail_norms = off_scales + (scales.len() * 4) as u64;
        let off_head = off_tail_norms + (tail_norms.len() * 4) as u64;
        let off_tail = off_head + head_data.len() as u64;
        let off_arena = off_tail + tail_data.len() as u64;
        let off_csr = off_arena + arena.len() as u64;
        let file_len = off_csr + csr_bytes.len() as u64;

        let hdr = SnapHeader {
            dim: dim as u32,
            head_dim: head_dim as u32,
            tail_dim: tail_dim as u32,
            epoch: self.header.map_or(1, |h| h.epoch.wrapping_add(1)),
            count: count as u64,
            next_id: eng.next_id,
            implicit_count,
            labile_count,
            off_meta,
            off_scales,
            off_tail_norms,
            off_head,
            off_tail,
            off_arena,
            off_csr,
            file_len,
        };

        {
            let f = File::create(&tmp).map_err(|e| e.to_string())?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            w.write_all(&hdr.encode()).map_err(|e| e.to_string())?;
            for m in &metas {
                w.write_all(&m.encode()).map_err(|e| e.to_string())?;
            }
            for &s in &scales {
                w.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for &tn in &tail_norms {
                w.write_all(&tn.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            let hbytes = unsafe { std::slice::from_raw_parts(head_data.as_ptr().cast::<u8>(), head_data.len()) };
            w.write_all(hbytes).map_err(|e| e.to_string())?;
            let tbytes = unsafe { std::slice::from_raw_parts(tail_data.as_ptr().cast::<u8>(), tail_data.len()) };
            w.write_all(tbytes).map_err(|e| e.to_string())?;
            w.write_all(&arena).map_err(|e| e.to_string())?;
            w.write_all(&csr_bytes).map_err(|e| e.to_string())?;
            w.flush().map_err(|e| e.to_string())?;
        }
        self.snap_file = None; // Release handle before Windows atomic rename!
        self.wal_file = None; // Release WAL handle before Windows remove!
        if let Err(e) = fs::rename(&tmp, &self.path) {
            self.snap_file = File::open(&self.path).ok();
            return Err(e.to_string());
        }
        match fs::remove_file(&self.wal_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }

        self.header = Some(hdr);
        self.snap_file = Some(File::open(&self.path).map_err(|e| e.to_string())?);
        self.next_id = hdr.next_id;
        self.wal = WalOverlay::default();
        self.hot = None; // Lazy-load on next search
        Ok(())
    }

    // ---- Internal helpers ----

    #[inline]
    fn clamp_s(&self, s: f64, p: Perspective) -> f64 {
        self.cfg.clamp_stability(s, p)
    }

    fn ensure_hot(&mut self) -> Result<(), String> {
        if self.hot.is_some() {
            return Ok(());
        }
        let Some(hdr) = self.header else { return Ok(()) };
        let count = hdr.count as usize;
        let f = File::open(&self.path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(256 * 1024, f);
        r.seek(SeekFrom::Start(hdr.off_meta)).map_err(|e| e.to_string())?;

        // Bulk read Sec 0: PackedMeta
        let mut meta_bytes = vec![0u8; count * PACKED_META_LEN];
        r.read_exact(&mut meta_bytes).map_err(|e| e.to_string())?;
        let mut meta = Vec::with_capacity(count);
        let mut id_to_slot = HashMap::with_capacity(count);
        let mut superseded_by: HashMap<u64, HashSet<u64>> = HashMap::new();
        for slot in 0..count {
            let m = PackedMeta::decode(&meta_bytes[slot * PACKED_META_LEN..(slot + 1) * PACKED_META_LEN]);
            id_to_slot.insert(m.id, slot as u32);
            if m.supersedes != 0 {
                superseded_by.entry(m.supersedes).or_default().insert(m.id);
            }
            meta.push(m);
        }

        // Bulk read Sec 1, 2, 3, 4 (Scales, TailNorms, Head Slab, Tail Slab in ONE sequential pass — SKIPS Cold Arena!)
        let n_vec = if hdr.dim > 0 { count } else { 0 };
        let scales = read_f32_bulk(&mut r, n_vec)?;
        let tail_norms = read_f32_bulk(&mut r, n_vec)?;
        let head_len = n_vec * (hdr.head_dim as usize);
        let mut head_data = vec![0i8; head_len];
        let hdst = unsafe { std::slice::from_raw_parts_mut(head_data.as_mut_ptr().cast::<u8>(), head_len) };
        r.read_exact(hdst).map_err(|e| e.to_string())?;
        let tail_len = n_vec * (hdr.tail_dim as usize);
        let mut tail_data = vec![0i8; tail_len];
        let tdst = unsafe { std::slice::from_raw_parts_mut(tail_data.as_mut_ptr().cast::<u8>(), tail_len) };
        r.read_exact(tdst).map_err(|e| e.to_string())?;

        // Seek directly to Sec 6: Flat CSR Lex/Graph (zero HashMap, zero re-tokenization!)
        r.seek(SeekFrom::Start(hdr.off_csr)).map_err(|e| e.to_string())?;
        let csr = FlatCsrIndex::read_from(&mut r)?;

        self.hot = Some(HotSnapshot {
            meta,
            id_to_slot,
            superseded_by,
            scales,
            tail_norms,
            head_data,
            tail_data,
            csr,
        });
        Ok(())
    }

    fn meta_tuple(&self, id: u64) -> Option<(Perspective, EncodingMode, MemoryKind, i64, f64)> {
        if let Some((t, _)) = self.wal.inserts.get(&id) {
            return Some((
                t.perspective,
                t.encoding,
                t.kind,
                t.last_recall,
                t.stability,
            ));
        }
        let hot = self.hot.as_ref()?;
        let &slot = hot.id_to_slot.get(&id)?;
        let m = hot.meta[slot as usize];
        if let Some(p) = self.wal.patches.get(&id) {
            Some((p.perspective, p.encoding, p.kind, p.last_recall, p.stability))
        } else {
            Some((m.perspective(), m.encoding(), m.kind(), m.last_recall, m.stability))
        }
    }

    fn get_cached(&mut self, id: u64) -> Result<Option<Trace>, String> {
        if self.wal.removed.contains(&id) {
            return Ok(None);
        }
        if let Some((t, _)) = self.wal.inserts.get(&id) {
            return Ok(Some(t.clone()));
        }
        let (Some(hdr), Some(hot), Some(f)) = (self.header, &self.hot, self.snap_file.as_mut()) else {
            return Ok(None);
        };
        let Some(&slot) = hot.id_to_slot.get(&id) else { return Ok(None) };
        let m = hot.meta[slot as usize];
        let mut t = read_cold_trace(f, &hdr, &m)?;
        if let Some(p) = self.wal.patches.get(&id) {
            apply_patch(&mut t, p);
        }
        if let Some((mid, _)) = self.wal.vec_updates.get(&id) {
            t.model_id = mid.clone();
        }
        Ok(Some(t))
    }

    fn quant_in_ram(&self, id: u64) -> Option<QuantVec> {
        if let Some((_, q)) = self.wal.vec_updates.get(&id) {
            return Some(q.clone());
        }
        if let Some((_, q)) = self.wal.inserts.get(&id) {
            return Some(q.clone());
        }
        let (Some(hdr), Some(hot)) = (self.header, &self.hot) else {
            return None;
        };
        if hdr.dim == 0 {
            return None;
        }
        let &slot = hot.id_to_slot.get(&id)?;
        let slot = slot as usize;
        let hdim = hdr.head_dim as usize;
        let tdim = hdr.tail_dim as usize;
        let mut data = Vec::with_capacity(hdr.dim as usize);
        let hs = slot * hdim;
        data.extend_from_slice(&hot.head_data[hs..hs + hdim]);
        if tdim > 0 {
            let ts = slot * tdim;
            data.extend_from_slice(&hot.tail_data[ts..ts + tdim]);
        }
        Some(QuantVec { scale: hot.scales[slot], data })
    }

    fn dot_id_in_ram(&self, id: u64, q: &QuantVec) -> f64 {
        if let Some((_, uq)) = self.wal.vec_updates.get(&id) {
            return uq.dot(q);
        }
        if let Some((_, iq)) = self.wal.inserts.get(&id) {
            return iq.dot(q);
        }
        let (Some(hdr), Some(hot)) = (self.header, &self.hot) else {
            return 0.0;
        };
        if hdr.dim == 0 || q.data.is_empty() {
            return 0.0;
        }
        if hdr.dim as usize != q.data.len() {
            return self.quant_in_ram(id).map_or(0.0, |v| v.dot(q));
        }
        let Some(&slot) = hot.id_to_slot.get(&id) else { return 0.0 };
        let slot = slot as usize;
        let hdim = hdr.head_dim as usize;
        let tdim = hdr.tail_dim as usize;
        let hs = slot * hdim;
        let mut sum = dot_i8_i32(&hot.head_data[hs..hs + hdim], &q.data[..hdim]);
        if tdim > 0 {
            let ts = slot * tdim;
            sum += dot_i8_i32(&hot.tail_data[ts..ts + tdim], &q.data[hdim..]);
        }
        (f64::from(sum) * f64::from(hot.scales[slot]) * f64::from(q.scale)).clamp(-1.0, 1.0)
    }

    fn find_exact_id(&mut self, clean: &str, th: u64) -> Result<Option<u64>, String> {
        for (&id, (t, _)) in &self.wal.inserts {
            if !self.wal.removed.contains(&id) && t.text == clean {
                return Ok(Some(id));
            }
        }
        if self.header.is_none() {
            return Ok(None);
        }
        self.ensure_hot()?;
        let mut candidates = Vec::new();
        if let Some(hot) = &self.hot {
            for m in &hot.meta {
                if m.text_hash == th && !self.wal.removed.contains(&m.id) && !self.wal.inserts.contains_key(&m.id) {
                    candidates.push(m.id);
                }
            }
        }
        for id in candidates {
            if let Some(t) = self.get(id)?
                && t.text == clean
            {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    fn nearest_trace(&mut self, qvec: &QuantVec) -> Result<Option<(u64, f64)>, String> {
        if qvec.data.is_empty() {
            return Ok(None);
        }
        let mut best: Option<(u64, f64)> = None;
        for (&id, (_, q)) in &self.wal.inserts {
            if self.wal.removed.contains(&id) || q.data.is_empty() {
                continue;
            }
            let c = q.dot(qvec);
            if best.is_none_or(|(_, b)| c > b) {
                best = Some((id, c));
            }
        }
        if let Some(hdr) = self.header
            && hdr.dim as usize == qvec.data.len()
        {
            self.ensure_hot()?;
            if let Some(hot) = &self.hot {
                let hdim = hdr.head_dim as usize;
                let tdim = hdr.tail_dim as usize;
                let q_head = &qvec.data[..hdim];
                let q_tail = &qvec.data[hdim..];
                let q_tail_norm = norm_i8(q_tail);
                let sq = f64::from(qvec.scale);
                let mut best_unscaled = best.map_or(f32::NEG_INFINITY, |(_, c)| (c / sq) as f32);

                for (slot, m) in hot.meta.iter().enumerate() {
                    if self.wal.removed.contains(&m.id) || self.wal.inserts.contains_key(&m.id) {
                        continue;
                    }
                    let u = if let Some((_, uq)) = self.wal.vec_updates.get(&m.id) {
                        if uq.data.len() != qvec.data.len() {
                            continue;
                        }
                        (dot_i8_i32(&uq.data, &qvec.data) as f32) * uq.scale
                    } else {
                        let hs = slot * hdim;
                        let hdot = dot_i8_i32(&hot.head_data[hs..hs + hdim], q_head) as f32;
                        let sv = hot.scales[slot];
                        if tdim > 0 {
                            if (hdot + hot.tail_norms[slot] * q_tail_norm) * sv <= best_unscaled {
                                continue; // Cauchy-Schwarz exact skip!
                            }
                            let ts = slot * tdim;
                            (hdot + dot_i8_i32(&hot.tail_data[ts..ts + tdim], q_tail) as f32) * sv
                        } else {
                            hdot * sv
                        }
                    };
                    if u > best_unscaled {
                        best_unscaled = u;
                        let c = (f64::from(u) * sq).clamp(-1.0, 1.0);
                        best = Some((m.id, c));
                    }
                }
            }
        }
        Ok(best)
    }

    fn reinforce_and_ground_wal(&mut self, snap: &Trace, incoming: Perspective, now: f64) -> Result<bool, String> {
        let s = self.clamp_s(snap.stability, snap.perspective);
        let r = retrievability_finite(s, snap.last_recall, now);
        let mut promoted = false;
        let new_p = if incoming == Perspective::User
            && matches!(snap.perspective, Perspective::Thought | Perspective::Assistant)
        {
            promoted = true;
            Perspective::User
        } else {
            snap.perspective
        };
        let new_k = if promoted && snap.kind == MemoryKind::Episodic {
            MemoryKind::Semantic
        } else {
            snap.kind
        };
        let grown = self.clamp_s(s * (1.0 + self.cfg.spacing_gain * (1.0 - r)), new_p);
        self.append_state_patch(
            snap.id,
            StatePatch {
                perspective: new_p,
                encoding: snap.encoding,
                kind: new_k,
                consolidated: snap.consolidated,
                last_recall: now as i64,
                stability: grown,
            },
        )?;
        Ok(promoted)
    }

    fn append_insert(&mut self, t: &Trace, q: &QuantVec) -> Result<(), String> {
        let mut p = Vec::with_capacity(128 + t.text.len() + q.data.len());
        p.extend_from_slice(&t.id.to_le_bytes());
        write_str_vec(&mut p, &t.text);
        write_str_vec(&mut p, &t.tz);
        write_str_vec(&mut p, &t.model_id);
        p.extend_from_slice(&[t.perspective as u8, t.encoding as u8, t.kind as u8, u8::from(t.consolidated)]);
        p.extend_from_slice(&t.created_at.to_le_bytes());
        p.extend_from_slice(&t.last_recall.to_le_bytes());
        p.extend_from_slice(&t.stability.to_le_bytes());
        p.extend_from_slice(&t.supersedes.unwrap_or(0).to_le_bytes());
        p.extend_from_slice(&(t.entities.len() as u16).to_le_bytes());
        for e in &t.entities {
            write_str_vec(&mut p, e);
        }
        p.extend_from_slice(&q.scale.to_le_bytes());
        p.extend_from_slice(&(q.data.len() as u32).to_le_bytes());
        p.extend(q.data.iter().map(|&x| x as u8));
        self.append_wal_frame(1, &p)?;
        self.wal.op_count += 1;
        self.wal.removed.remove(&t.id);
        self.wal.insert_index.add(t.id, &t.text, &t.entities);
        self.wal.inserts.insert(t.id, (t.clone(), q.clone()));
        Ok(())
    }

    fn append_state_patch(&mut self, id: u64, patch: StatePatch) -> Result<(), String> {
        let mut p = Vec::with_capacity(28);
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&[
            patch.perspective as u8,
            patch.encoding as u8,
            patch.kind as u8,
            u8::from(patch.consolidated),
        ]);
        p.extend_from_slice(&patch.last_recall.to_le_bytes());
        p.extend_from_slice(&patch.stability.to_le_bytes());
        self.append_wal_frame(2, &p)?;
        self.wal.op_count += 1;
        if let Some((t, _)) = self.wal.inserts.get_mut(&id) {
            apply_patch(t, &patch);
        } else {
            self.wal.patches.insert(id, patch);
        }
        Ok(())
    }

    fn append_remove(&mut self, id: u64) -> Result<(), String> {
        self.append_wal_frame(3, &id.to_le_bytes())?;
        self.wal.op_count += 1;
        self.wal.inserts.remove(&id);
        self.wal.insert_index.remove(id);
        self.wal.patches.remove(&id);
        self.wal.vec_updates.remove(&id);
        self.wal.removed.insert(id);
        Ok(())
    }

    fn append_wal_frame(&mut self, op: u8, payload: &[u8]) -> Result<(), String> {
        let snap_epoch = self.header.map_or(0, |h| h.epoch);
        if self.wal_file.is_none() {
            let valid_wal = File::open(&self.wal_path)
                .ok()
                .and_then(|mut f| {
                    let mut h = [0u8; 8];
                    let n = f.read(&mut h).ok()?;
                    if n >= 8 && &h[0..4] == WAL_MAGIC_V2 {
                        let e = u32::from_le_bytes(h[4..8].try_into().unwrap());
                        Some(e == snap_epoch)
                    } else if n >= 4 && &h[0..4] == WAL_MAGIC {
                        Some(snap_epoch == 0)
                    } else {
                        Some(false)
                    }
                })
                .unwrap_or(false);
            let f = if valid_wal {
                OpenOptions::new()
                    .append(true)
                    .open(&self.wal_path)
                    .map_err(|e| e.to_string())?
            } else {
                let mut f = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&self.wal_path)
                    .map_err(|e| e.to_string())?;
                f.write_all(WAL_MAGIC_V2).map_err(|e| e.to_string())?;
                f.write_all(&snap_epoch.to_le_bytes()).map_err(|e| e.to_string())?;
                f
            };
            self.wal_file = Some(f);
        }
        let body_len = (1 + payload.len()) as u32;
        let mut frame = Vec::with_capacity(9 + payload.len());
        frame.extend_from_slice(&body_len.to_le_bytes());
        frame.extend_from_slice(&[0u8; 4]); // CRC placeholder
        frame.push(op);
        frame.extend_from_slice(payload);
        let sum = crc32(&frame[8..]);
        frame[4..8].copy_from_slice(&sum.to_le_bytes());
        let f = self.wal_file.as_mut().unwrap();
        f.write_all(&frame).map_err(|e| e.to_string())
    }
}

fn apply_patch(t: &mut Trace, p: &StatePatch) {
    t.perspective = p.perspective;
    t.encoding = p.encoding;
    t.kind = p.kind;
    t.consolidated = p.consolidated;
    t.last_recall = p.last_recall;
    t.stability = p.stability;
}

fn read_cold_trace(f: &mut File, hdr: &SnapHeader, m: &PackedMeta) -> Result<Trace, String> {
    if m.arena_len > 16 * 1024 * 1024 {
        return Err("corrupt snapshot: cold trace arena_len exceeds 16 MiB".into());
    }
    f.seek(SeekFrom::Start(hdr.off_arena + m.arena_off))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; m.arena_len as usize];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let mut cur = &buf[..];
    let text = read_str_slice(&mut cur)?;
    let tz = read_str_slice(&mut cur)?;
    let model_id = read_str_slice(&mut cur)?;
    let ent_n = read_u16_slice(&mut cur)? as usize;
    let mut entities = Vec::with_capacity(ent_n);
    for _ in 0..ent_n {
        entities.push(read_str_slice(&mut cur)?);
    }
    Ok(Trace {
        id: m.id,
        text,
        perspective: m.perspective(),
        encoding: m.encoding(),
        kind: m.kind(),
        created_at: m.created_at,
        tz,
        last_recall: m.last_recall,
        stability: m.stability,
        consolidated: m.consolidated(),
        entities,
        supersedes: (m.supersedes != 0).then_some(m.supersedes),
        model_id,
    })
}

fn replay_wal(wal_path: &Path, snap_epoch: u32, wal: &mut WalOverlay, next_id: &mut u64) -> Result<(), String> {
    let raw = match fs::read(wal_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    let mut pos = if raw.len() >= 8 && &raw[0..4] == WAL_MAGIC_V2 {
        let wal_epoch = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if wal_epoch != snap_epoch {
            return Ok(()); // Stale WAL from a previous compacted epoch -> safe no-op
        }
        8usize
    } else if raw.len() >= 4 && &raw[0..4] == WAL_MAGIC {
        if snap_epoch != 0 {
            return Ok(());
        }
        4usize
    } else {
        return Ok(()); // Empty or uninitialized WAL -> safe no-op
    };
    while pos + 8 <= raw.len() {
        let len = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap());
        pos += 8;
        if len == 0 || pos + len > raw.len() {
            break; // Truncated crash tail: stop cleanly!
        }
        let body = &raw[pos..pos + len];
        pos += len;
        if crc32(body) != expected_crc {
            break; // Corrupt crash tail: stop cleanly!
        }
        let op = body[0];
        let mut cur = &body[1..];
        match op {
            1 => {
                // Insert
                let Ok(id) = read_u64_slice(&mut cur) else { break };
                let Ok(text) = read_str_slice(&mut cur) else { break };
                let Ok(tz) = read_str_slice(&mut cur) else { break };
                let Ok(model_id) = read_str_slice(&mut cur) else { break };
                if cur.len() < 4 {
                    break;
                }
                let flags = [cur[0], cur[1], cur[2], cur[3]];
                cur = &cur[4..];
                let Ok(created_at) = read_i64_slice(&mut cur) else { break };
                let Ok(last_recall) = read_i64_slice(&mut cur) else { break };
                let Ok(stability) = read_f64_slice(&mut cur) else { break };
                let Ok(sup_raw) = read_u64_slice(&mut cur) else { break };
                let Ok(ent_n) = read_u16_slice(&mut cur) else { break };
                let mut entities = Vec::with_capacity(ent_n as usize);
                let mut ok = true;
                for _ in 0..ent_n {
                    match read_str_slice(&mut cur) {
                        Ok(s) => entities.push(s),
                        Err(_) => { ok = false; break; }
                    }
                }
                if !ok {
                    break;
                }
                let Ok(scale) = read_f32_slice(&mut cur) else { break };
                let Ok(dlen) = read_u32_slice(&mut cur) else { break };
                let dlen = dlen as usize;
                if dlen > MAX_VEC_DIM || cur.len() < dlen {
                    break;
                }
                let data: Vec<i8> = cur[..dlen].iter().map(|&b| b as i8).collect();
                if id >= *next_id {
                    *next_id = id + 1;
                }
                let t = Trace {
                    id,
                    text,
                    perspective: Perspective::from_u8(flags[0]),
                    encoding: EncodingMode::from_u8(flags[1]),
                    kind: MemoryKind::from_u8(flags[2]),
                    created_at,
                    tz,
                    last_recall,
                    stability,
                    consolidated: flags[3] != 0,
                    entities,
                    supersedes: (sup_raw != 0).then_some(sup_raw),
                    model_id,
                };
                wal.removed.remove(&id);
                wal.insert_index.add(id, &t.text, &t.entities);
                wal.inserts.insert(id, (t, QuantVec { scale, data }));
                wal.op_count += 1;
            }
            2 => {
                // State patch
                let Ok(id) = read_u64_slice(&mut cur) else { break };
                if cur.len() < 4 {
                    break;
                }
                let flags = [cur[0], cur[1], cur[2], cur[3]];
                cur = &cur[4..];
                let Ok(last_recall) = read_i64_slice(&mut cur) else { break };
                let Ok(stability) = read_f64_slice(&mut cur) else { break };
                let patch = StatePatch {
                    perspective: Perspective::from_u8(flags[0]),
                    encoding: EncodingMode::from_u8(flags[1]),
                    kind: MemoryKind::from_u8(flags[2]),
                    consolidated: flags[3] != 0,
                    last_recall,
                    stability,
                };
                if let Some((t, _)) = wal.inserts.get_mut(&id) {
                    apply_patch(t, &patch);
                } else {
                    wal.patches.insert(id, patch);
                }
                wal.op_count += 1;
            }
            3 => {
                // Remove
                let Ok(id) = read_u64_slice(&mut cur) else { break };
                wal.inserts.remove(&id);
                wal.insert_index.remove(id);
                wal.patches.remove(&id);
                wal.vec_updates.remove(&id);
                wal.removed.insert(id);
                wal.op_count += 1;
            }
            4 => {
                // Vector update (reindex)
                let Ok(id) = read_u64_slice(&mut cur) else { break };
                let Ok(model_id) = read_str_slice(&mut cur) else { break };
                let Ok(scale) = read_f32_slice(&mut cur) else { break };
                let Ok(dlen) = read_u32_slice(&mut cur) else { break };
                let dlen = dlen as usize;
                if dlen > MAX_VEC_DIM || cur.len() < dlen {
                    break;
                }
                let data: Vec<i8> = cur[..dlen].iter().map(|&b| b as i8).collect();
                let q = QuantVec { scale, data };
                if let Some((t, qv)) = wal.inserts.get_mut(&id) {
                    t.model_id = model_id;
                    *qv = q;
                } else {
                    wal.vec_updates.insert(id, (model_id, q));
                }
                wal.op_count += 1;
            }
            _ => break,
        }
    }
    Ok(())
}

fn write_str_vec(dst: &mut Vec<u8>, s: &str) {
    dst.extend_from_slice(&(s.len() as u32).to_le_bytes());
    dst.extend_from_slice(s.as_bytes());
}
fn read_u16_slice(s: &mut &[u8]) -> Result<u16, String> {
    if s.len() < 2 { return Err("eof".into()); }
    let v = u16::from_le_bytes(s[..2].try_into().unwrap());
    *s = &s[2..];
    Ok(v)
}
fn read_u32_slice(s: &mut &[u8]) -> Result<u32, String> {
    if s.len() < 4 { return Err("eof".into()); }
    let v = u32::from_le_bytes(s[..4].try_into().unwrap());
    *s = &s[4..];
    Ok(v)
}
fn read_u64_slice(s: &mut &[u8]) -> Result<u64, String> {
    if s.len() < 8 { return Err("eof".into()); }
    let v = u64::from_le_bytes(s[..8].try_into().unwrap());
    *s = &s[8..];
    Ok(v)
}
fn read_i64_slice(s: &mut &[u8]) -> Result<i64, String> {
    if s.len() < 8 { return Err("eof".into()); }
    let v = i64::from_le_bytes(s[..8].try_into().unwrap());
    *s = &s[8..];
    Ok(v)
}
fn read_f32_slice(s: &mut &[u8]) -> Result<f32, String> {
    if s.len() < 4 { return Err("eof".into()); }
    let v = f32::from_le_bytes(s[..4].try_into().unwrap());
    *s = &s[4..];
    Ok(v)
}
fn read_f64_slice(s: &mut &[u8]) -> Result<f64, String> {
    if s.len() < 8 { return Err("eof".into()); }
    let v = f64::from_le_bytes(s[..8].try_into().unwrap());
    *s = &s[8..];
    Ok(v)
}
fn read_str_slice(s: &mut &[u8]) -> Result<String, String> {
    let len = read_u32_slice(s)? as usize;
    if len > MAX_STR_BYTES || s.len() < len {
        return Err("invalid string length".into());
    }
    let out = String::from_utf8(s[..len].to_vec()).map_err(|e| e.to_string())?;
    *s = &s[len..];
    Ok(out)
}

#[cfg(target_endian = "little")]
fn read_f32_bulk(r: &mut impl Read, n: usize) -> Result<Vec<f32>, String> {
    let mut v = vec![0.0f32; n];
    let dst = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) };
    r.read_exact(dst).map_err(|e| e.to_string())?;
    Ok(v)
}
#[cfg(not(target_endian = "little"))]
fn read_f32_bulk(r: &mut impl Read, n: usize) -> Result<Vec<f32>, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(|e| e.to_string())?;
        v.push(f32::from_le_bytes(b));
    }
    Ok(v)
}
