//! The bundled storage, pure Rust: one [redb](https://docs.rs/redb) file (ACID, B-trees)
//! holding the traces, one table per view, and an inverted-file (IVF) similarity index.
//!
//! Vectors live in lists, one per centroid. A search reads the lists whose centroids
//! are nearest the query, so it touches a few lists rather than every vector; a list
//! that grows past [`LIST_MAX`] is split in two by 2-means over its own members, so
//! the index refines itself as it grows and never needs a rebuild. Nothing is loaded
//! at open except, lazily, the centroids (a few per thousand traces). With one list —
//! under [`LIST_MAX`] traces of a model — search is exact.

use crate::storage::{Hit, Storage, View, Write};
use crate::vector::{dot, dot_le, normalized};
use crate::{Result, Trace};
use redb::{Database, ReadableTable, TableDefinition, TableHandle, WriteTransaction};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

/// Vectors per similarity list before it is split in two.
pub const LIST_MAX: u64 = 512;
/// A store file shorter than this (but not empty) is truncated, not a database.
const MIN_FILE: u64 = 1024;
/// Pages redb keeps in RAM (the OS page cache keeps the rest warm).
const CACHE_BYTES: usize = 128 << 20;
/// Leading tag byte for compact binary rows (legacy JSON rows start with `b'['`).
const ROW_BIN_TAG: u8 = 0x01;
/// Vectors a similarity search reads, from the lists with the nearest centroids: a
/// model with fewer is searched exactly, a larger one in about the same time.
const PROBE_VECTORS: u64 = 8192;

/// id → the trace without its vector (JSON).
const ROWS: TableDefinition<&str, &[u8]> = TableDefinition::new("rows");
/// (text, id): several traces may share a text.
const TEXT: TableDefinition<(&str, &str), ()> = TableDefinition::new("texts");
/// The text → id table of the first v2.2 files (one id per text), migrated at open.
const OLD_TEXT: TableDefinition<&str, &str> = TableDefinition::new("text");
/// (model, id) of the labile traces.
const LABILE: TableDefinition<(&str, &str), ()> = TableDefinition::new("labile");
/// (model, id) of every trace.
const MODEL: TableDefinition<(&str, &str), ()> = TableDefinition::new("model");
/// (band, last_recall, id) → created_at.
const BAND: TableDefinition<(u8, i64, &str), i64> = TableDefinition::new("band");
/// (created_at, id).
const CREATED: TableDefinition<(i64, &str), ()> = TableDefinition::new("created");
/// id → the list its vector is in.
const LISTED: TableDefinition<&str, u32> = TableDefinition::new("listed");
/// (model, list, id) → created_at (8 bytes) + vector (f32 little-endian).
const LISTS: TableDefinition<(&str, u32, &str), &[u8]> = TableDefinition::new("lists");
/// (model, list) → size (8 bytes) + centroid (f32 little-endian).
const CENTROIDS: TableDefinition<(&str, u32), &[u8]> = TableDefinition::new("centroids");
/// "count", "next:<model>".
const META: TableDefinition<&str, u64> = TableDefinition::new("meta");

/// A row as a write transaction finds it.
enum Row {
    Absent,
    Damaged,
    Found(Trace),
}

/// One list's centroid and size.
#[derive(Clone, Debug)]
struct List {
    id: u32,
    size: u64,
    centroid: Vec<f32>,
}

/// 256-bit mask of stability bands that currently hold at least one row.
type BandMask = [u64; 4];
/// One IVF scan hit before row hydration: `(cosine, id, list_id)`.
type Candidate = (f64, String, u32);

/// The bundled [`Storage`]: a redb file with an IVF index (see the module docs).
pub struct Store {
    db: Database,
    lists: RwLock<HashMap<String, Arc<Vec<List>>>>,
    bands: RwLock<Option<BandMask>>,
}

fn band_has(mask: &BandMask, b: u8) -> bool {
    (mask[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
}

fn band_set(mask: &mut BandMask, b: u8, on: bool) {
    let bit = 1u64 << (b & 63);
    if on {
        mask[(b >> 6) as usize] |= bit;
    } else {
        mask[(b >> 6) as usize] &= !bit;
    }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn entry_bytes(head: u64, v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + v.len() * 4);
    out.extend_from_slice(&head.to_le_bytes());
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn meta(t: &Trace) -> Vec<u8> {
    let cap = 1 + 25 + 16 + t.text.len() + t.tz.len() + t.cue.len() + t.model_id.len();
    let mut out = Vec::with_capacity(cap);
    out.push(ROW_BIN_TAG);
    out.extend_from_slice(&t.created_at.to_le_bytes());
    out.extend_from_slice(&t.last_recall.to_le_bytes());
    out.extend_from_slice(&t.stability.to_le_bytes());
    out.push(u8::from(t.consolidated));
    for s in [&t.text, &t.tz, &t.cue, &t.model_id] {
        out.extend_from_slice(&u32::try_from(s.len()).expect("trace field fits in u32").to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn trace_bin(id: &str, mut b: &[u8], vector: Vec<f32>) -> Option<Trace> {
    let take_str = |b: &mut &[u8]| -> Option<String> {
        let (len, rest) = b.split_first_chunk::<4>()?;
        let n = u32::from_le_bytes(*len) as usize;
        let (s, rest) = rest.split_at_checked(n)?;
        *b = rest;
        Some(std::str::from_utf8(s).ok()?.to_owned())
    };
    let (&header, rest) = b.split_first_chunk::<25>()?;
    b = rest;
    let created_at = i64::from_le_bytes(header[0..8].try_into().ok()?);
    let last_recall = i64::from_le_bytes(header[8..16].try_into().ok()?);
    let stability = f64::from_le_bytes(header[16..24].try_into().ok()?);
    let consolidated = match header[24] {
        0 => false,
        1 => true,
        _ => return None,
    };
    if !stability.is_finite() {
        return None;
    }
    let text = take_str(&mut b)?;
    let tz = take_str(&mut b)?;
    let cue = take_str(&mut b)?;
    let model_id = take_str(&mut b)?;
    if !b.is_empty() {
        return None;
    }
    Some(Trace { id: id.to_owned(), text, created_at, tz, last_recall, stability, consolidated, cue, model_id, vector })
}

fn trace(id: &str, row: &[u8], vector: Vec<f32>) -> Option<Trace> {
    if let Some((&ROW_BIN_TAG, rest)) = row.split_first() {
        return trace_bin(id, rest, vector);
    }
    let Value::Array(mut a) = serde_json::from_slice::<Value>(row).ok()? else { return None };
    if a.len() < 8 {
        return None;
    }
    let mut it = a.drain(..8);
    let take_s = |v: Option<Value>| match v? { Value::String(s) => Some(s), _ => None };
    let text = take_s(it.next())?;
    let created_at = it.next()?.as_i64()?;
    let tz = take_s(it.next())?;
    let last_recall = it.next()?.as_i64()?;
    let stability = it.next()?.as_f64()?;
    let consolidated = it.next()?.as_bool()?;
    let cue = take_s(it.next())?;
    let model_id = take_s(it.next())?;
    Some(Trace { id: id.to_owned(), text, created_at, tz, last_recall, stability, consolidated, cue, model_id, vector })
}

/// What a row that cannot be decoded is read as: no text, so the engine cannot use it.
fn unreadable(id: &str) -> Trace {
    Trace {
        id: id.to_owned(),
        text: String::new(),
        created_at: 0,
        tz: String::new(),
        last_recall: 0,
        stability: 1.0,
        consolidated: true,
        cue: String::new(),
        model_id: String::new(),
        vector: Vec::new(),
    }
}

/// The leading 8-byte little-endian number of an entry and the floats after it (`None`
/// for an entry too short to hold one: a damaged file is an error, never a panic).
fn split_entry(raw: &[u8]) -> Option<(u64, &[u8])> {
    let (n, rest) = raw.split_first_chunk::<8>()?;
    Some((u64::from_le_bytes(*n), rest))
}

fn decode_list(list: u32, raw: &[u8]) -> Result<List> {
    let (size, c) = split_entry(raw).ok_or("damaged centroid entry")?;
    let centroid = floats(c);
    if !centroid.iter().all(|x| x.is_finite()) {
        return Err("damaged centroid entry".into());
    }
    Ok(List { id: list, size, centroid })
}

/// The least string sorting after `s` (`s` + U+0000): a range from it skips exactly `s`.
fn after(s: &str) -> String {
    format!("{s}\0")
}

/// Creates every table (a no-op for those that exist).
fn create_tables(tx: &WriteTransaction) -> Result<()> {
    tx.open_table(ROWS)?;
    tx.open_table(TEXT)?;
    tx.open_table(LABILE)?;
    tx.open_table(MODEL)?;
    tx.open_table(BAND)?;
    tx.open_table(CREATED)?;
    tx.open_table(LISTED)?;
    tx.open_table(LISTS)?;
    tx.open_table(CENTROIDS)?;
    tx.open_table(META)?;
    Ok(())
}

impl Store {
    /// Opens (or creates) the store file at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        // redb asserts (and for a tiny file never returns) on a truncated database file: check first.
        if std::fs::metadata(path).is_ok_and(|m| m.len() > 0 && m.len() < MIN_FILE) {
            return Err(format!("{}: too small to be a store file", path.display()).into());
        }
        let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Database::builder().set_cache_size(CACHE_BYTES).create(path)));
        Self::init(opened.map_err(|_| format!("{}: damaged store file", path.display()))??)
    }

    /// A store that lives and dies with the process (tests, benchmarks, ephemeral agents).
    pub fn in_memory() -> Result<Self> {
        Self::init(Database::builder().create_with_backend(redb::backends::InMemoryBackend::new())?)
    }

    fn init(db: Database) -> Result<Self> {
        let tx = db.begin_write()?;
        create_tables(&tx)?;
        // A file an older version wrote has the one-id text table (and maybe a stale
        // `texts` from an earlier migration, since the old version kept writing rows):
        // rebuild `texts` from the rows, once. The only full pass, at the first open.
        if tx.list_tables()?.any(|t| t.name() == OLD_TEXT.name()) {
            tx.delete_table(TEXT)?;
            let (rows, mut text) = (tx.open_table(ROWS)?, tx.open_table(TEXT)?);
            for item in rows.iter()? {
                let (id, row) = item?;
                if let Some(t) = trace(id.value(), row.value(), Vec::new()) {
                    text.insert((t.text.as_str(), id.value()), ())?;
                }
            }
            drop((rows, text));
            tx.delete_table(OLD_TEXT)?;
        }
        tx.commit()?;
        Ok(Self { db, lists: RwLock::new(HashMap::new()), bands: RwLock::new(None) })
    }

    /// Which stability bands currently hold at least one row (lazily populated, then updated on commit).
    fn band_mask(&self) -> Result<[u64; 4]> {
        if let Some(m) = *self.bands.read().unwrap_or_else(|e| e.into_inner()) {
            return Ok(m);
        }
        let rx = self.db.begin_read()?;
        let table = rx.open_table(BAND)?;
        let mut mask = [0u64; 4];
        let mut next_b = 0u16;
        while next_b <= 255 {
            match table.range((next_b as u8, i64::MIN, "")..)?.next() {
                Some(item) => {
                    let b = item?.0.value().0;
                    band_set(&mut mask, b, true);
                    next_b = u16::from(b) + 1;
                }
                None => break,
            }
        }
        *self.bands.write().unwrap_or_else(|e| e.into_inner()) = Some(mask);
        Ok(mask)
    }

    /// The lists of `model` (centroids are read once, then shared).
    fn lists_of(&self, model: &str) -> Result<Arc<Vec<List>>> {
        if let Some(l) = self.lists.read().unwrap_or_else(|e| e.into_inner()).get(model) {
            return Ok(Arc::clone(l));
        }
        let rx = self.db.begin_read()?;
        let table = rx.open_table(CENTROIDS)?;
        let (mut lists, mut damaged) = (Vec::new(), false);
        for item in table.range((model, 0u32)..=(model, u32::MAX))? {
            let (k, v) = item?;
            match decode_list(k.value().1, v.value()) {
                Ok(l) => lists.push(l),
                Err(_) => damaged = true, // the list is skipped until a write rebuilds it
            }
        }
        let lists = Arc::new(lists);
        if !damaged {
            // The cache a write transaction starts from: it must not hide a list the write would rebuild.
            self.lists.write().unwrap_or_else(|e| e.into_inner()).insert(model.to_owned(), Arc::clone(&lists));
        }
        Ok(lists)
    }

    /// Full traces for `ids`, in that order (missing ids are skipped).
    fn rows_in(&self, rx: &redb::ReadTransaction, ids: &[String]) -> Result<Vec<Trace>> {
        let (rows, listed, lists) = (rx.open_table(ROWS)?, rx.open_table(LISTED)?, rx.open_table(LISTS)?);
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(row) = rows.get(id.as_str())? else { continue };
            // A row that cannot be decoded is returned as an unusable one (empty text): the
            // engine counts it, evicts it first and can forget it, like any row it cannot use.
            let mut t = trace(id, row.value(), Vec::new()).unwrap_or_else(|| unreadable(id));
            if let Some(list) = listed.get(id.as_str())?
                && let Some(entry) = lists.get((t.model_id.as_str(), list.value(), id.as_str()))?
            {
                // A damaged entry leaves the row without a vector (unindexed): not an error for every read.
                t.vector = split_entry(entry.value()).map_or_else(Vec::new, |(_, f)| floats(f));
            }
            out.push(t);
        }
        Ok(out)
    }

    /// Calls `f` with the ids of `view`, in the view's order, until it returns false.
    fn scan(&self, view: View<'_>, f: impl FnMut(&str) -> bool) -> Result<()> {
        self.scan_in(&self.db.begin_read()?, view, f)
    }

    fn scan_in(&self, rx: &redb::ReadTransaction, view: View<'_>, mut f: impl FnMut(&str) -> bool) -> Result<()> {
        match view {
            View::All => {
                for item in rx.open_table(ROWS)?.iter()? {
                    if !f(item?.0.value()) {
                        break;
                    }
                }
            }
            View::After(after) => {
                for item in rx.open_table(ROWS)?.range(after..)? {
                    let id = item?.0;
                    if id.value() != after && !f(id.value()) {
                        break;
                    }
                }
            }
            View::Id(id) => {
                if rx.open_table(ROWS)?.get(id)?.is_some() {
                    f(id);
                }
            }
            View::Text(text) => {
                for item in rx.open_table(TEXT)?.range((text, "")..)? {
                    let key = item?.0;
                    let (t, id) = key.value();
                    if t != text || !f(id) {
                        break;
                    }
                }
            }
            View::Labile { model_id, after } => {
                for item in rx.open_table(LABILE)?.range((model_id, after)..)? {
                    let key = item?.0;
                    let (m, id) = key.value();
                    if m != model_id {
                        break;
                    }
                    if id != after && !f(id) {
                        break;
                    }
                }
            }
            View::Stale { model_id } => {
                let table = rx.open_table(MODEL)?;
                let later = after(model_id);
                'models: for range in [table.range((later.as_str(), "")..)?, table.range(..(model_id, ""))?] {
                    for item in range.rev() {
                        if !f(item?.0.value().1) {
                            break 'models;
                        }
                    }
                }
            }
            View::Band { band, created_by } => {
                for item in rx.open_table(BAND)?.range((band, i64::MIN, "")..)? {
                    let (k, created_at) = item?;
                    let (b, _, id) = k.value();
                    if b != band || (created_at.value() <= created_by && !f(id)) {
                        break;
                    }
                }
            }
            View::Young { created_after } if created_after == i64::MAX => {} // nothing is later
            View::Young { created_after } => {
                for item in rx.open_table(CREATED)?.range((created_after.saturating_add(1), "")..)? {
                    if !f(item?.0.value().1) {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One write transaction's tables, and the lists and bands it changed.
struct Tx<'t> {
    cache: &'t RwLock<HashMap<String, Arc<Vec<List>>>>,
    rows: redb::Table<'t, &'static str, &'static [u8]>,
    text: redb::Table<'t, (&'static str, &'static str), ()>,
    labile: redb::Table<'t, (&'static str, &'static str), ()>,
    model: redb::Table<'t, (&'static str, &'static str), ()>,
    band: redb::Table<'t, (u8, i64, &'static str), i64>,
    created: redb::Table<'t, (i64, &'static str), ()>,
    listed: redb::Table<'t, &'static str, u32>,
    lists: redb::Table<'t, (&'static str, u32, &'static str), &'static [u8]>,
    centroids: redb::Table<'t, (&'static str, u32), &'static [u8]>,
    meta: redb::Table<'t, &'static str, u64>,
    touched: HashMap<String, Vec<List>>,
    dirty_centroids: HashMap<String, HashSet<u32>>,
    band_added: [u64; 4],
    band_maybe_empty: [u64; 4],
}

impl Tx<'_> {
    /// The row of `id`, without its vector (no write needs it): present, absent, or
    /// damaged — the same three states every read path sees (an unreadable row is
    /// skipped by `find`), so a damaged row can be removed or overwritten like any other.
    fn get(&self, id: &str) -> Result<Row> {
        Ok(match self.rows.get(id)? {
            None => Row::Absent,
            Some(row) => trace(id, row.value(), Vec::new()).map_or(Row::Damaged, Row::Found),
        })
    }

    /// Removes a row that cannot be decoded, with every index entry it has. Its keys are
    /// unknown, so the indexes are searched by id: a full pass, taken only to heal damage.
    fn purge(&mut self, id: &str) -> Result<()> {
        fn keys<K: redb::Key + 'static, V: redb::Value + 'static, T>(
            t: &redb::Table<'_, K, V>,
            pick: impl Fn(K::SelfType<'_>) -> Option<T>,
        ) -> Result<Vec<T>> {
            let mut out = Vec::new();
            for item in t.iter()? {
                out.extend(pick(item?.0.value()));
            }
            Ok(out)
        }
        self.rows.remove(id)?;
        for model in keys(&self.model, |(m, i)| (i == id).then(|| m.to_owned()))? {
            self.unlist(id, &model)?;
            self.model.remove((model.as_str(), id))?;
        }
        for model in keys(&self.labile, |(m, i)| (i == id).then(|| m.to_owned()))? {
            self.labile.remove((model.as_str(), id))?;
        }
        for text in keys(&self.text, |(t, i)| (i == id).then(|| t.to_owned()))? {
            self.text.remove((text.as_str(), id))?;
        }
        for c in keys(&self.created, |(c, i)| (i == id).then_some(c))? {
            self.created.remove((c, id))?;
        }
        for (b, l) in keys(&self.band, |(b, l, i)| (i == id).then_some((b, l)))? {
            self.band.remove((b, l, id))?;
            band_set(&mut self.band_maybe_empty, b, true);
        }
        self.listed.remove(id)?;
        Ok(())
    }

    fn bump(&mut self, key: &str, delta: i64) -> Result<u64> {
        let n = self.meta.get(key)?.map_or(0, |v| v.value()).saturating_add_signed(delta);
        self.meta.insert(key, n)?;
        Ok(n)
    }

    /// The lists of `model` as this transaction sees them: the shared cache (what the last
    /// commit left, none damaged) or, for a model it has not read yet, the centroid table.
    fn lists_of(&mut self, model: &str) -> Result<&mut Vec<List>> {
        if !self.touched.contains_key(model) {
            let cached = self.cache.read().unwrap_or_else(|e| e.into_inner()).get(model).map(|l| l.as_ref().clone());
            if let Some(lists) = cached {
                return Ok(self.touched.entry(model.to_owned()).or_insert(lists));
            }
            let mut lists = Vec::new();
            let mut damaged = Vec::new();
            for item in self.centroids.range((model, 0u32)..=(model, u32::MAX))? {
                let (k, v) = item?;
                match decode_list(k.value().1, v.value()) {
                    Ok(l) => lists.push(l),
                    Err(_) => damaged.push(k.value().1),
                }
            }
            for id in damaged {
                lists.push(self.rebuild_list(model, id)?); // the members are all still there
            }
            self.touched.insert(model.to_owned(), lists);
        }
        Ok(self.touched.get_mut(model).expect("just inserted"))
    }

    /// A list's size and centroid recomputed from its members (a damaged centroid entry).
    fn rebuild_list(&mut self, model: &str, id: u32) -> Result<List> {
        let (mut size, mut sum): (u64, Vec<f64>) = (0, Vec::new());
        for item in self.lists.range((model, id, "")..)? {
            let (k, v) = item?;
            let (m, l, _) = k.value();
            if m != model || l != id {
                break;
            }
            let Some((_, raw)) = split_entry(v.value()) else { continue };
            let vector = floats(raw);
            if sum.is_empty() {
                sum = vec![0.0; vector.len()];
            }
            if vector.len() == sum.len() {
                size += 1;
                for (a, x) in sum.iter_mut().zip(&vector) {
                    *a += f64::from(*x);
                }
            }
        }
        let centroid = normalized(&sum.iter().map(|&x| x as f32).collect::<Vec<_>>());
        let l = List { id, size, centroid };
        self.mark_centroid(model, id);
        Ok(l)
    }

    fn mark_centroid(&mut self, model: &str, id: u32) {
        self.dirty_centroids.entry(model.to_owned()).or_default().insert(id);
    }

    /// Flushes deferred centroid writes and computes final band-mask deltas right before commit.
    fn finish(mut self) -> Result<(HashMap<String, Vec<List>>, BandMask, BandMask)> {
        for (model, ids) in &self.dirty_centroids {
            let lists = self.touched.get(model);
            for &id in ids {
                match lists.and_then(|ls| ls.iter().find(|l| l.id == id)).filter(|l| l.size > 0) {
                    Some(l) => {
                        self.centroids.insert((model.as_str(), id), entry_bytes(l.size, &l.centroid).as_slice())?;
                    }
                    None => {
                        self.centroids.remove((model.as_str(), id))?;
                    }
                }
            }
        }
        let mut band_cleared = [0u64; 4];
        for b in 0..=u8::MAX {
            if band_has(&self.band_maybe_empty, b) {
                let has = self.band.range((b, i64::MIN, "")..)?.next().transpose()?.is_some_and(|(k, _)| k.value().0 == b);
                band_set(&mut self.band_added, b, has);
                band_set(&mut band_cleared, b, !has);
            }
        }
        Ok((self.touched, self.band_added, band_cleared))
    }

    /// Files the vector of `t` in the list with the nearest centroid; splits it when full.
    /// A list that cannot be split (duplicate vectors) is retried only when its size has
    /// doubled, so the attempts cost O(1) per insert amortized.
    fn list(&mut self, t: &Trace) -> Result<()> {
        let model = t.model_id.as_str();
        let best = self
            .lists_of(model)?
            .iter()
            .enumerate()
            .filter(|(_, l)| l.centroid.len() == t.vector.len())
            .max_by(|a, b| dot(&a.1.centroid, &t.vector).total_cmp(&dot(&b.1.centroid, &t.vector)))
            .map(|(i, _)| i);
        let at = match best {
            Some(i) => i,
            None => {
                let id = u32::try_from(self.bump(&format!("next:{model}"), 1)?)?;
                let lists = self.lists_of(model)?;
                lists.push(List { id, size: 0, centroid: t.vector.clone() });
                lists.len() - 1
            }
        };
        let (list_id, over) = {
            let lists = self.lists_of(model)?;
            let prev = lists[at].size;
            lists[at].size = prev.saturating_add(1);
            (lists[at].id, prev)
        };
        self.lists.insert((model, list_id, t.id.as_str()), entry_bytes(t.created_at as u64, &t.vector).as_slice())?;
        self.listed.insert(t.id.as_str(), list_id)?;
        self.mark_centroid(model, list_id);
        if over >= LIST_MAX && over.is_power_of_two() {
            self.split(model, list_id)?;
        }
        Ok(())
    }

    /// Takes `id`'s vector out of its list.
    fn unlist(&mut self, id: &str, model: &str) -> Result<()> {
        let Some(list) = self.listed.remove(id)?.map(|g| g.value()) else { return Ok(()) };
        self.lists.remove((model, list, id))?;
        let lists = self.lists_of(model)?;
        if let Some(i) = lists.iter().position(|l| l.id == list) {
            lists[i].size = lists[i].size.saturating_sub(1);
            if lists[i].size == 0 {
                lists.remove(i);
            }
            self.mark_centroid(model, list);
        }
        Ok(())
    }

    /// Splits a full list in two by 2-means over its members (a few passes over the list,
    /// whatever the store size).
    fn split(&mut self, model: &str, list: u32) -> Result<()> {
        let mut members: Vec<(String, i64, Vec<f32>)> = Vec::new();
        for item in self.lists.range((model, list, "")..)? {
            let (k, v) = item?;
            let (m, l, id) = k.value();
            if m != model || l != list {
                break;
            }
            let (created_at, vector) = split_entry(v.value()).ok_or("damaged list entry")?;
            members.push((id.to_owned(), created_at as i64, floats(vector)));
        }
        let Some(first) = members.first().map(|m| m.2.clone()) else { return Ok(()) };
        if members.iter().any(|m| m.2.len() != first.len() || !m.2.iter().all(|x| x.is_finite())) {
            return Err("damaged list entry".into()); // a list holds one finite dimension: never a panic or NaN centroid
        }
        let far = members.iter().min_by(|a, b| dot(&a.2, &first).total_cmp(&dot(&b.2, &first))).expect("members").2.clone();
        let mut c = [first, far];
        let mut side = vec![false; members.len()];
        let mut sum = vec![0.0f64; c[0].len()];
        let mut buf = vec![0.0f32; c[0].len()];
        for _ in 0..4 {
            for (s, m) in side.iter_mut().zip(&members) {
                *s = dot(&m.2, &c[1]) > dot(&m.2, &c[0]);
            }
            for (k, cent) in c.iter_mut().enumerate() {
                sum.fill(0.0);
                for (m, _) in members.iter().zip(&side).filter(|(_, s)| **s == (k == 1)) {
                    for (a, &x) in sum.iter_mut().zip(&m.2) {
                        *a += f64::from(x);
                    }
                }
                for (b, &x) in buf.iter_mut().zip(&sum) {
                    *b = x as f32;
                }
                *cent = normalized(&buf);
            }
        }
        let moved = side.iter().filter(|&&s| s).count() as u64;
        if moved == 0 || moved == members.len() as u64 {
            return Ok(()); // indivisible (duplicates): leave it whole
        }
        let new = u32::try_from(self.bump(&format!("next:{model}"), 1)?)?;
        for (m, _) in members.iter().zip(&side).filter(|(_, s)| **s) {
            self.lists.remove((model, list, m.0.as_str()))?;
            self.lists.insert((model, new, m.0.as_str()), entry_bytes(m.1 as u64, &m.2).as_slice())?;
            self.listed.insert(m.0.as_str(), new)?;
        }
        let lists = self.lists_of(model)?;
        let i = lists.iter().position(|l| l.id == list).expect("listed");
        lists[i].size = members.len() as u64 - moved;
        lists[i].centroid = c[0].clone();
        lists.push(List { id: new, size: moved, centroid: c[1].clone() });
        self.mark_centroid(model, list);
        self.mark_centroid(model, new);
        Ok(())
    }

    /// The row and the state indexes (band, labile) of `t`.
    fn put_state(&mut self, t: &Trace) -> Result<()> {
        if !t.stability.is_finite() || !t.vector.iter().all(|x| x.is_finite()) {
            return Err(format!("trace {}: stability and vector must be finite", t.id).into());
        }
        self.rows.insert(t.id.as_str(), meta(t).as_slice())?;
        if !t.consolidated {
            self.labile.insert((t.model_id.as_str(), t.id.as_str()), ())?;
        }
        let b = t.band();
        self.band.insert((b, t.last_recall, t.id.as_str()), t.created_at)?;
        band_set(&mut self.band_added, b, true);
        Ok(())
    }

    fn drop_state(&mut self, t: &Trace) -> Result<()> {
        self.labile.remove((t.model_id.as_str(), t.id.as_str()))?;
        let b = t.band();
        self.band.remove((b, t.last_recall, t.id.as_str()))?;
        band_set(&mut self.band_maybe_empty, b, true);
        Ok(())
    }

    /// Files `t` under `model` (its vector, when it has one, in a similarity list).
    fn index(&mut self, t: &Trace) -> Result<()> {
        self.model.insert((t.model_id.as_str(), t.id.as_str()), ())?;
        if !t.vector.is_empty() {
            self.list(t)?;
        }
        Ok(())
    }

    fn unindex(&mut self, t: &Trace) -> Result<()> {
        self.model.remove((t.model_id.as_str(), t.id.as_str()))?;
        self.unlist(&t.id, &t.model_id)
    }

    fn link(&mut self, t: &Trace) -> Result<()> {
        self.put_state(t)?;
        self.text.insert((t.text.as_str(), t.id.as_str()), ())?;
        self.created.insert((t.created_at, t.id.as_str()), ())?;
        self.index(t)
    }

    fn unlink(&mut self, t: &Trace) -> Result<()> {
        self.drop_state(t)?;
        self.rows.remove(t.id.as_str())?;
        self.text.remove((t.text.as_str(), t.id.as_str()))?;
        self.created.remove((t.created_at, t.id.as_str()))?;
        self.unindex(t)
    }

    /// Whether the vector filed under `t.id` is byte for byte the one `t` carries (none, for none).
    fn same_vector(&self, t: &Trace) -> Result<bool> {
        let Some(list) = self.listed.get(t.id.as_str())?.map(|g| g.value()) else { return Ok(t.vector.is_empty()) };
        let filed = self.lists.get((t.model_id.as_str(), list, t.id.as_str()))?;
        Ok(filed.is_some_and(|e| {
            let b = e.value();
            b.len() == 8 + t.vector.len() * 4
                && b[..8] == t.created_at.to_le_bytes()
                && b[8..].as_chunks::<4>().0.iter().zip(&t.vector).all(|(c, &x)| *c == x.to_le_bytes())
        }))
    }

    fn apply(&mut self, w: &Write<'_>) -> Result<()> {
        match *w {
            Write::Insert(t) => {
                match self.get(&t.id)? {
                    // Same text, time and vector: only the state indexes can have changed.
                    Row::Found(old) if old.text == t.text && old.created_at == t.created_at && old.model_id == t.model_id && self.same_vector(t)? => {
                        self.drop_state(&old)?;
                        return self.put_state(t);
                    }
                    Row::Found(old) => self.unlink(&old)?,
                    Row::Damaged => self.purge(&t.id)?,
                    Row::Absent => {
                        self.bump("count", 1)?;
                    }
                }
                self.link(t)
            }
            // Strengthening rewrites the row and two small indexes, never the vector.
            Write::State { id, last_recall, stability, consolidated } => {
                let Row::Found(old) = self.get(id)? else { return Ok(()) };
                self.drop_state(&old)?;
                self.put_state(&Trace { last_recall, stability, consolidated, ..old })
            }
            Write::Index { id, model_id, vector } => {
                let Row::Found(old) = self.get(id)? else { return Ok(()) };
                self.drop_state(&old)?;
                self.unindex(&old)?;
                let t = Trace { model_id: model_id.to_owned(), vector: vector.to_vec(), ..old };
                self.put_state(&t)?;
                self.index(&t)
            }
            Write::Remove(id) => {
                match self.get(id)? {
                    Row::Found(old) => self.unlink(&old)?,
                    Row::Damaged => self.purge(id)?,
                    Row::Absent => return Ok(()),
                }
                self.bump("count", -1)?;
                Ok(())
            }
        }
    }
}

impl Storage for Store {
    fn find(&self, view: View<'_>, limit: usize) -> Result<Vec<Trace>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if let View::Band { band, .. } = view
            && !band_has(&self.band_mask()?, band)
        {
            return Ok(Vec::new());
        }
        let rx = self.db.begin_read()?;
        let mut ids = Vec::new();
        self.scan_in(&rx, view, |id| {
            ids.push(id.to_owned());
            ids.len() < limit
        })?;
        if ids.is_empty() {
            return Ok(Vec::new()); // empty bands are common: skip the second read
        }
        self.rows_in(&rx, &ids)
    }

    fn count(&self, view: View<'_>) -> Result<usize> {
        if view == View::All {
            return Ok(self.db.begin_read()?.open_table(META)?.get("count")?.map_or(0, |v| v.value()) as usize);
        }
        if let View::Band { band, .. } = view
            && !band_has(&self.band_mask()?, band)
        {
            return Ok(0);
        }
        let mut n = 0;
        self.scan(view, |_| {
            n += 1;
            true
        })?;
        Ok(n)
    }

    fn count_up_to(&self, view: View<'_>, limit: usize) -> Result<usize> {
        if view == View::All {
            return Ok(self.count(view)?.min(limit));
        }
        if let View::Band { band, .. } = view
            && !band_has(&self.band_mask()?, band)
        {
            return Ok(0);
        }
        let mut n = 0;
        if limit > 0 {
            self.scan(view, |_| {
                n += 1;
                n < limit
            })?;
        }
        Ok(n)
    }

    /// Reads the lists with the nearest centroids until `PROBE_VECTORS` (8192) vectors have been
    /// read, so the cost is bounded (plus one dot product per centroid), not the store size.
    fn near(&self, q: &[f32], model_id: &str, min_cos: f64, k: usize, stated_by: Option<i64>) -> Result<Vec<Hit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let all = self.lists_of(model_id)?;
        let mut lists: Vec<(f64, &List)> = all.iter().filter(|l| l.centroid.len() == q.len()).map(|l| (dot(&l.centroid, q), l)).collect();
        lists.sort_by(|a, b| b.0.total_cmp(&a.0));
        let rx = self.db.begin_read()?;
        let table = rx.open_table(LISTS)?;
        let order = |a: &Candidate, b: &Candidate| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        // The `keep` best hits, sorted, and whether others were dropped. Only a hit that can
        // still enter the best `keep` is copied; the buffer is cut back to them whenever it
        // doubles, so the cost is a pass and a partial selection, not a sort of every hit.
        let scan = |keep: usize| -> Result<(Vec<Candidate>, bool)> {
            let mut best: Vec<Candidate> = Vec::new();
            let mut bar: Option<(f64, String)> = None; // the `keep`-th best so far
            let mut read = 0;
            'lists: for (_, l) in &lists {
                for item in table.range((model_id, l.id, "")..)? {
                    let (key, v) = item?;
                    let (m, list, id) = key.value();
                    if m != model_id || list != l.id {
                        break;
                    }
                    if read >= PROBE_VECTORS {
                        break 'lists;
                    }
                    read += 1;
                    let Some((created_at, raw)) = split_entry(v.value()).filter(|(_, r)| r.len() == 4 * q.len()) else { continue };
                    if stated_by.is_some_and(|s| created_at as i64 > s) {
                        continue;
                    }
                    let cos = dot_le(raw, q);
                    if cos < min_cos || bar.as_ref().is_some_and(|(c, i)| c.total_cmp(&cos).then_with(|| id.cmp(i.as_str())).is_ge()) {
                        continue;
                    }
                    best.push((cos, id.to_owned(), list));
                    if best.len() >= keep.saturating_mul(2) {
                        best.select_nth_unstable_by(keep - 1, order);
                        best.truncate(keep);
                        bar = Some((best[keep - 1].0, best[keep - 1].1.clone()));
                    }
                }
            }
            best.sort_unstable_by(order);
            let dropped = best.len() > keep;
            best.truncate(keep);
            Ok((best, dropped || bar.is_some()))
        };
        let rows_table = rx.open_table(ROWS)?;
        // Rows are read k at a time: an unreadable one is skipped and the next best takes
        // its place (matched by id, so no cosine shifts onto another trace). The first scan
        // keeps k hits; only when unreadable rows leave fewer than k, and hits were dropped, all are kept.
        let mut keep = k;
        loop {
            let (best, dropped) = scan(keep)?;
            let mut out = Vec::with_capacity(k.min(best.len()));
            for (cos, id, list) in &best {
                if out.len() >= k {
                    break;
                }
                let Some(row) = rows_table.get(id.as_str())? else { continue };
                let mut t = trace(id, row.value(), Vec::new()).unwrap_or_else(|| unreadable(id));
                if t.model_id == model_id
                    && let Some(entry) = table.get((model_id, *list, id.as_str()))?
                {
                    t.vector = split_entry(entry.value()).map_or_else(Vec::new, |(_, f)| floats(f));
                }
                out.push(Hit { cos: *cos, trace: t });
            }
            if out.len() >= k || !dropped {
                return Ok(out);
            }
            keep = usize::MAX;
        }
    }

    /// One atomic commit. Durability is "eventual" (like SQLite's WAL with
    /// `synchronous = NORMAL`): a crash can lose the last commits, never corrupt the file.
    fn write(&mut self, writes: &[Write<'_>]) -> Result<()> {
        let mut wx = self.db.begin_write()?;
        wx.set_durability(redb::Durability::Eventual);
        let (touched, band_added, band_cleared) = {
            let mut tx = Tx {
                cache: &self.lists,
                rows: wx.open_table(ROWS)?,
                text: wx.open_table(TEXT)?,
                labile: wx.open_table(LABILE)?,
                model: wx.open_table(MODEL)?,
                band: wx.open_table(BAND)?,
                created: wx.open_table(CREATED)?,
                listed: wx.open_table(LISTED)?,
                lists: wx.open_table(LISTS)?,
                centroids: wx.open_table(CENTROIDS)?,
                meta: wx.open_table(META)?,
                touched: HashMap::new(),
                dirty_centroids: HashMap::new(),
                band_added: [0; 4],
                band_maybe_empty: [0; 4],
            };
            for w in writes {
                tx.apply(w)?;
            }
            tx.finish()?
        };
        wx.commit()?;
        let mut cache = self.lists.write().unwrap_or_else(|e| e.into_inner());
        cache.extend(touched.into_iter().map(|(m, l)| (m, Arc::new(l))));
        if let Some(ref mut mask) = *self.bands.write().unwrap_or_else(|e| e.into_inner()) {
            for i in 0..4 {
                mask[i] = (mask[i] | band_added[i]) & !band_cleared[i];
            }
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<()> {
        let wx = self.db.begin_write()?;
        wx.delete_table(ROWS)?;
        wx.delete_table(TEXT)?;
        wx.delete_table(LABILE)?;
        wx.delete_table(MODEL)?;
        wx.delete_table(BAND)?;
        wx.delete_table(CREATED)?;
        wx.delete_table(LISTED)?;
        wx.delete_table(LISTS)?;
        wx.delete_table(CENTROIDS)?;
        wx.delete_table(META)?;
        create_tables(&wx)?;
        wx.commit()?;
        self.lists.write().unwrap_or_else(|e| e.into_inner()).clear();
        *self.bands.write().unwrap_or_else(|e| e.into_inner()) = Some([0; 4]);
        Ok(())
    }
}
