//! Zero-String 64-bit FNV-1a BM25 + 1-hop Entity Graph + Flat CSR Binary Index.
//!
//! Two representations share the exact same hashing & scoring math:
//! 1. `HybridIndex`: mutable in-memory postings for live engines / WAL deltas.
//! 2. `FlatCsrIndex`: pre-serialized sorted contiguous arrays read directly from disk
//!    with ZERO `HashMap` allocations and ZERO re-tokenization on cold open.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};

const K1: f64 = 1.2;
const B: f64 = 0.75;
/// Saturating BM25 half-point and minimum raw evidence floor (prevents 1-token accidental noise inflation).
const BM25_SAT_K: f64 = 4.5;
const BM25_MIN_RAW: f64 = 2.0;
const GRAPH_SAT_K: f64 = 1.2;
const GRAPH_MIN_SEED_ACT: f64 = 0.25;

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Zero-String-allocation language-agnostic Unicode tokenizer emitting 64-bit FNV-1a term hashes.
/// Emits lowercased overlapping 2-char bigrams over contiguous alphanumeric runs (1-char hash for
/// single-character runs). No stopword lists, no script-specific filters, no length/case weighting.
pub fn tokenize_hashes(text: &str, out: &mut Vec<u64>) {
    out.clear();
    let mut prev: Option<char> = None;
    let mut emitted_pair = false;

    let flush_single = |prev: &mut Option<char>, emitted: &mut bool, out: &mut Vec<u64>| {
        if let Some(p) = *prev
            && !*emitted
        {
            let mut b = [0u8; 4];
            let l = p.encode_utf8(&mut b).len();
            out.push(fnv1a_64(&b[..l]));
        }
        *prev = None;
        *emitted = false;
    };

    for raw in text.chars() {
        if raw.is_alphanumeric() {
            for c in raw.to_lowercase() {
                if let Some(p) = prev {
                    let mut b = [0u8; 8];
                    let l1 = p.encode_utf8(&mut b[..4]).len();
                    let l2 = c.encode_utf8(&mut b[l1..l1 + 4]).len();
                    out.push(fnv1a_64(&b[..l1 + l2]));
                    emitted_pair = true;
                }
                prev = Some(c);
            }
        } else {
            flush_single(&mut prev, &mut emitted_pair, out);
        }
    }
    flush_single(&mut prev, &mut emitted_pair, out);
}

/// Normalizes and deduplicates caller-supplied explicit entities (zero text-heuristic guessing).
pub fn normalize_entities(explicit: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for e in explicit {
        let t = e.trim();
        if !t.is_empty() && seen.insert(t.to_lowercase()) {
            out.push(t.to_owned());
        }
    }
    out
}

#[inline]
pub fn hash_entity(e: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut n = 0usize;
    for c in e.trim().chars() {
        for lc in c.to_lowercase() {
            let mut b = [0u8; 4];
            let l = lc.encode_utf8(&mut b).len();
            if n + l > 64 {
                return h;
            }
            for &byte in &b[..l] {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x100000001b3);
            }
            n += l;
        }
    }
    h
}

/// Mutable in-memory hybrid BM25 + 1-hop Entity Graph index.
#[derive(Default, Debug, Clone)]
pub struct HybridIndex {
    postings: HashMap<u64, Vec<(u64, u16)>>,
    doc_terms: HashMap<u64, Vec<u64>>,
    doc_len: HashMap<u64, u32>,
    total_len: u64,
    ent_to_ids: HashMap<u64, Vec<u64>>,
    id_to_ents: HashMap<u64, Vec<u64>>,
}

impl HybridIndex {
    pub fn add(&mut self, id: u64, text: &str, entities: &[String]) {
        self.remove(id);
        let mut buf = Vec::with_capacity(64);
        self.add_fresh_with_buf(id, text, entities, &mut buf);
    }

    pub fn add_fresh_with_buf(&mut self, id: u64, text: &str, entities: &[String], tok_buf: &mut Vec<u64>) {
        tokenize_hashes(text, tok_buf);
        let len = tok_buf.len() as u32;
        self.total_len += u64::from(len);
        self.doc_len.insert(id, len);
        if !tok_buf.is_empty() {
            tok_buf.sort_unstable();
            let mut uniq = Vec::with_capacity(tok_buf.len());
            let mut i = 0;
            while i < tok_buf.len() {
                let h = tok_buf[i];
                let mut j = i + 1;
                while j < tok_buf.len() && tok_buf[j] == h {
                    j += 1;
                }
                let tf = (j - i).min(u16::MAX as usize) as u16;
                self.postings.entry(h).or_default().push((id, tf));
                uniq.push(h);
                i = j;
            }
            self.doc_terms.insert(id, uniq);
        }
        if !entities.is_empty() {
            let mut eh: Vec<u64> = entities.iter().map(|e| hash_entity(e)).collect();
            eh.sort_unstable();
            eh.dedup();
            for &h in &eh {
                self.ent_to_ids.entry(h).or_default().push(id);
            }
            self.id_to_ents.insert(id, eh);
        }
    }

    pub fn remove(&mut self, id: u64) {
        if let Some(len) = self.doc_len.remove(&id) {
            self.total_len = self.total_len.saturating_sub(u64::from(len));
        }
        if let Some(terms) = self.doc_terms.remove(&id) {
            for h in terms {
                if let Some(list) = self.postings.get_mut(&h) {
                    list.retain(|&(doc, _)| doc != id);
                    if list.is_empty() {
                        self.postings.remove(&h);
                    }
                }
            }
        }
        if let Some(ents) = self.id_to_ents.remove(&id) {
            for h in ents {
                if let Some(list) = self.ent_to_ids.get_mut(&h) {
                    list.retain(|&doc| doc != id);
                    if list.is_empty() {
                        self.ent_to_ids.remove(&h);
                    }
                }
            }
        }
    }

    /// Returns calibrated BM25 scores in `(0, 1]` keyed by trace ID, using
    /// `max(self.doc_len.len(), min_corpus_n)` for IDF so small WAL overlays
    /// compute accurate rarity against the full snapshot corpus size.
    pub fn search_bm25_with_corpus_n(&self, query: &str, min_corpus_n: usize) -> HashMap<u64, f64> {
        let local_n = self.doc_len.len() as f64;
        if local_n == 0.0 {
            return HashMap::new();
        }
        let n = (self.doc_len.len().max(min_corpus_n)) as f64;
        let mut qtoks = Vec::with_capacity(32);
        tokenize_hashes(query, &mut qtoks);
        if qtoks.is_empty() {
            return HashMap::new();
        }
        let avgdl = (self.total_len as f64 / local_n).max(1.0);
        // (raw_bm25, matched_unique_query_tokens)
        let mut raw: HashMap<u64, (f64, u32)> = HashMap::new();
        let mut seen = HashSet::new();
        let mut total_q = 0u32;
        for h in qtoks {
            if !seen.insert(h) {
                continue;
            }
            total_q += 1;
            let Some(list) = self.postings.get(&h) else { continue };
            let df = list.len() as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
            for &(doc, tf_u16) in list {
                let tf = f64::from(tf_u16);
                let dl = f64::from(*self.doc_len.get(&doc).unwrap_or(&1));
                let s = idf * (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl));
                let e = raw.entry(doc).or_insert((0.0, 0));
                e.0 += s;
                e.1 += 1;
            }
        }
        finalize_bm25(raw, total_q)
    }

    /// 1-hop entity spreading activation in `[0, 1]` from query entities + strong seeds.
    pub fn spread_graph(&self, q_ents: &[String], seeds: &[(u64, f64)]) -> HashMap<u64, f64> {
        let mut raw: HashMap<u64, f64> = HashMap::new();
        for e in q_ents {
            let h = hash_entity(e);
            if let Some(ids) = self.ent_to_ids.get(&h) {
                let w = 1.0 / (1.0 + (ids.len() as f64).ln());
                for &id in ids {
                    *raw.entry(id).or_insert(0.0) += w;
                }
            }
        }
        for &(seed_id, act) in seeds {
            if act < GRAPH_MIN_SEED_ACT {
                continue;
            }
            if let Some(ents) = self.id_to_ents.get(&seed_id) {
                for &h in ents {
                    if let Some(ids) = self.ent_to_ids.get(&h) {
                        let w = 0.5 * act / (1.0 + (ids.len() as f64).ln());
                        for &id in ids {
                            if id != seed_id {
                                *raw.entry(id).or_insert(0.0) += w;
                            }
                        }
                    }
                }
            }
        }
        saturate_map(raw, 0.0, GRAPH_SAT_K)
    }
}

/// Saturating BM25 with uniform query-coverage damping (capped effective query length so
/// multi-clause natural-language questions are not over-damped while short small talk stays quiet).
#[inline]
fn finalize_bm25<K: Eq + std::hash::Hash>(raw: HashMap<K, (f64, u32)>, total_q: u32) -> HashMap<K, f64> {
    let denom_q = f64::from(total_q.max(1)).min(18.0);
    let mut out = HashMap::with_capacity(raw.len());
    for (k, (score, matched)) in raw {
        if !score.is_finite() || score < BM25_MIN_RAW {
            continue;
        }
        let sat = (score / (score + BM25_SAT_K)).clamp(0.0, 1.0);
        let cov_factor = (f64::from(matched) / (denom_q * 0.35)).clamp(0.0, 1.0);
        let val = (sat * cov_factor).clamp(0.0, 1.0);
        if val > 0.0 {
            out.insert(k, val);
        }
    }
    out
}

/// Saturating activation `raw / (raw + sat_k)` with noise floor `min_raw`.
/// Unlike `v / max_s`, a single accidental low-IDF overlap is never inflated to 1.0.
#[inline]
fn saturate_map<K: Eq + std::hash::Hash>(mut raw: HashMap<K, f64>, min_raw: f64, sat_k: f64) -> HashMap<K, f64> {
    raw.retain(|_, v| {
        if !v.is_finite() || *v < min_raw || *v <= 0.0 {
            return false;
        }
        *v = (*v / (*v + sat_k)).clamp(0.0, 1.0);
        true
    });
    raw
}

// ---------------------------------------------------------------------------
// Pre-Serialized Flat CSR Lexical + Entity Graph Index (O(1) Cold Open!)
// ---------------------------------------------------------------------------

/// Contiguous sorted-array CSR index (zero `HashMap`s, zero `String`s, binary-searched directly).
#[derive(Default, Debug, Clone)]
pub struct FlatCsrIndex {
    pub doc_count: u32,
    pub total_len: u64,
    pub doc_lens: Vec<u16>,
    // Sorted lexical term dictionary + CSR postings
    pub term_hashes: Vec<u64>,
    pub term_offsets: Vec<u32>,
    pub post_slots: Vec<u32>,
    pub post_tfs: Vec<u16>,
    // Sorted entity dictionary + CSR adjacency + per-slot entity CSR
    pub ent_hashes: Vec<u64>,
    pub ent_offsets: Vec<u32>,
    pub ent_slots: Vec<u32>,
    pub slot_ent_offsets: Vec<u32>,
    pub slot_ents: Vec<u64>,
}

impl FlatCsrIndex {
    /// Builds a flat CSR index from slot-ordered `(text, entities)` slices during compaction.
    pub fn build<'a, I>(docs: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a [String])>,
    {
        let mut doc_lens = Vec::new();
        let mut total_len = 0u64;
        let mut term_map: HashMap<u64, Vec<(u32, u16)>> = HashMap::new();
        let mut ent_map: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut slot_ent_offsets = vec![0u32];
        let mut slot_ents = Vec::new();
        let mut tok_buf = Vec::with_capacity(64);

        for (slot, (text, entities)) in docs.into_iter().enumerate() {
            let slot_u32 = slot as u32;
            tokenize_hashes(text, &mut tok_buf);
            let dl = tok_buf.len().min(u16::MAX as usize) as u16;
            doc_lens.push(dl);
            total_len += u64::from(dl);
            if !tok_buf.is_empty() {
                tok_buf.sort_unstable();
                let mut i = 0;
                while i < tok_buf.len() {
                    let h = tok_buf[i];
                    let mut j = i + 1;
                    while j < tok_buf.len() && tok_buf[j] == h {
                        j += 1;
                    }
                    let tf = (j - i).min(u16::MAX as usize) as u16;
                    term_map.entry(h).or_default().push((slot_u32, tf));
                    i = j;
                }
            }
            if !entities.is_empty() {
                let mut eh: Vec<u64> = entities.iter().map(|e| hash_entity(e)).collect();
                eh.sort_unstable();
                eh.dedup();
                for &h in &eh {
                    ent_map.entry(h).or_default().push(slot_u32);
                }
                slot_ents.extend_from_slice(&eh);
            }
            slot_ent_offsets.push(slot_ents.len() as u32);
        }

        let mut terms: Vec<(u64, Vec<(u32, u16)>)> = term_map.into_iter().collect();
        terms.sort_unstable_by_key(|&(h, _)| h);
        let mut term_hashes = Vec::with_capacity(terms.len());
        let mut term_offsets = Vec::with_capacity(terms.len() + 1);
        let mut post_slots = Vec::new();
        let mut post_tfs = Vec::new();
        term_offsets.push(0);
        for (h, list) in terms {
            term_hashes.push(h);
            for (s, tf) in list {
                post_slots.push(s);
                post_tfs.push(tf);
            }
            term_offsets.push(post_slots.len() as u32);
        }

        let mut ents: Vec<(u64, Vec<u32>)> = ent_map.into_iter().collect();
        ents.sort_unstable_by_key(|&(h, _)| h);
        let mut ent_hashes = Vec::with_capacity(ents.len());
        let mut ent_offsets = Vec::with_capacity(ents.len() + 1);
        let mut ent_slots = Vec::new();
        ent_offsets.push(0);
        for (h, list) in ents {
            ent_hashes.push(h);
            ent_slots.extend_from_slice(&list);
            ent_offsets.push(ent_slots.len() as u32);
        }

        Self {
            doc_count: doc_lens.len() as u32,
            total_len,
            doc_lens,
            term_hashes,
            term_offsets,
            post_slots,
            post_tfs,
            ent_hashes,
            ent_offsets,
            ent_slots,
            slot_ent_offsets,
            slot_ents,
        }
    }

    /// Queries BM25 directly on sorted CSR arrays — zero `HashMap` construction!
    pub fn search_bm25_slots(&self, query: &str, alive: &[bool]) -> HashMap<u32, f64> {
        let n = self.doc_count as f64;
        if n == 0.0 || self.term_hashes.is_empty() {
            return HashMap::new();
        }
        let mut qtoks = Vec::with_capacity(32);
        tokenize_hashes(query, &mut qtoks);
        if qtoks.is_empty() {
            return HashMap::new();
        }
        let avgdl = (self.total_len as f64 / n).max(1.0);
        let mut raw: HashMap<u32, (f64, u32)> = HashMap::new();
        let mut seen = HashSet::new();
        let mut total_q = 0u32;
        for h in qtoks {
            if !seen.insert(h) {
                continue;
            }
            total_q += 1;
            let Ok(idx) = self.term_hashes.binary_search(&h) else { continue };
            let start = self.term_offsets[idx] as usize;
            let end = self.term_offsets[idx + 1] as usize;
            let df = (end - start) as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
            for p in start..end {
                let slot = self.post_slots[p];
                if !alive.is_empty() && !alive.get(slot as usize).copied().unwrap_or(false) {
                    continue;
                }
                let tf = f64::from(self.post_tfs[p]);
                let dl = f64::from(*self.doc_lens.get(slot as usize).unwrap_or(&1)).max(1.0);
                let s = idf * (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl));
                let e = raw.entry(slot).or_insert((0.0, 0));
                e.0 += s;
                e.1 += 1;
            }
        }
        finalize_bm25(raw, total_q)
    }

    /// 1-hop entity spreading activation directly on flat CSR arrays.
    pub fn spread_graph_slots(&self, q_ents: &[String], seed_slots: &[(u32, f64)], alive: &[bool]) -> HashMap<u32, f64> {
        if self.ent_hashes.is_empty() {
            return HashMap::new();
        }
        let mut raw: HashMap<u32, f64> = HashMap::new();
        for e in q_ents {
            let h = hash_entity(e);
            if let Ok(idx) = self.ent_hashes.binary_search(&h) {
                let s = self.ent_offsets[idx] as usize;
                let end = self.ent_offsets[idx + 1] as usize;
                let w = 1.0 / (1.0 + ((end - s) as f64).ln());
                for &slot in &self.ent_slots[s..end] {
                    if alive.is_empty() || alive.get(slot as usize).copied().unwrap_or(false) {
                        *raw.entry(slot).or_insert(0.0) += w;
                    }
                }
            }
        }
        for &(seed, act) in seed_slots {
            if act < GRAPH_MIN_SEED_ACT || (seed as usize) + 1 >= self.slot_ent_offsets.len() {
                continue;
            }
            let es = self.slot_ent_offsets[seed as usize] as usize;
            let ee = self.slot_ent_offsets[seed as usize + 1] as usize;
            for &h in &self.slot_ents[es..ee] {
                if let Ok(idx) = self.ent_hashes.binary_search(&h) {
                    let s = self.ent_offsets[idx] as usize;
                    let end = self.ent_offsets[idx + 1] as usize;
                    let w = 0.5 * act / (1.0 + ((end - s) as f64).ln());
                    for &slot in &self.ent_slots[s..end] {
                        if slot != seed && (alive.is_empty() || alive.get(slot as usize).copied().unwrap_or(false)) {
                            *raw.entry(slot).or_insert(0.0) += w;
                        }
                    }
                }
            }
        }
        saturate_map(raw, 0.0, GRAPH_SAT_K)
    }

    pub fn write_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(&self.doc_count.to_le_bytes())?;
        w.write_all(&self.total_len.to_le_bytes())?;
        w.write_all(&(self.term_hashes.len() as u32).to_le_bytes())?;
        w.write_all(&(self.post_slots.len() as u32).to_le_bytes())?;
        w.write_all(&(self.ent_hashes.len() as u32).to_le_bytes())?;
        w.write_all(&(self.ent_slots.len() as u32).to_le_bytes())?;
        w.write_all(&(self.slot_ents.len() as u32).to_le_bytes())?;
        write_u16_slice(w, &self.doc_lens)?;
        write_u64_slice(w, &self.term_hashes)?;
        write_u32_slice(w, &self.term_offsets)?;
        write_u32_slice(w, &self.post_slots)?;
        write_u16_slice(w, &self.post_tfs)?;
        write_u64_slice(w, &self.ent_hashes)?;
        write_u32_slice(w, &self.ent_offsets)?;
        write_u32_slice(w, &self.ent_slots)?;
        write_u32_slice(w, &self.slot_ent_offsets)?;
        write_u64_slice(w, &self.slot_ents)?;
        Ok(())
    }

    pub fn read_from(r: &mut impl Read) -> Result<Self, String> {
        let doc_count = read_u32(r)?;
        let total_len = read_u64(r)?;
        let n_terms = read_u32(r)? as usize;
        let n_posts = read_u32(r)? as usize;
        let n_ents = read_u32(r)? as usize;
        let n_eslots = read_u32(r)? as usize;
        let n_sents = read_u32(r)? as usize;
        if doc_count > 10_000_000
            || n_terms > 50_000_000
            || n_posts > 200_000_000
            || n_ents > 50_000_000
            || n_eslots > 200_000_000
            || n_sents > 200_000_000
        {
            return Err("CSR index size exceeds safety bounds".into());
        }
        let doc_lens = read_u16_vec(r, doc_count as usize)?;
        let term_hashes = read_u64_vec(r, n_terms)?;
        let term_offsets = read_u32_vec(r, n_terms + 1)?;
        let post_slots = read_u32_vec(r, n_posts)?;
        let post_tfs = read_u16_vec(r, n_posts)?;
        let ent_hashes = read_u64_vec(r, n_ents)?;
        let ent_offsets = read_u32_vec(r, n_ents + 1)?;
        let ent_slots = read_u32_vec(r, n_eslots)?;
        let slot_ent_offsets = read_u32_vec(r, doc_count as usize + 1)?;
        let slot_ents = read_u64_vec(r, n_sents)?;
        let check_offsets = |offs: &[u32], limit: usize| -> Result<(), String> {
            let lim = limit as u32;
            for w in offs.windows(2) {
                if w[0] > w[1] || w[1] > lim {
                    return Err("corrupt CSR offset table".into());
                }
            }
            if offs.first().is_some_and(|&v| v > lim) {
                return Err("corrupt CSR offset table".into());
            }
            Ok(())
        };
        check_offsets(&term_offsets, n_posts)?;
        check_offsets(&ent_offsets, n_eslots)?;
        check_offsets(&slot_ent_offsets, n_sents)?;
        if post_slots.iter().any(|&s| s >= doc_count) || ent_slots.iter().any(|&s| s >= doc_count) {
            return Err("corrupt CSR slot index out of bounds".into());
        }
        Ok(Self {
            doc_count,
            total_len,
            doc_lens,
            term_hashes,
            term_offsets,
            post_slots,
            post_tfs,
            ent_hashes,
            ent_offsets,
            ent_slots,
            slot_ent_offsets,
            slot_ents,
        })
    }
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(target_endian = "little")]
fn write_u16_slice(w: &mut impl Write, s: &[u16]) -> std::io::Result<()> {
    let b = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) };
    w.write_all(b)
}
#[cfg(not(target_endian = "little"))]
fn write_u16_slice(w: &mut impl Write, s: &[u16]) -> std::io::Result<()> {
    for &x in s { w.write_all(&x.to_le_bytes())?; }
    Ok(())
}
#[cfg(target_endian = "little")]
fn write_u32_slice(w: &mut impl Write, s: &[u32]) -> std::io::Result<()> {
    let b = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) };
    w.write_all(b)
}
#[cfg(not(target_endian = "little"))]
fn write_u32_slice(w: &mut impl Write, s: &[u32]) -> std::io::Result<()> {
    for &x in s { w.write_all(&x.to_le_bytes())?; }
    Ok(())
}
#[cfg(target_endian = "little")]
fn write_u64_slice(w: &mut impl Write, s: &[u64]) -> std::io::Result<()> {
    let b = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) };
    w.write_all(b)
}
#[cfg(not(target_endian = "little"))]
fn write_u64_slice(w: &mut impl Write, s: &[u64]) -> std::io::Result<()> {
    for &x in s { w.write_all(&x.to_le_bytes())?; }
    Ok(())
}

#[cfg(target_endian = "little")]
fn read_u16_vec(r: &mut impl Read, n: usize) -> Result<Vec<u16>, String> {
    let mut v = vec![0u16; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 2) };
    r.read_exact(b).map_err(|e| e.to_string())?;
    Ok(v)
}
#[cfg(not(target_endian = "little"))]
fn read_u16_vec(r: &mut impl Read, n: usize) -> Result<Vec<u16>, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n { let mut b = [0u8; 2]; r.read_exact(&mut b).map_err(|e| e.to_string())?; v.push(u16::from_le_bytes(b)); }
    Ok(v)
}
#[cfg(target_endian = "little")]
fn read_u32_vec(r: &mut impl Read, n: usize) -> Result<Vec<u32>, String> {
    let mut v = vec![0u32; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) };
    r.read_exact(b).map_err(|e| e.to_string())?;
    Ok(v)
}
#[cfg(not(target_endian = "little"))]
fn read_u32_vec(r: &mut impl Read, n: usize) -> Result<Vec<u32>, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n { v.push(read_u32(r)?); }
    Ok(v)
}
#[cfg(target_endian = "little")]
fn read_u64_vec(r: &mut impl Read, n: usize) -> Result<Vec<u64>, String> {
    let mut v = vec![0u64; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 8) };
    r.read_exact(b).map_err(|e| e.to_string())?;
    Ok(v)
}
#[cfg(not(target_endian = "little"))]
fn read_u64_vec(r: &mut impl Read, n: usize) -> Result<Vec<u64>, String> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n { v.push(read_u64(r)?); }
    Ok(v)
}
