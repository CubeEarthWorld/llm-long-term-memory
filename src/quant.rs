//! Symmetric Int8 quantization & Split-SoA Head/Tail SIMD vector slab.
//!
//! Formally verified in `formal/one_memory_verify.mlw`:
//! - `Int8Quantization`: `safe_scale > 0`, coordinate error `<= 1/254`.
//! - `Int8DotNoOverflow`: pure 32-lane `i32` dot product never overflows for `dim <= 16_384`.
//! - `ScaleFactorOrderInvariance`: hoisting `q.scale` preserves strict Top-K ranking.
//! - `CauchySchwarzExactPruning`: skipping `tail` when `(head_dot + tail_norm_v * q_tail_norm) * s_v <= min_top`
//!   is 100% mathematically exact (zero approximate recall loss).

use std::collections::HashMap;

pub const MAX_VEC_DIM: usize = 16_384;

/// Unit-normalized vector compressed to symmetric `i8` + `f32` scale (~4x smaller than `f32`).
#[derive(Clone, Debug, PartialEq)]
pub struct QuantVec {
    pub scale: f32,
    pub data: Vec<i8>,
}

impl QuantVec {
    /// Normalizes `v` to unit length and quantizes symmetrically into `[-127, 127]`.
    pub fn from_f32(v: &[f32]) -> Self {
        let mut norm_sq = 0.0f64;
        for &x in v {
            if x.is_finite() {
                norm_sq += f64::from(x) * f64::from(x);
            }
        }
        let inv_norm = if norm_sq > 1e-24 { 1.0 / norm_sq.sqrt() } else { 0.0 };
        let mut max_abs = 0.0f64;
        for &x in v {
            if x.is_finite() {
                let u = (f64::from(x) * inv_norm).abs();
                if u > max_abs {
                    max_abs = u;
                }
            }
        }
        let scale = if max_abs > 1e-12 { (max_abs / 127.0) as f32 } else { 1.0f32 };
        let inv_scale = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
        let mut data = Vec::with_capacity(v.len());
        for &x in v {
            let q = if x.is_finite() {
                ((f64::from(x) * inv_norm) * inv_scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            data.push(q);
        }
        Self { scale, data }
    }

    /// Reconstructs approximate unit `f32` vector (for visualization / external interop).
    pub fn to_f32(&self) -> Vec<f32> {
        self.data.iter().map(|&q| f32::from(q) * self.scale).collect()
    }

    #[inline]
    pub fn dot(&self, other: &Self) -> f64 {
        if self.data.is_empty() || other.data.is_empty() {
            return 0.0;
        }
        if self.data.len() == other.data.len() {
            let s = dot_i8_i32(&self.data, &other.data);
            return (f64::from(s) * f64::from(self.scale) * f64::from(other.scale)).clamp(-1.0, 1.0);
        }
        // Matryoshka / cross-dimension prefix cosine similarity (renormalized over shared prefix)
        let common = self.data.len().min(other.data.len());
        let a = &self.data[..common];
        let b = &other.data[..common];
        let denom = f64::from(norm_i8(a)) * f64::from(norm_i8(b));
        if denom <= 1e-12 {
            return 0.0;
        }
        (f64::from(dot_i8_i32(a, b)) / denom).clamp(-1.0, 1.0)
    }
}

/// Chooses L2/L3-hot head dimension (25% of `dim`, aligned to 32 bytes for AVX2).
/// For `dim < 128`, keeps the entire vector in `head` so `head_dim > 0` holds for ALL `dim >= 1`.
#[inline]
pub fn choose_head_dim(dim: usize) -> usize {
    if dim >= 128 { (dim / 4) & !31 } else { dim }
}

/// Pure 32-lane unrolled `i32` dot product (Why3-verified overflow-free for `dim <= 16_384`).
#[inline]
pub fn dot_i8_i32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let (ac, ar) = a.as_chunks::<32>();
    let (bc, br) = b.as_chunks::<32>();
    let mut acc = [0i32; 32];
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..32 {
            acc[l] += i32::from(x[l]) * i32::from(y[l]);
        }
    }
    let mut sum = 0i32;
    for v in acc {
        sum += v;
    }
    for (&x, &y) in ar.iter().zip(br) {
        sum += i32::from(x) * i32::from(y);
    }
    sum
}

/// Euclidean L2 norm of quantized `i8` slice (precomputed once per tail for Cauchy-Schwarz pruning).
#[inline]
pub fn norm_i8(slice: &[i8]) -> f32 {
    let mut s = 0i32;
    for &x in slice {
        let v = i32::from(x);
        s += v * v;
    }
    (s as f32).sqrt()
}

/// Split Head/Tail contiguous Int8 vector slab with O(1) `swap_remove` bijection.
#[derive(Default, Debug, Clone)]
pub struct FlatInt8Slab {
    pub dim: usize,
    pub head_dim: usize,
    pub tail_dim: usize,
    pub head_data: Vec<i8>,
    pub tail_data: Vec<i8>,
    pub tail_norms: Vec<f32>,
    pub scales: Vec<f32>,
    pub ids: Vec<u64>,
    pub pos: HashMap<u64, usize>,
}

impl FlatInt8Slab {
    pub fn insert(&mut self, id: u64, q: &QuantVec) {
        if q.data.is_empty() {
            return;
        }
        if self.dim == 0 {
            self.dim = q.data.len().min(MAX_VEC_DIM);
            self.head_dim = choose_head_dim(self.dim);
            self.tail_dim = self.dim - self.head_dim;
        }
        // Handle arbitrary / mixed dimensions cleanly by resizing (truncating or zero-padding) to slab dim
        let mut owned_buf = Vec::new();
        let data: &[i8] = if q.data.len() == self.dim {
            &q.data
        } else {
            owned_buf.resize(self.dim, 0);
            let n = self.dim.min(q.data.len());
            owned_buf[..n].copy_from_slice(&q.data[..n]);
            &owned_buf
        };
        let head = &data[..self.head_dim];
        let tail = &data[self.head_dim..];
        let tnorm = norm_i8(tail);
        if let Some(&p) = self.pos.get(&id) {
            self.scales[p] = q.scale;
            self.tail_norms[p] = tnorm;
            let hs = p * self.head_dim;
            self.head_data[hs..hs + self.head_dim].copy_from_slice(head);
            if self.tail_dim > 0 {
                let ts = p * self.tail_dim;
                self.tail_data[ts..ts + self.tail_dim].copy_from_slice(tail);
            }
            return;
        }
        let p = self.ids.len();
        self.ids.push(id);
        self.scales.push(q.scale);
        self.tail_norms.push(tnorm);
        self.head_data.extend_from_slice(head);
        if self.tail_dim > 0 {
            self.tail_data.extend_from_slice(tail);
        }
        self.pos.insert(id, p);
    }

    /// O(1) swap-remove preserving exact slot bijection (`ids[pos[id]] == id`).
    pub fn remove(&mut self, id: u64) -> Option<QuantVec> {
        let p = self.pos.remove(&id)?;
        let last = self.ids.len() - 1;
        let hs = p * self.head_dim;
        let ts = p * self.tail_dim;
        let mut full = Vec::with_capacity(self.dim);
        full.extend_from_slice(&self.head_data[hs..hs + self.head_dim]);
        if self.tail_dim > 0 {
            full.extend_from_slice(&self.tail_data[ts..ts + self.tail_dim]);
        }
        let removed = QuantVec { scale: self.scales[p], data: full };
        if p != last {
            let moved_id = self.ids[last];
            self.ids[p] = moved_id;
            self.scales[p] = self.scales[last];
            self.tail_norms[p] = self.tail_norms[last];
            let lhs = last * self.head_dim;
            self.head_data.copy_within(lhs..lhs + self.head_dim, hs);
            if self.tail_dim > 0 {
                let lts = last * self.tail_dim;
                self.tail_data.copy_within(lts..lts + self.tail_dim, ts);
            }
            self.pos.insert(moved_id, p);
        }
        self.ids.pop();
        self.scales.pop();
        self.tail_norms.pop();
        self.head_data.truncate(last * self.head_dim);
        if self.tail_dim > 0 {
            self.tail_data.truncate(last * self.tail_dim);
        }
        Some(removed)
    }

    #[inline]
    pub fn dot_at(&self, slot: usize, q: &QuantVec) -> f64 {
        if q.data.len() != self.dim || self.dim == 0 {
            return 0.0;
        }
        let hs = slot * self.head_dim;
        let mut sum = dot_i8_i32(&self.head_data[hs..hs + self.head_dim], &q.data[..self.head_dim]);
        if self.tail_dim > 0 {
            let ts = slot * self.tail_dim;
            sum += dot_i8_i32(&self.tail_data[ts..ts + self.tail_dim], &q.data[self.head_dim..]);
        }
        (f64::from(sum) * f64::from(self.scales[slot]) * f64::from(q.scale)).clamp(-1.0, 1.0)
    }

    pub fn get_quant(&self, id: u64) -> Option<QuantVec> {
        let &p = self.pos.get(&id)?;
        let hs = p * self.head_dim;
        let mut data = Vec::with_capacity(self.dim);
        data.extend_from_slice(&self.head_data[hs..hs + self.head_dim]);
        if self.tail_dim > 0 {
            let ts = p * self.tail_dim;
            data.extend_from_slice(&self.tail_data[ts..ts + self.tail_dim]);
        }
        Some(QuantVec { scale: self.scales[p], data })
    }
}

#[inline]
pub fn find_min(buf: &[(u64, f32)]) -> (usize, f32) {
    if buf.is_empty() {
        return (0, 0.0);
    }
    let mut mi = 0;
    let mut mv = buf[0].1;
    for (j, &(_, v)) in buf.iter().enumerate().skip(1) {
        if v < mv {
            mv = v;
            mi = j;
        }
    }
    (mi, mv)
}
