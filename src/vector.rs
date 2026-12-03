//! Brute-force cosine over unit vectors — the engine's only heavy arithmetic.
//!
//! A dot product is multiply-adds in float32 over sixteen independent lanes, which the
//! compiler turns into SIMD; the lanes are summed in f64. For unit vectors of a few
//! thousand dimensions the error stays near 1e-7, far below any threshold the engine
//! compares against.

/// Independent accumulator lanes (two AVX2 registers of eight f32).
const LANES: usize = 16;

/// L2-normalised copy of `v`; a zero vector is returned as-is.
pub fn normalized(v: &[f32]) -> Vec<f32> {
    let norm = dot(v, v).sqrt();
    if norm.is_finite() && norm > 1e-15 {
        return v.iter().map(|&x| (f64::from(x) / norm) as f32).collect();
    }
    // The squares overflowed or vanished in f32: scale by the largest component first.
    if v.iter().any(|x| !x.is_finite()) {
        return v.to_vec();
    }
    let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if peak == 0.0 {
        return v.to_vec();
    }
    let sum: f64 = v
        .iter()
        .map(|&x| {
            let s = (f64::from(x) / f64::from(peak)) as f32;
            f64::from(s) * f64::from(s)
        })
        .sum();
    let norm = sum.sqrt();
    v.iter()
        .map(|&x| {
            let s = (f64::from(x) / f64::from(peak)) as f32;
            (f64::from(s) / norm) as f32
        })
        .collect()
}

/// Dot product (= cosine for unit vectors). Panics on a length mismatch: one model id
/// means one dimension, and a truncated product would be a cosine no threshold means.
pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "vector dimension mismatch");
    let (ac, ar) = a.as_chunks::<LANES>();
    let (bc, br) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..LANES {
            acc[l] = x[l].mul_add(y[l], acc[l]);
        }
    }
    let tail: f64 = ar.iter().zip(br).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    acc.iter().map(|&s| f64::from(s)).sum::<f64>() + tail
}

/// Fused dot product between a little-endian `f32` byte slice and `b` (no intermediate buffer).
#[cfg(feature = "store")]
pub(crate) fn dot_le(raw: &[u8], b: &[f32]) -> f64 {
    assert_eq!(raw.len(), b.len() * 4, "vector dimension mismatch");
    let (ac, ar) = raw.as_chunks::<{ LANES * 4 }>();
    let (bc, br) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (bytes, y) in ac.iter().zip(bc) {
        let (fs, _) = bytes.as_chunks::<4>();
        for l in 0..LANES {
            acc[l] = f32::from_le_bytes(fs[l]).mul_add(y[l], acc[l]);
        }
    }
    let tail: f64 = ar.as_chunks::<4>().0.iter().zip(br).map(|(c, &y)| f64::from(f32::from_le_bytes(*c)) * f64::from(y)).sum();
    acc.iter().map(|&s| f64::from(s)).sum::<f64>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_the_exact_sum() {
        let a: Vec<f32> = (0..771).map(|d| ((d * 7) % 13) as f32 / 7.0 - 0.9).collect();
        let b: Vec<f32> = (0..771).map(|d| ((d * 5) % 11) as f32 / 5.0 - 1.1).collect();
        let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
        assert!((dot(&a, &b) - exact).abs() < 1e-4 * exact.abs().max(1.0));
        #[cfg(feature = "store")]
        {
            let raw: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(dot_le(&raw, &b), dot(&a, &b));
        }
        let n = normalized(&a);
        assert!((dot(&n, &n) - 1.0).abs() < 1e-6);
        assert_eq!(normalized(&[0.0, 0.0]), [0.0, 0.0]);
        assert!(normalized(&[f32::NAN, 1.0])[0].is_nan());
    }
}
