//! Row/column-aligned 24-bit block floating-point (`BFP24`) matrix multiplication over Goldilocks.
//!
//! Every dot product accumulates exact `i32 * i32 -> i64` sums strictly inside
//! `(-GOLDILOCKS_HALF, GOLDILOCKS_HALF)`, rounds once via IEEE-754 RNE to canonical `Bf16`,
//! and adds biases separately via `bf16_add` so small activation rows can never overflow.

use crate::bf16::{Bf16, NumericError, align_bf16_to_mu, bf16_add, round_scaled_i128_to_bf16};

/// Goldilocks half-modulus guard (`floor(p / 2)` for `p = 2^64 - 2^32 + 1`).
pub const GOLDILOCKS_HALF: i64 = (0xFFFF_FFFF_0000_0001u64 / 2) as i64;

/// Maximum magnitude of an aligned 24-bit signed integer (`2^24 - 1`).
pub const BFP24_MAX_ABS: i32 = (1 << 24) - 1;

/// Aligns a `BF16` activation row onto a shared 24-bit integer grid anchored at `mu = max_k e_k`.
#[must_use]
pub fn align_bf16_row(row: &[Bf16]) -> (u8, Vec<i32>) {
    let mu = row.iter().map(|v| v.exp()).max().unwrap_or(0);
    let mut out = Vec::with_capacity(row.len());
    for &x in row {
        let m = align_bf16_to_mu(x, mu);
        debug_assert!(m.abs() <= BFP24_MAX_ABS);
        out.push(m);
    }
    (mu, out)
}

/// Exact integer RNE right-shift of a positive `u32` magnitude by `shift in 1..=24`.
#[must_use]
const fn rne_shift_right_u32(mag: u32, shift: u32) -> u32 {
    let q = mag >> shift;
    let rem = mag & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// Aligns an FP32 column vector offline into `(nu, w_col)` where `|w_col[k]| <= 2^24 - 1`
/// and `W[k] ~ w_col[k] * 2^(nu - 150)`.
pub fn align_fp32_col(col: &[f32]) -> Result<(u8, Vec<i32>), NumericError> {
    let mut nu: u8 = 0;
    for &x in col {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xFF) as u8;
        if exp == 255 {
            return Err(NumericError::NonFinite);
        }
        if exp > nu {
            nu = exp;
        }
    }
    if nu == 0 {
        return Ok((0, vec![0i32; col.len()]));
    }

    let mut out = Vec::with_capacity(col.len());
    for &x in col {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xFF) as u8;
        if exp == 0 {
            out.push(0);
            continue;
        }
        let delta = nu - exp;
        if delta >= 25 {
            out.push(0);
            continue;
        }
        let sig = (1u32 << 23) | (bits & 0x007F_FFFF);
        let mag = if delta == 0 {
            sig
        } else {
            rne_shift_right_u32(sig, u32::from(delta))
        };
        let signed = if (bits >> 31) != 0 {
            -(mag as i32)
        } else {
            mag as i32
        };
        debug_assert!(signed.abs() <= BFP24_MAX_ABS);
        out.push(signed);
    }
    Ok((nu, out))
}

/// Maximum inner dimension `K` supported by `BFP24` accumulation strictly below `GOLDILOCKS_HALF`.
/// `32_767 * (2^24 - 1)^2 = 9,223,089,462,400,024,575 < 9,223,372,034,707,292,160`.
pub const BFP24_MAX_K: usize = 32_767;

/// Column-aligned `BFP24` weight matrix of logical shape `[in_dim, out_dim]`, stored column-major
/// as `out_dim` contiguous columns of length `in_dim` for sequential dot-product access.
///
/// All fields are private so every constructed `AlignedMatrix` enforces:
/// - `in_dim <= BFP24_MAX_K`,
/// - `cols.len() == in_dim * out_dim`, `col_exps.len() == out_dim`,
/// - `col_exps[j] <= 254` for all `j`,
/// - `|cols[idx]| <= BFP24_MAX_ABS` for all `idx`,
/// - zero-column consistency (`col_exps[j] == 0 => cols[j, *] == 0`), and
/// - `bias.len() == out_dim` when present.
#[derive(Debug, Clone)]
pub struct AlignedMatrix {
    in_dim: usize,
    out_dim: usize,
    cols: Vec<i32>,
    col_exps: Vec<u8>,
    bias: Option<Vec<Bf16>>,
}

impl AlignedMatrix {
    /// Constructs an `AlignedMatrix` from raw column-major components after validating all
    /// `BFP24` Goldilocks non-wraparound and zero-column invariants.
    ///
    /// Note: this accepts any bounded signed 24-bit integer matrix (`|w| <= BFP24_MAX_ABS`,
    /// `nu == 0 => col == 0`), whereas [`Self::from_conv1d_f32`] and
    /// [`Self::from_row_major_out_in_f32`] additionally guarantee canonical FP32 alignment
    /// (every column with `nu > 0` has an attaining entry `|w| >= 2^23`).
    pub fn from_parts(
        in_dim: usize,
        out_dim: usize,
        cols: Vec<i32>,
        col_exps: Vec<u8>,
        bias: Option<Vec<Bf16>>,
    ) -> Result<Self, NumericError> {
        if in_dim > BFP24_MAX_K {
            return Err(NumericError::FixedPointRangeExceeded);
        }
        let expected_len = in_dim
            .checked_mul(out_dim)
            .ok_or(NumericError::FixedPointRangeExceeded)?;
        if cols.len() != expected_len || col_exps.len() != out_dim {
            return Err(NumericError::DomainError);
        }
        if let Some(b) = &bias
            && b.len() != out_dim
        {
            return Err(NumericError::DomainError);
        }
        for (j, &nu) in col_exps.iter().enumerate() {
            if nu == 255 {
                return Err(NumericError::NonFinite);
            }
            let col = &cols[j * in_dim..(j + 1) * in_dim];
            for &w in col {
                if w.unsigned_abs() > (BFP24_MAX_ABS as u32) {
                    return Err(NumericError::FixedPointRangeExceeded);
                }
                if nu == 0 && w != 0 {
                    return Err(NumericError::DomainError);
                }
            }
        }
        Ok(Self {
            in_dim,
            out_dim,
            cols,
            col_exps,
            bias,
        })
    }

    /// Builds an `AlignedMatrix` from a row-major FP32 matrix in HuggingFace `Conv1D` layout
    /// `[in_dim, out_dim]` plus optional FP32 bias `[out_dim]`.
    pub fn from_conv1d_f32(
        weights: &[f32],
        in_dim: usize,
        out_dim: usize,
        bias_f32: Option<&[f32]>,
    ) -> Result<Self, NumericError> {
        if in_dim > BFP24_MAX_K {
            return Err(NumericError::FixedPointRangeExceeded);
        }
        let expected_len = in_dim
            .checked_mul(out_dim)
            .ok_or(NumericError::FixedPointRangeExceeded)?;
        if weights.len() != expected_len {
            return Err(NumericError::DomainError);
        }
        let mut cols = Vec::with_capacity(expected_len);
        let mut col_exps = Vec::with_capacity(out_dim);
        let mut col_buf = vec![0.0f32; in_dim];

        for j in 0..out_dim {
            for k in 0..in_dim {
                col_buf[k] = weights[k * out_dim + j];
            }
            let (nu, aligned) = align_fp32_col(&col_buf)?;
            col_exps.push(nu);
            cols.extend_from_slice(&aligned);
        }

        let bias = match bias_f32 {
            Some(b) => {
                if b.len() != out_dim {
                    return Err(NumericError::DomainError);
                }
                let mut out_b = Vec::with_capacity(out_dim);
                for &v in b {
                    out_b.push(Bf16::from_f32_rne(v)?);
                }
                Some(out_b)
            }
            None => None,
        };

        Self::from_parts(in_dim, out_dim, cols, col_exps, bias)
    }

    /// Builds an `AlignedMatrix` from a row-major `[out_dim, in_dim]` matrix (such as `wte`,
    /// where each vocabulary row `v` is also output column `v` of tied `lm_head`).
    pub fn from_row_major_out_in_f32(
        weights: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, NumericError> {
        if in_dim > BFP24_MAX_K {
            return Err(NumericError::FixedPointRangeExceeded);
        }
        let expected_len = out_dim
            .checked_mul(in_dim)
            .ok_or(NumericError::FixedPointRangeExceeded)?;
        if weights.len() != expected_len {
            return Err(NumericError::DomainError);
        }
        let mut cols = Vec::with_capacity(expected_len);
        let mut col_exps = Vec::with_capacity(out_dim);

        for j in 0..out_dim {
            let row = &weights[j * in_dim..(j + 1) * in_dim];
            let (nu, aligned) = align_fp32_col(row)?;
            col_exps.push(nu);
            cols.extend_from_slice(&aligned);
        }

        Self::from_parts(in_dim, out_dim, cols, col_exps, None)
    }

    /// Input reduction dimension `K`.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Output width `N`.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Contiguous column-major signed 24-bit mantissas (`len == out_dim * in_dim`).
    #[must_use]
    pub fn cols(&self) -> &[i32] {
        &self.cols
    }

    /// Private per-column max biased exponents (`len == out_dim`).
    #[must_use]
    pub fn col_exps(&self) -> &[u8] {
        &self.col_exps
    }

    /// Optional canonical `BF16` bias vector (`len == out_dim`).
    #[must_use]
    pub fn bias(&self) -> Option<&[Bf16]> {
        self.bias.as_deref()
    }

    /// Returns column `j` (length `in_dim`).
    #[must_use]
    pub fn col(&self, j: usize) -> &[i32] {
        let start = j * self.in_dim;
        &self.cols[start..start + self.in_dim]
    }

    /// Perturbs one committed weight `(col_idx, row_idx)` by 1 LSB while preserving all
    /// `BFP24` invariants (including non-zero `col_exp` consistency).
    pub fn perturb_entry(&mut self, col_idx: usize, row_idx: usize) -> Result<(i32, i32), NumericError> {
        if col_idx >= self.out_dim || row_idx >= self.in_dim {
            return Err(NumericError::DomainError);
        }
        let idx = col_idx * self.in_dim + row_idx;
        let old = self.cols[idx];
        let new = if self.col_exps[col_idx] == 0 {
            // Canonical single-entry representation of 2^-23 when perturbing an all-zero column.
            self.col_exps[col_idx] = 104;
            1 << 23
        } else if old < BFP24_MAX_ABS {
            old + 1
        } else {
            old - 1
        };
        self.cols[idx] = new;
        Ok((old, new))
    }
}

/// Checked exact `BFP24` inner product in `i64` enforcing `m.len() == w.len() <= BFP24_MAX_K`
/// and `|m[k]|, |w[k]| <= BFP24_MAX_ABS` so accumulation never overflows `i64` or Goldilocks.
pub fn bfp24_dot(m: &[i32], w: &[i32]) -> Result<i64, NumericError> {
    if m.len() != w.len() {
        return Err(NumericError::DomainError);
    }
    if m.len() > BFP24_MAX_K {
        return Err(NumericError::FixedPointRangeExceeded);
    }
    let mut acc: i64 = 0;
    for (&a, &b) in m.iter().zip(w.iter()) {
        if a.unsigned_abs() > (BFP24_MAX_ABS as u32) || b.unsigned_abs() > (BFP24_MAX_ABS as u32) {
            return Err(NumericError::FixedPointRangeExceeded);
        }
        acc += i64::from(a) * i64::from(b);
    }
    debug_assert!(acc.unsigned_abs() < GOLDILOCKS_HALF as u64);
    Ok(acc)
}

/// Internal fast dot product for invariant-validated `BFP24` slices (`len <= BFP24_MAX_K` and
/// every element already proven `|x| <= BFP24_MAX_ABS`).
#[inline]
pub(crate) fn bfp24_dot_validated(m: &[i32], w: &[i32]) -> i64 {
    debug_assert_eq!(m.len(), w.len());
    debug_assert!(m.len() <= BFP24_MAX_K);
    let mut acc: i64 = 0;
    for (&a, &b) in m.iter().zip(w.iter()) {
        debug_assert!(a.unsigned_abs() <= BFP24_MAX_ABS as u32);
        debug_assert!(b.unsigned_abs() <= BFP24_MAX_ABS as u32);
        acc += i64::from(a) * i64::from(b);
    }
    debug_assert!(acc.unsigned_abs() < GOLDILOCKS_HALF as u64);
    acc
}

/// Computes `C[t, j] = bf16_add(round_bf16(BFP24_dot(A[t], W[:, j])), bias[j])`
/// across `n_rows` activation rows of width `w.in_dim()`.
///
/// Parallelizes deterministically over output columns using `std::thread::scope` when work
/// is large enough; every output element runs the exact same sequential inner loop `0..in_dim`.
pub fn bfp24_matmul(
    a_rows: &[Bf16],
    n_rows: usize,
    w: &AlignedMatrix,
) -> Result<Vec<Bf16>, NumericError> {
    let k = w.in_dim;
    let n = w.out_dim;
    let expected_a = n_rows
        .checked_mul(k)
        .ok_or(NumericError::FixedPointRangeExceeded)?;
    if a_rows.len() != expected_a {
        return Err(NumericError::DomainError);
    }
    let out_len = n_rows
        .checked_mul(n)
        .ok_or(NumericError::FixedPointRangeExceeded)?;

    // Align all activation rows once.
    let mut row_exps = Vec::with_capacity(n_rows);
    let mut aligned_a = Vec::with_capacity(expected_a);
    for t in 0..n_rows {
        let (mu, m) = align_bf16_row(&a_rows[t * k..(t + 1) * k]);
        row_exps.push(mu);
        aligned_a.extend_from_slice(&m);
    }

    let mut out = vec![Bf16::ZERO; out_len];
    let total_macs = out_len.saturating_mul(k);
    let n_threads = if total_macs >= 2_000_000 {
        std::thread::available_parallelism().map_or(1, usize::from).min(n)
    } else {
        1
    };

    if n_threads <= 1 {
        compute_row_range(0..n_rows, &aligned_a, &row_exps, w, &mut out)?;
        return Ok(out);
    }

    // Parallelize across rows if n_rows >= n_threads; otherwise parallelize across output columns
    // (critical for single-token KV-cached decode where n_rows == 1 and n up to 50_257).
    if n_rows >= n_threads {
        let rows_per_chunk = n_rows.div_ceil(n_threads);
        std::thread::scope(|scope| -> Result<(), NumericError> {
            let mut handles = Vec::new();
            for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * n).enumerate() {
                let r_start = chunk_idx * rows_per_chunk;
                let r_end = (r_start + out_chunk.len() / n).min(n_rows);
                let aligned_a_ref = &aligned_a;
                let row_exps_ref = &row_exps;
                handles.push(scope.spawn(move || {
                    compute_row_range(r_start..r_end, aligned_a_ref, row_exps_ref, w, out_chunk)
                }));
            }
            for h in handles {
                h.join().expect("matmul worker panicked")?;
            }
            Ok(())
        })?;
    } else {
        let cols_per_chunk = n.div_ceil(n_threads);
        let mut col_results: Vec<Result<Vec<Bf16>, NumericError>> = Vec::with_capacity(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk_idx in 0..n_threads {
                let c_start = chunk_idx * cols_per_chunk;
                if c_start >= n {
                    break;
                }
                let c_end = (c_start + cols_per_chunk).min(n);
                let aligned_a_ref = &aligned_a;
                let row_exps_ref = &row_exps;
                handles.push(scope.spawn(move || {
                    compute_col_range(n_rows, c_start..c_end, aligned_a_ref, row_exps_ref, w)
                }));
            }
            for h in handles {
                col_results.push(h.join().expect("matmul col worker panicked"));
            }
        });
        for (chunk_idx, res) in col_results.into_iter().enumerate() {
            let chunk_buf = res?;
            let c_start = chunk_idx * cols_per_chunk;
            let c_end = (c_start + cols_per_chunk).min(n);
            let width = c_end - c_start;
            for t in 0..n_rows {
                out[t * n + c_start..t * n + c_end]
                    .copy_from_slice(&chunk_buf[t * width..(t + 1) * width]);
            }
        }
    }

    Ok(out)
}

fn compute_row_range(
    row_range: std::ops::Range<usize>,
    aligned_a: &[i32],
    row_exps: &[u8],
    w: &AlignedMatrix,
    out_slice: &mut [Bf16],
) -> Result<(), NumericError> {
    let k = w.in_dim;
    let n = w.out_dim;
    for (local_r, t) in row_range.enumerate() {
        let m = &aligned_a[t * k..(t + 1) * k];
        let mu = i32::from(row_exps[t]);
        let dst = &mut out_slice[local_r * n..(local_r + 1) * n];
        for j in 0..n {
            let acc = bfp24_dot_validated(m, w.col(j));
            let dot_bf = if acc == 0 {
                Bf16::ZERO
            } else {
                round_scaled_i128_to_bf16(i128::from(acc), mu + i32::from(w.col_exps[j]) - 300)?
            };
            dst[j] = match &w.bias {
                Some(b) => bf16_add(dot_bf, b[j])?,
                None => dot_bf,
            };
        }
    }
    Ok(())
}

fn compute_col_range(
    n_rows: usize,
    col_range: std::ops::Range<usize>,
    aligned_a: &[i32],
    row_exps: &[u8],
    w: &AlignedMatrix,
) -> Result<Vec<Bf16>, NumericError> {
    let k = w.in_dim;
    let width = col_range.len();
    let mut buf = vec![Bf16::ZERO; n_rows * width];
    for t in 0..n_rows {
        let m = &aligned_a[t * k..(t + 1) * k];
        let mu = i32::from(row_exps[t]);
        let dst = &mut buf[t * width..(t + 1) * width];
        for (local_j, j) in col_range.clone().enumerate() {
            let acc = bfp24_dot_validated(m, w.col(j));
            let dot_bf = if acc == 0 {
                Bf16::ZERO
            } else {
                round_scaled_i128_to_bf16(i128::from(acc), mu + i32::from(w.col_exps[j]) - 300)?
            };
            dst[local_j] = match &w.bias {
                Some(b) => bf16_add(dot_bf, b[j])?,
                None => dot_bf,
            };
        }
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfp24_handles_3000x_outlier_and_tiny_bias_without_overflow() {
        // bf16(3000.0) rounds to even 3008.0 (0x453C), ratio 3008 / 0.125 = 24_064.
        let x_outlier = Bf16::from_f32_rne(3000.0).unwrap();
        assert_eq!(x_outlier.to_f32(), 3008.0);
        let a = vec![
            x_outlier,
            Bf16::from_f32_rne(0.125).unwrap(),
            Bf16::from_f32_rne(1e-20).unwrap(),
            Bf16::from_f32_rne(0.0).unwrap(),
        ];
        let w = AlignedMatrix::from_conv1d_f32(&[0.5, -2.0], 2, 1, Some(&[1.5])).unwrap();
        let out = bfp24_matmul(&a, 2, &w).unwrap();
        // Row 0: dot = 3008*0.5 + 0.125*(-2) = 1503.75 -> bf16(1504.0); bf16_add(1504.0, 1.5) = 1504.0
        assert_eq!(out[0], Bf16::from_f32_rne(1504.0).unwrap());
        // Row 1: 1e-20*0.5 + 0 + 1.5 = 1.5 (would overflow if bias were added inside dot!)
        assert_eq!(out[1], Bf16::from_f32_rne(1.5).unwrap());

        // Exact cancellation case: dot = 1503.75 rounds to 1504.0, then separate bias -1504.0
        // produces exact 0.0 (whereas fused dot + bias would produce -0.25).
        let w_cancel = AlignedMatrix::from_conv1d_f32(&[0.5, -2.0], 2, 1, Some(&[-1504.0])).unwrap();
        let out_cancel = bfp24_matmul(&a[0..2], 1, &w_cancel).unwrap();
        assert_eq!(out_cancel[0], Bf16::ZERO);
    }

    #[test]
    fn zero_row_and_zero_col_produce_exact_zero() {
        let a = vec![Bf16::ZERO; 4];
        let w = AlignedMatrix::from_conv1d_f32(&[0.0; 8], 4, 2, None).unwrap();
        let out = bfp24_matmul(&a, 1, &w).unwrap();
        assert_eq!(out, vec![Bf16::ZERO, Bf16::ZERO]);
    }

    #[test]
    fn align_fp32_col_rejects_non_finite_and_handles_rne_and_subnormals() {
        assert_eq!(align_fp32_col(&[1.0, f32::NAN]), Err(NumericError::NonFinite));
        assert_eq!(align_fp32_col(&[1.0, f32::INFINITY]), Err(NumericError::NonFinite));
        assert_eq!(align_fp32_col(&[1.0, f32::NEG_INFINITY]), Err(NumericError::NonFinite));

        // Subnormal-only column flushes cleanly to zero with nu == 0.
        let (nu, w) = align_fp32_col(&[1e-42, -1e-42, 0.0]).unwrap();
        assert_eq!(nu, 0);
        assert_eq!(w, vec![0, 0, 0]);

        // delta == 24: 1.0 * 2^-24 is an exact half-way tie (q=0 even -> rounds to 0),
        // while (1.0 + 2^-23) * 2^-24 is strictly above half-way (rounds to 1).
        let exact_half = f32::from_bits((127 - 24) << 23);
        let above_half = f32::from_bits(((127 - 24) << 23) | 1);
        let (nu2, w2) = align_fp32_col(&[1.0, exact_half, above_half, -above_half]).unwrap();
        assert_eq!(nu2, 127);
        assert_eq!(w2, vec![1 << 23, 0, 1, -1]);
    }

    #[test]
    fn separate_bias_addition_distinguishes_double_rne_from_fused_add() {
        // Exact dot product = 1.0 + 2^-8 (ties to even -> rounds to 1.0 = 0x3F80).
        // Separate bf16_add(1.0, 2^-8) ALSO ties to even -> 1.0 (0x3F80), whereas fused
        // (1 + 2^-8 + 2^-8 = 1 + 2^-7) would produce 0x3F81.
        let a = vec![Bf16::ONE, Bf16::from_f32_rne(1.0 / 256.0).unwrap()];
        let w = AlignedMatrix::from_conv1d_f32(&[1.0, 1.0], 2, 1, Some(&[1.0 / 256.0])).unwrap();
        let out = bfp24_matmul(&a, 1, &w).unwrap();
        assert_eq!(out[0], Bf16::ONE);
    }

    #[test]
    fn aligned_matrix_and_bfp24_dot_reject_out_of_contract_operands() {
        // Out-of-range mantissa (> BFP24_MAX_ABS) must be rejected.
        assert_eq!(
            AlignedMatrix::from_parts(1, 1, vec![1 << 30], vec![127], None).unwrap_err(),
            NumericError::FixedPointRangeExceeded
        );
        // Exponent 255 (Inf/NaN) must be rejected.
        assert_eq!(
            AlignedMatrix::from_parts(1, 1, vec![1], vec![255], None).unwrap_err(),
            NumericError::NonFinite
        );
        // Zero-column inconsistency (col_exp == 0 with non-zero mantissa) must be rejected.
        assert_eq!(
            AlignedMatrix::from_parts(1, 1, vec![1], vec![0], None).unwrap_err(),
            NumericError::DomainError
        );
        // Public bfp24_dot must reject out-of-range operands instead of overflowing i64.
        assert_eq!(
            bfp24_dot(&[1 << 23], &[1 << 30]),
            Err(NumericError::FixedPointRangeExceeded)
        );
    }
}
