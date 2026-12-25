//! Multilinear `ZeroCheck`, `LogUp` public-table lookups, `RowSumCheck`, canonical `BF16`
//! bit decomposition + `ord_key`, normative Goldilocks `round_rne`, `bf16_add`, `bf16_mul`,
//! and `BFP24` row alignment with attainment selectors.
//!
//! Note on M3 scope: this module implements the bare multilinear IOP constraints over `Fp` / `Fp3`
//! using domain-separated `BLAKE3` digests as stand-ins for polynomial commitments. M4 replaces
//! those commitment slots with `p3-whir` Merkle roots (`vk.bin` + witness trace), and M6 adds
//! zero-knowledge masking for sumchecks and final evaluations.

use crate::GOLDILOCKS_MODULUS;
use crate::field::{FieldError, Fp, Fp3};
use crate::mle::{IopError, MAX_MLE_VARS, MleFp, MleFp3, eq_eval, eq_eval_point_index, eq_table};
use crate::sumcheck::{
    MAX_SUMCHECK_DEGREE, SumcheckProof, Transcript, UnivariatePoly, absorb_round_poly,
    absorb_sumcheck_header, verify_sumcheck,
};

// ============================================================================
// Pure BF16 helper functions (independent of `gpt2-model` to keep `field-iop`
// decoupled from the ML engine; bit-exact parity is cross-checked in `prover-cli`
// and `oracles/m3_gadgets_oracle.py`).
// ============================================================================

/// Maximum `round_rne` magnitude bound supported (`2^61 - 1`, covering all M3-M5 call sites
/// up to causal `P * V` while staying strictly below `floor(p / 2)`).
pub const MAX_ROUND_RNE_BOUND: u64 = (1u64 << 61) - 1;

/// Returns `true` iff `bits` is a canonical finite `BF16` (`+0.0`, or normal with `exp in 1..=254`).
#[inline]
#[must_use]
pub const fn bf16_is_canonical(bits: u16) -> bool {
    let exp = (bits >> 7) & 0xFF;
    if exp == 255 {
        return false;
    }
    if exp == 0 && bits != 0 {
        return false;
    }
    true
}

/// Strictly monotonic unsigned order key for canonical `BF16` (`ord(a) < ord(b) <=> a < b`).
#[inline]
#[must_use]
pub const fn bf16_ord_key(bits: u16) -> u16 {
    if (bits & 0x8000) == 0 {
        bits ^ 0x8000
    } else {
        !bits
    }
}

/// Negates a canonical `BF16` bit pattern (preserving canonical `+0.0`).
#[inline]
#[must_use]
pub const fn bf16_neg_bits(bits: u16) -> u16 {
    if bits == 0 { 0 } else { bits ^ 0x8000 }
}

/// Rounds `val * 2^exp2` once via IEEE-754 RNE into canonical `BF16` bits (subnormals flush
/// to `+0.0`, `biased_e >= 255` returns `Err`).
pub fn bf16_round_rne_i128(val: i128, exp2: i32) -> Result<u16, IopError> {
    if val == 0 {
        return Ok(0);
    }
    let neg = val < 0;
    let mag = val.unsigned_abs();
    let msb = 127 - (mag.leading_zeros() as i32);
    let mut biased_e = i64::from(msb) + i64::from(exp2) + 127;
    if biased_e <= 0 {
        return Ok(0);
    }
    if biased_e >= 255 {
        return Err(IopError::DimensionMismatch(format!(
            "BF16 overflow in round_rne: biased_e={biased_e}"
        )));
    }
    let shift = msb - 7;
    let mut q = if shift <= 0 {
        mag << (-shift)
    } else {
        let su = shift as u32;
        let base = mag >> su;
        let rem = mag & ((1u128 << su) - 1);
        let half = 1u128 << (su - 1);
        if rem > half || (rem == half && (base & 1) == 1) {
            base + 1
        } else {
            base
        }
    };
    if q == 256 {
        q = 128;
        biased_e += 1;
        if biased_e >= 255 {
            return Err(IopError::DimensionMismatch(
                "BF16 overflow after RNE carry".into(),
            ));
        }
    }
    let sign_bit = if neg { 0x8000u16 } else { 0 };
    Ok(sign_bit | ((biased_e as u16) << 7) | ((q - 128) as u16))
}

/// Aligns a single canonical `BF16` bit pattern onto a shared 24-bit integer grid at `mu >= exp`.
#[must_use]
pub const fn bf16_align_to_mu(bits: u16, mu: u8) -> i32 {
    if bits == 0 {
        return 0;
    }
    let exp = ((bits >> 7) & 0xFF) as u8;
    let delta = mu - exp;
    if delta >= 24 {
        return 0;
    }
    let sig = (128 + (bits & 0x7F)) as i32;
    let mag = if delta <= 16 {
        sig << (16 - delta)
    } else {
        sig >> (delta - 16)
    };
    if (bits & 0x8000) != 0 { -mag } else { mag }
}

/// Exact canonical `BF16` addition (`bf16_add`) aligned onto the shared 24-bit grid.
pub fn bf16_add_bits(a: u16, b: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(a) || !bf16_is_canonical(b) {
        return Err(IopError::DimensionMismatch(format!(
            "non-canonical BF16 in bf16_add: 0x{a:04X}, 0x{b:04X}"
        )));
    }
    if a == 0 {
        return Ok(b);
    }
    if b == 0 {
        return Ok(a);
    }
    let ea = ((a >> 7) & 0xFF) as u8;
    let eb = ((b >> 7) & 0xFF) as u8;
    let e_max = ea.max(eb);
    let ma = i128::from(bf16_align_to_mu(a, e_max));
    let mb = i128::from(bf16_align_to_mu(b, e_max));
    bf16_round_rne_i128(ma + mb, i32::from(e_max) - 150)
}

/// Exact canonical `BF16` subtraction `a - b` (validates BOTH original operands before negation,
/// so non-canonical `-0.0` (`0x8000`) is rejected in either slot).
pub fn bf16_sub_bits(a: u16, b: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(a) || !bf16_is_canonical(b) {
        return Err(IopError::DimensionMismatch(format!(
            "non-canonical BF16 in bf16_sub: 0x{a:04X}, 0x{b:04X}"
        )));
    }
    bf16_add_bits(a, bf16_neg_bits(b))
}

/// Exact canonical `BF16` multiplication `a * b`.
pub fn bf16_mul_bits(a: u16, b: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(a) || !bf16_is_canonical(b) {
        return Err(IopError::DimensionMismatch(format!(
            "non-canonical BF16 in bf16_mul: 0x{a:04X}, 0x{b:04X}"
        )));
    }
    if a == 0 || b == 0 {
        return Ok(0);
    }
    let sa = (a >> 15) & 1;
    let sb = (b >> 15) & 1;
    let ea = i32::from((a >> 7) & 0xFF);
    let eb = i32::from((b >> 7) & 0xFF);
    let sig_a = i128::from(128 + (a & 0x7F));
    let sig_b = i128::from(128 + (b & 0x7F));
    let prod = sig_a * sig_b;
    let signed = if (sa ^ sb) != 0 { -prod } else { prod };
    bf16_round_rne_i128(signed, ea + eb - 268)
}

// ============================================================================
// Verifier-computable public indicator MLEs (O(n) or O(real_rows * (p + v)))
// ============================================================================

/// Evaluates the multilinear extension of the prefix indicator `1_{idx < bound}` over
/// `{0, 1}^{r.len()}` (LSB-first `r[0] = LSB`) in `O(r.len())` time without allocation.
pub fn prefix_lt_eval(r: &[Fp3], bound: usize) -> Result<Fp3, IopError> {
    let m = r.len();
    if m >= (usize::BITS as usize) {
        return Err(IopError::InvalidLength(m));
    }
    let limit = 1usize << m;
    if bound > limit {
        return Err(IopError::DimensionMismatch(format!(
            "prefix_lt_eval bound {bound} exceeds 2^{m} = {limit}"
        )));
    }
    if bound == 0 {
        return Ok(Fp3::ZERO);
    }
    if bound == limit {
        return Ok(Fp3::ONE);
    }
    let mut acc = Fp3::ZERO;
    let mut eq_prefix = Fp3::ONE;
    for k in (0..m).rev() {
        let rk = r[k];
        if ((bound >> k) & 1) == 1 {
            acc += eq_prefix * (Fp3::ONE - rk);
            eq_prefix *= rk;
        } else {
            eq_prefix *= Fp3::ONE - rk;
        }
    }
    Ok(acc)
}

/// Evaluates the multilinear extension of `1_{lo <= idx < hi}` over `{0, 1}^{r.len()}` in `O(r.len())`.
pub fn range_indicator_eval(r: &[Fp3], lo: usize, hi: usize) -> Result<Fp3, IopError> {
    if lo > hi {
        return Err(IopError::DimensionMismatch(format!(
            "range_indicator_eval invalid range [{lo}, {hi})"
        )));
    }
    Ok(prefix_lt_eval(r, hi)? - prefix_lt_eval(r, lo)?)
}

/// Evaluates the multilinear extension of the causal attention indicator
/// `I_causal(row, col) = 1_{col <= row < active_len}` over `{0, 1}^{t_vars} x {0, 1}^{t_vars}`
/// (LSB-first `r_row`, `r_col`) in `O(t_vars)` time (16 transitions per bit).
pub fn causal_indicator_eval(
    r_row: &[Fp3],
    r_col: &[Fp3],
    active_len: usize,
) -> Result<Fp3, IopError> {
    let m = r_row.len();
    if r_col.len() != m {
        return Err(IopError::DimensionMismatch(format!(
            "causal_indicator_eval var mismatch: {} vs {}",
            m,
            r_col.len()
        )));
    }
    if m >= (usize::BITS as usize) {
        return Err(IopError::InvalidLength(m));
    }
    let limit = 1usize << m;
    if active_len > limit {
        return Err(IopError::DimensionMismatch(format!(
            "causal_indicator_eval active_len {active_len} > {limit}"
        )));
    }
    if active_len == 0 {
        return Ok(Fp3::ZERO);
    }
    // State dp[strict_t][strict_s]:
    //   strict_t = 0 => t_prefix == active_len_prefix; 1 => t_prefix < active_len_prefix
    //   strict_s = 0 => s_prefix == t_prefix;          1 => s_prefix < t_prefix
    let mut dp = [[Fp3::ZERO; 2]; 2];
    if active_len == limit {
        dp[1][0] = Fp3::ONE;
    } else {
        dp[0][0] = Fp3::ONE;
    }

    for k in (0..m).rev() {
        let lb = (active_len >> k) & 1;
        let wt = [Fp3::ONE - r_row[k], r_row[k]];
        let ws = [Fp3::ONE - r_col[k], r_col[k]];
        let mut next = [[Fp3::ZERO; 2]; 2];
        for (tb, &wtb) in wt.iter().enumerate() {
            for (sb, &wsb) in ws.iter().enumerate() {
                let w = wtb * wsb;
                for (st, dp_row) in dp.iter().enumerate() {
                    if st == 0 && tb > lb {
                        continue;
                    }
                    let nst = usize::from(st == 1 || tb < lb);
                    for (ss, &dp_val) in dp_row.iter().enumerate() {
                        if ss == 0 && sb > tb {
                            continue;
                        }
                        let nss = usize::from(ss == 1 || sb < tb);
                        next[nst][nss] += dp_val * w;
                    }
                }
            }
        }
        dp = next;
    }
    Ok(dp[1][0] + dp[1][1])
}

/// Evaluates the multilinear extension of `I_below(row, col) = 1_{row_offset <= row < row_offset + y_star.len() && col < y_star[row - row_offset]}`
/// in `O(y_star.len() * (r_row.len() + r_col.len()))` time.
pub fn argmax_below_eval(
    r_row: &[Fp3],
    r_col: &[Fp3],
    row_offset: usize,
    y_star: &[u32],
) -> Result<Fp3, IopError> {
    let p_vars = r_row.len();
    let v_vars = r_col.len();
    if p_vars >= (usize::BITS as usize) || v_vars >= (usize::BITS as usize) {
        return Err(IopError::InvalidLength(p_vars.max(v_vars)));
    }
    let row_limit = 1usize << p_vars;
    let col_limit = 1usize << v_vars;
    let end_row = row_offset
        .checked_add(y_star.len())
        .ok_or(IopError::InvalidLength(usize::MAX))?;
    if end_row > row_limit {
        return Err(IopError::DimensionMismatch(format!(
            "argmax_below_eval rows {row_offset}..{end_row} exceed 2^{p_vars}"
        )));
    }
    let mut acc = Fp3::ZERO;
    for (i, &y) in y_star.iter().enumerate() {
        let yu = y as usize;
        if yu > col_limit {
            return Err(IopError::DimensionMismatch(format!(
                "argmax_below_eval y_star[{i}]={y} exceeds 2^{v_vars}"
            )));
        }
        let eq_r = eq_eval_point_index(r_row, row_offset + i)?;
        let pref = prefix_lt_eval(r_col, yu)?;
        acc += eq_r * pref;
    }
    Ok(acc)
}

/// Verifier-computable public multilinear column specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PubColSpec {
    /// Constant `1` everywhere.
    One,
    /// `1_{lo <= row < hi}` (depends only on high/row coordinates; for 1D use `ColRange`).
    RowRange {
        /// Inclusive start row.
        lo: usize,
        /// Exclusive end row.
        hi: usize,
    },
    /// `1_{lo <= col < hi}` (depends only on low/col coordinates).
    ColRange {
        /// Inclusive start col.
        lo: usize,
        /// Exclusive end col.
        hi: usize,
    },
    /// `1_{row_lo <= row < row_hi && col_lo <= col < col_hi}` (separable 2D active box).
    ActiveRect {
        /// Inclusive start row.
        row_lo: usize,
        /// Exclusive end row.
        row_hi: usize,
        /// Inclusive start col.
        col_lo: usize,
        /// Exclusive end col.
        col_hi: usize,
    },
    /// `1_{col <= row < active_len}` (causal attention triangle on square `[2^t, 2^t]`).
    CausalTriangle {
        /// Number of active sequence rows (`col <= row < active_len`).
        active_len: usize,
    },
    /// `1_{row_offset <= row < row_offset + y_star.len() && col < y_star[row - row_offset]}`.
    ArgmaxBelow {
        /// Starting row index inside `0..2^{high_vars}`.
        row_offset: usize,
        /// Public winning token IDs per active row.
        y_star: Vec<u32>,
    },
    /// Small explicit public table column (used by `LogUp` table ZeroChecks).
    ExplicitTableCol(MleFp),
}

impl PubColSpec {
    /// Scope of this public column in a `(low_vars, high_vars)` domain.
    #[must_use]
    pub fn scope(&self) -> ColScope {
        match self {
            Self::One | Self::ColRange { .. } => ColScope::Low,
            Self::RowRange { .. } => ColScope::High,
            Self::ActiveRect { .. }
            | Self::CausalTriangle { .. }
            | Self::ArgmaxBelow { .. }
            | Self::ExplicitTableCol(_) => ColScope::Full,
        }
    }

    /// Evaluates this public column's MLE directly at `(r_low, r_high)` without commitments.
    pub fn eval(&self, r_low: &[Fp3], r_high: &[Fp3]) -> Result<Fp3, IopError> {
        match self {
            Self::One => Ok(Fp3::ONE),
            Self::RowRange { lo, hi } => range_indicator_eval(r_high, *lo, *hi),
            Self::ColRange { lo, hi } => range_indicator_eval(r_low, *lo, *hi),
            Self::ActiveRect {
                row_lo,
                row_hi,
                col_lo,
                col_hi,
            } => {
                let er = range_indicator_eval(r_high, *row_lo, *row_hi)?;
                let ec = range_indicator_eval(r_low, *col_lo, *col_hi)?;
                Ok(er * ec)
            }
            Self::CausalTriangle { active_len } => {
                causal_indicator_eval(r_high, r_low, *active_len)
            }
            Self::ArgmaxBelow { row_offset, y_star } => {
                argmax_below_eval(r_high, r_low, *row_offset, y_star)
            }
            Self::ExplicitTableCol(mle) => {
                let mut pt = Vec::with_capacity(r_low.len() + r_high.len());
                pt.extend_from_slice(r_low);
                pt.extend_from_slice(r_high);
                mle.eval(&pt)
            }
        }
    }

    /// Materializes this public column over its native scope (`Low` -> `2^low_vars`,
    /// `High` -> `2^high_vars`, `Full` -> `2^(low_vars + high_vars)`).
    pub fn materialize(&self, low_vars: usize, high_vars: usize) -> Result<Vec<Fp>, IopError> {
        let total_vars = low_vars
            .checked_add(high_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total_vars));
        }
        let low_len = 1usize << low_vars;
        let high_len = 1usize << high_vars;
        match self {
            Self::One => Ok(vec![Fp::ONE; low_len]),
            Self::RowRange { lo, hi } => {
                if *lo > *hi || *hi > high_len {
                    return Err(IopError::DimensionMismatch(format!(
                        "RowRange [{lo}, {hi}) out of bounds for {high_len}"
                    )));
                }
                let mut v = vec![Fp::ZERO; high_len];
                for slot in v.iter_mut().take(*hi).skip(*lo) {
                    *slot = Fp::ONE;
                }
                Ok(v)
            }
            Self::ColRange { lo, hi } => {
                if *lo > *hi || *hi > low_len {
                    return Err(IopError::DimensionMismatch(format!(
                        "ColRange [{lo}, {hi}) out of bounds for {low_len}"
                    )));
                }
                let mut v = vec![Fp::ZERO; low_len];
                for slot in v.iter_mut().take(*hi).skip(*lo) {
                    *slot = Fp::ONE;
                }
                Ok(v)
            }
            Self::ActiveRect {
                row_lo,
                row_hi,
                col_lo,
                col_hi,
            } => {
                if *row_lo > *row_hi || *row_hi > high_len || *col_lo > *col_hi || *col_hi > low_len
                {
                    return Err(IopError::DimensionMismatch(
                        "ActiveRect out of hypercube bounds".into(),
                    ));
                }
                let mut v = vec![Fp::ZERO; high_len * low_len];
                for r in *row_lo..*row_hi {
                    for c in *col_lo..*col_hi {
                        v[r * low_len + c] = Fp::ONE;
                    }
                }
                Ok(v)
            }
            Self::CausalTriangle { active_len } => {
                if low_vars != high_vars || *active_len > high_len {
                    return Err(IopError::DimensionMismatch(
                        "CausalTriangle requires square domain and active_len <= 2^t_vars".into(),
                    ));
                }
                let mut v = vec![Fp::ZERO; high_len * low_len];
                for r in 0..*active_len {
                    for c in 0..=r {
                        v[r * low_len + c] = Fp::ONE;
                    }
                }
                Ok(v)
            }
            Self::ArgmaxBelow { row_offset, y_star } => {
                let end = row_offset
                    .checked_add(y_star.len())
                    .ok_or(IopError::InvalidLength(usize::MAX))?;
                if end > high_len {
                    return Err(IopError::DimensionMismatch(
                        "ArgmaxBelow exceeds row domain".into(),
                    ));
                }
                let mut v = vec![Fp::ZERO; high_len * low_len];
                for (i, &y) in y_star.iter().enumerate() {
                    let yu = y as usize;
                    if yu > low_len {
                        return Err(IopError::DimensionMismatch(
                            "ArgmaxBelow y_star exceeds col domain".into(),
                        ));
                    }
                    let r = row_offset + i;
                    for c in 0..yu {
                        v[r * low_len + c] = Fp::ONE;
                    }
                }
                Ok(v)
            }
            Self::ExplicitTableCol(mle) => {
                if mle.num_vars() != total_vars {
                    return Err(IopError::DimensionMismatch(format!(
                        "ExplicitTableCol has {} vars, expected {total_vars}",
                        mle.num_vars()
                    )));
                }
                Ok(mle.evals().to_vec())
            }
        }
    }

    /// Reads this public column at boolean index `(row, col)`.
    #[must_use]
    pub fn eval_bool(&self, row: usize, col: usize, low_vars: usize) -> Fp {
        match self {
            Self::One => Fp::ONE,
            Self::RowRange { lo, hi } => Fp::from_u64_reduce(u64::from(row >= *lo && row < *hi)),
            Self::ColRange { lo, hi } => Fp::from_u64_reduce(u64::from(col >= *lo && col < *hi)),
            Self::ActiveRect {
                row_lo,
                row_hi,
                col_lo,
                col_hi,
            } => Fp::from_u64_reduce(u64::from(
                row >= *row_lo && row < *row_hi && col >= *col_lo && col < *col_hi,
            )),
            Self::CausalTriangle { active_len } => {
                Fp::from_u64_reduce(u64::from(row < *active_len && col <= row))
            }
            Self::ArgmaxBelow { row_offset, y_star } => {
                if row >= *row_offset && row - *row_offset < y_star.len() {
                    Fp::from_u64_reduce(u64::from(col < y_star[row - *row_offset] as usize))
                } else {
                    Fp::ZERO
                }
            }
            Self::ExplicitTableCol(mle) => mle.evals()[(row << low_vars) | col],
        }
    }

    /// Feeds this public column's canonical tagged representation into `h` for Fiat-Shamir
    /// statement binding (`E16`).
    pub fn update_hasher(&self, h: &mut blake3::Hasher) {
        match self {
            Self::One => {
                h.update(&[0u8]);
            }
            Self::RowRange { lo, hi } => {
                h.update(&[1u8]);
                h.update(&(*lo as u64).to_le_bytes());
                h.update(&(*hi as u64).to_le_bytes());
            }
            Self::ColRange { lo, hi } => {
                h.update(&[2u8]);
                h.update(&(*lo as u64).to_le_bytes());
                h.update(&(*hi as u64).to_le_bytes());
            }
            Self::ActiveRect {
                row_lo,
                row_hi,
                col_lo,
                col_hi,
            } => {
                h.update(&[3u8]);
                h.update(&(*row_lo as u64).to_le_bytes());
                h.update(&(*row_hi as u64).to_le_bytes());
                h.update(&(*col_lo as u64).to_le_bytes());
                h.update(&(*col_hi as u64).to_le_bytes());
            }
            Self::CausalTriangle { active_len } => {
                h.update(&[4u8]);
                h.update(&(*active_len as u64).to_le_bytes());
            }
            Self::ArgmaxBelow { row_offset, y_star } => {
                h.update(&[5u8]);
                h.update(&(*row_offset as u64).to_le_bytes());
                h.update(&(y_star.len() as u64).to_le_bytes());
                for &y in y_star {
                    h.update(&y.to_le_bytes());
                }
            }
            Self::ExplicitTableCol(mle) => {
                h.update(&[6u8]);
                h.update(&mle.digest());
            }
        }
    }
}

// ============================================================================
// Symbolic polynomial constraints + ZeroCheck IOP
// ============================================================================

/// Axis scope of a witness or public column inside a `(low_vars, high_vars)` domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColScope {
    /// Full 2D `(row, col)` column of length `2^(low_vars + high_vars)`.
    Full,
    /// Row-only 1D column of length `2^high_vars` broadcast across all `col` coordinates.
    High,
    /// Col-only 1D column of length `2^low_vars` broadcast across all `row` coordinates.
    Low,
}

/// Reference to a column inside a `ZeroCheck` constraint polynomial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VarRef {
    /// Base-field witness column `fp_cols[idx]`.
    FpCol(usize),
    /// Extension-field witness column `fp3_cols[idx]` (committed as 3 `Fp` limbs).
    Fp3Col(usize),
    /// Verifier-evaluated public column `pub_cols[idx]`.
    PubCol(usize),
}

/// Single monomial term `coeff * prod_j vars[j]` in a constraint polynomial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Monomial {
    /// Extension-field scalar coefficient (base-field constants lift via `Fp3::from_base`).
    pub coeff: Fp3,
    /// Factor column references (length = degree of this monomial).
    pub vars: Vec<VarRef>,
}

/// Symbolic multivariate constraint polynomial `sum_t terms[t] == 0`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolyExpr {
    /// Additive monomial terms.
    pub terms: Vec<Monomial>,
}

impl PolyExpr {
    /// Zero polynomial.
    #[must_use]
    pub const fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Constant base-field polynomial.
    #[must_use]
    pub fn const_fp(c: Fp) -> Self {
        if c.is_zero() {
            Self::zero()
        } else {
            Self {
                terms: vec![Monomial {
                    coeff: Fp3::from_base(c),
                    vars: Vec::new(),
                }],
            }
        }
    }

    /// Constant `u64` polynomial (reduced mod `p`).
    #[must_use]
    pub fn const_u64(v: u64) -> Self {
        Self::const_fp(Fp::from_u64_reduce(v))
    }

    /// Constant signed `i64` polynomial.
    #[must_use]
    pub fn const_i64(v: i64) -> Self {
        Self::const_fp(Fp::from_signed_i64(v).expect("constant within Goldilocks half"))
    }

    /// Constant `Fp3` polynomial.
    #[must_use]
    pub fn const_fp3(c: Fp3) -> Self {
        if c.is_zero() {
            Self::zero()
        } else {
            Self {
                terms: vec![Monomial {
                    coeff: c,
                    vars: Vec::new(),
                }],
            }
        }
    }

    /// Single variable polynomial `1 * var`.
    #[must_use]
    pub fn var(v: VarRef) -> Self {
        Self {
            terms: vec![Monomial {
                coeff: Fp3::ONE,
                vars: vec![v],
            }],
        }
    }

    /// Single base-field witness column `fp_cols[idx]`.
    #[must_use]
    pub fn fp(idx: usize) -> Self {
        Self::var(VarRef::FpCol(idx))
    }

    /// Single `Fp3` witness column `fp3_cols[idx]`.
    #[must_use]
    pub fn fp3(idx: usize) -> Self {
        Self::var(VarRef::Fp3Col(idx))
    }

    /// Single public column `pub_cols[idx]`.
    #[must_use]
    pub fn pub_col(idx: usize) -> Self {
        Self::var(VarRef::PubCol(idx))
    }

    /// Negation `-self`.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|m| Monomial {
                    coeff: -m.coeff,
                    vars: m.vars.clone(),
                })
                .collect(),
        }
    }

    /// Scaling by base-field scalar `s`.
    #[must_use]
    pub fn scale_fp(&self, s: Fp) -> Self {
        if s.is_zero() {
            return Self::zero();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|m| Monomial {
                    coeff: m.coeff.mul_base(s),
                    vars: m.vars.clone(),
                })
                .collect(),
        }
    }

    /// Scaling by extension-field scalar `s`.
    #[must_use]
    pub fn scale_fp3(&self, s: Fp3) -> Self {
        if s.is_zero() {
            return Self::zero();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|m| Monomial {
                    coeff: m.coeff * s,
                    vars: m.vars.clone(),
                })
                .collect(),
        }
    }

    /// Addition `self + rhs`.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        let mut terms = Vec::with_capacity(self.terms.len() + rhs.terms.len());
        terms.extend(self.terms.iter().cloned());
        terms.extend(rhs.terms.iter().cloned());
        Self { terms }
    }

    /// Subtraction `self - rhs`.
    #[must_use]
    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    /// Multiplication `self * rhs` (distributes monomials).
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut terms = Vec::with_capacity(self.terms.len() * rhs.terms.len());
        for a in &self.terms {
            for b in &rhs.terms {
                let coeff = a.coeff * b.coeff;
                if coeff.is_zero() {
                    continue;
                }
                let mut vars = Vec::with_capacity(a.vars.len() + b.vars.len());
                vars.extend_from_slice(&a.vars);
                vars.extend_from_slice(&b.vars);
                terms.push(Monomial { coeff, vars });
            }
        }
        Self { terms }
    }

    /// `1 - self`.
    #[must_use]
    pub fn one_minus(&self) -> Self {
        Self::const_fp(Fp::ONE).sub(self)
    }

    /// Maximum total factor count across all monomials.
    #[must_use]
    pub fn max_monomial_degree(&self) -> usize {
        self.terms.iter().map(|m| m.vars.len()).max().unwrap_or(0)
    }

    /// Evaluates this polynomial given slices of `Fp3` column values.
    #[must_use]
    pub fn eval_fp3(&self, fp_vals: &[Fp3], fp3_vals: &[Fp3], pub_vals: &[Fp3]) -> Fp3 {
        let mut acc = Fp3::ZERO;
        for m in &self.terms {
            let mut prod = m.coeff;
            for &v in &m.vars {
                let val = match v {
                    VarRef::FpCol(i) => fp_vals[i],
                    VarRef::Fp3Col(i) => fp3_vals[i],
                    VarRef::PubCol(i) => pub_vals[i],
                };
                prod *= val;
            }
            acc += prod;
        }
        acc
    }

    /// Evaluates a purely base-field polynomial on base-field slices (`Fp`), panicking if any
    /// `Fp3Col` or non-base coefficient is encountered. Used only for fast prover checks.
    fn eval_fp_base(&self, fp_vals: &[Fp], pub_vals: &[Fp]) -> Fp {
        let mut acc = Fp::ZERO;
        for m in &self.terms {
            let c = m.coeff.coeffs()[0];
            let mut prod = c;
            for &v in &m.vars {
                let val = match v {
                    VarRef::FpCol(i) => fp_vals[i],
                    VarRef::PubCol(i) => pub_vals[i],
                    VarRef::Fp3Col(_) => unreachable!("fp3 col in base-field eval"),
                };
                prod *= val;
            }
            acc += prod;
        }
        acc
    }

    fn is_pure_base_field(&self) -> bool {
        self.terms.iter().all(|m| {
            let [_, c1, c2] = m.coeff.coeffs();
            c1.is_zero()
                && c2.is_zero()
                && m.vars.iter().all(|v| !matches!(v, VarRef::Fp3Col(_)))
        })
    }
}

/// Complete public specification of a multilinear `ZeroCheck` instance over
/// `{0, 1}^(low_vars + high_vars)`.
#[derive(Debug, Clone)]
pub struct ZeroCheckSpec {
    /// Low-axis (column) variable count.
    pub low_vars: usize,
    /// High-axis (row) variable count.
    pub high_vars: usize,
    /// Scope of each base-field witness column.
    pub fp_scopes: Vec<ColScope>,
    /// Scope of each extension-field (`Fp3`) witness column (committed as 3 `Fp` limbs).
    pub fp3_scopes: Vec<ColScope>,
    /// Verifier-evaluated public columns.
    pub pub_cols: Vec<PubColSpec>,
    /// Polynomial constraints `P_c(...) == 0` enforced over the entire hypercube.
    pub constraints: Vec<PolyExpr>,
}

impl ZeroCheckSpec {
    /// Total number of boolean variables (`low_vars + high_vars`).
    pub fn num_vars(&self) -> Result<usize, IopError> {
        let n = self
            .low_vars
            .checked_add(self.high_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if n > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(n));
        }
        Ok(n)
    }

    /// Univariate sumcheck round degree: `1 + max_c deg(P_c)` (accounting for `eq(r_eq, x)`).
    pub fn max_degree(&self) -> Result<usize, IopError> {
        let poly_deg = self
            .constraints
            .iter()
            .map(PolyExpr::max_monomial_degree)
            .max()
            .unwrap_or(0);
        let d = poly_deg.checked_add(1).ok_or(IopError::InvalidDegree(usize::MAX))?;
        if d > MAX_SUMCHECK_DEGREE {
            return Err(IopError::InvalidDegree(d));
        }
        Ok(d)
    }

    /// Validates all variable counts, column indices, and degree bounds.
    pub fn validate(&self) -> Result<(usize, usize), IopError> {
        let num_vars = self.num_vars()?;
        let max_deg = self.max_degree()?;
        if self.constraints.is_empty() {
            return Err(IopError::EmptyBatch);
        }
        for c in &self.constraints {
            for m in &c.terms {
                for &v in &m.vars {
                    match v {
                        VarRef::FpCol(i) if i >= self.fp_scopes.len() => {
                            return Err(IopError::DimensionMismatch(format!(
                                "ZeroCheck FpCol({i}) out of bounds ({})",
                                self.fp_scopes.len()
                            )));
                        }
                        VarRef::Fp3Col(i) if i >= self.fp3_scopes.len() => {
                            return Err(IopError::DimensionMismatch(format!(
                                "ZeroCheck Fp3Col({i}) out of bounds ({})",
                                self.fp3_scopes.len()
                            )));
                        }
                        VarRef::PubCol(i) if i >= self.pub_cols.len() => {
                            return Err(IopError::DimensionMismatch(format!(
                                "ZeroCheck PubCol({i}) out of bounds ({})",
                                self.pub_cols.len()
                            )));
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok((num_vars, max_deg))
    }

    fn expected_vars(&self, scope: ColScope) -> usize {
        match scope {
            ColScope::Full => self.low_vars + self.high_vars,
            ColScope::High => self.high_vars,
            ColScope::Low => self.low_vars,
        }
    }

    /// Canonical `BLAKE3` digest of the complete `ZeroCheckSpec` (dimensions, column scopes,
    /// all public column parameters, and all symbolic constraint polynomials) for `E16`.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let scope_byte = |sc: ColScope| match sc {
            ColScope::Full => 0u8,
            ColScope::High => 1u8,
            ColScope::Low => 2u8,
        };
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-zc-spec-v1");
        h.update(&(self.low_vars as u64).to_le_bytes());
        h.update(&(self.high_vars as u64).to_le_bytes());
        h.update(&(self.fp_scopes.len() as u64).to_le_bytes());
        for &sc in &self.fp_scopes {
            h.update(&[scope_byte(sc)]);
        }
        h.update(&(self.fp3_scopes.len() as u64).to_le_bytes());
        for &sc in &self.fp3_scopes {
            h.update(&[scope_byte(sc)]);
        }
        h.update(&(self.pub_cols.len() as u64).to_le_bytes());
        for p in &self.pub_cols {
            p.update_hasher(&mut h);
        }
        h.update(&(self.constraints.len() as u64).to_le_bytes());
        for c in &self.constraints {
            h.update(&(c.terms.len() as u64).to_le_bytes());
            for m in &c.terms {
                h.update(&m.coeff.to_le_bytes());
                h.update(&(m.vars.len() as u64).to_le_bytes());
                for &v in &m.vars {
                    match v {
                        VarRef::FpCol(i) => {
                            h.update(&[0u8]);
                            h.update(&(i as u64).to_le_bytes());
                        }
                        VarRef::Fp3Col(i) => {
                            h.update(&[1u8]);
                            h.update(&(i as u64).to_le_bytes());
                        }
                        VarRef::PubCol(i) => {
                            h.update(&[2u8]);
                            h.update(&(i as u64).to_le_bytes());
                        }
                    }
                }
            }
        }
        *h.finalize().as_bytes()
    }
}

/// Typed commitment digests for all witness columns of a `ZeroCheck` instance.
///
/// Absorbed into the transcript strictly BEFORE squeezing `(gamma, r_eq)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCheckCommitments {
    /// Commitment/digest of each base-field witness column.
    pub fp_cols: Vec<[u8; 32]>,
    /// Commitment/digest of the 3 base-field limbs `[c0, c1, c2]` of each `Fp3` witness column.
    pub fp3_cols: Vec<[[u8; 32]; 3]>,
}

impl ZeroCheckCommitments {
    /// Computes canonical `BLAKE3` digests directly from the witness MLEs.
    #[must_use]
    pub fn from_witnesses(fp_cols: &[MleFp], fp3_cols: &[[MleFp; 3]]) -> Self {
        Self {
            fp_cols: fp_cols.iter().map(MleFp::digest).collect(),
            fp3_cols: fp3_cols
                .iter()
                .map(|limbs| [limbs[0].digest(), limbs[1].digest(), limbs[2].digest()])
                .collect(),
        }
    }
}

/// Non-interactive multilinear `ZeroCheck` proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCheckProof {
    /// `num_vars`-round sumcheck proof for `claimed_sum == 0`.
    pub sumcheck: SumcheckProof,
    /// Claimed evaluations of each base-field witness column at its scoped challenge point.
    pub fp_evals: Vec<Fp3>,
    /// Claimed evaluations of each `Fp3` witness column's 3 base-field limbs `[c0, c1, c2]`.
    pub fp3_limb_evals: Vec<[Fp3; 3]>,
}

/// Reduced oracle opening obligations returned by `verify_zerocheck`.
#[must_use = "caller MUST discharge every ZeroCheck oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCheckOracleClaims {
    /// Low-axis challenge coordinates `r_low` (`low_vars`).
    pub r_low: Vec<Fp3>,
    /// High-axis challenge coordinates `r_high` (`high_vars`).
    pub r_high: Vec<Fp3>,
    /// Claimed evaluations of each base-field witness column (`Full` at `r_low || r_high`,
    /// `High` at `r_high`, `Low` at `r_low`).
    pub fp_evals: Vec<Fp3>,
    /// Claimed evaluations of the 3 base-field limbs of each `Fp3` witness column.
    pub fp3_limb_evals: Vec<[Fp3; 3]>,
}

/// Reconstructs `e0 + u * e1 + u^2 * e2` in `Fp3` from the 3 `Fp3` evaluations of base-field
/// limb MLEs `[c0, c1, c2]`.
#[inline]
#[must_use]
pub fn combine_fp3_limb_evals(limbs: [Fp3; 3]) -> Fp3 {
    let u = Fp3::new(Fp::ZERO, Fp::ONE, Fp::ZERO);
    let u2 = Fp3::new(Fp::ZERO, Fp::ZERO, Fp::ONE);
    limbs[0] + u * limbs[1] + u2 * limbs[2]
}

/// Splits an `MleFp3` into its 3 base-field limb MLEs `[c0, c1, c2]`.
pub fn split_mle_fp3_to_limbs(mle: &MleFp3) -> Result<[MleFp; 3], IopError> {
    let len = mle.evals().len();
    let mut c0 = Vec::with_capacity(len);
    let mut c1 = Vec::with_capacity(len);
    let mut c2 = Vec::with_capacity(len);
    for &v in mle.evals() {
        let [a0, a1, a2] = v.coeffs();
        c0.push(a0);
        c1.push(a1);
        c2.push(a2);
    }
    Ok([MleFp::new(c0)?, MleFp::new(c1)?, MleFp::new(c2)?])
}

/// Reconstructs an `MleFp3` from its 3 base-field limb MLEs `[c0, c1, c2]`.
pub fn join_limbs_to_mle_fp3(limbs: &[MleFp; 3]) -> Result<MleFp3, IopError> {
    let n = limbs[0].num_vars();
    if limbs[1].num_vars() != n || limbs[2].num_vars() != n {
        return Err(IopError::DimensionMismatch(
            "Fp3 limb MLEs have mismatched num_vars".into(),
        ));
    }
    let evals = limbs[0]
        .evals()
        .iter()
        .zip(limbs[1].evals().iter())
        .zip(limbs[2].evals().iter())
        .map(|((&a0, &a1), &a2)| Fp3::new(a0, a1, a2))
        .collect();
    MleFp3::new(evals)
}

fn absorb_zerocheck_header(
    transcript: &mut impl Transcript,
    spec: &ZeroCheckSpec,
    max_deg: usize,
    commitments: &ZeroCheckCommitments,
    statement_binding: &[u8],
) {
    transcript.absorb_bytes(b"zc_domain", b"multilinear-zerocheck-v1");
    transcript.absorb_bytes(b"zc_spec_digest", &spec.digest());
    transcript.absorb_u64(b"zc_low_vars", spec.low_vars as u64);
    transcript.absorb_u64(b"zc_high_vars", spec.high_vars as u64);
    transcript.absorb_u64(b"zc_max_deg", max_deg as u64);
    transcript.absorb_u64(b"zc_n_constraints", spec.constraints.len() as u64);
    transcript.absorb_u64(b"zc_n_fp", spec.fp_scopes.len() as u64);
    transcript.absorb_u64(b"zc_n_fp3", spec.fp3_scopes.len() as u64);
    transcript.absorb_u64(b"zc_n_pub", spec.pub_cols.len() as u64);
    transcript.absorb_bytes(b"zc_binding", statement_binding);
    for c in &commitments.fp_cols {
        transcript.absorb_bytes(b"zc_com_fp", c);
    }
    for limbs in &commitments.fp3_cols {
        for l in limbs {
            transcript.absorb_bytes(b"zc_com_fp3_limb", l);
        }
    }
}

fn squeeze_vec(transcript: &mut impl Transcript, label: &'static [u8], len: usize) -> Vec<Fp3> {
    (0..len).map(|_| transcript.squeeze_fp3(label)).collect()
}

fn gamma_powers(gamma: Fp3, count: usize) -> Vec<Fp3> {
    let mut out = Vec::with_capacity(count);
    let mut cur = Fp3::ONE;
    for _ in 0..count {
        out.push(cur);
        cur *= gamma;
    }
    out
}

/// Evaluates `sum_c gamma^c * P_c(fp_vals, fp3_vals, pub_vals)`.
fn eval_batched_constraints(
    constraints: &[PolyExpr],
    g_pows: &[Fp3],
    fp_vals: &[Fp3],
    fp3_vals: &[Fp3],
    pub_vals: &[Fp3],
) -> Fp3 {
    let mut acc = Fp3::ZERO;
    for (c, &gp) in constraints.iter().zip(g_pows.iter()) {
        acc += gp * c.eval_fp3(fp_vals, fp3_vals, pub_vals);
    }
    acc
}

/// Proves that EVERY polynomial constraint `P_c` in `spec` vanishes at EVERY boolean point
/// `(row, col) in {0, 1}^high_vars x {0, 1}^low_vars`.
///
/// Uses zero-broadcast scoped storage (`High` columns stay size `2^high_vars` across all
/// `low_vars` rounds; `Low` columns collapse to scalars after `low_vars` rounds) and absorbs
/// all witness commitments strictly before squeezing `(gamma, r_eq)`.
pub fn prove_zerocheck(
    spec: &ZeroCheckSpec,
    fp_cols: &[MleFp],
    fp3_cols: &[[MleFp; 3]],
    commitments: &ZeroCheckCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<ZeroCheckProof, IopError> {
    let (num_vars, max_deg) = spec.validate()?;
    if fp_cols.len() != spec.fp_scopes.len()
        || fp3_cols.len() != spec.fp3_scopes.len()
        || commitments.fp_cols.len() != spec.fp_scopes.len()
        || commitments.fp3_cols.len() != spec.fp3_scopes.len()
    {
        return Err(IopError::DimensionMismatch(
            "ZeroCheck witness or commitment column count mismatch".into(),
        ));
    }
    for (i, (mle, &scope)) in fp_cols.iter().zip(spec.fp_scopes.iter()).enumerate() {
        let exp = spec.expected_vars(scope);
        if mle.num_vars() != exp {
            return Err(IopError::DimensionMismatch(format!(
                "ZeroCheck fp_col[{i}] has {} vars, expected {exp}",
                mle.num_vars()
            )));
        }
    }
    for (i, (limbs, &scope)) in fp3_cols.iter().zip(spec.fp3_scopes.iter()).enumerate() {
        let exp = spec.expected_vars(scope);
        for (l, mle) in limbs.iter().enumerate() {
            if mle.num_vars() != exp {
                return Err(IopError::DimensionMismatch(format!(
                    "ZeroCheck fp3_col[{i}] limb {l} has {} vars, expected {exp}",
                    mle.num_vars()
                )));
            }
        }
    }

    // Materialize public columns once.
    let mut pub_mles_fp: Vec<Vec<Fp>> = Vec::with_capacity(spec.pub_cols.len());
    let mut pub_scopes: Vec<ColScope> = Vec::with_capacity(spec.pub_cols.len());
    for p in &spec.pub_cols {
        pub_scopes.push(p.scope());
        pub_mles_fp.push(p.materialize(spec.low_vars, spec.high_vars)?);
    }

    // Prover local check: every constraint must evaluate to 0 on the entire boolean hypercube.
    let low_len = 1usize << spec.low_vars;
    let high_len = 1usize << spec.high_vars;
    let all_pure_base = spec.constraints.iter().all(PolyExpr::is_pure_base_field);
    if all_pure_base {
        let mut fp_pt = vec![Fp::ZERO; fp_cols.len()];
        let mut pub_pt = vec![Fp::ZERO; pub_mles_fp.len()];
        for r in 0..high_len {
            for c in 0..low_len {
                let idx = (r << spec.low_vars) | c;
                for (i, (mle, &sc)) in fp_cols.iter().zip(spec.fp_scopes.iter()).enumerate() {
                    fp_pt[i] = match sc {
                        ColScope::Full => mle.evals()[idx],
                        ColScope::High => mle.evals()[r],
                        ColScope::Low => mle.evals()[c],
                    };
                }
                for (i, (pv, &sc)) in pub_mles_fp.iter().zip(pub_scopes.iter()).enumerate() {
                    pub_pt[i] = match sc {
                        ColScope::Full => pv[idx],
                        ColScope::High => pv[r],
                        ColScope::Low => pv[c],
                    };
                }
                for (ci, expr) in spec.constraints.iter().enumerate() {
                    if !expr.eval_fp_base(&fp_pt, &pub_pt).is_zero() {
                        return Err(IopError::DimensionMismatch(format!(
                            "ZeroCheck constraint {ci} unsatisfied at (row={r}, col={c})"
                        )));
                    }
                }
            }
        }
    }

    absorb_zerocheck_header(transcript, spec, max_deg, commitments, statement_binding);

    let gamma = transcript.squeeze_fp3(b"zc_gamma");
    let r_eq_low = squeeze_vec(transcript, b"zc_r_eq_low", spec.low_vars);
    let r_eq_high = squeeze_vec(transcript, b"zc_r_eq_high", spec.high_vars);
    let g_pows = gamma_powers(gamma, spec.constraints.len());

    // Factorized eq table: eq_low (size 2^low_vars) and eq_high (size 2^high_vars).
    let mut eq_low = MleFp3::new(eq_table(&r_eq_low)?)?;
    let mut eq_high = MleFp3::new(eq_table(&r_eq_high)?)?;

    // Lift witness and public columns into working MleFp3 buffers in their native scopes.
    let mut w_fp: Vec<MleFp3> = fp_cols.iter().map(MleFp3::from_mle_fp).collect();
    let mut w_fp3: Vec<MleFp3> = Vec::with_capacity(fp3_cols.len());
    for limbs in fp3_cols {
        w_fp3.push(join_limbs_to_mle_fp3(limbs)?);
    }
    let mut w_pub: Vec<MleFp3> = pub_mles_fp
        .into_iter()
        .map(|v| MleFp3::new(v.into_iter().map(Fp3::from_base).collect()))
        .collect::<Result<Vec<_>, _>>()?;

    absorb_sumcheck_header(transcript, num_vars, max_deg, Fp3::ZERO);

    let n_fp = w_fp.len();
    let n_fp3 = w_fp3.len();
    let n_pub = w_pub.len();

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    let mut ys = vec![Fp3::ZERO; max_deg + 1];
    let mut fp_cur = vec![Fp3::ZERO; n_fp];
    let mut fp_step = vec![Fp3::ZERO; n_fp];
    let mut fp3_cur = vec![Fp3::ZERO; n_fp3];
    let mut fp3_step = vec![Fp3::ZERO; n_fp3];
    let mut pub_cur = vec![Fp3::ZERO; n_pub];
    let mut pub_step = vec![Fp3::ZERO; n_pub];
    let mut current_claim = Fp3::ZERO;

    let mut cur_low_len = low_len;
    let mut cur_high_len = high_len;

    for round in 0..num_vars {
        ys.fill(Fp3::ZERO);
        let binding_low = round < spec.low_vars;

        if binding_low {
            let half_low = cur_low_len / 2;
            let eq_h_ev = eq_high.evals();
            let eq_l_ev = eq_low.evals();

            for r in 0..cur_high_len {
                let eq_h_val = eq_h_ev[r];
                let row_off = r * cur_low_len;
                for m in 0..half_low {
                    let eq_l0 = eq_l_ev[2 * m];
                    let eq_l1 = eq_l_ev[2 * m + 1];
                    let mut eq_cur = eq_h_val * eq_l0;
                    let eq_step = eq_h_val * (eq_l1 - eq_l0);

                    for (i, (w, &sc)) in w_fp.iter().zip(spec.fp_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                let v0 = ev[row_off + 2 * m];
                                let v1 = ev[row_off + 2 * m + 1];
                                fp_cur[i] = v0;
                                fp_step[i] = v1 - v0;
                            }
                            ColScope::High => {
                                fp_cur[i] = ev[r];
                                fp_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                let v0 = ev[2 * m];
                                let v1 = ev[2 * m + 1];
                                fp_cur[i] = v0;
                                fp_step[i] = v1 - v0;
                            }
                        }
                    }
                    for (i, (w, &sc)) in w_fp3.iter().zip(spec.fp3_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                let v0 = ev[row_off + 2 * m];
                                let v1 = ev[row_off + 2 * m + 1];
                                fp3_cur[i] = v0;
                                fp3_step[i] = v1 - v0;
                            }
                            ColScope::High => {
                                fp3_cur[i] = ev[r];
                                fp3_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                let v0 = ev[2 * m];
                                let v1 = ev[2 * m + 1];
                                fp3_cur[i] = v0;
                                fp3_step[i] = v1 - v0;
                            }
                        }
                    }
                    for (i, (w, &sc)) in w_pub.iter().zip(pub_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                let v0 = ev[row_off + 2 * m];
                                let v1 = ev[row_off + 2 * m + 1];
                                pub_cur[i] = v0;
                                pub_step[i] = v1 - v0;
                            }
                            ColScope::High => {
                                pub_cur[i] = ev[r];
                                pub_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                let v0 = ev[2 * m];
                                let v1 = ev[2 * m + 1];
                                pub_cur[i] = v0;
                                pub_step[i] = v1 - v0;
                            }
                        }
                    }

                    for y_slot in &mut ys {
                        let comb = eval_batched_constraints(
                            &spec.constraints,
                            &g_pows,
                            &fp_cur,
                            &fp3_cur,
                            &pub_cur,
                        );
                        *y_slot += eq_cur * comb;
                        eq_cur += eq_step;
                        for i in 0..n_fp {
                            fp_cur[i] += fp_step[i];
                        }
                        for i in 0..n_fp3 {
                            fp3_cur[i] += fp3_step[i];
                        }
                        for i in 0..n_pub {
                            pub_cur[i] += pub_step[i];
                        }
                    }
                }
            }
        } else {
            // Low variables are already fully bound (`cur_low_len == 1`); now bind high variables.
            let half_high = cur_high_len / 2;
            let eq_l_scalar = eq_low.evals()[0];
            let eq_h_ev = eq_high.evals();

            for m in 0..half_high {
                let eq_h0 = eq_h_ev[2 * m];
                let eq_h1 = eq_h_ev[2 * m + 1];
                let mut eq_cur = eq_l_scalar * eq_h0;
                let eq_step = eq_l_scalar * (eq_h1 - eq_h0);

                for (i, (w, &sc)) in w_fp.iter().zip(spec.fp_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            let v0 = ev[2 * m];
                            let v1 = ev[2 * m + 1];
                            fp_cur[i] = v0;
                            fp_step[i] = v1 - v0;
                        }
                        ColScope::Low => {
                            fp_cur[i] = ev[0];
                            fp_step[i] = Fp3::ZERO;
                        }
                    }
                }
                for (i, (w, &sc)) in w_fp3.iter().zip(spec.fp3_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            let v0 = ev[2 * m];
                            let v1 = ev[2 * m + 1];
                            fp3_cur[i] = v0;
                            fp3_step[i] = v1 - v0;
                        }
                        ColScope::Low => {
                            fp3_cur[i] = ev[0];
                            fp3_step[i] = Fp3::ZERO;
                        }
                    }
                }
                for (i, (w, &sc)) in w_pub.iter().zip(pub_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            let v0 = ev[2 * m];
                            let v1 = ev[2 * m + 1];
                            pub_cur[i] = v0;
                            pub_step[i] = v1 - v0;
                        }
                        ColScope::Low => {
                            pub_cur[i] = ev[0];
                            pub_step[i] = Fp3::ZERO;
                        }
                    }
                }

                for y_slot in &mut ys {
                    let comb = eval_batched_constraints(
                        &spec.constraints,
                        &g_pows,
                        &fp_cur,
                        &fp3_cur,
                        &pub_cur,
                    );
                    *y_slot += eq_cur * comb;
                    eq_cur += eq_step;
                    for i in 0..n_fp {
                        fp_cur[i] += fp_step[i];
                    }
                    for i in 0..n_fp3 {
                        fp3_cur[i] += fp3_step[i];
                    }
                    for i in 0..n_pub {
                        pub_cur[i] += pub_step[i];
                    }
                }
            }
        }

        if ys[0] + ys[1] != current_claim {
            return Err(IopError::RoundSumMismatch { round });
        }
        let poly = UnivariatePoly::interpolate_from_consecutive_evals(&ys)?;
        absorb_round_poly(transcript, &poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        current_claim = poly.eval(r);

        if binding_low {
            eq_low.bind_lsb_in_place(r)?;
            for (w, &sc) in w_fp.iter_mut().zip(spec.fp_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            for (w, &sc) in w_fp3.iter_mut().zip(spec.fp3_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            for (w, &sc) in w_pub.iter_mut().zip(pub_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            cur_low_len /= 2;
        } else {
            eq_high.bind_lsb_in_place(r)?;
            for (w, &sc) in w_fp.iter_mut().zip(spec.fp_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            for (w, &sc) in w_fp3.iter_mut().zip(spec.fp3_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            for (w, &sc) in w_pub.iter_mut().zip(pub_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r)?;
                }
            }
            cur_high_len /= 2;
        }
        round_polys.push(poly);
        challenges.push(r);
    }

    let r_low = &challenges[..spec.low_vars];
    let r_high = &challenges[spec.low_vars..];

    let mut fp_evals = Vec::with_capacity(n_fp);
    for w in &w_fp {
        fp_evals.push(w.constant_value()?);
    }

    // Evaluate each Fp3 column's 3 base-field limbs directly at its scoped point so verifier
    // opens base-field MleFps directly and reconstructs e0 + u*e1 + u^2*e2.
    let mut fp3_limb_evals = Vec::with_capacity(n_fp3);
    let mut fp3_reconstructed = Vec::with_capacity(n_fp3);
    for (limbs, &sc) in fp3_cols.iter().zip(spec.fp3_scopes.iter()) {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &challenges,
            ColScope::High => r_high,
            ColScope::Low => r_low,
        };
        let e0 = limbs[0].eval(pt)?;
        let e1 = limbs[1].eval(pt)?;
        let e2 = limbs[2].eval(pt)?;
        fp3_limb_evals.push([e0, e1, e2]);
        fp3_reconstructed.push(combine_fp3_limb_evals([e0, e1, e2]));
    }

    let mut pub_evals = Vec::with_capacity(n_pub);
    for p in &spec.pub_cols {
        pub_evals.push(p.eval(r_low, r_high)?);
    }
    let eq_at_r = eq_eval(&r_eq_low, r_low)? * eq_eval(&r_eq_high, r_high)?;
    let comb = eval_batched_constraints(
        &spec.constraints,
        &g_pows,
        &fp_evals,
        &fp3_reconstructed,
        &pub_evals,
    );
    if eq_at_r * comb != current_claim {
        return Err(IopError::FinalEvalMismatch);
    }

    for &e in &fp_evals {
        transcript.absorb_fp3(b"zc_eval_fp", e);
    }
    for limbs in &fp3_limb_evals {
        for &e in limbs {
            transcript.absorb_fp3(b"zc_eval_fp3_limb", e);
        }
    }

    Ok(ZeroCheckProof {
        sumcheck: SumcheckProof { round_polys },
        fp_evals,
        fp3_limb_evals,
    })
}

/// Verifies a multilinear `ZeroCheck` proof, returning `#[must_use]` oracle opening obligations.
pub fn verify_zerocheck(
    spec: &ZeroCheckSpec,
    proof: &ZeroCheckProof,
    commitments: &ZeroCheckCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<ZeroCheckOracleClaims, IopError> {
    let (num_vars, max_deg) = spec.validate()?;
    if commitments.fp_cols.len() != spec.fp_scopes.len()
        || commitments.fp3_cols.len() != spec.fp3_scopes.len()
        || proof.fp_evals.len() != spec.fp_scopes.len()
        || proof.fp3_limb_evals.len() != spec.fp3_scopes.len()
    {
        return Err(IopError::DimensionMismatch(
            "ZeroCheck proof or commitment column count mismatch".into(),
        ));
    }

    absorb_zerocheck_header(transcript, spec, max_deg, commitments, statement_binding);

    let gamma = transcript.squeeze_fp3(b"zc_gamma");
    let r_eq_low = squeeze_vec(transcript, b"zc_r_eq_low", spec.low_vars);
    let r_eq_high = squeeze_vec(transcript, b"zc_r_eq_high", spec.high_vars);
    let g_pows = gamma_powers(gamma, spec.constraints.len());

    let ver = verify_sumcheck(Fp3::ZERO, num_vars, max_deg, &proof.sumcheck, transcript)?;
    let r_low = ver.challenges[..spec.low_vars].to_vec();
    let r_high = ver.challenges[spec.low_vars..].to_vec();

    let mut pub_evals = Vec::with_capacity(spec.pub_cols.len());
    for p in &spec.pub_cols {
        pub_evals.push(p.eval(&r_low, &r_high)?);
    }
    let fp3_reconstructed: Vec<Fp3> = proof
        .fp3_limb_evals
        .iter()
        .map(|&limbs| combine_fp3_limb_evals(limbs))
        .collect();
    let eq_at_r = eq_eval(&r_eq_low, &r_low)? * eq_eval(&r_eq_high, &r_high)?;
    let comb = eval_batched_constraints(
        &spec.constraints,
        &g_pows,
        &proof.fp_evals,
        &fp3_reconstructed,
        &pub_evals,
    );
    if eq_at_r * comb != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }

    for &e in &proof.fp_evals {
        transcript.absorb_fp3(b"zc_eval_fp", e);
    }
    for limbs in &proof.fp3_limb_evals {
        for &e in limbs {
            transcript.absorb_fp3(b"zc_eval_fp3_limb", e);
        }
    }

    Ok(ZeroCheckOracleClaims {
        r_low,
        r_high,
        fp_evals: proof.fp_evals.clone(),
        fp3_limb_evals: proof.fp3_limb_evals.clone(),
    })
}

/// Verifies a `ZeroCheck` proof directly against witness MLEs, recomputing ALL commitments
/// directly from the supplied witnesses and discharging every returned opening claim.
pub fn verify_zerocheck_against_witnesses(
    spec: &ZeroCheckSpec,
    proof: &ZeroCheckProof,
    fp_cols: &[MleFp],
    fp3_cols: &[[MleFp; 3]],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<ZeroCheckOracleClaims, IopError> {
    if fp_cols.len() != spec.fp_scopes.len() || fp3_cols.len() != spec.fp3_scopes.len() {
        return Err(IopError::DimensionMismatch(
            "ZeroCheck direct witness count mismatch".into(),
        ));
    }
    for (i, (mle, &sc)) in fp_cols.iter().zip(spec.fp_scopes.iter()).enumerate() {
        if mle.num_vars() != spec.expected_vars(sc) {
            return Err(IopError::DimensionMismatch(format!(
                "ZeroCheck direct fp_col[{i}] var mismatch"
            )));
        }
    }
    for (i, (limbs, &sc)) in fp3_cols.iter().zip(spec.fp3_scopes.iter()).enumerate() {
        let exp = spec.expected_vars(sc);
        for mle in limbs {
            if mle.num_vars() != exp {
                return Err(IopError::DimensionMismatch(format!(
                    "ZeroCheck direct fp3_col[{i}] var mismatch"
                )));
            }
        }
    }

    let commitments = ZeroCheckCommitments::from_witnesses(fp_cols, fp3_cols);
    let claims = verify_zerocheck(spec, proof, &commitments, statement_binding, transcript)?;
    let mut full_pt = Vec::with_capacity(spec.low_vars + spec.high_vars);
    full_pt.extend_from_slice(&claims.r_low);
    full_pt.extend_from_slice(&claims.r_high);

    for ((mle, &sc), &claimed) in fp_cols
        .iter()
        .zip(spec.fp_scopes.iter())
        .zip(claims.fp_evals.iter())
    {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &full_pt,
            ColScope::High => &claims.r_high,
            ColScope::Low => &claims.r_low,
        };
        if mle.eval(pt)? != claimed {
            return Err(IopError::FinalEvalMismatch);
        }
    }
    for ((limbs, &sc), claimed_limbs) in fp3_cols
        .iter()
        .zip(spec.fp3_scopes.iter())
        .zip(claims.fp3_limb_evals.iter())
    {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &full_pt,
            ColScope::High => &claims.r_high,
            ColScope::Low => &claims.r_low,
        };
        for l in 0..3 {
            if limbs[l].eval(pt)? != claimed_limbs[l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }
    Ok(claims)
}

// ============================================================================
// LogUp multilinear public-table lookup IOP (Habock 2022)
// ============================================================================

/// Public multilinear lookup table of `2^table_vars` rows and `width >= 1` base-field columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogUpTable {
    /// Human-readable domain tag for table binding.
    pub name: &'static str,
    /// Log2 number of rows (`len == 2^table_vars`).
    pub table_vars: usize,
    /// Number of tuple columns (`>= 1`).
    pub width: usize,
    /// Public table columns (`cols.len() == width`, each of `table_vars` vars).
    pub cols: Vec<MleFp>,
}

impl LogUpTable {
    /// Constructs and validates a `LogUpTable`.
    pub fn new(name: &'static str, cols: Vec<MleFp>) -> Result<Self, IopError> {
        if cols.is_empty() {
            return Err(IopError::EmptyBatch);
        }
        let table_vars = cols[0].num_vars();
        for c in &cols {
            if c.num_vars() != table_vars {
                return Err(IopError::DimensionMismatch(
                    "LogUpTable columns have differing num_vars".into(),
                ));
            }
        }
        Ok(Self {
            name,
            table_vars,
            width: cols.len(),
            cols,
        })
    }

    /// Canonical domain-separated `BLAKE3` digest binding table name, dimensions, and all entries.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-logup-table-v1");
        h.update(&(self.name.len() as u64).to_le_bytes());
        h.update(self.name.as_bytes());
        h.update(&(self.table_vars as u64).to_le_bytes());
        h.update(&(self.width as u64).to_le_bytes());
        for c in &self.cols {
            h.update(&c.digest());
        }
        *h.finalize().as_bytes()
    }
}

/// Public specification of a batched multi-query `LogUp` lookup instance into one `LogUpTable`.
#[derive(Debug, Clone)]
pub struct LogUpSpec {
    /// Low-axis variable count of the query domain.
    pub query_low_vars: usize,
    /// High-axis variable count of the query domain.
    pub query_high_vars: usize,
    /// Public lookup table.
    pub table: LogUpTable,
    /// Per-query public active mask (`None` = constant `1` everywhere).
    pub active_masks: Vec<Option<PubColSpec>>,
}

impl LogUpSpec {
    /// Total query domain variables.
    pub fn query_vars(&self) -> Result<usize, IopError> {
        let n = self
            .query_low_vars
            .checked_add(self.query_high_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if n > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(n));
        }
        Ok(n)
    }

    /// Validates query count, Habock characteristic bound `num_queries * 2^query_vars < p`,
    /// and every `active_mask`'s axis bounds and boolean `{0, 1}` domain in `O(1)` for
    /// structured indicators (avoiding `O(2^q_vars)` verifier allocations).
    pub fn validate(&self) -> Result<usize, IopError> {
        let q_vars = self.query_vars()?;
        if self.active_masks.is_empty() {
            return Err(IopError::EmptyBatch);
        }
        let total_lookups = (self.active_masks.len() as u128)
            .checked_mul(1u128 << q_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total_lookups >= u128::from(GOLDILOCKS_MODULUS) {
            return Err(IopError::InvalidLength(self.active_masks.len()));
        }
        let low_len = 1usize << self.query_low_vars;
        let high_len = 1usize << self.query_high_vars;
        for (idx, mask_opt) in self.active_masks.iter().enumerate() {
            let Some(mask) = mask_opt else {
                continue;
            };
            match mask {
                PubColSpec::One => {}
                PubColSpec::RowRange { lo, hi } => {
                    if *lo > *hi || *hi > high_len {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] RowRange [{lo}, {hi}) out of bounds for {high_len}"
                        )));
                    }
                }
                PubColSpec::ColRange { lo, hi } => {
                    if *lo > *hi || *hi > low_len {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] ColRange [{lo}, {hi}) out of bounds for {low_len}"
                        )));
                    }
                }
                PubColSpec::ActiveRect {
                    row_lo,
                    row_hi,
                    col_lo,
                    col_hi,
                } => {
                    if *row_lo > *row_hi
                        || *row_hi > high_len
                        || *col_lo > *col_hi
                        || *col_hi > low_len
                    {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] ActiveRect out of bounds"
                        )));
                    }
                }
                PubColSpec::CausalTriangle { active_len } => {
                    if self.query_low_vars != self.query_high_vars || *active_len > high_len {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] CausalTriangle out of bounds"
                        )));
                    }
                }
                PubColSpec::ArgmaxBelow { row_offset, y_star } => {
                    let end = row_offset
                        .checked_add(y_star.len())
                        .ok_or(IopError::InvalidLength(usize::MAX))?;
                    if end > high_len || y_star.iter().any(|&y| (y as usize) > low_len) {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] ArgmaxBelow out of bounds"
                        )));
                    }
                }
                PubColSpec::ExplicitTableCol(mle) => {
                    if mle.num_vars() != q_vars {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] ExplicitTableCol vars {} != {q_vars}",
                            mle.num_vars()
                        )));
                    }
                    if mle.evals().iter().any(|&v| v != Fp::ZERO && v != Fp::ONE) {
                        return Err(IopError::DimensionMismatch(format!(
                            "LogUp active_mask[{idx}] ExplicitTableCol must be boolean {{0, 1}}"
                        )));
                    }
                }
            }
        }
        Ok(q_vars)
    }

    /// Canonical `BLAKE3` digest of the complete `LogUpSpec` (query axis split, table digest,
    /// and every per-query `active_mask` with all parameters) for `E16`.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-logup-spec-v1");
        h.update(&(self.query_low_vars as u64).to_le_bytes());
        h.update(&(self.query_high_vars as u64).to_le_bytes());
        h.update(&self.table.digest());
        h.update(&(self.active_masks.len() as u64).to_le_bytes());
        for mask in &self.active_masks {
            match mask {
                Some(m) => {
                    h.update(&[1u8]);
                    m.update_hasher(&mut h);
                }
                None => {
                    h.update(&[0u8]);
                }
            }
        }
        *h.finalize().as_bytes()
    }
}

/// Pre-challenge commitments for `LogUp`: query columns AND multiplicity column `m`.
///
/// BOTH `query_cols` AND `multiplicity` MUST be absorbed strictly BEFORE squeezing `(gamma, alpha)`
/// (absorbing `multiplicity` after `alpha` would allow solving a 3x3 `Fp` linear system for any
/// forged lookup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogUpPreCommitments {
    /// Per-query column commitments (`query_cols.len() == num_queries`, each `width` digests).
    pub query_cols: Vec<Vec<[u8; 32]>>,
    /// Commitment/digest of the table multiplicity MLE `m` (`table_vars` vars).
    pub multiplicity: [u8; 32],
}

/// Post-`alpha` helper commitments for `LogUp` fractional helper columns `h_q` and `h_t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogUpHelperCommitments {
    /// Per-query `h_q` limb commitments (`num_queries` entries, each `[c0, c1, c2]`).
    pub h_q_limbs: Vec<[[u8; 32]; 3]>,
    /// Table `h_t` limb commitments `[c0, c1, c2]`.
    pub h_t_limbs: [[u8; 32]; 3],
}

/// Prover witness columns produced during `prove_logup` (`m`, `h_q`, `h_t`).
#[derive(Debug, Clone)]
pub struct LogUpWitness {
    /// Table multiplicity MLE `m` (`table_vars` vars).
    pub multiplicity: MleFp,
    /// Per-query fractional helper limbs `h_q` (`query_vars` vars, 3 `Fp` limbs each).
    pub h_q_limbs: Vec<[MleFp; 3]>,
    /// Table fractional helper limbs `h_t` (`table_vars` vars, 3 `Fp` limbs).
    pub h_t_limbs: [MleFp; 3],
}

impl LogUpWitness {
    /// Computes canonical `BLAKE3` helper commitments `[h_q_limbs, h_t_limbs]`.
    #[must_use]
    pub fn helper_commitments(&self) -> LogUpHelperCommitments {
        LogUpHelperCommitments {
            h_q_limbs: self
                .h_q_limbs
                .iter()
                .map(|l| [l[0].digest(), l[1].digest(), l[2].digest()])
                .collect(),
            h_t_limbs: [
                self.h_t_limbs[0].digest(),
                self.h_t_limbs[1].digest(),
                self.h_t_limbs[2].digest(),
            ],
        }
    }
}

/// Non-interactive `LogUp` lookup proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogUpProof {
    /// Post-`alpha` commitments to `h_q` and `h_t` limbs (bound to PCS in M4).
    pub helper_commitments: LogUpHelperCommitments,
    /// Query-side degree-3 ZeroCheck proving `h_q[l] * (alpha - q_pack[l]) - I[l] == 0`.
    pub query_zc: ZeroCheckProof,
    /// Table-side degree-3 ZeroCheck proving `h_t * (alpha - t_pack) - m == 0`.
    pub table_zc: ZeroCheckProof,
    /// Claimed evaluations of each `h_q[l]`'s 3 limbs at `(1/2, ..., 1/2)` (query domain).
    pub h_q_half_limbs: Vec<[Fp3; 3]>,
    /// Claimed evaluations of `h_t`'s 3 limbs at `(1/2, ..., 1/2)` (table domain).
    pub h_t_half_limbs: [Fp3; 3],
}

/// Reduced oracle opening obligations returned by `verify_logup`.
#[must_use = "caller MUST discharge every LogUp oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogUpOracleClaims {
    /// Query-side ZeroCheck opening obligations (for all `Q` columns and `h_q` limbs at `r_q`).
    pub query_zc_claims: ZeroCheckOracleClaims,
    /// Table-side ZeroCheck opening obligations (for `m` and `h_t` limbs at `r_t`).
    pub table_zc_claims: ZeroCheckOracleClaims,
    /// Query-side half point `[INV_TWO; query_vars]` and claimed `h_q` limb evals.
    pub half_q_point: Vec<Fp3>,
    /// Claimed `h_q[l]` limb evals at `half_q_point`.
    pub h_q_half_limbs: Vec<[Fp3; 3]>,
    /// Table-side half point `[INV_TWO; table_vars]` and claimed `h_t` limb evals.
    pub half_t_point: Vec<Fp3>,
    /// Claimed `h_t` limb evals at `half_t_point`.
    pub h_t_half_limbs: [Fp3; 3],
}

fn build_logup_query_zc_spec(
    spec: &LogUpSpec,
    gamma: Fp3,
    alpha: Fp3,
) -> Result<ZeroCheckSpec, IopError> {
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    let g_pows = gamma_powers(gamma, w);
    let fp_scopes = vec![ColScope::Full; n_q * w];
    let fp3_scopes = vec![ColScope::Full; n_q];

    let mut pub_cols = Vec::new();
    let mut constraints = Vec::with_capacity(n_q);
    for (l, mask_opt) in spec.active_masks.iter().enumerate() {
        let mut denom = PolyExpr::const_fp3(alpha);
        for (j, &gp) in g_pows.iter().enumerate() {
            let q_var = PolyExpr::fp(l * w + j).scale_fp3(gp);
            denom = denom.sub(&q_var);
        }
        let lhs = PolyExpr::fp3(l).mul(&denom);
        let rhs = match mask_opt {
            Some(pub_spec) => {
                let p_idx = pub_cols.len();
                pub_cols.push(pub_spec.clone());
                PolyExpr::pub_col(p_idx)
            }
            None => PolyExpr::const_fp(Fp::ONE),
        };
        constraints.push(lhs.sub(&rhs));
    }

    Ok(ZeroCheckSpec {
        low_vars: spec.query_low_vars,
        high_vars: spec.query_high_vars,
        fp_scopes,
        fp3_scopes,
        pub_cols,
        constraints,
    })
}

fn build_logup_table_zc_spec(
    spec: &LogUpSpec,
    gamma: Fp3,
    alpha: Fp3,
) -> Result<ZeroCheckSpec, IopError> {
    let w = spec.table.width;
    let g_pows = gamma_powers(gamma, w);
    let pub_cols: Vec<PubColSpec> = spec
        .table
        .cols
        .iter()
        .cloned()
        .map(PubColSpec::ExplicitTableCol)
        .collect();
    let mut denom = PolyExpr::const_fp3(alpha);
    for (j, &gp) in g_pows.iter().enumerate() {
        denom = denom.sub(&PolyExpr::pub_col(j).scale_fp3(gp));
    }
    // h_t * (alpha - sum_j gamma^j * T_j) - m == 0
    let constraint = PolyExpr::fp3(0).mul(&denom).sub(&PolyExpr::fp(0));
    Ok(ZeroCheckSpec {
        low_vars: spec.table.table_vars,
        high_vars: 0,
        fp_scopes: vec![ColScope::Full],
        fp3_scopes: vec![ColScope::Full],
        pub_cols,
        constraints: vec![constraint],
    })
}

/// Computes the exact multiplicity MLE `m` for `queries` into `spec.table`, returning an error
/// if ANY active query row does not match any entry of `spec.table`.
pub fn compute_logup_multiplicities(
    spec: &LogUpSpec,
    queries: &[Vec<MleFp>],
) -> Result<MleFp, IopError> {
    let q_vars = spec.validate()?;
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    if queries.len() != n_q {
        return Err(IopError::DimensionMismatch(
            "LogUp query group count mismatch".into(),
        ));
    }
    for (l, grp) in queries.iter().enumerate() {
        if grp.len() != w {
            return Err(IopError::DimensionMismatch(format!(
                "LogUp query group {l} width mismatch"
            )));
        }
        for col in grp {
            if col.num_vars() != q_vars {
                return Err(IopError::DimensionMismatch(format!(
                    "LogUp query group {l} num_vars mismatch"
                )));
            }
        }
    }

    let t_len = 1usize << spec.table.table_vars;
    let q_len = 1usize << q_vars;

    // Fast path for width == 1 table with values in 0..t_len (like BYTE_TABLE 0..256), else HashMap.
    let mut row_map = std::collections::HashMap::<Vec<u64>, usize>::with_capacity(t_len);
    let mut key = vec![0u64; w];
    for y in 0..t_len {
        for j in 0..w {
            key[j] = spec.table.cols[j].evals()[y].as_canonical_u64();
        }
        row_map.entry(key.clone()).or_insert(y);
    }

    let mut mult = vec![0u64; t_len];
    let low_len = 1usize << spec.query_low_vars;
    let high_len = 1usize << spec.query_high_vars;
    for (l, grp) in queries.iter().enumerate() {
        let mask = &spec.active_masks[l];
        for r in 0..high_len {
            for c in 0..low_len {
                let idx = (r << spec.query_low_vars) | c;
                if let Some(ms) = mask
                    && ms.eval_bool(r, c, spec.query_low_vars).is_zero()
                {
                    continue;
                }
                for j in 0..w {
                    key[j] = grp[j].evals()[idx].as_canonical_u64();
                }
                let &row_idx = row_map.get(&key).ok_or_else(|| {
                    IopError::DimensionMismatch(format!(
                        "LogUp query {l} at idx {idx} not found in table '{}': {key:?}",
                        spec.table.name
                    ))
                })?;
                mult[row_idx] += 1;
            }
        }
    }
    let _ = q_len;
    let mult_fp: Vec<Fp> = mult
        .into_iter()
        .map(Fp::from_canonical_u64)
        .collect::<Result<Vec<_>, _>>()?;
    MleFp::new(mult_fp)
}

fn absorb_logup_pre_header(
    transcript: &mut impl Transcript,
    spec: &LogUpSpec,
    q_vars: usize,
    pre: &LogUpPreCommitments,
    statement_binding: &[u8],
) {
    transcript.absorb_bytes(b"lu_domain", b"multilinear-logup-v1");
    transcript.absorb_bytes(b"lu_spec_digest", &spec.digest());
    transcript.absorb_u64(b"lu_q_vars", q_vars as u64);
    transcript.absorb_u64(b"lu_t_vars", spec.table.table_vars as u64);
    transcript.absorb_u64(b"lu_width", spec.table.width as u64);
    transcript.absorb_u64(b"lu_n_queries", spec.active_masks.len() as u64);
    transcript.absorb_bytes(b"lu_table_digest", &spec.table.digest());
    transcript.absorb_bytes(b"lu_binding", statement_binding);
    for grp in &pre.query_cols {
        for c in grp {
            transcript.absorb_bytes(b"lu_com_q", c);
        }
    }
    // CRITICAL: multiplicity commitment MUST be absorbed BEFORE squeezing (gamma, alpha)!
    transcript.absorb_bytes(b"lu_com_m", &pre.multiplicity);
}

fn absorb_logup_helper_commitments(
    transcript: &mut impl Transcript,
    helpers: &LogUpHelperCommitments,
) {
    for limbs in &helpers.h_q_limbs {
        for c in limbs {
            transcript.absorb_bytes(b"lu_com_hq_limb", c);
        }
    }
    for c in &helpers.h_t_limbs {
        transcript.absorb_bytes(b"lu_com_ht_limb", c);
    }
}

/// Proves a batched multi-query `LogUp` membership relation into `spec.table`.
///
/// Requires `multiplicity` to be precomputed and committed in `pre.multiplicity` BEFORE calling
/// so `pre` is absorbed strictly before `(gamma, alpha)` are squeezed.
pub fn prove_logup(
    spec: &LogUpSpec,
    queries: &[Vec<MleFp>],
    multiplicity: MleFp,
    pre: &LogUpPreCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(LogUpProof, LogUpWitness), IopError> {
    let q_vars = spec.validate()?;
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    if queries.len() != n_q || pre.query_cols.len() != n_q {
        return Err(IopError::DimensionMismatch(
            "LogUp query group count mismatch".into(),
        ));
    }
    if multiplicity.num_vars() != spec.table.table_vars {
        return Err(IopError::DimensionMismatch(
            "LogUp multiplicity num_vars mismatch".into(),
        ));
    }
    for (l, grp) in queries.iter().enumerate() {
        if grp.len() != w || pre.query_cols[l].len() != w {
            return Err(IopError::DimensionMismatch(
                "LogUp query width mismatch".into(),
            ));
        }
        for col in grp {
            if col.num_vars() != q_vars {
                return Err(IopError::DimensionMismatch(
                    "LogUp query column num_vars mismatch".into(),
                ));
            }
        }
    }

    absorb_logup_pre_header(transcript, spec, q_vars, pre, statement_binding);

    let gamma = transcript.squeeze_fp3(b"lu_gamma");
    let alpha = transcript.squeeze_fp3(b"lu_alpha");
    let g_pows = gamma_powers(gamma, w);

    let q_len = 1usize << q_vars;
    let low_len = 1usize << spec.query_low_vars;
    let high_len = 1usize << spec.query_high_vars;
    let mut h_q_limbs = Vec::with_capacity(n_q);
    for (l, grp) in queries.iter().enumerate() {
        let mask = &spec.active_masks[l];
        let mut evals = Vec::with_capacity(q_len);
        for r in 0..high_len {
            for c in 0..low_len {
                let idx = (r << spec.query_low_vars) | c;
                let active = match mask {
                    Some(ms) => ms.eval_bool(r, c, spec.query_low_vars),
                    None => Fp::ONE,
                };
                if active.is_zero() {
                    evals.push(Fp3::ZERO);
                } else {
                    let mut pack = Fp3::ZERO;
                    for (j, &gp) in g_pows.iter().enumerate() {
                        pack += gp.mul_base(grp[j].evals()[idx]);
                    }
                    let denom = alpha - pack;
                    let inv = denom.inv().ok_or(IopError::Field(FieldError::DivisionByZero))?;
                    evals.push(inv.mul_base(active));
                }
            }
        }
        let mle = MleFp3::new(evals)?;
        h_q_limbs.push(split_mle_fp3_to_limbs(&mle)?);
    }

    let t_len = 1usize << spec.table.table_vars;
    let mut h_t_evals = Vec::with_capacity(t_len);
    for y in 0..t_len {
        let m_y = multiplicity.evals()[y];
        if m_y.is_zero() {
            h_t_evals.push(Fp3::ZERO);
        } else {
            let mut pack = Fp3::ZERO;
            for (j, &gp) in g_pows.iter().enumerate() {
                pack += gp.mul_base(spec.table.cols[j].evals()[y]);
            }
            let denom = alpha - pack;
            let inv = denom.inv().ok_or(IopError::Field(FieldError::DivisionByZero))?;
            h_t_evals.push(inv.mul_base(m_y));
        }
    }
    let h_t_mle = MleFp3::new(h_t_evals)?;
    let h_t_limbs = split_mle_fp3_to_limbs(&h_t_mle)?;

    let witness = LogUpWitness {
        multiplicity,
        h_q_limbs,
        h_t_limbs,
    };
    let helper_commitments = witness.helper_commitments();
    absorb_logup_helper_commitments(transcript, &helper_commitments);

    // 1) Query ZeroCheck (degree 3)
    let q_zc_spec = build_logup_query_zc_spec(spec, gamma, alpha)?;
    let flat_q_cols: Vec<MleFp> = queries.iter().flat_map(|g| g.iter().cloned()).collect();
    let flat_q_coms: Vec<[u8; 32]> = pre
        .query_cols
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();
    let q_zc_com = ZeroCheckCommitments {
        fp_cols: flat_q_coms,
        fp3_cols: helper_commitments.h_q_limbs.clone(),
    };
    let query_zc = prove_zerocheck(
        &q_zc_spec,
        &flat_q_cols,
        &witness.h_q_limbs,
        &q_zc_com,
        b"logup-q-zc",
        transcript,
    )?;

    // 2) Table ZeroCheck (degree 3)
    let t_zc_spec = build_logup_table_zc_spec(spec, gamma, alpha)?;
    let t_zc_com = ZeroCheckCommitments {
        fp_cols: vec![pre.multiplicity],
        fp3_cols: vec![helper_commitments.h_t_limbs],
    };
    let table_zc = prove_zerocheck(
        &t_zc_spec,
        std::slice::from_ref(&witness.multiplicity),
        std::slice::from_ref(&witness.h_t_limbs),
        &t_zc_com,
        b"logup-t-zc",
        transcript,
    )?;

    // 3) Zero-round sum equality via evaluation at (1/2, ..., 1/2):
    //    2^q_vars * sum_l h_q[l]~(1/2,...,1/2) == 2^t_vars * h_t~(1/2,...,1/2).
    let half_q = vec![Fp3::from_base(Fp::INV_TWO); q_vars];
    let half_t = vec![Fp3::from_base(Fp::INV_TWO); spec.table.table_vars];
    let mut h_q_half_limbs = Vec::with_capacity(n_q);
    let mut sum_q_half = Fp3::ZERO;
    for limbs in &witness.h_q_limbs {
        let e = [
            limbs[0].eval(&half_q)?,
            limbs[1].eval(&half_q)?,
            limbs[2].eval(&half_q)?,
        ];
        sum_q_half += combine_fp3_limb_evals(e);
        h_q_half_limbs.push(e);
    }
    let h_t_half_limbs = [
        witness.h_t_limbs[0].eval(&half_t)?,
        witness.h_t_limbs[1].eval(&half_t)?,
        witness.h_t_limbs[2].eval(&half_t)?,
    ];
    let sum_t_half = combine_fp3_limb_evals(h_t_half_limbs);
    let scale_q = Fp::from_u64_reduce(1u64 << q_vars);
    let scale_t = Fp::from_u64_reduce(1u64 << spec.table.table_vars);
    if sum_q_half.mul_base(scale_q) != sum_t_half.mul_base(scale_t) {
        return Err(IopError::FinalEvalMismatch);
    }
    for limbs in &h_q_half_limbs {
        for &e in limbs {
            transcript.absorb_fp3(b"lu_hq_half", e);
        }
    }
    for &e in &h_t_half_limbs {
        transcript.absorb_fp3(b"lu_ht_half", e);
    }

    Ok((
        LogUpProof {
            helper_commitments,
            query_zc,
            table_zc,
            h_q_half_limbs,
            h_t_half_limbs,
        },
        witness,
    ))
}

/// Verifies a batched `LogUp` proof, returning `#[must_use]` oracle opening obligations.
pub fn verify_logup(
    spec: &LogUpSpec,
    proof: &LogUpProof,
    pre: &LogUpPreCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<LogUpOracleClaims, IopError> {
    let q_vars = spec.validate()?;
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    if pre.query_cols.len() != n_q
        || proof.helper_commitments.h_q_limbs.len() != n_q
        || proof.h_q_half_limbs.len() != n_q
    {
        return Err(IopError::DimensionMismatch(
            "LogUp proof or commitment count mismatch".into(),
        ));
    }
    for grp in &pre.query_cols {
        if grp.len() != w {
            return Err(IopError::DimensionMismatch(
                "LogUp pre-commitment width mismatch".into(),
            ));
        }
    }

    absorb_logup_pre_header(transcript, spec, q_vars, pre, statement_binding);

    let gamma = transcript.squeeze_fp3(b"lu_gamma");
    let alpha = transcript.squeeze_fp3(b"lu_alpha");

    absorb_logup_helper_commitments(transcript, &proof.helper_commitments);

    let q_zc_spec = build_logup_query_zc_spec(spec, gamma, alpha)?;
    let flat_q_coms: Vec<[u8; 32]> = pre
        .query_cols
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();
    let q_zc_com = ZeroCheckCommitments {
        fp_cols: flat_q_coms,
        fp3_cols: proof.helper_commitments.h_q_limbs.clone(),
    };
    let query_zc_claims = verify_zerocheck(
        &q_zc_spec,
        &proof.query_zc,
        &q_zc_com,
        b"logup-q-zc",
        transcript,
    )?;

    let t_zc_spec = build_logup_table_zc_spec(spec, gamma, alpha)?;
    let t_zc_com = ZeroCheckCommitments {
        fp_cols: vec![pre.multiplicity],
        fp3_cols: vec![proof.helper_commitments.h_t_limbs],
    };
    let table_zc_claims = verify_zerocheck(
        &t_zc_spec,
        &proof.table_zc,
        &t_zc_com,
        b"logup-t-zc",
        transcript,
    )?;

    let mut sum_q_half = Fp3::ZERO;
    for &limbs in &proof.h_q_half_limbs {
        sum_q_half += combine_fp3_limb_evals(limbs);
    }
    let sum_t_half = combine_fp3_limb_evals(proof.h_t_half_limbs);
    let scale_q = Fp::from_u64_reduce(1u64 << q_vars);
    let scale_t = Fp::from_u64_reduce(1u64 << spec.table.table_vars);
    if sum_q_half.mul_base(scale_q) != sum_t_half.mul_base(scale_t) {
        return Err(IopError::FinalEvalMismatch);
    }
    for limbs in &proof.h_q_half_limbs {
        for &e in limbs {
            transcript.absorb_fp3(b"lu_hq_half", e);
        }
    }
    for &e in &proof.h_t_half_limbs {
        transcript.absorb_fp3(b"lu_ht_half", e);
    }

    Ok(LogUpOracleClaims {
        query_zc_claims,
        table_zc_claims,
        half_q_point: vec![Fp3::from_base(Fp::INV_TWO); q_vars],
        h_q_half_limbs: proof.h_q_half_limbs.clone(),
        half_t_point: vec![Fp3::from_base(Fp::INV_TWO); spec.table.table_vars],
        h_t_half_limbs: proof.h_t_half_limbs,
    })
}

/// Verifies a `LogUp` proof directly against query MLEs and `LogUpWitness`, recomputing ALL
/// commitments (including helper commitments!) and discharging every opening claim.
pub fn verify_logup_against_oracles(
    spec: &LogUpSpec,
    proof: &LogUpProof,
    queries: &[Vec<MleFp>],
    witness: &LogUpWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<LogUpOracleClaims, IopError> {
    let q_vars = spec.validate()?;
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    if queries.len() != n_q || witness.h_q_limbs.len() != n_q {
        return Err(IopError::DimensionMismatch(
            "LogUp direct oracle count mismatch".into(),
        ));
    }
    if witness.multiplicity.num_vars() != spec.table.table_vars {
        return Err(IopError::DimensionMismatch(
            "LogUp direct multiplicity num_vars mismatch".into(),
        ));
    }
    for grp in queries {
        if grp.len() != w {
            return Err(IopError::DimensionMismatch(
                "LogUp direct query width mismatch".into(),
            ));
        }
        for col in grp {
            if col.num_vars() != q_vars {
                return Err(IopError::DimensionMismatch(
                    "LogUp direct query num_vars mismatch".into(),
                ));
            }
        }
    }
    for limbs in &witness.h_q_limbs {
        for m in limbs {
            if m.num_vars() != q_vars {
                return Err(IopError::DimensionMismatch(
                    "LogUp direct h_q limb num_vars mismatch".into(),
                ));
            }
        }
    }
    for m in &witness.h_t_limbs {
        if m.num_vars() != spec.table.table_vars {
            return Err(IopError::DimensionMismatch(
                "LogUp direct h_t limb num_vars mismatch".into(),
            ));
        }
    }

    // Recompute helper commitments directly from witness and verify exact binding with proof.
    if witness.helper_commitments() != proof.helper_commitments {
        return Err(IopError::FinalEvalMismatch);
    }

    let pre = LogUpPreCommitments {
        query_cols: queries
            .iter()
            .map(|g| g.iter().map(MleFp::digest).collect())
            .collect(),
        multiplicity: witness.multiplicity.digest(),
    };
    let claims = verify_logup(spec, proof, &pre, statement_binding, transcript)?;

    // Discharge query ZeroCheck openings.
    let mut r_q = Vec::with_capacity(q_vars);
    r_q.extend_from_slice(&claims.query_zc_claims.r_low);
    r_q.extend_from_slice(&claims.query_zc_claims.r_high);
    let mut flat_idx = 0usize;
    for grp in queries {
        for col in grp {
            if col.eval(&r_q)? != claims.query_zc_claims.fp_evals[flat_idx] {
                return Err(IopError::FinalEvalMismatch);
            }
            flat_idx += 1;
        }
    }
    for (limbs, claimed) in witness
        .h_q_limbs
        .iter()
        .zip(claims.query_zc_claims.fp3_limb_evals.iter())
    {
        for l in 0..3 {
            if limbs[l].eval(&r_q)? != claimed[l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }

    // Discharge table ZeroCheck openings.
    let r_t = &claims.table_zc_claims.r_low;
    if witness.multiplicity.eval(r_t)? != claims.table_zc_claims.fp_evals[0] {
        return Err(IopError::FinalEvalMismatch);
    }
    for l in 0..3 {
        if witness.h_t_limbs[l].eval(r_t)? != claims.table_zc_claims.fp3_limb_evals[0][l] {
            return Err(IopError::FinalEvalMismatch);
        }
    }

    // Discharge (1/2, ..., 1/2) sum-equality openings.
    for (limbs, claimed) in witness.h_q_limbs.iter().zip(claims.h_q_half_limbs.iter()) {
        for l in 0..3 {
            if limbs[l].eval(&claims.half_q_point)? != claimed[l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }
    for l in 0..3 {
        if witness.h_t_limbs[l].eval(&claims.half_t_point)? != claims.h_t_half_limbs[l] {
            return Err(IopError::FinalEvalMismatch);
        }
    }

    Ok(claims)
}

// ============================================================================
// Standard public lookup tables (`BYTE_TABLE`, `MSB_TABLE`, `ALIGN_DELTA_TABLE`)
// ============================================================================

/// 256-entry public byte table (`0..256`, `table_vars = 8`, `width = 1`).
#[must_use]
pub fn byte_table() -> LogUpTable {
    let vals: Vec<Fp> = (0u64..256).map(Fp::from_u64_reduce).collect();
    LogUpTable::new("byte_u8", vec![MleFp::new(vals).unwrap()]).unwrap()
}

/// 64-entry public MSB table (`0..=60`, rows `61..64` duplicate row `0`, `width = 6`):
/// `(msb, pow2_msb, hi_msb, pow2_shift, half, pow2_left)`.
#[must_use]
pub fn msb_table() -> LogUpTable {
    let mut c_msb = Vec::with_capacity(64);
    let mut c_pow2 = Vec::with_capacity(64);
    let mut c_hi = Vec::with_capacity(64);
    let mut c_shift = Vec::with_capacity(64);
    let mut c_half = Vec::with_capacity(64);
    let mut c_left = Vec::with_capacity(64);
    for raw in 0u64..64 {
        let m = if raw <= 60 { raw } else { 0 };
        c_msb.push(Fp::from_u64_reduce(m));
        c_pow2.push(Fp::from_u64_reduce(1u64 << m));
        if m >= 8 {
            c_hi.push(Fp::ONE);
            c_shift.push(Fp::from_u64_reduce(1u64 << (m - 7)));
            c_half.push(Fp::from_u64_reduce(1u64 << (m - 8)));
            c_left.push(Fp::ZERO);
        } else {
            c_hi.push(Fp::ZERO);
            c_shift.push(Fp::ZERO);
            c_half.push(Fp::ZERO);
            c_left.push(Fp::from_u64_reduce(1u64 << (7 - m)));
        }
    }
    LogUpTable::new(
        "round_rne_msb_0_60",
        vec![
            MleFp::new(c_msb).unwrap(),
            MleFp::new(c_pow2).unwrap(),
            MleFp::new(c_hi).unwrap(),
            MleFp::new(c_shift).unwrap(),
            MleFp::new(c_half).unwrap(),
            MleFp::new(c_left).unwrap(),
        ],
    )
    .unwrap()
}

/// 256-entry public `BFP24` alignment delta table (`0..=254`, row `255` duplicates row `0`,
/// `width = 5`): `(delta, br_lshift, br_rshift, pow2_lshift, pow2_rshift)`.
#[must_use]
pub fn align_delta_table() -> LogUpTable {
    let mut c_delta = Vec::with_capacity(256);
    let mut c_l = Vec::with_capacity(256);
    let mut c_r = Vec::with_capacity(256);
    let mut c_pl = Vec::with_capacity(256);
    let mut c_pr = Vec::with_capacity(256);
    for raw in 0u64..256 {
        let d = if raw <= 254 { raw } else { 0 };
        c_delta.push(Fp::from_u64_reduce(d));
        if d <= 16 {
            c_l.push(Fp::ONE);
            c_r.push(Fp::ZERO);
            c_pl.push(Fp::from_u64_reduce(1u64 << (16 - d)));
            c_pr.push(Fp::ZERO);
        } else if d <= 23 {
            c_l.push(Fp::ZERO);
            c_r.push(Fp::ONE);
            c_pl.push(Fp::ZERO);
            c_pr.push(Fp::from_u64_reduce(1u64 << (d - 16)));
        } else {
            c_l.push(Fp::ZERO);
            c_r.push(Fp::ZERO);
            c_pl.push(Fp::ZERO);
            c_pr.push(Fp::ZERO);
        }
    }
    LogUpTable::new(
        "align_delta_0_254",
        vec![
            MleFp::new(c_delta).unwrap(),
            MleFp::new(c_l).unwrap(),
            MleFp::new(c_r).unwrap(),
            MleFp::new(c_pl).unwrap(),
            MleFp::new(c_pr).unwrap(),
        ],
    )
    .unwrap()
}

// ============================================================================
// Composable Circuit Builder (`CircuitSpec` + `CircuitWitness` + `DualDomain`)
// ============================================================================

/// Identifier of a registered public `LogUpTable` inside a `CircuitSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableId(pub usize);

/// Identifier of a base-field witness column inside a `CircuitSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColId(pub usize);

/// Identifier of a public indicator column inside a `CircuitSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PubId(pub usize);

/// Lookup query recorded inside a `CircuitSpec`.
#[derive(Debug, Clone)]
pub struct LookupQuery {
    /// Target table ID in `CircuitSpec::tables`.
    pub table: TableId,
    /// Query columns (`Full` scope `ColId`s, length == `table.width`).
    pub cols: Vec<ColId>,
    /// Optional public active indicator (`None` = constant `1` everywhere).
    pub active_mask: Option<PubColSpec>,
}

/// Deterministic, witness-free circuit specification combining ONE `ZeroCheck` and one batched
/// `LogUp` per distinct public lookup table over a `(low_vars, high_vars)` hypercube.
///
/// Both prover and verifier call the EXACT same builder function on the public gadget spec so
/// constraints can never drift between prover and verifier.
#[derive(Debug, Clone)]
pub struct CircuitSpec {
    /// Low-axis (column) variable count.
    pub low_vars: usize,
    /// High-axis (row) variable count.
    pub high_vars: usize,
    /// Scope of each allocated `ColId`.
    pub col_scopes: Vec<ColScope>,
    /// Registered public indicator columns (`PubId`).
    pub pub_cols: Vec<PubColSpec>,
    /// Polynomial constraints enforced by `ZeroCheck`.
    pub constraints: Vec<PolyExpr>,
    /// Distinct public lookup tables (`TableId`).
    pub tables: Vec<LogUpTable>,
    /// Lookup queries grouped by `TableId`.
    pub lookups: Vec<LookupQuery>,
}

impl CircuitSpec {
    /// Creates an empty `CircuitSpec` for a `(low_vars, high_vars)` domain.
    pub fn new(low_vars: usize, high_vars: usize) -> Result<Self, IopError> {
        let total = low_vars
            .checked_add(high_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total));
        }
        Ok(Self {
            low_vars,
            high_vars,
            col_scopes: Vec::new(),
            pub_cols: Vec::new(),
            constraints: Vec::new(),
            tables: Vec::new(),
            lookups: Vec::new(),
        })
    }

    /// Allocates a new witness column with the given scope.
    pub fn alloc_col(&mut self, scope: ColScope) -> ColId {
        let id = ColId(self.col_scopes.len());
        self.col_scopes.push(scope);
        id
    }

    /// Allocates a `Full`-scope witness column.
    pub fn alloc_full(&mut self) -> ColId {
        self.alloc_col(ColScope::Full)
    }

    /// Allocates a `High`-scope (row-only) witness column.
    pub fn alloc_high(&mut self) -> ColId {
        self.alloc_col(ColScope::High)
    }

    /// Allocates a `Low`-scope (col-only) witness column.
    pub fn alloc_low(&mut self) -> ColId {
        self.alloc_col(ColScope::Low)
    }

    /// Registers a public column and returns its `PubId`.
    pub fn add_pub(&mut self, spec: PubColSpec) -> PubId {
        let id = PubId(self.pub_cols.len());
        self.pub_cols.push(spec);
        id
    }

    /// Registers a public lookup table (deduplicating by `name`) and returns its `TableId`.
    pub fn register_table(&mut self, table: LogUpTable) -> TableId {
        if let Some(pos) = self.tables.iter().position(|t| t.name == table.name) {
            return TableId(pos);
        }
        let id = TableId(self.tables.len());
        self.tables.push(table);
        id
    }

    /// Convenience helper returning the `TableId` of the shared 256-entry `BYTE_TABLE`.
    pub fn byte_table_id(&mut self) -> TableId {
        self.register_table(byte_table())
    }

    /// Convenience helper returning the `TableId` of the shared 64-entry `MSB_TABLE`.
    pub fn msb_table_id(&mut self) -> TableId {
        self.register_table(msb_table())
    }

    /// Convenience helper returning the `TableId` of the shared 256-entry `ALIGN_DELTA_TABLE`.
    pub fn align_delta_table_id(&mut self) -> TableId {
        self.register_table(align_delta_table())
    }

    /// Appends a polynomial constraint `expr == 0` to `ZeroCheck`.
    pub fn add_constraint(&mut self, expr: PolyExpr) {
        self.constraints.push(expr);
    }

    /// Adds a boolean constraint `x * (x - 1) == 0`.
    pub fn add_bool(&mut self, col: ColId) {
        let x = PolyExpr::fp(col.0);
        self.add_constraint(x.mul(&x.sub(&PolyExpr::const_fp(Fp::ONE))));
    }

    /// Adds a `LogUp` lookup query over `Full`-scope columns.
    pub fn add_lookup(
        &mut self,
        table: TableId,
        cols: Vec<ColId>,
        active_mask: Option<PubColSpec>,
    ) -> Result<(), IopError> {
        let t = self
            .tables
            .get(table.0)
            .ok_or_else(|| IopError::DimensionMismatch("invalid TableId".into()))?;
        if cols.len() != t.width {
            return Err(IopError::DimensionMismatch(format!(
                "lookup width {} != table '{}' width {}",
                cols.len(),
                t.name,
                t.width
            )));
        }
        for &c in &cols {
            if self.col_scopes.get(c.0) != Some(&ColScope::Full) {
                return Err(IopError::DimensionMismatch(
                    "LogUp lookup columns must have ColScope::Full".into(),
                ));
            }
        }
        self.lookups.push(LookupQuery {
            table,
            cols,
            active_mask,
        });
        Ok(())
    }

    /// Builds the `ZeroCheckSpec` for this circuit.
    #[must_use]
    pub fn zerocheck_spec(&self) -> ZeroCheckSpec {
        ZeroCheckSpec {
            low_vars: self.low_vars,
            high_vars: self.high_vars,
            fp_scopes: self.col_scopes.clone(),
            fp3_scopes: Vec::new(),
            pub_cols: self.pub_cols.clone(),
            constraints: self.constraints.clone(),
        }
    }

    /// Groups all registered lookups by `TableId`, returning `(table_id, LogUpSpec, query_col_ids)`
    /// for every table with at least 1 lookup query.
    #[must_use]
    pub fn logup_groups(&self) -> Vec<(TableId, LogUpSpec, Vec<Vec<ColId>>)> {
        let mut groups = Vec::new();
        for (tid, table) in self.tables.iter().enumerate() {
            let mut active_masks = Vec::new();
            let mut q_cols = Vec::new();
            for q in &self.lookups {
                if q.table.0 == tid {
                    active_masks.push(q.active_mask.clone());
                    q_cols.push(q.cols.clone());
                }
            }
            if !q_cols.is_empty() {
                groups.push((
                    TableId(tid),
                    LogUpSpec {
                        query_low_vars: self.low_vars,
                        query_high_vars: self.high_vars,
                        table: table.clone(),
                        active_masks,
                    },
                    q_cols,
                ));
            }
        }
        groups
    }

    /// Expected variable count for `scope`.
    #[must_use]
    pub const fn expected_vars(&self, scope: ColScope) -> usize {
        match scope {
            ColScope::Full => self.low_vars + self.high_vars,
            ColScope::High => self.high_vars,
            ColScope::Low => self.low_vars,
        }
    }

    /// Canonical `BLAKE3` digest of the complete `CircuitSpec` (ZeroCheck constraints, public
    /// columns, lookup tables, and lookup queries) for `E16`.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-circ-spec-v1");
        h.update(&self.zerocheck_spec().digest());
        h.update(&(self.tables.len() as u64).to_le_bytes());
        for t in &self.tables {
            h.update(&t.digest());
        }
        h.update(&(self.lookups.len() as u64).to_le_bytes());
        for q in &self.lookups {
            h.update(&(q.table.0 as u64).to_le_bytes());
            h.update(&(q.cols.len() as u64).to_le_bytes());
            for c in &q.cols {
                h.update(&(c.0 as u64).to_le_bytes());
            }
            match &q.active_mask {
                Some(m) => {
                    h.update(&[1u8]);
                    m.update_hasher(&mut h);
                }
                None => {
                    h.update(&[0u8]);
                }
            }
        }
        *h.finalize().as_bytes()
    }
}

/// Mutable witness buffer aligned 1-to-1 with a `CircuitSpec`'s `ColId`s.
#[derive(Debug, Clone)]
pub struct WitnessBuilder {
    low_vars: usize,
    high_vars: usize,
    cols: Vec<Vec<Fp>>,
}

impl WitnessBuilder {
    /// Allocates empty zero-filled witness vectors matching `spec.col_scopes`.
    #[must_use]
    pub fn for_circuit(spec: &CircuitSpec) -> Self {
        let cols = spec
            .col_scopes
            .iter()
            .map(|&sc| vec![Fp::ZERO; 1usize << spec.expected_vars(sc)])
            .collect();
        Self {
            low_vars: spec.low_vars,
            high_vars: spec.high_vars,
            cols,
        }
    }

    /// Writes `val` at `idx` in column `col`.
    #[inline]
    pub fn set(&mut self, col: ColId, idx: usize, val: Fp) {
        self.cols[col.0][idx] = val;
    }

    /// Reads `val` at `idx` in column `col`.
    #[inline]
    #[must_use]
    pub fn get(&self, col: ColId, idx: usize) -> Fp {
        self.cols[col.0][idx]
    }

    /// Replaces an entire column buffer (verifying exact length).
    pub fn set_col(&mut self, col: ColId, data: Vec<Fp>) -> Result<(), IopError> {
        if data.len() != self.cols[col.0].len() {
            return Err(IopError::DimensionMismatch(format!(
                "WitnessBuilder::set_col length {} != {}",
                data.len(),
                self.cols[col.0].len()
            )));
        }
        self.cols[col.0] = data;
        Ok(())
    }

    /// Number of rows in `Full` scope (`2^(low_vars + high_vars)`).
    #[inline]
    #[must_use]
    pub const fn full_len(&self) -> usize {
        1usize << (self.low_vars + self.high_vars)
    }

    /// Freezes all columns into `Vec<MleFp>`.
    pub fn finish(self) -> Result<Vec<MleFp>, IopError> {
        self.cols.into_iter().map(MleFp::new).collect()
    }
}

/// Proof for one `CircuitSpec` domain (ZeroCheck + all grouped `LogUp`s).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitProof {
    /// Pre-challenge `LogUp` multiplicity commitments (absorbed before any challenge is squeezed).
    pub logup_mult_commitments: Vec<[u8; 32]>,
    /// Main `ZeroCheck` proof.
    pub zerocheck: ZeroCheckProof,
    /// Per-table batched `LogUp` proofs.
    pub logups: Vec<LogUpProof>,
}

/// Prover auxiliary witnesses produced alongside `CircuitProof` (`LogUp` multiplicities and `h_q`/`h_t`).
#[derive(Debug, Clone)]
pub struct CircuitAuxWitness {
    /// Per-table `LogUpWitness` (`m`, `h_q_limbs`, `h_t_limbs`).
    pub logups: Vec<LogUpWitness>,
}

/// Reduced oracle opening obligations returned by `verify_circuit`.
#[must_use = "caller MUST discharge every Circuit oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitOracleClaims {
    /// Opening obligations from `ZeroCheck`.
    pub zerocheck: ZeroCheckOracleClaims,
    /// Opening obligations from each grouped `LogUp`.
    pub logups: Vec<LogUpOracleClaims>,
}

/// Proves a `CircuitSpec` against witness MLEs `cols`, absorbing ALL witness commitments AND
/// ALL `LogUp` multiplicity commitments strictly before squeezing any challenge.
pub fn prove_circuit(
    spec: &CircuitSpec,
    cols: &[MleFp],
    col_commitments: &[[u8; 32]],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(CircuitProof, CircuitAuxWitness), IopError> {
    if cols.len() != spec.col_scopes.len() || col_commitments.len() != spec.col_scopes.len() {
        return Err(IopError::DimensionMismatch(
            "prove_circuit column/commitment count mismatch".into(),
        ));
    }
    let groups = spec.logup_groups();

    // Compute and commit ALL LogUp multiplicities BEFORE absorbing/squeezing anything!
    let mut mult_mles = Vec::with_capacity(groups.len());
    let mut logup_mult_commitments = Vec::with_capacity(groups.len());
    for (_, lu_spec, q_ids) in &groups {
        let q_mles: Vec<Vec<MleFp>> = q_ids
            .iter()
            .map(|ids| ids.iter().map(|c| cols[c.0].clone()).collect())
            .collect();
        let m = compute_logup_multiplicities(lu_spec, &q_mles)?;
        logup_mult_commitments.push(m.digest());
        mult_mles.push((q_mles, m));
    }

    transcript.absorb_bytes(b"circ_domain", b"circuit-iop-v1");
    transcript.absorb_bytes(b"circ_spec_digest", &spec.digest());
    transcript.absorb_u64(b"circ_low_vars", spec.low_vars as u64);
    transcript.absorb_u64(b"circ_high_vars", spec.high_vars as u64);
    transcript.absorb_u64(b"circ_n_cols", cols.len() as u64);
    transcript.absorb_u64(b"circ_n_logups", groups.len() as u64);
    transcript.absorb_bytes(b"circ_binding", statement_binding);
    for c in col_commitments {
        transcript.absorb_bytes(b"circ_com_col", c);
    }
    for mc in &logup_mult_commitments {
        transcript.absorb_bytes(b"circ_com_mult", mc);
    }

    let zc_spec = spec.zerocheck_spec();
    let zc_com = ZeroCheckCommitments {
        fp_cols: col_commitments.to_vec(),
        fp3_cols: Vec::new(),
    };
    let zerocheck = prove_zerocheck(&zc_spec, cols, &[], &zc_com, b"circ-zc", transcript)?;

    let mut logup_proofs = Vec::with_capacity(groups.len());
    let mut logup_witnesses = Vec::with_capacity(groups.len());
    for (((_, lu_spec, q_ids), (q_mles, m)), &m_com) in groups
        .iter()
        .zip(mult_mles)
        .zip(logup_mult_commitments.iter())
    {
        let pre = LogUpPreCommitments {
            query_cols: q_ids
                .iter()
                .map(|ids| ids.iter().map(|c| col_commitments[c.0]).collect())
                .collect(),
            multiplicity: m_com,
        };
        let (lp, lw) = prove_logup(
            lu_spec,
            &q_mles,
            m,
            &pre,
            lu_spec.table.name.as_bytes(),
            transcript,
        )?;
        logup_proofs.push(lp);
        logup_witnesses.push(lw);
    }

    Ok((
        CircuitProof {
            logup_mult_commitments,
            zerocheck,
            logups: logup_proofs,
        },
        CircuitAuxWitness {
            logups: logup_witnesses,
        },
    ))
}

/// Verifies a `CircuitProof` given trusted column commitments `col_commitments`, returning
/// `#[must_use]` opening obligations for every `ZeroCheck` and `LogUp` oracle.
pub fn verify_circuit(
    spec: &CircuitSpec,
    proof: &CircuitProof,
    col_commitments: &[[u8; 32]],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    if col_commitments.len() != spec.col_scopes.len() {
        return Err(IopError::DimensionMismatch(
            "verify_circuit commitment count mismatch".into(),
        ));
    }
    let groups = spec.logup_groups();
    if proof.logup_mult_commitments.len() != groups.len() || proof.logups.len() != groups.len() {
        return Err(IopError::DimensionMismatch(
            "verify_circuit LogUp group count mismatch".into(),
        ));
    }

    transcript.absorb_bytes(b"circ_domain", b"circuit-iop-v1");
    transcript.absorb_bytes(b"circ_spec_digest", &spec.digest());
    transcript.absorb_u64(b"circ_low_vars", spec.low_vars as u64);
    transcript.absorb_u64(b"circ_high_vars", spec.high_vars as u64);
    transcript.absorb_u64(b"circ_n_cols", col_commitments.len() as u64);
    transcript.absorb_u64(b"circ_n_logups", groups.len() as u64);
    transcript.absorb_bytes(b"circ_binding", statement_binding);
    for c in col_commitments {
        transcript.absorb_bytes(b"circ_com_col", c);
    }
    for mc in &proof.logup_mult_commitments {
        transcript.absorb_bytes(b"circ_com_mult", mc);
    }

    let zc_spec = spec.zerocheck_spec();
    let zc_com = ZeroCheckCommitments {
        fp_cols: col_commitments.to_vec(),
        fp3_cols: Vec::new(),
    };
    let zerocheck = verify_zerocheck(&zc_spec, &proof.zerocheck, &zc_com, b"circ-zc", transcript)?;

    let mut logups = Vec::with_capacity(groups.len());
    for (((_, lu_spec, q_ids), lp), &m_com) in groups
        .iter()
        .zip(proof.logups.iter())
        .zip(proof.logup_mult_commitments.iter())
    {
        let pre = LogUpPreCommitments {
            query_cols: q_ids
                .iter()
                .map(|ids| ids.iter().map(|c| col_commitments[c.0]).collect())
                .collect(),
            multiplicity: m_com,
        };
        let lc = verify_logup(
            lu_spec,
            lp,
            &pre,
            lu_spec.table.name.as_bytes(),
            transcript,
        )?;
        logups.push(lc);
    }

    Ok(CircuitOracleClaims { zerocheck, logups })
}

/// Verifies a `CircuitProof` directly against witness columns and `CircuitAuxWitness`,
/// recomputing ALL commitments from the MLEs and discharging every opening claim.
pub fn verify_circuit_against_witnesses(
    spec: &CircuitSpec,
    proof: &CircuitProof,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    if cols.len() != spec.col_scopes.len() {
        return Err(IopError::DimensionMismatch(
            "verify_circuit_against_witnesses column count mismatch".into(),
        ));
    }
    for (i, (mle, &sc)) in cols.iter().zip(spec.col_scopes.iter()).enumerate() {
        if mle.num_vars() != spec.expected_vars(sc) {
            return Err(IopError::DimensionMismatch(format!(
                "verify_circuit col[{i}] num_vars mismatch"
            )));
        }
    }
    let groups = spec.logup_groups();
    if aux.logups.len() != groups.len()
        || proof.logup_mult_commitments.len() != groups.len()
        || proof.logups.len() != groups.len()
    {
        return Err(IopError::DimensionMismatch(
            "verify_circuit_against_witnesses LogUp count mismatch".into(),
        ));
    }
    for (lw, (&m_com, lp)) in aux
        .logups
        .iter()
        .zip(proof.logup_mult_commitments.iter().zip(proof.logups.iter()))
    {
        if lw.multiplicity.digest() != m_com || lw.helper_commitments() != lp.helper_commitments {
            return Err(IopError::FinalEvalMismatch);
        }
    }

    let col_commitments: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
    let claims = verify_circuit(spec, proof, &col_commitments, statement_binding, transcript)?;

    // Discharge ZeroCheck openings.
    let mut full_pt = Vec::with_capacity(spec.low_vars + spec.high_vars);
    full_pt.extend_from_slice(&claims.zerocheck.r_low);
    full_pt.extend_from_slice(&claims.zerocheck.r_high);
    for ((mle, &sc), &claimed) in cols
        .iter()
        .zip(spec.col_scopes.iter())
        .zip(claims.zerocheck.fp_evals.iter())
    {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &full_pt,
            ColScope::High => &claims.zerocheck.r_high,
            ColScope::Low => &claims.zerocheck.r_low,
        };
        if mle.eval(pt)? != claimed {
            return Err(IopError::FinalEvalMismatch);
        }
    }

    // Discharge LogUp openings.
    for (((_, lu_spec, q_ids), lw), lc) in groups
        .iter()
        .zip(aux.logups.iter())
        .zip(claims.logups.iter())
    {
        let mut r_q = Vec::with_capacity(lu_spec.query_low_vars + lu_spec.query_high_vars);
        r_q.extend_from_slice(&lc.query_zc_claims.r_low);
        r_q.extend_from_slice(&lc.query_zc_claims.r_high);
        let mut flat_idx = 0usize;
        for ids in q_ids {
            for &c in ids {
                if cols[c.0].eval(&r_q)? != lc.query_zc_claims.fp_evals[flat_idx] {
                    return Err(IopError::FinalEvalMismatch);
                }
                flat_idx += 1;
            }
        }
        for (limbs, claimed) in lw
            .h_q_limbs
            .iter()
            .zip(lc.query_zc_claims.fp3_limb_evals.iter())
        {
            for l in 0..3 {
                if limbs[l].eval(&r_q)? != claimed[l] {
                    return Err(IopError::FinalEvalMismatch);
                }
            }
        }
        let r_t = &lc.table_zc_claims.r_low;
        if lw.multiplicity.eval(r_t)? != lc.table_zc_claims.fp_evals[0] {
            return Err(IopError::FinalEvalMismatch);
        }
        for l in 0..3 {
            if lw.h_t_limbs[l].eval(r_t)? != lc.table_zc_claims.fp3_limb_evals[0][l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
        for (limbs, claimed) in lw.h_q_limbs.iter().zip(lc.h_q_half_limbs.iter()) {
            for l in 0..3 {
                if limbs[l].eval(&lc.half_q_point)? != claimed[l] {
                    return Err(IopError::FinalEvalMismatch);
                }
            }
        }
        for l in 0..3 {
            if lw.h_t_limbs[l].eval(&lc.half_t_point)? != lc.h_t_half_limbs[l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }

    Ok(claims)
}

// ============================================================================
// Dual-domain (1D row + optional 1D col + 2D cell + RowSumCheck) protocol
// ============================================================================

/// Single row-sum identity `sum_{col} cell_col[row, col] == sum_k c_k * row_col_k[row] + sum_p d_p * row_pub_p[row]`.
#[derive(Debug, Clone)]
pub struct RowSumIdentity {
    /// `Full`-scope column index inside `cell_circuit`.
    pub cell_col: ColId,
    /// Linear terms `(row_col_id, coeff)` referencing `Full`-scope columns of `row_circuit`.
    pub rhs_row_cols: Vec<(ColId, Fp)>,
    /// Linear public terms `(PubColSpec, coeff)` evaluated directly at `r_row` (`ColRange` on `row_vars`).
    pub rhs_row_pubs: Vec<(PubColSpec, Fp)>,
}

/// Wiring record linking a `High` or `Low` column in `cell_circuit` to a `Full` column in
/// `row_circuit` or `col_circuit` so both domains share ONE single commitment and ONE MLE!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossDomainWire {
    /// Column ID inside `cell_circuit` (must have `ColScope::High` or `ColScope::Low`).
    pub cell_col: ColId,
    /// Source `Full`-scope column ID inside `row_circuit` (for `High`) or `col_circuit` (for `Low`).
    pub source_col: ColId,
}

/// Complete specification of a coupled 1D+2D circuit (used by `row_alignment`, `layernorm`,
/// `causal_softmax`, and `argmax`).
#[derive(Debug, Clone)]
pub struct DualDomainSpec {
    /// Row-level 1D circuit (`low_vars = row_vars, high_vars = 0`).
    pub row_circuit: CircuitSpec,
    /// Optional column-level 1D circuit (`low_vars = col_vars, high_vars = 0`, e.g., `gamma`/`beta`).
    pub col_circuit: Option<CircuitSpec>,
    /// Cell-level 2D circuit (`low_vars = col_vars, high_vars = row_vars`).
    pub cell_circuit: CircuitSpec,
    /// Bindings from `cell_circuit`'s `High` columns to `row_circuit`'s `Full` columns.
    pub high_wires: Vec<CrossDomainWire>,
    /// Bindings from `cell_circuit`'s `Low` columns to `col_circuit`'s `Full` columns.
    pub low_wires: Vec<CrossDomainWire>,
    /// Row-sum identities `RowSum(cell_col) == rhs(row)` checked at a single shared `r_row`.
    pub row_sums: Vec<RowSumIdentity>,
}

impl DualDomainSpec {
    /// Validates cross-domain wiring and variable counts.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.row_circuit.high_vars != 0 || self.row_circuit.low_vars != self.cell_circuit.high_vars {
            return Err(IopError::DimensionMismatch(
                "DualDomainSpec row_circuit vars mismatch".into(),
            ));
        }
        if let Some(cc) = &self.col_circuit
            && (cc.high_vars != 0 || cc.low_vars != self.cell_circuit.low_vars)
        {
            return Err(IopError::DimensionMismatch(
                "DualDomainSpec col_circuit vars mismatch".into(),
            ));
        }
        let mut high_wired = vec![false; self.cell_circuit.col_scopes.len()];
        for w in &self.high_wires {
            if self.cell_circuit.col_scopes.get(w.cell_col.0) != Some(&ColScope::High)
                || self.row_circuit.col_scopes.get(w.source_col.0) != Some(&ColScope::Full)
            {
                return Err(IopError::DimensionMismatch(
                    "invalid high_wire in DualDomainSpec".into(),
                ));
            }
            if high_wired[w.cell_col.0] {
                return Err(IopError::DimensionMismatch(
                    "duplicate high_wire target in DualDomainSpec".into(),
                ));
            }
            high_wired[w.cell_col.0] = true;
        }
        let mut low_wired = vec![false; self.cell_circuit.col_scopes.len()];
        for w in &self.low_wires {
            let Some(cc) = &self.col_circuit else {
                return Err(IopError::DimensionMismatch(
                    "low_wire present without col_circuit".into(),
                ));
            };
            if self.cell_circuit.col_scopes.get(w.cell_col.0) != Some(&ColScope::Low)
                || cc.col_scopes.get(w.source_col.0) != Some(&ColScope::Full)
            {
                return Err(IopError::DimensionMismatch(
                    "invalid low_wire in DualDomainSpec".into(),
                ));
            }
            if low_wired[w.cell_col.0] {
                return Err(IopError::DimensionMismatch(
                    "duplicate low_wire target in DualDomainSpec".into(),
                ));
            }
            low_wired[w.cell_col.0] = true;
        }
        // Every High/Low column in cell_circuit MUST be wired to row_circuit/col_circuit
        // so no free unwired column can exist.
        for (idx, &sc) in self.cell_circuit.col_scopes.iter().enumerate() {
            if sc == ColScope::High && !high_wired[idx] {
                return Err(IopError::DimensionMismatch(format!(
                    "unwired High column {idx} in DualDomainSpec"
                )));
            }
            if sc == ColScope::Low && !low_wired[idx] {
                return Err(IopError::DimensionMismatch(format!(
                    "unwired Low column {idx} in DualDomainSpec"
                )));
            }
        }
        for rs in &self.row_sums {
            if self.cell_circuit.col_scopes.get(rs.cell_col.0) != Some(&ColScope::Full) {
                return Err(IopError::DimensionMismatch(
                    "RowSumIdentity cell_col must be Full".into(),
                ));
            }
            for &(rc, _) in &rs.rhs_row_cols {
                if self.row_circuit.col_scopes.get(rc.0) != Some(&ColScope::Full) {
                    return Err(IopError::DimensionMismatch(
                        "RowSumIdentity rhs_row_col must be Full in row_circuit".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Canonical `BLAKE3` digest of the complete `DualDomainSpec` (all 3 circuits, cross-domain
    /// wires, and all `RowSumIdentity` coefficients and public terms) for `E16`.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-dd-spec-v1");
        h.update(&self.row_circuit.digest());
        match &self.col_circuit {
            Some(c) => {
                h.update(&[1u8]);
                h.update(&c.digest());
            }
            None => {
                h.update(&[0u8]);
            }
        }
        h.update(&self.cell_circuit.digest());
        h.update(&(self.high_wires.len() as u64).to_le_bytes());
        for w in &self.high_wires {
            h.update(&(w.cell_col.0 as u64).to_le_bytes());
            h.update(&(w.source_col.0 as u64).to_le_bytes());
        }
        h.update(&(self.low_wires.len() as u64).to_le_bytes());
        for w in &self.low_wires {
            h.update(&(w.cell_col.0 as u64).to_le_bytes());
            h.update(&(w.source_col.0 as u64).to_le_bytes());
        }
        h.update(&(self.row_sums.len() as u64).to_le_bytes());
        for rs in &self.row_sums {
            h.update(&(rs.cell_col.0 as u64).to_le_bytes());
            h.update(&(rs.rhs_row_cols.len() as u64).to_le_bytes());
            for &(rc, coeff) in &rs.rhs_row_cols {
                h.update(&(rc.0 as u64).to_le_bytes());
                h.update(&coeff.to_le_bytes());
            }
            h.update(&(rs.rhs_row_pubs.len() as u64).to_le_bytes());
            for (p, coeff) in &rs.rhs_row_pubs {
                p.update_hasher(&mut h);
                h.update(&coeff.to_le_bytes());
            }
        }
        *h.finalize().as_bytes()
    }

    fn resolve_cell_commitments(
        &self,
        row_coms: &[[u8; 32]],
        col_coms: Option<&[[u8; 32]]>,
        cell_own_coms: &[[u8; 32]],
    ) -> Result<Vec<[u8; 32]>, IopError> {
        if row_coms.len() != self.row_circuit.col_scopes.len()
            || cell_own_coms.len() != self.cell_circuit.col_scopes.len()
        {
            return Err(IopError::DimensionMismatch(
                "DualDomain row/cell commitment length mismatch".into(),
            ));
        }
        match (&self.col_circuit, col_coms) {
            (Some(cs), Some(cc)) if cc.len() == cs.col_scopes.len() => {}
            (None, None) => {}
            _ => {
                return Err(IopError::DimensionMismatch(
                    "DualDomain col commitment presence/length mismatch".into(),
                ));
            }
        }
        let mut out = cell_own_coms.to_vec();
        for w in &self.high_wires {
            if out[w.cell_col.0] != row_coms[w.source_col.0] {
                return Err(IopError::FinalEvalMismatch);
            }
            out[w.cell_col.0] = row_coms[w.source_col.0];
        }
        if let Some(cc) = col_coms {
            for w in &self.low_wires {
                if out[w.cell_col.0] != cc[w.source_col.0] {
                    return Err(IopError::FinalEvalMismatch);
                }
                out[w.cell_col.0] = cc[w.source_col.0];
            }
        }
        Ok(out)
    }
}

/// Typed commitments for a `DualDomainSpec` (one commitment array per domain).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualDomainCommitments {
    /// Commitments to `row_circuit` columns.
    pub row_cols: Vec<[u8; 32]>,
    /// Optional commitments to `col_circuit` columns.
    pub col_cols: Option<Vec<[u8; 32]>>,
    /// Commitments to `cell_circuit` columns (wired `High`/`Low` entries must match `row_cols`/`col_cols`).
    pub cell_cols: Vec<[u8; 32]>,
}

/// Non-interactive proof for a `DualDomainSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualDomainProof {
    /// 1D row circuit proof.
    pub row_proof: CircuitProof,
    /// Optional 1D col circuit proof.
    pub col_proof: Option<CircuitProof>,
    /// 2D cell circuit proof.
    pub cell_proof: CircuitProof,
    /// For each `RowSumIdentity`, claimed `cell_col~(r_row_sum, half_col)`.
    pub row_sum_cell_half_evals: Vec<Fp3>,
    /// For each `RowSumIdentity`, claimed `row_col~(r_row_sum)` for every term in `rhs_row_cols`.
    pub row_sum_rhs_evals: Vec<Vec<Fp3>>,
}

/// Prover auxiliary witnesses for a `DualDomainProof`.
#[derive(Debug, Clone)]
pub struct DualDomainAuxWitness {
    /// Row-domain auxiliary LogUp witnesses.
    pub row_aux: CircuitAuxWitness,
    /// Optional col-domain auxiliary LogUp witnesses.
    pub col_aux: Option<CircuitAuxWitness>,
    /// Cell-domain auxiliary LogUp witnesses.
    pub cell_aux: CircuitAuxWitness,
}

/// Reduced oracle opening obligations returned by `verify_dual_domain`.
#[must_use = "caller MUST discharge every DualDomain oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualDomainOracleClaims {
    /// Row-domain opening obligations.
    pub row_claims: CircuitOracleClaims,
    /// Optional col-domain opening obligations.
    pub col_claims: Option<CircuitOracleClaims>,
    /// Cell-domain opening obligations.
    pub cell_claims: CircuitOracleClaims,
    /// Shared random row point for all `RowSumIdentity` checks (empty if `row_sums.is_empty()`).
    pub r_row_sum: Vec<Fp3>,
    /// Half-col point `[INV_TWO; col_vars]`.
    pub half_col: Vec<Fp3>,
    /// Claimed `cell_col~(r_row_sum, half_col)` per row-sum identity.
    pub row_sum_cell_half_evals: Vec<Fp3>,
    /// Claimed `row_col~(r_row_sum)` per term per row-sum identity.
    pub row_sum_rhs_evals: Vec<Vec<Fp3>>,
}

/// Proves a `DualDomainSpec`, absorbing ALL commitments across all domains before squeezing.
pub fn prove_dual_domain(
    spec: &DualDomainSpec,
    row_cols: &[MleFp],
    col_cols: Option<&[MleFp]>,
    cell_cols: &[MleFp],
    commitments: &DualDomainCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(DualDomainProof, DualDomainAuxWitness), IopError> {
    spec.validate()?;
    validate_circuit_cols_shape(&spec.row_circuit, row_cols)?;
    match (&spec.col_circuit, col_cols) {
        (Some(cs), Some(cc)) => validate_circuit_cols_shape(cs, cc)?,
        (None, None) => {}
        _ => {
            return Err(IopError::DimensionMismatch(
                "prove_dual_domain col_cols presence mismatch".into(),
            ));
        }
    }
    validate_circuit_cols_shape(&spec.cell_circuit, cell_cols)?;
    let resolved_cell_coms = spec.resolve_cell_commitments(
        &commitments.row_cols,
        commitments.col_cols.as_deref(),
        &commitments.cell_cols,
    )?;
    // Verify wired MLEs are bit-identical across domains.
    for w in &spec.high_wires {
        if cell_cols[w.cell_col.0] != row_cols[w.source_col.0] {
            return Err(IopError::FinalEvalMismatch);
        }
    }
    if let Some(cc) = col_cols {
        for w in &spec.low_wires {
            if cell_cols[w.cell_col.0] != cc[w.source_col.0] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }

    transcript.absorb_bytes(b"dd_domain", b"dual-domain-iop-v1");
    transcript.absorb_bytes(b"dd_spec_digest", &spec.digest());
    transcript.absorb_u64(b"dd_row_vars", spec.row_circuit.low_vars as u64);
    transcript.absorb_u64(b"dd_col_vars", spec.cell_circuit.low_vars as u64);
    transcript.absorb_u64(b"dd_n_row_sums", spec.row_sums.len() as u64);
    transcript.absorb_bytes(b"dd_binding", statement_binding);
    for c in &commitments.row_cols {
        transcript.absorb_bytes(b"dd_com_row", c);
    }
    if let Some(cc) = &commitments.col_cols {
        for c in cc {
            transcript.absorb_bytes(b"dd_com_col", c);
        }
    }
    for c in &resolved_cell_coms {
        transcript.absorb_bytes(b"dd_com_cell", c);
    }

    let (row_proof, row_aux) = prove_circuit(
        &spec.row_circuit,
        row_cols,
        &commitments.row_cols,
        b"dd-row",
        transcript,
    )?;

    let (col_proof, col_aux) = match (&spec.col_circuit, col_cols, &commitments.col_cols) {
        (Some(cspec), Some(ccols), Some(ccoms)) => {
            let (p, a) = prove_circuit(cspec, ccols, ccoms, b"dd-col", transcript)?;
            (Some(p), Some(a))
        }
        (None, None, None) => (None, None),
        _ => {
            return Err(IopError::DimensionMismatch(
                "DualDomain col_circuit presence mismatch".into(),
            ));
        }
    };

    let (cell_proof, cell_aux) = prove_circuit(
        &spec.cell_circuit,
        cell_cols,
        &resolved_cell_coms,
        b"dd-cell",
        transcript,
    )?;

    let mut row_sum_cell_half_evals = Vec::with_capacity(spec.row_sums.len());
    let mut row_sum_rhs_evals = Vec::with_capacity(spec.row_sums.len());
    if !spec.row_sums.is_empty() {
        let row_vars = spec.cell_circuit.high_vars;
        let col_vars = spec.cell_circuit.low_vars;
        let r_row_sum = squeeze_vec(transcript, b"dd_r_row_sum", row_vars);
        let half_col = vec![Fp3::from_base(Fp::INV_TWO); col_vars];
        let mut cell_pt = Vec::with_capacity(col_vars + row_vars);
        cell_pt.extend_from_slice(&half_col);
        cell_pt.extend_from_slice(&r_row_sum);
        let col_scale = Fp::from_u64_reduce(1u64 << col_vars);

        for rs in &spec.row_sums {
            let cell_half = cell_cols[rs.cell_col.0].eval(&cell_pt)?;
            let mut rhs_evals = Vec::with_capacity(rs.rhs_row_cols.len());
            let mut rhs_total = Fp3::ZERO;
            for &(rc, coeff) in &rs.rhs_row_cols {
                let ev = row_cols[rc.0].eval(&r_row_sum)?;
                rhs_total += ev.mul_base(coeff);
                rhs_evals.push(ev);
            }
            for (pub_spec, coeff) in &rs.rhs_row_pubs {
                let pev = pub_spec.eval(&r_row_sum, &[])?;
                rhs_total += pev.mul_base(*coeff);
            }
            if cell_half.mul_base(col_scale) != rhs_total {
                return Err(IopError::FinalEvalMismatch);
            }
            transcript.absorb_fp3(b"dd_rs_cell", cell_half);
            for &ev in &rhs_evals {
                transcript.absorb_fp3(b"dd_rs_rhs", ev);
            }
            row_sum_cell_half_evals.push(cell_half);
            row_sum_rhs_evals.push(rhs_evals);
        }
    }

    Ok((
        DualDomainProof {
            row_proof,
            col_proof,
            cell_proof,
            row_sum_cell_half_evals,
            row_sum_rhs_evals,
        },
        DualDomainAuxWitness {
            row_aux,
            col_aux,
            cell_aux,
        },
    ))
}

/// Verifies a `DualDomainProof` given trusted domain commitments, enforcing cross-domain
/// commitment equality on every wire and returning `#[must_use]` opening obligations.
pub fn verify_dual_domain(
    spec: &DualDomainSpec,
    proof: &DualDomainProof,
    commitments: &DualDomainCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<DualDomainOracleClaims, IopError> {
    spec.validate()?;
    let resolved_cell_coms = spec.resolve_cell_commitments(
        &commitments.row_cols,
        commitments.col_cols.as_deref(),
        &commitments.cell_cols,
    )?;

    transcript.absorb_bytes(b"dd_domain", b"dual-domain-iop-v1");
    transcript.absorb_bytes(b"dd_spec_digest", &spec.digest());
    transcript.absorb_u64(b"dd_row_vars", spec.row_circuit.low_vars as u64);
    transcript.absorb_u64(b"dd_col_vars", spec.cell_circuit.low_vars as u64);
    transcript.absorb_u64(b"dd_n_row_sums", spec.row_sums.len() as u64);
    transcript.absorb_bytes(b"dd_binding", statement_binding);
    for c in &commitments.row_cols {
        transcript.absorb_bytes(b"dd_com_row", c);
    }
    if let Some(cc) = &commitments.col_cols {
        for c in cc {
            transcript.absorb_bytes(b"dd_com_col", c);
        }
    }
    for c in &resolved_cell_coms {
        transcript.absorb_bytes(b"dd_com_cell", c);
    }

    let row_claims = verify_circuit(
        &spec.row_circuit,
        &proof.row_proof,
        &commitments.row_cols,
        b"dd-row",
        transcript,
    )?;
    let col_claims = match (&spec.col_circuit, &proof.col_proof, &commitments.col_cols) {
        (Some(cspec), Some(cp), Some(ccoms)) => {
            Some(verify_circuit(cspec, cp, ccoms, b"dd-col", transcript)?)
        }
        (None, None, None) => None,
        _ => {
            return Err(IopError::DimensionMismatch(
                "DualDomain verify col_circuit presence mismatch".into(),
            ));
        }
    };
    let cell_claims = verify_circuit(
        &spec.cell_circuit,
        &proof.cell_proof,
        &resolved_cell_coms,
        b"dd-cell",
        transcript,
    )?;

    let col_vars = spec.cell_circuit.low_vars;
    let half_col = vec![Fp3::from_base(Fp::INV_TWO); col_vars];
    // Validate row-sum proof lengths unconditionally (including when spec.row_sums is empty,
    // preventing malleable non-empty trailing vectors in gadgets like argmax).
    if proof.row_sum_cell_half_evals.len() != spec.row_sums.len()
        || proof.row_sum_rhs_evals.len() != spec.row_sums.len()
    {
        return Err(IopError::DimensionMismatch(
            "DualDomain row_sum proof length mismatch".into(),
        ));
    }
    let mut r_row_sum = Vec::new();
    if !spec.row_sums.is_empty() {
        r_row_sum = squeeze_vec(transcript, b"dd_r_row_sum", spec.cell_circuit.high_vars);
        let col_scale = Fp::from_u64_reduce(1u64 << col_vars);
        for (idx, rs) in spec.row_sums.iter().enumerate() {
            let cell_half = proof.row_sum_cell_half_evals[idx];
            let rhs_evals = &proof.row_sum_rhs_evals[idx];
            if rhs_evals.len() != rs.rhs_row_cols.len() {
                return Err(IopError::DimensionMismatch(
                    "DualDomain row_sum rhs_evals length mismatch".into(),
                ));
            }
            let mut rhs_total = Fp3::ZERO;
            for (&ev, &(_, coeff)) in rhs_evals.iter().zip(rs.rhs_row_cols.iter()) {
                rhs_total += ev.mul_base(coeff);
            }
            for (pub_spec, coeff) in &rs.rhs_row_pubs {
                let pev = pub_spec.eval(&r_row_sum, &[])?;
                rhs_total += pev.mul_base(*coeff);
            }
            if cell_half.mul_base(col_scale) != rhs_total {
                return Err(IopError::FinalEvalMismatch);
            }
            transcript.absorb_fp3(b"dd_rs_cell", cell_half);
            for &ev in rhs_evals {
                transcript.absorb_fp3(b"dd_rs_rhs", ev);
            }
        }
    }

    Ok(DualDomainOracleClaims {
        row_claims,
        col_claims,
        cell_claims,
        r_row_sum,
        half_col,
        row_sum_cell_half_evals: proof.row_sum_cell_half_evals.clone(),
        row_sum_rhs_evals: proof.row_sum_rhs_evals.clone(),
    })
}

/// Borrowed bundle of witness MLEs and auxiliary `LogUp` witnesses for a `DualDomainSpec`.
#[derive(Debug, Clone, Copy)]
pub struct DualDomainWitnessRef<'a> {
    /// Row-domain witness columns.
    pub row_cols: &'a [MleFp],
    /// Optional col-domain witness columns.
    pub col_cols: Option<&'a [MleFp]>,
    /// Cell-domain witness columns.
    pub cell_cols: &'a [MleFp],
    /// Auxiliary `LogUp` witnesses across all domains.
    pub aux: &'a DualDomainAuxWitness,
}

/// Verifies a `DualDomainProof` directly against witness MLEs across all domains, recomputing
/// every commitment and discharging every opening claim.
pub fn verify_dual_domain_against_witnesses(
    spec: &DualDomainSpec,
    proof: &DualDomainProof,
    witnesses: DualDomainWitnessRef<'_>,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<DualDomainOracleClaims, IopError> {
    spec.validate()?;
    let row_cols = witnesses.row_cols;
    let col_cols = witnesses.col_cols;
    let cell_cols = witnesses.cell_cols;
    let aux = witnesses.aux;
    validate_circuit_cols_shape(&spec.row_circuit, row_cols)?;
    match (&spec.col_circuit, col_cols) {
        (Some(cs), Some(cc)) => validate_circuit_cols_shape(cs, cc)?,
        (None, None) => {}
        _ => {
            return Err(IopError::DimensionMismatch(
                "DualDomain witness col_cols presence mismatch".into(),
            ));
        }
    }
    validate_circuit_cols_shape(&spec.cell_circuit, cell_cols)?;
    let commitments = DualDomainCommitments {
        row_cols: row_cols.iter().map(MleFp::digest).collect(),
        col_cols: col_cols.map(|cc| cc.iter().map(MleFp::digest).collect()),
        cell_cols: cell_cols.iter().map(MleFp::digest).collect(),
    };
    // Verify auxiliary LogUp witnesses match proof commitments directly (exhaustive match
    // on col_circuit prevents skipping col-domain checks if prover omits `aux.col_aux`).
    check_circuit_aux_binding(&spec.row_circuit, &proof.row_proof, &aux.row_aux)?;
    match (&spec.col_circuit, col_cols, &proof.col_proof, &aux.col_aux) {
        (Some(cspec), Some(_), Some(cp), Some(ca)) => {
            check_circuit_aux_binding(cspec, cp, ca)?;
        }
        (None, None, None, None) => {}
        _ => {
            return Err(IopError::DimensionMismatch(
                "DualDomain col_circuit/aux/proof presence mismatch".into(),
            ));
        }
    }
    check_circuit_aux_binding(&spec.cell_circuit, &proof.cell_proof, &aux.cell_aux)?;

    let claims = verify_dual_domain(spec, proof, &commitments, statement_binding, transcript)?;

    discharge_circuit_claims(&spec.row_circuit, row_cols, &aux.row_aux, &claims.row_claims)?;
    match (&spec.col_circuit, col_cols, &aux.col_aux, &claims.col_claims) {
        (Some(cspec), Some(ccols), Some(ca), Some(cclaims)) => {
            discharge_circuit_claims(cspec, ccols, ca, cclaims)?;
        }
        (None, None, None, None) => {}
        _ => {
            return Err(IopError::DimensionMismatch(
                "DualDomain col_circuit/claims discharge presence mismatch".into(),
            ));
        }
    }
    discharge_circuit_claims(&spec.cell_circuit, cell_cols, &aux.cell_aux, &claims.cell_claims)?;

    if !spec.row_sums.is_empty() {
        let mut cell_pt = Vec::with_capacity(claims.half_col.len() + claims.r_row_sum.len());
        cell_pt.extend_from_slice(&claims.half_col);
        cell_pt.extend_from_slice(&claims.r_row_sum);
        for (idx, rs) in spec.row_sums.iter().enumerate() {
            if cell_cols[rs.cell_col.0].eval(&cell_pt)? != claims.row_sum_cell_half_evals[idx] {
                return Err(IopError::FinalEvalMismatch);
            }
            for (&(rc, _), &claimed) in rs
                .rhs_row_cols
                .iter()
                .zip(claims.row_sum_rhs_evals[idx].iter())
            {
                if row_cols[rc.0].eval(&claims.r_row_sum)? != claimed {
                    return Err(IopError::FinalEvalMismatch);
                }
            }
        }
    }

    Ok(claims)
}

fn validate_circuit_cols_shape(spec: &CircuitSpec, cols: &[MleFp]) -> Result<(), IopError> {
    if cols.len() != spec.col_scopes.len() {
        return Err(IopError::DimensionMismatch(format!(
            "circuit witness column count {} != {}",
            cols.len(),
            spec.col_scopes.len()
        )));
    }
    for (i, (mle, &sc)) in cols.iter().zip(spec.col_scopes.iter()).enumerate() {
        let exp = spec.expected_vars(sc);
        if mle.num_vars() != exp {
            return Err(IopError::DimensionMismatch(format!(
                "circuit witness col[{i}] num_vars {} != {exp}",
                mle.num_vars()
            )));
        }
    }
    Ok(())
}

fn check_circuit_aux_binding(
    spec: &CircuitSpec,
    proof: &CircuitProof,
    aux: &CircuitAuxWitness,
) -> Result<(), IopError> {
    let groups = spec.logup_groups();
    if aux.logups.len() != groups.len()
        || proof.logup_mult_commitments.len() != groups.len()
        || proof.logups.len() != groups.len()
    {
        return Err(IopError::DimensionMismatch("aux LogUp count mismatch".into()));
    }
    for (lw, (&m_com, lp)) in aux
        .logups
        .iter()
        .zip(proof.logup_mult_commitments.iter().zip(proof.logups.iter()))
    {
        if lw.multiplicity.digest() != m_com || lw.helper_commitments() != lp.helper_commitments {
            return Err(IopError::FinalEvalMismatch);
        }
    }
    Ok(())
}

fn discharge_circuit_claims(
    spec: &CircuitSpec,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    claims: &CircuitOracleClaims,
) -> Result<(), IopError> {
    let mut full_pt = Vec::with_capacity(spec.low_vars + spec.high_vars);
    full_pt.extend_from_slice(&claims.zerocheck.r_low);
    full_pt.extend_from_slice(&claims.zerocheck.r_high);
    for ((mle, &sc), &claimed) in cols
        .iter()
        .zip(spec.col_scopes.iter())
        .zip(claims.zerocheck.fp_evals.iter())
    {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &full_pt,
            ColScope::High => &claims.zerocheck.r_high,
            ColScope::Low => &claims.zerocheck.r_low,
        };
        if mle.eval(pt)? != claimed {
            return Err(IopError::FinalEvalMismatch);
        }
    }
    let groups = spec.logup_groups();
    for (((_, lu_spec, q_ids), lw), lc) in groups
        .iter()
        .zip(aux.logups.iter())
        .zip(claims.logups.iter())
    {
        let mut r_q = Vec::with_capacity(lu_spec.query_low_vars + lu_spec.query_high_vars);
        r_q.extend_from_slice(&lc.query_zc_claims.r_low);
        r_q.extend_from_slice(&lc.query_zc_claims.r_high);
        let mut flat_idx = 0usize;
        for ids in q_ids {
            for &c in ids {
                if cols[c.0].eval(&r_q)? != lc.query_zc_claims.fp_evals[flat_idx] {
                    return Err(IopError::FinalEvalMismatch);
                }
                flat_idx += 1;
            }
        }
        for (limbs, claimed) in lw
            .h_q_limbs
            .iter()
            .zip(lc.query_zc_claims.fp3_limb_evals.iter())
        {
            for l in 0..3 {
                if limbs[l].eval(&r_q)? != claimed[l] {
                    return Err(IopError::FinalEvalMismatch);
                }
            }
        }
        let r_t = &lc.table_zc_claims.r_low;
        if lw.multiplicity.eval(r_t)? != lc.table_zc_claims.fp_evals[0] {
            return Err(IopError::FinalEvalMismatch);
        }
        for l in 0..3 {
            if lw.h_t_limbs[l].eval(r_t)? != lc.table_zc_claims.fp3_limb_evals[0][l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
        for (limbs, claimed) in lw.h_q_limbs.iter().zip(lc.h_q_half_limbs.iter()) {
            for l in 0..3 {
                if limbs[l].eval(&lc.half_q_point)? != claimed[l] {
                    return Err(IopError::FinalEvalMismatch);
                }
            }
        }
        for l in 0..3 {
            if lw.h_t_limbs[l].eval(&lc.half_t_point)? != lc.h_t_half_limbs[l] {
                return Err(IopError::FinalEvalMismatch);
            }
        }
    }
    Ok(())
}

// ============================================================================
// Reusable Gadget Builders on `CircuitSpec` + `WitnessBuilder`
// ============================================================================

/// Allocated columns for a byte-limb unsigned range check `0 <= x < 2^width_bits`.
#[derive(Debug, Clone)]
pub struct UBitsWire {
    /// Byte limb columns `b_0..b_{n_bytes - 1}` (little-endian base 256).
    pub limbs: Vec<ColId>,
    /// Optional shifted top limb `b_last + (256 - 2^(width % 8))` when `width % 8 != 0`.
    pub top_shift: Option<ColId>,
    /// Bit width `0..=62`.
    pub width_bits: usize,
}

/// Adds constraints enforcing `0 <= expr < 2^width_bits` (`width_bits <= 62`) via the shared
/// 256-entry `BYTE_TABLE` `LogUp`.
pub fn add_u_bits_check(
    cs: &mut CircuitSpec,
    expr: &PolyExpr,
    width_bits: usize,
) -> Result<UBitsWire, IopError> {
    if width_bits > 62 {
        return Err(IopError::DimensionMismatch(format!(
            "add_u_bits_check width {width_bits} > 62"
        )));
    }
    if width_bits == 0 {
        cs.add_constraint(expr.clone());
        return Ok(UBitsWire {
            limbs: Vec::new(),
            top_shift: None,
            width_bits: 0,
        });
    }
    if width_bits == 1 {
        let b = cs.alloc_full();
        cs.add_bool(b);
        cs.add_constraint(expr.sub(&PolyExpr::fp(b.0)));
        return Ok(UBitsWire {
            limbs: vec![b],
            top_shift: None,
            width_bits: 1,
        });
    }
    let byte_tid = cs.byte_table_id();
    let n_bytes = width_bits.div_ceil(8);
    let mut limbs = Vec::with_capacity(n_bytes);
    let mut recon = PolyExpr::zero();
    for k in 0..n_bytes {
        let bk = cs.alloc_full();
        cs.add_lookup(byte_tid, vec![bk], None)?;
        let scale = Fp::from_u64_reduce(1u64 << (8 * k));
        recon = recon.add(&PolyExpr::fp(bk.0).scale_fp(scale));
        limbs.push(bk);
    }
    cs.add_constraint(expr.sub(&recon));

    let rem = width_bits % 8;
    let top_shift = if rem != 0 {
        let shift_add = 256u64 - (1u64 << rem);
        let ts = cs.alloc_full();
        let top = limbs[n_bytes - 1];
        cs.add_constraint(
            PolyExpr::fp(ts.0)
                .sub(&PolyExpr::fp(top.0))
                .sub(&PolyExpr::const_u64(shift_add)),
        );
        cs.add_lookup(byte_tid, vec![ts], None)?;
        Some(ts)
    } else {
        None
    };

    Ok(UBitsWire {
        limbs,
        top_shift,
        width_bits,
    })
}

/// Populates byte-limb witnesses for `add_u_bits_check` at index `idx` from unsigned `val < 2^width_bits`.
pub fn fill_u_bits(wb: &mut WitnessBuilder, wire: &UBitsWire, idx: usize, val: u64) -> Result<(), IopError> {
    if wire.width_bits == 0 {
        if val != 0 {
            return Err(IopError::DimensionMismatch(format!(
                "fill_u_bits(width=0) got non-zero {val}"
            )));
        }
        return Ok(());
    }
    if val >= (1u64 << wire.width_bits) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_u_bits val {val} >= 2^{}",
            wire.width_bits
        )));
    }
    for (k, &col) in wire.limbs.iter().enumerate() {
        let byte = (val >> (8 * k)) & 0xFF;
        wb.set(col, idx, Fp::from_u64_reduce(byte));
    }
    if let Some(ts) = wire.top_shift {
        let rem = wire.width_bits % 8;
        let shift_add = 256u64 - (1u64 << rem);
        let top = (val >> (8 * (wire.limbs.len() - 1))) & 0xFF;
        wb.set(ts, idx, Fp::from_u64_reduce(top + shift_add));
    }
    Ok(())
}

/// Allocated columns for an arbitrary inclusive range check `0 <= x <= max_val` (`max_val <= 2^62 - 1`).
#[derive(Debug, Clone)]
pub struct LeBoundWire {
    /// Lower check `x in [0, 2^w)` (or byte check for `max_val <= 255`).
    pub val_bits: UBitsWire,
    /// Optional slack check `max_val - x in [0, 2^w)` (or shifted byte `x + (255 - max_val)`).
    pub slack_col: Option<ColId>,
    /// Optional slack byte-limb decomposition when `max_val > 255` and `max_val + 1` not power of 2.
    pub slack_bits: Option<UBitsWire>,
    /// Inclusive upper bound `max_val`.
    pub max_val: u64,
}

/// Adds constraints enforcing `0 <= expr <= max_val` (`max_val <= (1 << 62) - 1 < floor(p / 2)`).
pub fn add_le_bound_check(
    cs: &mut CircuitSpec,
    expr: &PolyExpr,
    max_val: u64,
) -> Result<LeBoundWire, IopError> {
    if max_val > (1u64 << 62) - 1 {
        return Err(IopError::DimensionMismatch(format!(
            "add_le_bound_check max_val {max_val} > 2^62 - 1"
        )));
    }
    // Exact power-of-two minus 1 (e.g., 0, 1, 127, 255, 65535, 2^60-1, 2^61-1) needs no slack!
    if max_val == 0 || (max_val + 1).is_power_of_two() {
        let w = if max_val == 0 {
            0
        } else {
            (max_val + 1).trailing_zeros() as usize
        };
        let val_bits = add_u_bits_check(cs, expr, w)?;
        return Ok(LeBoundWire {
            val_bits,
            slack_col: None,
            slack_bits: None,
            max_val,
        });
    }
    // Fast byte path for max_val < 255: x in 0..256 AND x + (255 - max_val) in 0..256!
    if max_val < 255 {
        let val_bits = add_u_bits_check(cs, expr, 8)?;
        let byte_tid = cs.byte_table_id();
        let shift = 255 - max_val;
        let sc = cs.alloc_full();
        cs.add_constraint(
            PolyExpr::fp(sc.0)
                .sub(expr)
                .sub(&PolyExpr::const_u64(shift)),
        );
        cs.add_lookup(byte_tid, vec![sc], None)?;
        return Ok(LeBoundWire {
            val_bits,
            slack_col: Some(sc),
            slack_bits: None,
            max_val,
        });
    }
    // General path: x in [0, 2^w) AND slack = max_val - x in [0, 2^w) with w <= 62.
    let w = (64 - max_val.leading_zeros()) as usize;
    let val_bits = add_u_bits_check(cs, expr, w)?;
    let slack_col = cs.alloc_full();
    cs.add_constraint(
        expr.add(&PolyExpr::fp(slack_col.0))
            .sub(&PolyExpr::const_u64(max_val)),
    );
    let slack_bits = add_u_bits_check(cs, &PolyExpr::fp(slack_col.0), w)?;
    Ok(LeBoundWire {
        val_bits,
        slack_col: Some(slack_col),
        slack_bits: Some(slack_bits),
        max_val,
    })
}

/// Populates witness columns for `add_le_bound_check` at index `idx` from `0 <= val <= max_val`.
pub fn fill_le_bound(
    wb: &mut WitnessBuilder,
    wire: &LeBoundWire,
    idx: usize,
    val: u64,
) -> Result<(), IopError> {
    if val > wire.max_val {
        return Err(IopError::DimensionMismatch(format!(
            "fill_le_bound val {val} > max_val {}",
            wire.max_val
        )));
    }
    fill_u_bits(wb, &wire.val_bits, idx, val)?;
    if let Some(sc) = wire.slack_col {
        if let Some(sb) = &wire.slack_bits {
            let slack = wire.max_val - val;
            wb.set(sc, idx, Fp::from_u64_reduce(slack));
            fill_u_bits(wb, sb, idx, slack)?;
        } else {
            let shifted = val + (255 - wire.max_val);
            wb.set(sc, idx, Fp::from_u64_reduce(shifted));
        }
    }
    Ok(())
}

/// Validated canonical `BF16` wire bundle (all invariants guaranteed inside `CircuitSpec`).
#[derive(Debug, Clone, Copy)]
pub struct Bf16Wire {
    /// Packed canonical 16-bit representation (`0x0000`, or `exp in 1..=254`).
    pub bits: ColId,
    /// Sign bit (`0` for non-negative including `+0.0`, `1` for negative).
    pub sign: ColId,
    /// Biased exponent (`0` for zero, `1..=254` for normal).
    pub exp: ColId,
    /// 7-bit mantissa fraction (`0` for zero, `0..=127` for normal).
    pub frac: ColId,
    /// Exact `IsZero(exp)` indicator (`1` iff `bits == 0x0000`).
    pub is_zero: ColId,
    /// 8-bit significand (`0` for zero, `128 + frac` for normal).
    pub sig: ColId,
}

/// Helper columns for canonical `BF16` decomposition of an existing `bits` column.
#[derive(Debug, Clone)]
pub struct Bf16DecompWire {
    /// Validated `Bf16Wire` handles.
    pub wire: Bf16Wire,
    /// Inverse `exp_inv` witnessing `exp * exp_inv == 1 - is_zero`.
    pub exp_inv: ColId,
    /// Range check `exp in [0, 254]`.
    pub exp_bound: LeBoundWire,
    /// Range check `frac in [0, 127]`.
    pub frac_bound: UBitsWire,
    /// Optional monotonic order key `ord_key(bits)`.
    pub ord: Option<ColId>,
}

/// Decomposes an existing `Full`-scope `bits` column into canonical `BF16`, banning `Inf`/`NaN`
/// (`exp = 255`), `-0.0` (`0x8000`), and all 254 subnormals, enforcing `(1 - I_active) * bits == 0`
/// when `active_pub` is given, and optionally emitting `ord_key`.
pub fn add_bf16_canonical(
    cs: &mut CircuitSpec,
    bits: ColId,
    active_pub: Option<PubId>,
    with_ord: bool,
) -> Result<Bf16DecompWire, IopError> {
    let sign = cs.alloc_full();
    let exp = cs.alloc_full();
    let frac = cs.alloc_full();
    let is_zero = cs.alloc_full();
    let exp_inv = cs.alloc_full();
    let sig = cs.alloc_full();

    cs.add_bool(sign);
    cs.add_bool(is_zero);
    let exp_bound = add_le_bound_check(cs, &PolyExpr::fp(exp.0), 254)?;
    let frac_bound = add_u_bits_check(cs, &PolyExpr::fp(frac.0), 7)?;

    let e = PolyExpr::fp(exp.0);
    let z = PolyExpr::fp(is_zero.0);
    let s = PolyExpr::fp(sign.0);
    let f = PolyExpr::fp(frac.0);
    let b = PolyExpr::fp(bits.0);

    // Bidirectional IsZero(exp): z * e == 0, e * exp_inv == 1 - z, and pin z * exp_inv == 0
    cs.add_constraint(z.mul(&e));
    cs.add_constraint(e.mul(&PolyExpr::fp(exp_inv.0)).sub(&z.one_minus()));
    cs.add_constraint(z.mul(&PolyExpr::fp(exp_inv.0)));
    // Ban -0.0 and subnormals: z * sign == 0, z * frac == 0
    cs.add_constraint(z.mul(&s));
    cs.add_constraint(z.mul(&f));
    // Pack bits == 32768*sign + 128*exp + frac
    let packed = s
        .scale_fp(Fp::from_u64_reduce(32_768))
        .add(&e.scale_fp(Fp::from_u64_reduce(128)))
        .add(&f);
    cs.add_constraint(b.sub(&packed));
    // sig == (1 - is_zero) * (128 + frac)
    cs.add_constraint(
        PolyExpr::fp(sig.0).sub(&z.one_minus().mul(&PolyExpr::const_u64(128).add(&f))),
    );
    // Padding closure: (1 - I_active) * bits == 0
    if let Some(pid) = active_pub {
        cs.add_constraint(PolyExpr::pub_col(pid.0).one_minus().mul(&b));
    }

    let ord = if with_ord {
        let o = cs.alloc_full();
        // ord == (1 - sign) * (bits + 32768) + sign * (65535 - bits)
        let pos_part = s
            .one_minus()
            .mul(&b.add(&PolyExpr::const_u64(32_768)));
        let neg_part = s.mul(&PolyExpr::const_u64(65_535).sub(&b));
        cs.add_constraint(PolyExpr::fp(o.0).sub(&pos_part.add(&neg_part)));
        Some(o)
    } else {
        None
    };

    Ok(Bf16DecompWire {
        wire: Bf16Wire {
            bits,
            sign,
            exp,
            frac,
            is_zero,
            sig,
        },
        exp_inv,
        exp_bound,
        frac_bound,
        ord,
    })
}

/// Populates witness columns for `add_bf16_canonical` at `idx` from canonical `u16` `bits`.
pub fn fill_bf16_canonical(
    wb: &mut WitnessBuilder,
    dw: &Bf16DecompWire,
    idx: usize,
    bits: u16,
) -> Result<(), IopError> {
    if !bf16_is_canonical(bits) {
        return Err(IopError::DimensionMismatch(format!(
            "non-canonical BF16 bits: 0x{bits:04X}"
        )));
    }
    let sign = u64::from(bits >> 15);
    let exp = u64::from((bits >> 7) & 0xFF);
    let frac = u64::from(bits & 0x7F);
    let is_zero = u64::from(exp == 0);
    let exp_inv = if exp == 0 {
        Fp::ZERO
    } else {
        Fp::from_u64_reduce(exp).inv().unwrap()
    };
    let sig = if exp == 0 { 0 } else { 128 + frac };

    wb.set(dw.wire.bits, idx, Fp::from_u64_reduce(u64::from(bits)));
    wb.set(dw.wire.sign, idx, Fp::from_u64_reduce(sign));
    wb.set(dw.wire.exp, idx, Fp::from_u64_reduce(exp));
    wb.set(dw.wire.frac, idx, Fp::from_u64_reduce(frac));
    wb.set(dw.wire.is_zero, idx, Fp::from_u64_reduce(is_zero));
    wb.set(dw.exp_inv, idx, exp_inv);
    wb.set(dw.wire.sig, idx, Fp::from_u64_reduce(sig));
    fill_le_bound(wb, &dw.exp_bound, idx, exp)?;
    fill_u_bits(wb, &dw.frac_bound, idx, frac)?;
    if let Some(o) = dw.ord {
        wb.set(o, idx, Fp::from_u64_reduce(u64::from(bf16_ord_key(bits))));
    }
    Ok(())
}

/// Adds an `ord_key` column directly from an existing validated `Bf16Wire`.
pub fn add_ord_key_from_wire(cs: &mut CircuitSpec, w: Bf16Wire) -> ColId {
    let o = cs.alloc_full();
    let s = PolyExpr::fp(w.sign.0);
    let b = PolyExpr::fp(w.bits.0);
    let pos_part = s.one_minus().mul(&b.add(&PolyExpr::const_u64(32_768)));
    let neg_part = s.mul(&PolyExpr::const_u64(65_535).sub(&b));
    cs.add_constraint(PolyExpr::fp(o.0).sub(&pos_part.add(&neg_part)));
    o
}

// ============================================================================
// Normative `round_rne(val, exp2, B)` gadget (`docs/spec.md` Section 3.1.1)
// ============================================================================

/// Allocated witness columns for one normative `round_rne(val, exp2, B)` gadget.
#[derive(Debug, Clone)]
pub struct RoundRneWire {
    /// Validated canonical `BF16` output bundle.
    pub out: Bf16Wire,
    /// Absolute magnitude bound `B`.
    pub bound: u64,
    /// `floor(log2(B))` (`0..=60`).
    pub msb_max: usize,
    /// `msb_max.saturating_sub(7)` (`0..=53`).
    pub shift_max: usize,
    /// Sign of input `val` (`0` if `val >= 0`, `1` if `val < 0`).
    pub sign: ColId,
    /// Exact `IsZero(mag)` indicator.
    pub is_zero: ColId,
    /// Inverse `mag_inv` witnessing `mag * mag_inv == 1 - is_zero`.
    pub mag_inv: ColId,
    /// Unsigned magnitude `mag in [0, B]`.
    pub mag: ColId,
    /// Optional intermediate `(1 - 2*sign) * mag` when `active_pub` is present (keeps degree <= 3).
    pub signed_mag: Option<ColId>,
    /// Range check `mag in [0, B]`.
    pub mag_bound: LeBoundWire,
    /// Optional `exp2 + 512 in [0, 1024)` range check when `exp2` is unconstrained input.
    pub exp2_bound: Option<(ColId, UBitsWire)>,
    /// MSB table lookup columns.
    pub msb: ColId,
    /// `2^msb` from `MSB_TABLE`.
    pub pow2_msb: ColId,
    /// Bidirectional `hi_msb = 1_{msb >= 8}` from `MSB_TABLE`.
    pub hi_msb: ColId,
    /// `2^(msb - 7)` when `hi_msb == 1`, else `0`.
    pub pow2_shift: ColId,
    /// `2^(msb - 8)` when `hi_msb == 1`, else `0`.
    pub half: ColId,
    /// `2^(7 - msb)` when `hi_msb == 0`, else `0`.
    pub pow2_left: ColId,
    /// `(1 - is_zero) * (mag - pow2_msb)` in `[0, 2^msb_max)`.
    pub d_lo: ColId,
    /// Range check for `d_lo`.
    pub d_lo_bits: UBitsWire,
    /// `(1 - is_zero) * (2 * pow2_msb - 1 - mag)` in `[0, 2^msb_max)`.
    pub d_hi: ColId,
    /// Range check for `d_hi`.
    pub d_hi_bits: UBitsWire,
    /// `(1 - is_zero) * hi_msb`.
    pub en_hi: ColId,
    /// `(1 - is_zero) * (1 - hi_msb)`.
    pub en_lo: ColId,
    /// `base - 128 in [0, 128)`.
    pub base_frac: ColId,
    /// `base_frac / 2 in [0, 64)`.
    pub base_half: ColId,
    /// Range check for `base_half in [0, 64)`.
    pub base_half_bits: UBitsWire,
    /// `base_frac & 1 in {0, 1}` (parity of `base = 128 + base_frac`).
    pub base_lsb: ColId,
    /// RNE remainder `rem in [0, 2^shift_max)`.
    pub rem: ColId,
    /// Range check for `rem`.
    pub rem_bits: UBitsWire,
    /// `en_hi * (pow2_shift - 1 - rem)` in `[0, 2^shift_max)`.
    pub rem_slack: ColId,
    /// Range check for `rem_slack`.
    pub rem_slack_bits: UBitsWire,
    /// Bidirectional `rem == half` indicator.
    pub rem_eq_half: ColId,
    /// Inverse `(rem - half)^-1` when `en_hi == 1 && rem != half`.
    pub rem_diff_inv: ColId,
    /// Bidirectional `rem > half` indicator.
    pub rem_gt_half: ColId,
    /// `en_hi * (1 - rem_eq_half)`.
    pub en_hi_neq: ColId,
    /// Signed comparison witness `t_cmp in [0, 2^shift_max)`.
    pub t_cmp: ColId,
    /// Range check for `t_cmp`.
    pub t_cmp_bits: UBitsWire,
    /// `round_up = en_hi * (rem_gt_half + rem_eq_half * base_lsb)`.
    pub round_up: ColId,
    /// Rounded significand `q in 128..=256` (or `0` when `is_zero == 1`).
    pub q: ColId,
    /// Bidirectional FTZ selector (`1 <=> biased_e <= 0`).
    pub ftz: ColId,
    /// Signed FTZ witness `t_ftz in [0, 1024)`.
    pub t_ftz: ColId,
    /// Range check for `t_ftz`.
    pub t_ftz_bits: UBitsWire,
    /// `(1 - is_zero) * (1 - ftz)`.
    pub en_out: ColId,
    /// Bidirectional carry selector (`1 <=> q == 256`).
    pub carry: ColId,
    /// Output mantissa `frac_out in [0, 128)`.
    pub frac_out: ColId,
    /// Range check for `frac_out`.
    pub frac_out_bits: UBitsWire,
    /// `en_out * (biased_e + carry - 1) in [0, 253]` (overflow rejection for `>= 255`).
    pub exp_out_minus_1: ColId,
    /// Range check `exp_out_minus_1 in [0, 253]`.
    pub exp_out_bound: LeBoundWire,
}

/// Adds the complete normative Goldilocks `round_rne(val, exp2, B)` gadget (`docs/spec.md`
/// Section 3.1.1 items 1-4) to `cs`, returning its `RoundRneWire` (including validated `Bf16Wire`).
///
/// Every polynomial constraint has monomial degree `<= 3` (`ZeroCheck` `max_degree <= 4`).
pub fn add_round_rne(
    cs: &mut CircuitSpec,
    val_expr: &PolyExpr,
    exp2_expr: &PolyExpr,
    bound: u64,
    active_pub: Option<PubId>,
    check_exp2_range: bool,
) -> Result<RoundRneWire, IopError> {
    if bound == 0 || bound > MAX_ROUND_RNE_BOUND {
        return Err(IopError::DimensionMismatch(format!(
            "round_rne bound {bound} outside 1..={MAX_ROUND_RNE_BOUND}"
        )));
    }
    let msb_max = (63 - bound.leading_zeros()) as usize;
    let shift_max = msb_max.saturating_sub(7);

    let sign = cs.alloc_full();
    let is_zero = cs.alloc_full();
    let mag_inv = cs.alloc_full();
    let mag = cs.alloc_full();
    cs.add_bool(sign);
    cs.add_bool(is_zero);

    let s = PolyExpr::fp(sign.0);
    let z = PolyExpr::fp(is_zero.0);
    let m = PolyExpr::fp(mag.0);
    let nz = z.one_minus();
    let sign_factor = PolyExpr::const_fp(Fp::ONE).sub(&s.scale_fp(Fp::TWO));

    // Item 1: sign/magnitude split + bidirectional IsZero(mag) + padding zero closure.
    let signed_mag = if let Some(pid) = active_pub {
        let act = PolyExpr::pub_col(pid.0);
        let sm = cs.alloc_full();
        cs.add_constraint(PolyExpr::fp(sm.0).sub(&sign_factor.mul(&m)));
        cs.add_constraint(act.mul(&val_expr.sub(&PolyExpr::fp(sm.0))));
        cs.add_constraint(act.one_minus().mul(&m));
        Some(sm)
    } else {
        cs.add_constraint(val_expr.sub(&sign_factor.mul(&m)));
        None
    };
    let mag_bound = add_le_bound_check(cs, &m, bound)?;
    cs.add_constraint(z.mul(&m));
    cs.add_constraint(m.mul(&PolyExpr::fp(mag_inv.0)).sub(&nz));
    cs.add_constraint(z.mul(&PolyExpr::fp(mag_inv.0)));
    cs.add_constraint(z.mul(&s));

    // Optional exp2 range check: exp2 in [-512, 511] on active lanes.
    let exp2_bound = if check_exp2_range {
        let e2s = cs.alloc_full();
        let shifted = exp2_expr.add(&PolyExpr::const_u64(512));
        if let Some(pid) = active_pub {
            cs.add_constraint(PolyExpr::fp(e2s.0).sub(&PolyExpr::pub_col(pid.0).mul(&shifted)));
        } else {
            cs.add_constraint(PolyExpr::fp(e2s.0).sub(&shifted));
        }
        let bits = add_u_bits_check(cs, &PolyExpr::fp(e2s.0), 10)?;
        Some((e2s, bits))
    } else {
        None
    };

    // Item 2: MSB normalization via 64-row public MSB_TABLE.
    let msb_tid = cs.msb_table_id();
    let msb = cs.alloc_full();
    let pow2_msb = cs.alloc_full();
    let hi_msb = cs.alloc_full();
    let pow2_shift = cs.alloc_full();
    let half = cs.alloc_full();
    let pow2_left = cs.alloc_full();
    cs.add_lookup(
        msb_tid,
        vec![msb, pow2_msb, hi_msb, pow2_shift, half, pow2_left],
        None,
    )?;
    // Pin MSB_TABLE to unique row 0 (msb=0, pow2_msb=1, hi_msb=0, pow2_left=128) on zero lanes.
    cs.add_constraint(z.mul(&PolyExpr::fp(msb.0)));

    let d_lo = cs.alloc_full();
    let d_hi = cs.alloc_full();
    let p2m = PolyExpr::fp(pow2_msb.0);
    // d_lo = (1 - is_zero) * (mag - pow2_msb) in [0, 2^msb_max)
    cs.add_constraint(PolyExpr::fp(d_lo.0).sub(&nz.mul(&m.sub(&p2m))));
    let d_lo_bits = add_u_bits_check(cs, &PolyExpr::fp(d_lo.0), msb_max)?;
    // d_hi = (1 - is_zero) * (2*pow2_msb - 1 - mag) in [0, 2^msb_max)
    cs.add_constraint(
        PolyExpr::fp(d_hi.0).sub(&nz.mul(&p2m.scale_fp(Fp::TWO).sub(&PolyExpr::const_fp(Fp::ONE)).sub(&m))),
    );
    let d_hi_bits = add_u_bits_check(cs, &PolyExpr::fp(d_hi.0), msb_max)?;

    // Item 3: Exact RNE shift with bidirectional hi_msb / rem_eq_half / rem_gt_half.
    let en_hi = cs.alloc_full();
    let en_lo = cs.alloc_full();
    let ehi = PolyExpr::fp(en_hi.0);
    let elo = PolyExpr::fp(en_lo.0);
    cs.add_constraint(ehi.sub(&nz.mul(&PolyExpr::fp(hi_msb.0))));
    cs.add_constraint(elo.sub(&nz.mul(&PolyExpr::fp(hi_msb.0).one_minus())));

    let base_frac = cs.alloc_full();
    let base_half = cs.alloc_full();
    let base_lsb = cs.alloc_full();
    cs.add_bool(base_lsb);
    let base_half_bits = add_u_bits_check(cs, &PolyExpr::fp(base_half.0), 6)?;
    // base_frac == 2*base_half + base_lsb (automatically enforces base_frac in [0, 127]!)
    cs.add_constraint(
        PolyExpr::fp(base_frac.0)
            .sub(&PolyExpr::fp(base_half.0).scale_fp(Fp::TWO))
            .sub(&PolyExpr::fp(base_lsb.0)),
    );
    // Pin base_frac == 0 when en_hi == 0 (also uniquely pins base_half = base_lsb = 0).
    cs.add_constraint(ehi.one_minus().mul(&PolyExpr::fp(base_frac.0)));

    let rem = cs.alloc_full();
    let rem_slack = cs.alloc_full();
    let rem_e = PolyExpr::fp(rem.0);
    let p2s = PolyExpr::fp(pow2_shift.0);
    let half_e = PolyExpr::fp(half.0);
    // en_hi * (mag - (128 + base_frac) * pow2_shift - rem) == 0  (deg 3!)
    let base_e = PolyExpr::const_u64(128).add(&PolyExpr::fp(base_frac.0));
    cs.add_constraint(ehi.mul(&m.sub(&base_e.mul(&p2s)).sub(&rem_e)));
    // (1 - en_hi) * rem == 0
    cs.add_constraint(ehi.one_minus().mul(&rem_e));
    // rem_slack == en_hi * (pow2_shift - 1 - rem)
    cs.add_constraint(
        PolyExpr::fp(rem_slack.0)
            .sub(&ehi.mul(&p2s.sub(&PolyExpr::const_fp(Fp::ONE)).sub(&rem_e))),
    );
    let rem_bits = add_u_bits_check(cs, &rem_e, shift_max)?;
    let rem_slack_bits = add_u_bits_check(cs, &PolyExpr::fp(rem_slack.0), shift_max)?;

    let rem_eq_half = cs.alloc_full();
    let rem_diff_inv = cs.alloc_full();
    let rem_gt_half = cs.alloc_full();
    let en_hi_neq = cs.alloc_full();
    let t_cmp = cs.alloc_full();
    cs.add_bool(rem_eq_half);
    cs.add_bool(rem_gt_half);

    let req = PolyExpr::fp(rem_eq_half.0);
    let rgt = PolyExpr::fp(rem_gt_half.0);
    let rdiff = rem_e.sub(&half_e);
    // Bidirectional IsZero(rem - half) gated by en_hi:
    cs.add_constraint(ehi.mul(&req).mul(&rdiff)); // deg 3
    cs.add_constraint(ehi.mul(&rdiff.mul(&PolyExpr::fp(rem_diff_inv.0)).sub(&req.one_minus()))); // deg 3
    // When rem == half, rem_gt_half MUST be 0; pin inactive/tie helpers deterministically to 0:
    cs.add_constraint(ehi.mul(&req).mul(&rgt)); // deg 3
    cs.add_constraint(ehi.one_minus().mul(&req));
    cs.add_constraint(ehi.one_minus().mul(&rgt));
    cs.add_constraint(ehi.one_minus().mul(&PolyExpr::fp(rem_diff_inv.0)));
    cs.add_constraint(req.mul(&PolyExpr::fp(rem_diff_inv.0)));
    // en_hi_neq == en_hi * (1 - rem_eq_half)
    let ehneq = PolyExpr::fp(en_hi_neq.0);
    cs.add_constraint(ehneq.sub(&ehi.mul(&req.one_minus())));
    // t_cmp == en_hi_neq * (rgt * (rem - half - 1) + (1 - rgt) * (half - rem - 1))  (deg 3!)
    let gt_branch = rgt.mul(&rdiff.sub(&PolyExpr::const_fp(Fp::ONE)));
    let lt_branch = rgt
        .one_minus()
        .mul(&half_e.sub(&rem_e).sub(&PolyExpr::const_fp(Fp::ONE)));
    cs.add_constraint(PolyExpr::fp(t_cmp.0).sub(&ehneq.mul(&gt_branch.add(&lt_branch))));
    let t_cmp_bits = add_u_bits_check(cs, &PolyExpr::fp(t_cmp.0), shift_max)?;

    let round_up = cs.alloc_full();
    // round_up == en_hi * (rem_gt_half + rem_eq_half * base_lsb)  (deg 3!)
    cs.add_constraint(
        PolyExpr::fp(round_up.0)
            .sub(&ehi.mul(&rgt.add(&req.mul(&PolyExpr::fp(base_lsb.0))))),
    );

    let q = cs.alloc_full();
    // q == en_hi * (128 + base_frac + round_up) + en_lo * (mag * pow2_left)  (deg 3!)
    let q_hi = ehi.mul(&base_e.add(&PolyExpr::fp(round_up.0)));
    let q_lo = elo.mul(&m.mul(&PolyExpr::fp(pow2_left.0)));
    cs.add_constraint(PolyExpr::fp(q.0).sub(&q_hi.add(&q_lo)));

    // Item 4: Bidirectional FTZ, carry, overflow bound (<= 254), and validated Bf16Wire output.
    let biased_e = PolyExpr::fp(msb.0)
        .add(exp2_expr)
        .add(&PolyExpr::const_u64(127));
    let ftz = cs.alloc_full();
    let t_ftz = cs.alloc_full();
    let en_out = cs.alloc_full();
    let carry = cs.alloc_full();
    let frac_out = cs.alloc_full();
    let exp_out_minus_1 = cs.alloc_full();
    cs.add_bool(ftz);
    cs.add_bool(carry);

    let ftz_e = PolyExpr::fp(ftz.0);
    // Pin ftz == 0 on zero lanes:
    cs.add_constraint(z.mul(&ftz_e));
    // t_ftz == (1 - is_zero) * (ftz * (-biased_e) + (1 - ftz) * (biased_e - 1)) in [0, 1024) (deg 3!)
    let ftz_pos = ftz_e.mul(&biased_e.neg());
    let ftz_neg = ftz_e
        .one_minus()
        .mul(&biased_e.sub(&PolyExpr::const_fp(Fp::ONE)));
    cs.add_constraint(PolyExpr::fp(t_ftz.0).sub(&nz.mul(&ftz_pos.add(&ftz_neg))));
    let t_ftz_bits = add_u_bits_check(cs, &PolyExpr::fp(t_ftz.0), 10)?;

    let eout = PolyExpr::fp(en_out.0);
    cs.add_constraint(eout.sub(&nz.mul(&ftz_e.one_minus())));

    let carry_e = PolyExpr::fp(carry.0);
    let fout_e = PolyExpr::fp(frac_out.0);
    // Pin carry == 0 and frac_out == 0 whenever en_out == 0 (zero or FTZ lanes):
    cs.add_constraint(eout.one_minus().mul(&carry_e));
    cs.add_constraint(eout.one_minus().mul(&fout_e));
    let frac_out_bits = add_u_bits_check(cs, &fout_e, 7)?;
    // en_out * (q - 128 - frac_out - 128 * carry) == 0  (deg 2!)
    cs.add_constraint(eout.mul(
        &PolyExpr::fp(q.0)
            .sub(&PolyExpr::const_u64(128))
            .sub(&fout_e)
            .sub(&carry_e.scale_fp(Fp::from_u64_reduce(128))),
    ));

    // Overflow bound: en_out * (biased_e + carry - 1) in [0, 253] (forces 1 <= exp_out <= 254).
    let exp_raw = biased_e.add(&carry_e);
    cs.add_constraint(
        PolyExpr::fp(exp_out_minus_1.0)
            .sub(&eout.mul(&exp_raw.sub(&PolyExpr::const_fp(Fp::ONE)))),
    );
    let exp_out_bound = add_le_bound_check(cs, &PolyExpr::fp(exp_out_minus_1.0), 253)?;

    // Validated canonical Bf16Wire output columns.
    let out_sign = cs.alloc_full();
    let out_exp = cs.alloc_full();
    let out_frac = cs.alloc_full();
    let out_is_zero = cs.alloc_full();
    let out_sig = cs.alloc_full();
    let out_bits = cs.alloc_full();

    cs.add_constraint(PolyExpr::fp(out_sign.0).sub(&eout.mul(&s)));
    cs.add_constraint(PolyExpr::fp(out_exp.0).sub(&eout.mul(&exp_raw)));
    cs.add_constraint(PolyExpr::fp(out_frac.0).sub(&eout.mul(&fout_e)));
    cs.add_constraint(PolyExpr::fp(out_is_zero.0).sub(&eout.one_minus()));
    cs.add_constraint(
        PolyExpr::fp(out_sig.0).sub(&eout.mul(&PolyExpr::const_u64(128).add(&fout_e))),
    );
    let packed_out = PolyExpr::fp(out_sign.0)
        .scale_fp(Fp::from_u64_reduce(32_768))
        .add(&PolyExpr::fp(out_exp.0).scale_fp(Fp::from_u64_reduce(128)))
        .add(&PolyExpr::fp(out_frac.0));
    cs.add_constraint(PolyExpr::fp(out_bits.0).sub(&packed_out));

    Ok(RoundRneWire {
        out: Bf16Wire {
            bits: out_bits,
            sign: out_sign,
            exp: out_exp,
            frac: out_frac,
            is_zero: out_is_zero,
            sig: out_sig,
        },
        bound,
        msb_max,
        shift_max,
        sign,
        is_zero,
        mag_inv,
        mag,
        signed_mag,
        mag_bound,
        exp2_bound,
        msb,
        pow2_msb,
        hi_msb,
        pow2_shift,
        half,
        pow2_left,
        d_lo,
        d_lo_bits,
        d_hi,
        d_hi_bits,
        en_hi,
        en_lo,
        base_frac,
        base_half,
        base_half_bits,
        base_lsb,
        rem,
        rem_bits,
        rem_slack,
        rem_slack_bits,
        rem_eq_half,
        rem_diff_inv,
        rem_gt_half,
        en_hi_neq,
        t_cmp,
        t_cmp_bits,
        round_up,
        q,
        ftz,
        t_ftz,
        t_ftz_bits,
        en_out,
        carry,
        frac_out,
        frac_out_bits,
        exp_out_minus_1,
        exp_out_bound,
    })
}

/// Populates ALL witness columns of `RoundRneWire` at `idx` from signed `val`, `exp2`, and `active`,
/// returning the exact canonical output `BF16` bits.
pub fn fill_round_rne(
    wb: &mut WitnessBuilder,
    rw: &RoundRneWire,
    idx: usize,
    val: i128,
    exp2: i32,
    active: bool,
) -> Result<u16, IopError> {
    if active && !(-512..=511).contains(&exp2) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_round_rne exp2 {exp2} outside [-512, 511]"
        )));
    }
    if let Some((e2col, e2bits)) = &rw.exp2_bound {
        let shifted = if active { (exp2 + 512) as u64 } else { 0 };
        wb.set(*e2col, idx, Fp::from_u64_reduce(shifted));
        fill_u_bits(wb, e2bits, idx, shifted)?;
    }

    let eff_val = if active { val } else { 0 };
    let mag_u128 = eff_val.unsigned_abs();
    if mag_u128 > u128::from(rw.bound) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_round_rne |val|={mag_u128} > bound {}",
            rw.bound
        )));
    }
    let mag = mag_u128 as u64;
    let is_zero = mag == 0;
    let sign = if !is_zero && eff_val < 0 { 1u64 } else { 0u64 };
    let mag_inv = if is_zero {
        Fp::ZERO
    } else {
        Fp::from_u64_reduce(mag).inv().unwrap()
    };

    wb.set(rw.sign, idx, Fp::from_u64_reduce(sign));
    wb.set(rw.is_zero, idx, Fp::from_u64_reduce(u64::from(is_zero)));
    wb.set(rw.mag_inv, idx, mag_inv);
    wb.set(rw.mag, idx, Fp::from_u64_reduce(mag));
    if let Some(sm) = rw.signed_mag {
        wb.set(sm, idx, Fp::from_signed_i128(eff_val)?);
    }
    fill_le_bound(wb, &rw.mag_bound, idx, mag)?;

    let msb: u64 = if is_zero { 0 } else { 63 - u64::from(mag.leading_zeros()) };
    let pow2_msb: u64 = 1u64 << msb;
    let hi_msb = msb >= 8;
    let pow2_shift: u64 = if hi_msb { 1u64 << (msb - 7) } else { 0 };
    let half: u64 = if hi_msb { 1u64 << (msb - 8) } else { 0 };
    let pow2_left: u64 = if !hi_msb { 1u64 << (7 - msb) } else { 0 };

    wb.set(rw.msb, idx, Fp::from_u64_reduce(msb));
    wb.set(rw.pow2_msb, idx, Fp::from_u64_reduce(pow2_msb));
    wb.set(rw.hi_msb, idx, Fp::from_u64_reduce(u64::from(hi_msb)));
    wb.set(rw.pow2_shift, idx, Fp::from_u64_reduce(pow2_shift));
    wb.set(rw.half, idx, Fp::from_u64_reduce(half));
    wb.set(rw.pow2_left, idx, Fp::from_u64_reduce(pow2_left));

    let d_lo = if is_zero { 0 } else { mag - pow2_msb };
    let d_hi = if is_zero { 0 } else { 2 * pow2_msb - 1 - mag };
    wb.set(rw.d_lo, idx, Fp::from_u64_reduce(d_lo));
    fill_u_bits(wb, &rw.d_lo_bits, idx, d_lo)?;
    wb.set(rw.d_hi, idx, Fp::from_u64_reduce(d_hi));
    fill_u_bits(wb, &rw.d_hi_bits, idx, d_hi)?;

    let en_hi = !is_zero && hi_msb;
    let en_lo = !is_zero && !hi_msb;
    wb.set(rw.en_hi, idx, Fp::from_u64_reduce(u64::from(en_hi)));
    wb.set(rw.en_lo, idx, Fp::from_u64_reduce(u64::from(en_lo)));

    let (base_frac, rem, rem_slack, rem_eq_half, rem_diff_inv, rem_gt_half, en_hi_neq, t_cmp, round_up, q) =
        if en_hi {
            let shift = (msb - 7) as u32;
            let base = mag >> shift;
            let bf = base - 128;
            let r = mag & (pow2_shift - 1);
            let rs = pow2_shift - 1 - r;
            let eq = r == half;
            let gt = r > half;
            let diff_fp = Fp::from_u64_reduce(r) - Fp::from_u64_reduce(half);
            let dinv = if eq { Fp::ZERO } else { diff_fp.inv().unwrap() };
            let neq = !eq;
            let tc = if eq {
                0
            } else if gt {
                r - half - 1
            } else {
                half - r - 1
            };
            let ru = u64::from(gt || (eq && (bf & 1) == 1));
            (bf, r, rs, eq, dinv, gt, neq, tc, ru, base + ru)
        } else {
            let qv = if en_lo { mag * pow2_left } else { 0 };
            (0, 0, 0, false, Fp::ZERO, false, false, 0, 0, qv)
        };

    wb.set(rw.base_frac, idx, Fp::from_u64_reduce(base_frac));
    wb.set(rw.base_half, idx, Fp::from_u64_reduce(base_frac >> 1));
    fill_u_bits(wb, &rw.base_half_bits, idx, base_frac >> 1)?;
    wb.set(rw.base_lsb, idx, Fp::from_u64_reduce(base_frac & 1));
    wb.set(rw.rem, idx, Fp::from_u64_reduce(rem));
    fill_u_bits(wb, &rw.rem_bits, idx, rem)?;
    wb.set(rw.rem_slack, idx, Fp::from_u64_reduce(rem_slack));
    fill_u_bits(wb, &rw.rem_slack_bits, idx, rem_slack)?;
    wb.set(rw.rem_eq_half, idx, Fp::from_u64_reduce(u64::from(rem_eq_half)));
    wb.set(rw.rem_diff_inv, idx, rem_diff_inv);
    wb.set(rw.rem_gt_half, idx, Fp::from_u64_reduce(u64::from(rem_gt_half)));
    wb.set(rw.en_hi_neq, idx, Fp::from_u64_reduce(u64::from(en_hi_neq)));
    wb.set(rw.t_cmp, idx, Fp::from_u64_reduce(t_cmp));
    fill_u_bits(wb, &rw.t_cmp_bits, idx, t_cmp)?;
    wb.set(rw.round_up, idx, Fp::from_u64_reduce(round_up));
    wb.set(rw.q, idx, Fp::from_u64_reduce(q));

    let biased_e: i64 = (msb as i64) + i64::from(exp2) + 127;
    let ftz = !is_zero && biased_e <= 0;
    let t_ftz: u64 = if is_zero {
        0
    } else if ftz {
        (-biased_e) as u64
    } else {
        (biased_e - 1) as u64
    };
    let en_out = !is_zero && !ftz;
    let carry = en_out && q == 256;
    let frac_out: u64 = if en_out {
        if carry { 0 } else { q - 128 }
    } else {
        0
    };
    let final_exp: i64 = biased_e + i64::from(carry);
    if en_out && !(1..=254).contains(&final_exp) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_round_rne overflow: final_exp={final_exp}"
        )));
    }
    let exp_out_minus_1 = if en_out { (final_exp - 1) as u64 } else { 0 };

    wb.set(rw.ftz, idx, Fp::from_u64_reduce(u64::from(ftz)));
    wb.set(rw.t_ftz, idx, Fp::from_u64_reduce(t_ftz));
    fill_u_bits(wb, &rw.t_ftz_bits, idx, t_ftz)?;
    wb.set(rw.en_out, idx, Fp::from_u64_reduce(u64::from(en_out)));
    wb.set(rw.carry, idx, Fp::from_u64_reduce(u64::from(carry)));
    wb.set(rw.frac_out, idx, Fp::from_u64_reduce(frac_out));
    fill_u_bits(wb, &rw.frac_out_bits, idx, frac_out)?;
    wb.set(rw.exp_out_minus_1, idx, Fp::from_u64_reduce(exp_out_minus_1));
    fill_le_bound(wb, &rw.exp_out_bound, idx, exp_out_minus_1)?;

    let out_sign = if en_out { sign } else { 0 };
    let out_exp = if en_out { final_exp as u64 } else { 0 };
    let out_frac = if en_out { frac_out } else { 0 };
    let out_is_zero = u64::from(!en_out);
    let out_sig = if en_out { 128 + out_frac } else { 0 };
    let out_bits_u16 = ((out_sign as u16) << 15) | ((out_exp as u16) << 7) | (out_frac as u16);

    wb.set(rw.out.sign, idx, Fp::from_u64_reduce(out_sign));
    wb.set(rw.out.exp, idx, Fp::from_u64_reduce(out_exp));
    wb.set(rw.out.frac, idx, Fp::from_u64_reduce(out_frac));
    wb.set(rw.out.is_zero, idx, Fp::from_u64_reduce(out_is_zero));
    wb.set(rw.out.sig, idx, Fp::from_u64_reduce(out_sig));
    wb.set(rw.out.bits, idx, Fp::from_u64_reduce(u64::from(out_bits_u16)));
    Ok(out_bits_u16)
}

// ============================================================================
// Single-element alignment to `mu`, `bf16_add`/`bf16_sub`, and `bf16_mul`
// ============================================================================

/// Allocated columns aligning one `Bf16Wire` to a target exponent `mu_expr >= x.exp` via
/// `ALIGN_DELTA_TABLE`.
#[derive(Debug, Clone)]
pub struct AlignElemWire {
    /// Optional gated significand `active * x.sig` (handles `High`/`Low` wires on inactive lanes).
    pub sig_eff: Option<ColId>,
    /// `delta = active * (mu - x.exp)` in `[0, 254]`.
    pub delta: ColId,
    /// `1_{delta <= 16}` from `ALIGN_DELTA_TABLE`.
    pub br_lshift: ColId,
    /// `1_{17 <= delta <= 23}` from `ALIGN_DELTA_TABLE`.
    pub br_rshift: ColId,
    /// `2^(16 - delta)` if `delta <= 16`, else `0`.
    pub pow2_lshift: ColId,
    /// `2^(delta - 16)` if `17 <= delta <= 23`, else `0`.
    pub pow2_rshift: ColId,
    /// Truncating right-shift quotient `q_rshift in [0, 128)`.
    pub q_rshift: ColId,
    /// Range check for `q_rshift`.
    pub q_rshift_bits: UBitsWire,
    /// Truncating right-shift remainder `r_rshift in [0, 128)`.
    pub r_rshift: ColId,
    /// Range check for `r_rshift`.
    pub r_rshift_bits: UBitsWire,
    /// `br_rshift * (pow2_rshift - 1 - r_rshift)` in `[0, 128)`.
    pub r_slack: ColId,
    /// Range check for `r_slack`.
    pub r_slack_bits: UBitsWire,
    /// Unsigned aligned magnitude `mag_m`.
    pub mag_m: ColId,
    /// Signed aligned mantissa `m = (1 - 2 * sign) * mag_m`.
    pub aligned: ColId,
}

/// Aligns a `Bf16Wire` onto `mu_expr` (`mu >= x.exp` on active lanes), producing `aligned`
/// (`|m| <= 16_711_680 < 2^24`, `0` on inactive lanes or when `x == 0`).
pub fn add_align_elem(
    cs: &mut CircuitSpec,
    x: Bf16Wire,
    mu_expr: &PolyExpr,
    active_pub: Option<PubId>,
) -> Result<AlignElemWire, IopError> {
    let tid = cs.align_delta_table_id();
    let sig_eff = if let Some(pid) = active_pub {
        let se = cs.alloc_full();
        cs.add_constraint(
            PolyExpr::fp(se.0).sub(&PolyExpr::pub_col(pid.0).mul(&PolyExpr::fp(x.sig.0))),
        );
        Some(se)
    } else {
        None
    };

    let delta = cs.alloc_full();
    let br_lshift = cs.alloc_full();
    let br_rshift = cs.alloc_full();
    let pow2_lshift = cs.alloc_full();
    let pow2_rshift = cs.alloc_full();

    let diff = mu_expr.sub(&PolyExpr::fp(x.exp.0));
    if let Some(pid) = active_pub {
        cs.add_constraint(PolyExpr::fp(delta.0).sub(&PolyExpr::pub_col(pid.0).mul(&diff)));
    } else {
        cs.add_constraint(PolyExpr::fp(delta.0).sub(&diff));
    }
    cs.add_lookup(
        tid,
        vec![delta, br_lshift, br_rshift, pow2_lshift, pow2_rshift],
        None,
    )?;

    let q_rshift = cs.alloc_full();
    let r_rshift = cs.alloc_full();
    let r_slack = cs.alloc_full();
    let q_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(q_rshift.0), 7)?;
    let r_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(r_rshift.0), 7)?;
    let r_slack_bits = add_u_bits_check(cs, &PolyExpr::fp(r_slack.0), 7)?;

    let brr = PolyExpr::fp(br_rshift.0);
    let sig_e = match sig_eff {
        Some(se) => PolyExpr::fp(se.0),
        None => PolyExpr::fp(x.sig.0),
    };
    let p2r = PolyExpr::fp(pow2_rshift.0);
    let qr = PolyExpr::fp(q_rshift.0);
    let rr = PolyExpr::fp(r_rshift.0);
    // br_rshift * (sig_eff - q_rshift * pow2_rshift - r_rshift) == 0  (deg 3!)
    cs.add_constraint(brr.mul(&sig_e.sub(&qr.mul(&p2r)).sub(&rr)));
    cs.add_constraint(
        PolyExpr::fp(r_slack.0).sub(&brr.mul(&p2r.sub(&PolyExpr::const_fp(Fp::ONE)).sub(&rr))),
    );
    cs.add_constraint(brr.one_minus().mul(&qr));
    cs.add_constraint(brr.one_minus().mul(&rr));

    let mag_m = cs.alloc_full();
    let aligned = cs.alloc_full();
    // mag_m == sig_eff * pow2_lshift + q_rshift  (deg 2!)
    cs.add_constraint(
        PolyExpr::fp(mag_m.0).sub(&sig_e.mul(&PolyExpr::fp(pow2_lshift.0)).add(&qr)),
    );
    // aligned == (1 - 2 * sign) * mag_m  (deg 2!)
    let sign_factor = PolyExpr::const_fp(Fp::ONE).sub(&PolyExpr::fp(x.sign.0).scale_fp(Fp::TWO));
    cs.add_constraint(PolyExpr::fp(aligned.0).sub(&sign_factor.mul(&PolyExpr::fp(mag_m.0))));

    Ok(AlignElemWire {
        sig_eff,
        delta,
        br_lshift,
        br_rshift,
        pow2_lshift,
        pow2_rshift,
        q_rshift,
        q_rshift_bits,
        r_rshift,
        r_rshift_bits,
        r_slack,
        r_slack_bits,
        mag_m,
        aligned,
    })
}

/// Populates witness columns of `AlignElemWire` at `idx`, returning the exact signed aligned `i32`.
pub fn fill_align_elem(
    wb: &mut WitnessBuilder,
    aw: &AlignElemWire,
    idx: usize,
    x_bits: u16,
    mu: u8,
    active: bool,
) -> Result<i32, IopError> {
    if !bf16_is_canonical(x_bits) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_align_elem non-canonical BF16: 0x{x_bits:04X}"
        )));
    }
    let sign = (x_bits >> 15) & 1;
    let exp = ((x_bits >> 7) & 0xFF) as u8;
    let raw_sig = if x_bits == 0 { 0u64 } else { u64::from(128 + (x_bits & 0x7F)) };
    let sig_eff_val = if active { raw_sig } else { 0 };
    if let Some(se) = aw.sig_eff {
        wb.set(se, idx, Fp::from_u64_reduce(sig_eff_val));
    }
    let delta: u64 = if active {
        if mu < exp {
            return Err(IopError::DimensionMismatch(format!(
                "fill_align_elem mu={mu} < exp={exp}"
            )));
        }
        u64::from(mu - exp)
    } else {
        0
    };
    let (br_l, br_r, p2l, p2r) = if delta <= 16 {
        (1u64, 0u64, 1u64 << (16 - delta), 0u64)
    } else if delta <= 23 {
        (0u64, 1u64, 0u64, 1u64 << (delta - 16))
    } else {
        (0u64, 0u64, 0u64, 0u64)
    };
    wb.set(aw.delta, idx, Fp::from_u64_reduce(delta));
    wb.set(aw.br_lshift, idx, Fp::from_u64_reduce(br_l));
    wb.set(aw.br_rshift, idx, Fp::from_u64_reduce(br_r));
    wb.set(aw.pow2_lshift, idx, Fp::from_u64_reduce(p2l));
    wb.set(aw.pow2_rshift, idx, Fp::from_u64_reduce(p2r));

    let (qr, rr, rs) = if br_r == 1 {
        let qv = sig_eff_val / p2r;
        let rv = sig_eff_val % p2r;
        (qv, rv, p2r - 1 - rv)
    } else {
        (0, 0, 0)
    };
    wb.set(aw.q_rshift, idx, Fp::from_u64_reduce(qr));
    fill_u_bits(wb, &aw.q_rshift_bits, idx, qr)?;
    wb.set(aw.r_rshift, idx, Fp::from_u64_reduce(rr));
    fill_u_bits(wb, &aw.r_rshift_bits, idx, rr)?;
    wb.set(aw.r_slack, idx, Fp::from_u64_reduce(rs));
    fill_u_bits(wb, &aw.r_slack_bits, idx, rs)?;

    let mag_m = sig_eff_val * p2l + qr;
    let aligned_i32 = if sign != 0 {
        -(mag_m as i32)
    } else {
        mag_m as i32
    };
    wb.set(aw.mag_m, idx, Fp::from_u64_reduce(mag_m));
    wb.set(aw.aligned, idx, Fp::from_signed_i64(i64::from(aligned_i32))?);
    Ok(aligned_i32)
}

/// Allocated columns for canonical `bf16_add(a, b)` or `bf16_sub(a, b)`.
#[derive(Debug, Clone)]
pub struct Bf16AddWire {
    /// Whether this wire computes `a - b` instead of `a + b`.
    pub subtract: bool,
    /// `e_max = active * max(a.exp, b.exp)` in `[0, 254]`.
    pub e_max: ColId,
    /// Range check `e_max in [0, 254]`.
    pub e_max_bound: LeBoundWire,
    /// Alignment of `a` to `e_max`.
    pub align_a: AlignElemWire,
    /// Alignment of `b` to `e_max`.
    pub align_b: AlignElemWire,
    /// Single-round RNE back to canonical `BF16` (`B = 2^25 - 1`).
    pub round: RoundRneWire,
}

/// Adds canonical `bf16_add(a, b)` (or `bf16_sub(a, b)` when `subtract == true`) to `cs`.
pub fn add_bf16_add(
    cs: &mut CircuitSpec,
    a: Bf16Wire,
    b: Bf16Wire,
    subtract: bool,
    active_pub: Option<PubId>,
) -> Result<Bf16AddWire, IopError> {
    let e_max = cs.alloc_full();
    let e_max_bound = add_le_bound_check(cs, &PolyExpr::fp(e_max.0), 254)?;
    if let Some(pid) = active_pub {
        cs.add_constraint(PolyExpr::pub_col(pid.0).one_minus().mul(&PolyExpr::fp(e_max.0)));
    }
    let align_a = add_align_elem(cs, a, &PolyExpr::fp(e_max.0), active_pub)?;
    let align_b = add_align_elem(cs, b, &PolyExpr::fp(e_max.0), active_pub)?;
    // Exact max attainment: da * db == 0 (since da >= 0 and db >= 0 are forced by ALIGN_DELTA_TABLE).
    cs.add_constraint(PolyExpr::fp(align_a.delta.0).mul(&PolyExpr::fp(align_b.delta.0)));

    let sum_expr = if subtract {
        PolyExpr::fp(align_a.aligned.0).sub(&PolyExpr::fp(align_b.aligned.0))
    } else {
        PolyExpr::fp(align_a.aligned.0).add(&PolyExpr::fp(align_b.aligned.0))
    };
    // e_max in [0, 254] => exp2 = e_max - 150 in [-150, 104] subset [-512, 511].
    let exp2_expr = PolyExpr::fp(e_max.0).sub(&PolyExpr::const_u64(150));
    let round = add_round_rne(
        cs,
        &sum_expr,
        &exp2_expr,
        (1u64 << 25) - 1,
        active_pub,
        false,
    )?;

    Ok(Bf16AddWire {
        subtract,
        e_max,
        e_max_bound,
        align_a,
        align_b,
        round,
    })
}

/// Populates witness columns of `Bf16AddWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_bf16_add(
    wb: &mut WitnessBuilder,
    aw: &Bf16AddWire,
    idx: usize,
    a_bits: u16,
    b_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if !bf16_is_canonical(a_bits) || !bf16_is_canonical(b_bits) {
        return Err(IopError::DimensionMismatch(
            "fill_bf16_add non-canonical input".into(),
        ));
    }
    let ea = ((a_bits >> 7) & 0xFF) as u8;
    let eb = ((b_bits >> 7) & 0xFF) as u8;
    let e_max = if active { ea.max(eb) } else { 0 };
    wb.set(aw.e_max, idx, Fp::from_u64_reduce(u64::from(e_max)));
    fill_le_bound(wb, &aw.e_max_bound, idx, u64::from(e_max))?;
    let ma = fill_align_elem(wb, &aw.align_a, idx, a_bits, e_max, active)?;
    let mb = fill_align_elem(wb, &aw.align_b, idx, b_bits, e_max, active)?;
    let sum = if aw.subtract {
        i128::from(ma) - i128::from(mb)
    } else {
        i128::from(ma) + i128::from(mb)
    };
    fill_round_rne(wb, &aw.round, idx, sum, i32::from(e_max) - 150, active)
}

/// Allocated columns for canonical `bf16_mul(a, b)` (`docs/spec.md` Section 3.1.1 item 5).
#[derive(Debug, Clone)]
pub struct Bf16MulWire {
    /// Product sign `s_a + s_b - 2 * s_a * s_b`.
    pub sign_p: ColId,
    /// Product magnitude `sig_a * sig_b` (`0..=65_025`).
    pub prod_mag: ColId,
    /// Signed product `(1 - 2 * sign_p) * prod_mag`.
    pub signed_prod: ColId,
    /// Single-round RNE back to canonical `BF16` (`B = 2^16 - 1`).
    pub round: RoundRneWire,
}

/// Adds normative `bf16_mul(a, b)` (`B = 2^16 - 1`, `exp2 = e_a + e_b - 268`) to `cs`.
pub fn add_bf16_mul(
    cs: &mut CircuitSpec,
    a: Bf16Wire,
    b: Bf16Wire,
    active_pub: Option<PubId>,
) -> Result<Bf16MulWire, IopError> {
    let sign_p = cs.alloc_full();
    let prod_mag = cs.alloc_full();
    let signed_prod = cs.alloc_full();

    let sa = PolyExpr::fp(a.sign.0);
    let sb = PolyExpr::fp(b.sign.0);
    // sign_p == sa + sb - 2 * sa * sb  (deg 2!)
    cs.add_constraint(
        PolyExpr::fp(sign_p.0).sub(&sa.add(&sb).sub(&sa.mul(&sb).scale_fp(Fp::TWO))),
    );
    // prod_mag == sig_a * sig_b  (deg 2!)
    cs.add_constraint(
        PolyExpr::fp(prod_mag.0).sub(&PolyExpr::fp(a.sig.0).mul(&PolyExpr::fp(b.sig.0))),
    );
    // signed_prod == (1 - 2 * sign_p) * prod_mag  (deg 2!)
    let sp_factor = PolyExpr::const_fp(Fp::ONE).sub(&PolyExpr::fp(sign_p.0).scale_fp(Fp::TWO));
    cs.add_constraint(
        PolyExpr::fp(signed_prod.0).sub(&sp_factor.mul(&PolyExpr::fp(prod_mag.0))),
    );

    // e_a, e_b in [0, 254] => e_a + e_b - 268 in [-268, 240] subset [-512, 511].
    let exp2_expr = PolyExpr::fp(a.exp.0)
        .add(&PolyExpr::fp(b.exp.0))
        .sub(&PolyExpr::const_u64(268));
    let round = add_round_rne(
        cs,
        &PolyExpr::fp(signed_prod.0),
        &exp2_expr,
        (1u64 << 16) - 1,
        active_pub,
        false,
    )?;

    Ok(Bf16MulWire {
        sign_p,
        prod_mag,
        signed_prod,
        round,
    })
}

/// Populates witness columns of `Bf16MulWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_bf16_mul(
    wb: &mut WitnessBuilder,
    mw: &Bf16MulWire,
    idx: usize,
    a_bits: u16,
    b_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if !bf16_is_canonical(a_bits) || !bf16_is_canonical(b_bits) {
        return Err(IopError::DimensionMismatch(
            "fill_bf16_mul non-canonical input".into(),
        ));
    }
    let sa = u64::from(a_bits >> 15);
    let sb = u64::from(b_bits >> 15);
    let ea = i32::from((a_bits >> 7) & 0xFF);
    let eb = i32::from((b_bits >> 7) & 0xFF);
    let sig_a = if a_bits == 0 { 0u64 } else { u64::from(128 + (a_bits & 0x7F)) };
    let sig_b = if b_bits == 0 { 0u64 } else { u64::from(128 + (b_bits & 0x7F)) };
    let sign_p = sa ^ sb;
    let prod_mag = sig_a * sig_b;
    let signed_prod: i128 = if sign_p != 0 {
        -i128::from(prod_mag)
    } else {
        i128::from(prod_mag)
    };
    wb.set(mw.sign_p, idx, Fp::from_u64_reduce(sign_p));
    wb.set(mw.prod_mag, idx, Fp::from_u64_reduce(prod_mag));
    wb.set(mw.signed_prod, idx, Fp::from_signed_i128(signed_prod)?);
    fill_round_rne(wb, &mw.round, idx, signed_prod, ea + eb - 268, active)
}

// ============================================================================
// Standalone Prover/Verifier APIs (`round_rne`, `bf16_add`, `bf16_mul`, `row_alignment`)
// ============================================================================

/// Specification for a standalone `round_rne` IOP proof over `2^num_vars` elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundRneSpec {
    /// Log2 domain length (`len == 2^num_vars`).
    pub num_vars: usize,
    /// Number of active elements (`0..active_len`; lanes `>= active_len` are zero-padded).
    pub active_len: usize,
    /// Call-site absolute magnitude bound `B in 1..=MAX_ROUND_RNE_BOUND`.
    pub bound: u64,
}

impl RoundRneSpec {
    /// Validates dimensions and bound.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.num_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(self.num_vars));
        }
        let limit = 1usize << self.num_vars;
        if self.active_len == 0 || self.active_len > limit {
            return Err(IopError::DimensionMismatch(format!(
                "RoundRneSpec active_len {} outside 1..={limit}",
                self.active_len
            )));
        }
        if self.bound == 0 || self.bound > MAX_ROUND_RNE_BOUND {
            return Err(IopError::DimensionMismatch(format!(
                "RoundRneSpec bound {} outside 1..={MAX_ROUND_RNE_BOUND}",
                self.bound
            )));
        }
        Ok(())
    }
}

/// Handle indices for a standalone `RoundRne` circuit.
#[derive(Debug, Clone)]
pub struct RoundRneCircuit {
    /// Deterministic circuit specification (identical for prover and verifier).
    pub circuit: CircuitSpec,
    /// Input signed value column `val`.
    pub val_col: ColId,
    /// Input signed exponent column `exp2` (in `[-512, 511]`).
    pub exp2_col: ColId,
    /// Internal `round_rne` gadget wires (includes `out.bits`).
    pub wire: RoundRneWire,
}

/// Builds the deterministic `RoundRneCircuit` for `spec`.
pub fn build_round_rne_circuit(spec: &RoundRneSpec) -> Result<RoundRneCircuit, IopError> {
    spec.validate()?;
    let mut cs = CircuitSpec::new(spec.num_vars, 0)?;
    let val_col = cs.alloc_full();
    let exp2_col = cs.alloc_full();
    let active_pub = if spec.active_len < (1usize << spec.num_vars) {
        let pid = cs.add_pub(PubColSpec::ColRange {
            lo: 0,
            hi: spec.active_len,
        });
        // Enforce E17 payload zero-padding on standalone val and exp2 inputs!
        let not_act = PolyExpr::pub_col(pid.0).one_minus();
        cs.add_constraint(not_act.mul(&PolyExpr::fp(val_col.0)));
        cs.add_constraint(not_act.mul(&PolyExpr::fp(exp2_col.0)));
        Some(pid)
    } else {
        None
    };
    let wire = add_round_rne(
        &mut cs,
        &PolyExpr::fp(val_col.0),
        &PolyExpr::fp(exp2_col.0),
        spec.bound,
        active_pub,
        true,
    )?;
    Ok(RoundRneCircuit {
        circuit: cs,
        val_col,
        exp2_col,
        wire,
    })
}

/// Proves `out_bits[i] = round_rne(vals[i], exp2s[i], spec.bound)` for `i < active_len` and `0`
/// for padded lanes, returning `(proof, cols, aux, out_bits)`.
pub fn prove_round_rne(
    spec: &RoundRneSpec,
    vals: &[i128],
    exp2s: &[i32],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(CircuitProof, Vec<MleFp>, CircuitAuxWitness, Vec<u16>), IopError> {
    let rc = build_round_rne_circuit(spec)?;
    if vals.len() != spec.active_len || exp2s.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(
            "prove_round_rne input slice length != active_len".into(),
        ));
    }
    let mut wb = WitnessBuilder::for_circuit(&rc.circuit);
    let len = wb.full_len();
    let mut out_bits = Vec::with_capacity(spec.active_len);
    for idx in 0..len {
        let active = idx < spec.active_len;
        let v = if active { vals[idx] } else { 0 };
        let e2 = if active { exp2s[idx] } else { 0 };
        wb.set(rc.val_col, idx, Fp::from_signed_i128(v)?);
        wb.set(rc.exp2_col, idx, Fp::from_signed_i64(i64::from(e2))?);
        let b = fill_round_rne(&mut wb, &rc.wire, idx, v, e2, active)?;
        if active {
            out_bits.push(b);
        }
    }
    let cols = wb.finish()?;
    let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
    let (proof, aux) = prove_circuit(&rc.circuit, &cols, &coms, statement_binding, transcript)?;
    Ok((proof, cols, aux, out_bits))
}

/// Verifies a standalone `RoundRne` proof directly against witness columns and auxiliary witnesses.
pub fn verify_round_rne_against_witnesses(
    spec: &RoundRneSpec,
    proof: &CircuitProof,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    let rc = build_round_rne_circuit(spec)?;
    verify_circuit_against_witnesses(&rc.circuit, proof, cols, aux, statement_binding, transcript)
}

/// Specification for standalone `bf16_add`, `bf16_sub`, or `bf16_mul` over `2^num_vars` elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16BinOpSpec {
    /// Log2 domain length.
    pub num_vars: usize,
    /// Number of active lanes (`0..active_len`; padded lanes constrained to `0`).
    pub active_len: usize,
}

impl Bf16BinOpSpec {
    /// Validates domain dimensions.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.num_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(self.num_vars));
        }
        let limit = 1usize << self.num_vars;
        if self.active_len == 0 || self.active_len > limit {
            return Err(IopError::DimensionMismatch(format!(
                "Bf16BinOpSpec active_len {} outside 1..={limit}",
                self.active_len
            )));
        }
        Ok(())
    }
}

/// Deterministic `bf16_add` / `bf16_sub` circuit handles.
#[derive(Debug, Clone)]
pub struct Bf16AddCircuit {
    /// Deterministic circuit spec.
    pub circuit: CircuitSpec,
    /// Canonical decomposition of operand `a`.
    pub a: Bf16DecompWire,
    /// Canonical decomposition of operand `b`.
    pub b: Bf16DecompWire,
    /// Adder wire (output in `add.round.out`).
    pub add: Bf16AddWire,
}

/// Builds the deterministic `bf16_add` (or `bf16_sub`) circuit for `spec`, with optional
/// per-operand input zero-padding closure (`zero_pad_a`, `zero_pad_b`).
///
/// Setting `zero_pad_b = false` allows `E02` (`wte + wpe`) to share the committed `wpe`
/// table directly from `vk.bin` (where `wpe[1023]` is a genuine non-zero checkpoint parameter)
/// while still validating canonical `BF16` everywhere and strictly zeroing the addition output
/// on inactive slots.
pub fn build_bf16_add_circuit_with_input_masking(
    spec: &Bf16BinOpSpec,
    subtract: bool,
    zero_pad_a: bool,
    zero_pad_b: bool,
) -> Result<Bf16AddCircuit, IopError> {
    spec.validate()?;
    let mut cs = CircuitSpec::new(spec.num_vars, 0)?;
    let active_pub = if spec.active_len < (1usize << spec.num_vars) {
        Some(cs.add_pub(PubColSpec::ColRange {
            lo: 0,
            hi: spec.active_len,
        }))
    } else {
        None
    };
    let a_bits = cs.alloc_full();
    let b_bits = cs.alloc_full();
    let a = add_bf16_canonical(
        &mut cs,
        a_bits,
        if zero_pad_a { active_pub } else { None },
        false,
    )?;
    let b = add_bf16_canonical(
        &mut cs,
        b_bits,
        if zero_pad_b { active_pub } else { None },
        false,
    )?;
    let add = add_bf16_add(&mut cs, a.wire, b.wire, subtract, active_pub)?;
    Ok(Bf16AddCircuit {
        circuit: cs,
        a,
        b,
        add,
    })
}

/// Builds the deterministic `bf16_add` (or `bf16_sub`) circuit for `spec` with both input
/// operands zero-closed on padded lanes.
pub fn build_bf16_add_circuit(
    spec: &Bf16BinOpSpec,
    subtract: bool,
) -> Result<Bf16AddCircuit, IopError> {
    build_bf16_add_circuit_with_input_masking(spec, subtract, true, true)
}

/// Proves elementwise `bf16_add` (or `bf16_sub` when `subtract == true`).
pub fn prove_bf16_add(
    spec: &Bf16BinOpSpec,
    a_vals: &[u16],
    b_vals: &[u16],
    subtract: bool,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(CircuitProof, Vec<MleFp>, CircuitAuxWitness, Vec<u16>), IopError> {
    let ac = build_bf16_add_circuit(spec, subtract)?;
    if a_vals.len() != spec.active_len || b_vals.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(
            "prove_bf16_add input length != active_len".into(),
        ));
    }
    let mut wb = WitnessBuilder::for_circuit(&ac.circuit);
    let len = wb.full_len();
    let mut out = Vec::with_capacity(spec.active_len);
    for idx in 0..len {
        let active = idx < spec.active_len;
        let av = if active { a_vals[idx] } else { 0 };
        let bv = if active { b_vals[idx] } else { 0 };
        fill_bf16_canonical(&mut wb, &ac.a, idx, av)?;
        fill_bf16_canonical(&mut wb, &ac.b, idx, bv)?;
        let ov = fill_bf16_add(&mut wb, &ac.add, idx, av, bv, active)?;
        if active {
            out.push(ov);
        }
    }
    let cols = wb.finish()?;
    let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
    let (proof, aux) = prove_circuit(&ac.circuit, &cols, &coms, statement_binding, transcript)?;
    Ok((proof, cols, aux, out))
}

/// Verifies a `bf16_add` / `bf16_sub` proof directly against witness columns and auxiliary witnesses.
pub fn verify_bf16_add_against_witnesses(
    spec: &Bf16BinOpSpec,
    subtract: bool,
    proof: &CircuitProof,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    let ac = build_bf16_add_circuit(spec, subtract)?;
    verify_circuit_against_witnesses(&ac.circuit, proof, cols, aux, statement_binding, transcript)
}

/// Deterministic `bf16_mul` circuit handles.
#[derive(Debug, Clone)]
pub struct Bf16MulCircuit {
    /// Deterministic circuit spec.
    pub circuit: CircuitSpec,
    /// Canonical decomposition of operand `a`.
    pub a: Bf16DecompWire,
    /// Canonical decomposition of operand `b`.
    pub b: Bf16DecompWire,
    /// Multiplier wire (output in `mul.round.out`).
    pub mul: Bf16MulWire,
}

/// Builds the deterministic `bf16_mul` circuit for `spec`.
pub fn build_bf16_mul_circuit(spec: &Bf16BinOpSpec) -> Result<Bf16MulCircuit, IopError> {
    spec.validate()?;
    let mut cs = CircuitSpec::new(spec.num_vars, 0)?;
    let active_pub = if spec.active_len < (1usize << spec.num_vars) {
        Some(cs.add_pub(PubColSpec::ColRange {
            lo: 0,
            hi: spec.active_len,
        }))
    } else {
        None
    };
    let a_bits = cs.alloc_full();
    let b_bits = cs.alloc_full();
    let a = add_bf16_canonical(&mut cs, a_bits, active_pub, false)?;
    let b = add_bf16_canonical(&mut cs, b_bits, active_pub, false)?;
    let mul = add_bf16_mul(&mut cs, a.wire, b.wire, active_pub)?;
    Ok(Bf16MulCircuit {
        circuit: cs,
        a,
        b,
        mul,
    })
}

/// Proves elementwise `bf16_mul(a, b)`.
pub fn prove_bf16_mul(
    spec: &Bf16BinOpSpec,
    a_vals: &[u16],
    b_vals: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(CircuitProof, Vec<MleFp>, CircuitAuxWitness, Vec<u16>), IopError> {
    let mc = build_bf16_mul_circuit(spec)?;
    if a_vals.len() != spec.active_len || b_vals.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(
            "prove_bf16_mul input length != active_len".into(),
        ));
    }
    let mut wb = WitnessBuilder::for_circuit(&mc.circuit);
    let len = wb.full_len();
    let mut out = Vec::with_capacity(spec.active_len);
    for idx in 0..len {
        let active = idx < spec.active_len;
        let av = if active { a_vals[idx] } else { 0 };
        let bv = if active { b_vals[idx] } else { 0 };
        fill_bf16_canonical(&mut wb, &mc.a, idx, av)?;
        fill_bf16_canonical(&mut wb, &mc.b, idx, bv)?;
        let ov = fill_bf16_mul(&mut wb, &mc.mul, idx, av, bv, active)?;
        if active {
            out.push(ov);
        }
    }
    let cols = wb.finish()?;
    let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
    let (proof, aux) = prove_circuit(&mc.circuit, &cols, &coms, statement_binding, transcript)?;
    Ok((proof, cols, aux, out))
}

/// Verifies a `bf16_mul` proof directly against witness columns and auxiliary witnesses.
pub fn verify_bf16_mul_against_witnesses(
    spec: &Bf16BinOpSpec,
    proof: &CircuitProof,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    let mc = build_bf16_mul_circuit(spec)?;
    verify_circuit_against_witnesses(&mc.circuit, proof, cols, aux, statement_binding, transcript)
}

// ============================================================================
// Row Alignment (`BFP24` activation rows with exact `mu_i = max_k e_{i,k}`)
// ============================================================================

/// Specification for 2D `BFP24` row alignment (`real_rows x real_cols` placed at rows
/// `row_offset..row_offset + real_rows` inside `2^row_vars x 2^col_vars`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowAlignmentSpec {
    /// Starting row index inside `0..2^row_vars` (`0` for `ln_1`/`ln_2`, `511` for `E14` `ln_f`).
    pub row_offset: usize,
    /// Active row count (`>= 1`).
    pub real_rows: usize,
    /// Active column count (`>= 1`).
    pub real_cols: usize,
    /// Padded row variables (`2^row_vars >= row_offset + real_rows`).
    pub row_vars: usize,
    /// Padded column variables (`2^col_vars >= real_cols`).
    pub col_vars: usize,
    /// When `true`, omits `(1 - I_active) * x.bits == 0` on the shared input column so a full
    /// upstream tensor that is legitimately non-zero off-window (such as Layer 11's `X^(12)`
    /// feeding `E14` `ln_f` on rows `[511, 1023)`) can share ONE commitment directly while
    /// canonical `BF16` is still enforced everywhere and ALL outputs/intermediates remain gated
    /// and zeroed off-window.
    pub shared_unmasked_input: bool,
}

impl RowAlignmentSpec {
    /// Validates shape and power-of-two bounds.
    pub fn validate(&self) -> Result<(), IopError> {
        let total = self
            .row_vars
            .checked_add(self.col_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total));
        }
        let row_hi = self
            .row_offset
            .checked_add(self.real_rows)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if self.real_rows == 0
            || self.real_cols == 0
            || row_hi > (1usize << self.row_vars)
            || self.real_cols > (1usize << self.col_vars)
        {
            return Err(IopError::DimensionMismatch(
                "RowAlignmentSpec real dims outside padded hypercube".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic row-alignment circuit handles (reused by `LayerNorm`).
#[derive(Debug, Clone)]
pub struct RowAlignmentWire {
    /// Row-domain `mu[t]` column (`Full` in `row_circuit`).
    pub row_mu: ColId,
    /// Range check `mu[t] in [0, 254]` in `row_circuit`.
    pub row_mu_bound: LeBoundWire,
    /// Cell-domain `High`-scope wire referencing `row_mu`.
    pub cell_mu_high: ColId,
    /// Cell-domain canonical decomposition of input `X[t, k]`.
    pub x: Bf16DecompWire,
    /// Cell-domain boolean attainment selector `is_max[t, k]`.
    pub is_max: ColId,
    /// Cell-domain element alignment wire (aligned output in `align.aligned`).
    pub align: AlignElemWire,
}

/// Appends row-alignment columns, constraints, cross-domain wiring, and `RowSum(is_max) == I_row`
/// directly into an existing `DualDomainSpec`.
pub fn add_row_alignment_to_dual(
    spec: &RowAlignmentSpec,
    dual: &mut DualDomainSpec,
    row_active_pub: PubId,
    cell_active_pub: PubId,
    x_bits_col: ColId,
) -> Result<RowAlignmentWire, IopError> {
    spec.validate()?;
    let row_cs = &mut dual.row_circuit;
    let cell_cs = &mut dual.cell_circuit;
    let high_wires = &mut dual.high_wires;
    let row_sums = &mut dual.row_sums;
    // Row domain: mu[t] in [0, 254], zero on inactive rows.
    let row_mu = row_cs.alloc_full();
    let row_mu_bound = add_le_bound_check(row_cs, &PolyExpr::fp(row_mu.0), 254)?;
    row_cs.add_constraint(
        PolyExpr::pub_col(row_active_pub.0)
            .one_minus()
            .mul(&PolyExpr::fp(row_mu.0)),
    );

    // Cell domain: wire mu[t] as High column, decompose X[t, k], align, and enforce attainment.
    let cell_mu_high = cell_cs.alloc_high();
    high_wires.push(CrossDomainWire {
        cell_col: cell_mu_high,
        source_col: row_mu,
    });

    let x = add_bf16_canonical(
        cell_cs,
        x_bits_col,
        if spec.shared_unmasked_input {
            None
        } else {
            Some(cell_active_pub)
        },
        false,
    )?;
    let align = add_align_elem(
        cell_cs,
        x.wire,
        &PolyExpr::fp(cell_mu_high.0),
        Some(cell_active_pub),
    )?;

    let is_max = cell_cs.alloc_full();
    cell_cs.add_bool(is_max);
    // Padding closure: (1 - I_active) * is_max == 0
    cell_cs.add_constraint(
        PolyExpr::pub_col(cell_active_pub.0)
            .one_minus()
            .mul(&PolyExpr::fp(is_max.0)),
    );
    // Attainment: is_max * delta == 0 (so wherever is_max == 1, mu == exp!)
    cell_cs.add_constraint(PolyExpr::fp(is_max.0).mul(&PolyExpr::fp(align.delta.0)));

    // Row-sum identity: sum_k is_max[t, k] == I_row[t] (1_{row_offset <= t < row_offset + real_rows})
    row_sums.push(RowSumIdentity {
        cell_col: is_max,
        rhs_row_cols: Vec::new(),
        rhs_row_pubs: vec![(
            PubColSpec::ColRange {
                lo: spec.row_offset,
                hi: spec.row_offset + spec.real_rows,
            },
            Fp::ONE,
        )],
    });

    Ok(RowAlignmentWire {
        row_mu,
        row_mu_bound,
        cell_mu_high,
        x,
        is_max,
        align,
    })
}

/// Populates row and cell witnesses for `RowAlignmentWire` from dense unpadded `x_rows`
/// (`real_rows * real_cols`), zeroing off-window input cells.
pub fn fill_row_alignment(
    spec: &RowAlignmentSpec,
    wire: &RowAlignmentWire,
    row_wb: &mut WitnessBuilder,
    cell_wb: &mut WitnessBuilder,
    x_rows: &[u16],
) -> Result<(Vec<u8>, Vec<i32>), IopError> {
    if x_rows.len() != spec.real_rows * spec.real_cols {
        return Err(IopError::DimensionMismatch(
            "fill_row_alignment x_rows length mismatch".into(),
        ));
    }
    let padded_rows = 1usize << spec.row_vars;
    let padded_cols = 1usize << spec.col_vars;
    let mut x_full = vec![0u16; padded_rows * padded_cols];
    for r in 0..spec.real_rows {
        let dst = (spec.row_offset + r) * padded_cols;
        let src = r * spec.real_cols;
        x_full[dst..dst + spec.real_cols].copy_from_slice(&x_rows[src..src + spec.real_cols]);
    }
    fill_row_alignment_full(spec, wire, row_wb, cell_wb, &x_full)
}

/// Populates row and cell witnesses for `RowAlignmentWire` from a FULL padded canonical grid
/// `x_full` (`2^(row_vars + col_vars)`), preserving non-zero off-window input values when
/// `spec.shared_unmasked_input == true` (e.g., `E14` `ln_f` directly sharing Layer 11 `X^(12)`).
pub fn fill_row_alignment_full(
    spec: &RowAlignmentSpec,
    wire: &RowAlignmentWire,
    row_wb: &mut WitnessBuilder,
    cell_wb: &mut WitnessBuilder,
    x_full: &[u16],
) -> Result<(Vec<u8>, Vec<i32>), IopError> {
    let padded_rows = 1usize << spec.row_vars;
    let padded_cols = 1usize << spec.col_vars;
    if x_full.len() != padded_rows * padded_cols {
        return Err(IopError::DimensionMismatch(
            "fill_row_alignment_full x_full length mismatch".into(),
        ));
    }
    let mut mus = Vec::with_capacity(spec.real_rows);
    let mut aligned_out = Vec::with_capacity(spec.real_rows * spec.real_cols);

    let row_hi = spec.row_offset + spec.real_rows;
    for t in 0..padded_rows {
        let row_active = t >= spec.row_offset && t < row_hi;
        let (mu, max_k) = if row_active {
            let mut best_e = 0u8;
            let mut best_k = 0usize;
            for k in 0..spec.real_cols {
                let bits = x_full[(t << spec.col_vars) | k];
                if !bf16_is_canonical(bits) {
                    return Err(IopError::DimensionMismatch(format!(
                        "non-canonical BF16 at ({t}, {k}): 0x{bits:04X}"
                    )));
                }
                let e = ((bits >> 7) & 0xFF) as u8;
                if e > best_e {
                    best_e = e;
                    best_k = k;
                }
            }
            mus.push(best_e);
            (best_e, best_k)
        } else {
            (0u8, 0usize)
        };

        let mu_fp = Fp::from_u64_reduce(u64::from(mu));
        row_wb.set(wire.row_mu, t, mu_fp);
        fill_le_bound(row_wb, &wire.row_mu_bound, t, u64::from(mu))?;
        cell_wb.set(wire.cell_mu_high, t, mu_fp);

        for k in 0..padded_cols {
            let idx = (t << spec.col_vars) | k;
            let active = row_active && k < spec.real_cols;
            let bits = x_full[idx];
            if !active && !spec.shared_unmasked_input && bits != 0 {
                return Err(IopError::DimensionMismatch(format!(
                    "non-zero off-window input at ({t}, {k}) with shared_unmasked_input=false"
                )));
            }
            fill_bf16_canonical(cell_wb, &wire.x, idx, bits)?;
            let m = fill_align_elem(cell_wb, &wire.align, idx, bits, mu, active)?;
            let is_m = u64::from(active && k == max_k);
            cell_wb.set(wire.is_max, idx, Fp::from_u64_reduce(is_m));
            if active {
                aligned_out.push(m);
            }
        }
    }
    Ok((mus, aligned_out))
}

/// Deterministic standalone `RowAlignment` dual-domain circuit handles.
#[derive(Debug, Clone)]
pub struct RowAlignmentCircuit {
    /// Coupled 1D row + 2D cell dual-domain spec.
    pub dual: DualDomainSpec,
    /// Row-alignment wire handles.
    pub wire: RowAlignmentWire,
}

/// Builds the deterministic standalone `RowAlignmentCircuit` for `spec`.
pub fn build_row_alignment_circuit(spec: &RowAlignmentSpec) -> Result<RowAlignmentCircuit, IopError> {
    spec.validate()?;
    let mut row_cs = CircuitSpec::new(spec.row_vars, 0)?;
    let mut cell_cs = CircuitSpec::new(spec.col_vars, spec.row_vars)?;
    let row_hi = spec.row_offset + spec.real_rows;
    let row_act = row_cs.add_pub(PubColSpec::ColRange {
        lo: spec.row_offset,
        hi: row_hi,
    });
    let cell_act = cell_cs.add_pub(PubColSpec::ActiveRect {
        row_lo: spec.row_offset,
        row_hi,
        col_lo: 0,
        col_hi: spec.real_cols,
    });
    let x_bits = cell_cs.alloc_full();
    let mut dual = DualDomainSpec {
        row_circuit: row_cs,
        col_circuit: None,
        cell_circuit: cell_cs,
        high_wires: Vec::new(),
        low_wires: Vec::new(),
        row_sums: Vec::new(),
    };
    let wire = add_row_alignment_to_dual(spec, &mut dual, row_act, cell_act, x_bits)?;
    Ok(RowAlignmentCircuit { dual, wire })
}

/// Witness container for a proved `RowAlignment` instance.
#[derive(Debug, Clone)]
pub struct RowAlignmentWitness {
    /// 1D row witness columns.
    pub row_cols: Vec<MleFp>,
    /// 2D cell witness columns.
    pub cell_cols: Vec<MleFp>,
    /// Auxiliary `LogUp` witnesses.
    pub aux: DualDomainAuxWitness,
    /// Exact per-row max exponents `mu[t]`.
    pub mus: Vec<u8>,
    /// Exact aligned 24-bit signed mantissas (`real_rows * real_cols`).
    pub aligned: Vec<i32>,
}

/// Proves 2D `BFP24` row alignment with exact `mu_i = max_k e_{i,k}` attainment.
pub fn prove_row_alignment(
    spec: &RowAlignmentSpec,
    x_rows: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(DualDomainProof, RowAlignmentWitness), IopError> {
    let rc = build_row_alignment_circuit(spec)?;
    let mut row_wb = WitnessBuilder::for_circuit(&rc.dual.row_circuit);
    let mut cell_wb = WitnessBuilder::for_circuit(&rc.dual.cell_circuit);
    let (mus, aligned) = fill_row_alignment(spec, &rc.wire, &mut row_wb, &mut cell_wb, x_rows)?;
    let row_cols = row_wb.finish()?;
    let cell_cols = cell_wb.finish()?;
    let commitments = DualDomainCommitments {
        row_cols: row_cols.iter().map(MleFp::digest).collect(),
        col_cols: None,
        cell_cols: cell_cols.iter().map(MleFp::digest).collect(),
    };
    let (proof, aux) = prove_dual_domain(
        &rc.dual,
        &row_cols,
        None,
        &cell_cols,
        &commitments,
        statement_binding,
        transcript,
    )?;
    Ok((
        proof,
        RowAlignmentWitness {
            row_cols,
            cell_cols,
            aux,
            mus,
            aligned,
        },
    ))
}

/// Verifies a `RowAlignment` proof directly against witness columns and auxiliary witnesses.
pub fn verify_row_alignment_against_witnesses(
    spec: &RowAlignmentSpec,
    proof: &DualDomainProof,
    witness: &RowAlignmentWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<DualDomainOracleClaims, IopError> {
    let rc = build_row_alignment_circuit(spec)?;
    verify_dual_domain_against_witnesses(
        &rc.dual,
        proof,
        DualDomainWitnessRef {
            row_cols: &witness.row_cols,
            col_cols: None,
            cell_cols: &witness.cell_cols,
            aux: &witness.aux,
        },
        statement_binding,
        transcript,
    )
}

/// Locally checks that every `ZeroCheck` constraint vanishes on every boolean point AND every
/// `LogUp` query row appears in its public lookup table (fast O(2^n) helper used for exhaustive
/// full-domain circuit verification across all 162,562 nonlinearity inputs).
pub fn check_circuit_witness_locally(spec: &CircuitSpec, cols: &[MleFp]) -> Result<(), IopError> {
    validate_circuit_cols_shape(spec, cols)?;
    let zc = spec.zerocheck_spec();
    let (_, _) = zc.validate()?;
    let low_len = 1usize << spec.low_vars;
    let high_len = 1usize << spec.high_vars;
    let mut pub_mles_fp = Vec::with_capacity(spec.pub_cols.len());
    let mut pub_scopes = Vec::with_capacity(spec.pub_cols.len());
    for p in &spec.pub_cols {
        pub_scopes.push(p.scope());
        pub_mles_fp.push(p.materialize(spec.low_vars, spec.high_vars)?);
    }
    let pure_base: Vec<bool> = spec
        .constraints
        .iter()
        .map(PolyExpr::is_pure_base_field)
        .collect();
    let mut fp_pt = vec![Fp::ZERO; cols.len()];
    let mut pub_pt = vec![Fp::ZERO; pub_mles_fp.len()];
    let mut fp3_pt = vec![Fp3::ZERO; cols.len()];
    let mut pub3_pt = vec![Fp3::ZERO; pub_mles_fp.len()];
    for r in 0..high_len {
        for c in 0..low_len {
            let idx = (r << spec.low_vars) | c;
            for (i, (mle, &sc)) in cols.iter().zip(spec.col_scopes.iter()).enumerate() {
                fp_pt[i] = match sc {
                    ColScope::Full => mle.evals()[idx],
                    ColScope::High => mle.evals()[r],
                    ColScope::Low => mle.evals()[c],
                };
            }
            for (i, (pv, &sc)) in pub_mles_fp.iter().zip(pub_scopes.iter()).enumerate() {
                pub_pt[i] = match sc {
                    ColScope::Full => pv[idx],
                    ColScope::High => pv[r],
                    ColScope::Low => pv[c],
                };
            }
            for (ci, (expr, &is_base)) in spec.constraints.iter().zip(pure_base.iter()).enumerate() {
                let ok = if is_base {
                    expr.eval_fp_base(&fp_pt, &pub_pt).is_zero()
                } else {
                    for (dst, &v) in fp3_pt.iter_mut().zip(fp_pt.iter()) {
                        *dst = Fp3::from_base(v);
                    }
                    for (dst, &v) in pub3_pt.iter_mut().zip(pub_pt.iter()) {
                        *dst = Fp3::from_base(v);
                    }
                    expr.eval_fp3(&fp3_pt, &[], &pub3_pt).is_zero()
                };
                if !ok {
                    return Err(IopError::DimensionMismatch(format!(
                        "local circuit check failed at constraint {ci}, (row={r}, col={c})"
                    )));
                }
            }
        }
    }
    for (_, lu_spec, q_ids) in spec.logup_groups() {
        let q_mles: Vec<Vec<MleFp>> = q_ids
            .iter()
            .map(|ids| ids.iter().map(|c| cols[c.0].clone()).collect())
            .collect();
        let _ = compute_logup_multiplicities(&lu_spec, &q_mles)?;
    }
    Ok(())
}

/// Standalone canonical `BF16` + `ord_key` proof over `2^num_vars` elements (`0..active_len` active).
pub fn build_bf16_canonical_circuit(
    num_vars: usize,
    active_len: usize,
) -> Result<(CircuitSpec, Bf16DecompWire), IopError> {
    let mut cs = CircuitSpec::new(num_vars, 0)?;
    let limit = 1usize << num_vars;
    if active_len == 0 || active_len > limit {
        return Err(IopError::DimensionMismatch(
            "build_bf16_canonical_circuit active_len out of range".into(),
        ));
    }
    let active_pub = if active_len < limit {
        Some(cs.add_pub(PubColSpec::ColRange {
            lo: 0,
            hi: active_len,
        }))
    } else {
        None
    };
    let bits = cs.alloc_full();
    let dw = add_bf16_canonical(&mut cs, bits, active_pub, true)?;
    Ok((cs, dw))
}

#[cfg(test)]
pub(crate) fn forge_zerocheck_propagating_lie(
    spec: &ZeroCheckSpec,
    fp_cols: &[MleFp],
    fp3_cols: &[[MleFp; 3]],
    commitments: &ZeroCheckCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> ZeroCheckProof {
    let (num_vars, max_deg) = spec.validate().unwrap();
    let mut pub_mles_fp = Vec::with_capacity(spec.pub_cols.len());
    let mut pub_scopes = Vec::with_capacity(spec.pub_cols.len());
    for p in &spec.pub_cols {
        pub_scopes.push(p.scope());
        pub_mles_fp.push(p.materialize(spec.low_vars, spec.high_vars).unwrap());
    }

    absorb_zerocheck_header(transcript, spec, max_deg, commitments, statement_binding);
    let gamma = transcript.squeeze_fp3(b"zc_gamma");
    let r_eq_low = squeeze_vec(transcript, b"zc_r_eq_low", spec.low_vars);
    let r_eq_high = squeeze_vec(transcript, b"zc_r_eq_high", spec.high_vars);
    let g_pows = gamma_powers(gamma, spec.constraints.len());

    let mut eq_low = MleFp3::new(eq_table(&r_eq_low).unwrap()).unwrap();
    let mut eq_high = MleFp3::new(eq_table(&r_eq_high).unwrap()).unwrap();
    let mut w_fp: Vec<MleFp3> = fp_cols.iter().map(MleFp3::from_mle_fp).collect();
    let mut w_fp3: Vec<MleFp3> = fp3_cols
        .iter()
        .map(|l| join_limbs_to_mle_fp3(l).unwrap())
        .collect();
    let mut w_pub: Vec<MleFp3> = pub_mles_fp
        .into_iter()
        .map(|v| MleFp3::new(v.into_iter().map(Fp3::from_base).collect()).unwrap())
        .collect();

    absorb_sumcheck_header(transcript, num_vars, max_deg, Fp3::ZERO);

    let n_fp = w_fp.len();
    let n_fp3 = w_fp3.len();
    let n_pub = w_pub.len();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    let mut ys = vec![Fp3::ZERO; max_deg + 1];
    let mut fp_cur = vec![Fp3::ZERO; n_fp];
    let mut fp_step = vec![Fp3::ZERO; n_fp];
    let mut fp3_cur = vec![Fp3::ZERO; n_fp3];
    let mut fp3_step = vec![Fp3::ZERO; n_fp3];
    let mut pub_cur = vec![Fp3::ZERO; n_pub];
    let mut pub_step = vec![Fp3::ZERO; n_pub];
    let mut current_claim = Fp3::ZERO;
    let mut cur_low_len = 1usize << spec.low_vars;
    let mut cur_high_len = 1usize << spec.high_vars;

    for round in 0..num_vars {
        ys.fill(Fp3::ZERO);
        let binding_low = round < spec.low_vars;
        if binding_low {
            let half_low = cur_low_len / 2;
            let eq_h_ev = eq_high.evals();
            let eq_l_ev = eq_low.evals();
            for r in 0..cur_high_len {
                let eq_h_val = eq_h_ev[r];
                let row_off = r * cur_low_len;
                for m in 0..half_low {
                    let eq_l0 = eq_l_ev[2 * m];
                    let eq_l1 = eq_l_ev[2 * m + 1];
                    let mut eq_cur = eq_h_val * eq_l0;
                    let eq_step = eq_h_val * (eq_l1 - eq_l0);
                    for (i, (w, &sc)) in w_fp.iter().zip(spec.fp_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                fp_cur[i] = ev[row_off + 2 * m];
                                fp_step[i] = ev[row_off + 2 * m + 1] - fp_cur[i];
                            }
                            ColScope::High => {
                                fp_cur[i] = ev[r];
                                fp_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                fp_cur[i] = ev[2 * m];
                                fp_step[i] = ev[2 * m + 1] - fp_cur[i];
                            }
                        }
                    }
                    for (i, (w, &sc)) in w_fp3.iter().zip(spec.fp3_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                fp3_cur[i] = ev[row_off + 2 * m];
                                fp3_step[i] = ev[row_off + 2 * m + 1] - fp3_cur[i];
                            }
                            ColScope::High => {
                                fp3_cur[i] = ev[r];
                                fp3_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                fp3_cur[i] = ev[2 * m];
                                fp3_step[i] = ev[2 * m + 1] - fp3_cur[i];
                            }
                        }
                    }
                    for (i, (w, &sc)) in w_pub.iter().zip(pub_scopes.iter()).enumerate() {
                        let ev = w.evals();
                        match sc {
                            ColScope::Full => {
                                pub_cur[i] = ev[row_off + 2 * m];
                                pub_step[i] = ev[row_off + 2 * m + 1] - pub_cur[i];
                            }
                            ColScope::High => {
                                pub_cur[i] = ev[r];
                                pub_step[i] = Fp3::ZERO;
                            }
                            ColScope::Low => {
                                pub_cur[i] = ev[2 * m];
                                pub_step[i] = ev[2 * m + 1] - pub_cur[i];
                            }
                        }
                    }
                    for y_slot in &mut ys {
                        *y_slot += eq_cur
                            * eval_batched_constraints(
                                &spec.constraints,
                                &g_pows,
                                &fp_cur,
                                &fp3_cur,
                                &pub_cur,
                            );
                        eq_cur += eq_step;
                        for i in 0..n_fp {
                            fp_cur[i] += fp_step[i];
                        }
                        for i in 0..n_fp3 {
                            fp3_cur[i] += fp3_step[i];
                        }
                        for i in 0..n_pub {
                            pub_cur[i] += pub_step[i];
                        }
                    }
                }
            }
        } else {
            let half_high = cur_high_len / 2;
            let eq_l_scalar = eq_low.evals()[0];
            let eq_h_ev = eq_high.evals();
            for m in 0..half_high {
                let eq_h0 = eq_h_ev[2 * m];
                let eq_h1 = eq_h_ev[2 * m + 1];
                let mut eq_cur = eq_l_scalar * eq_h0;
                let eq_step = eq_l_scalar * (eq_h1 - eq_h0);
                for (i, (w, &sc)) in w_fp.iter().zip(spec.fp_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            fp_cur[i] = ev[2 * m];
                            fp_step[i] = ev[2 * m + 1] - fp_cur[i];
                        }
                        ColScope::Low => {
                            fp_cur[i] = ev[0];
                            fp_step[i] = Fp3::ZERO;
                        }
                    }
                }
                for (i, (w, &sc)) in w_fp3.iter().zip(spec.fp3_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            fp3_cur[i] = ev[2 * m];
                            fp3_step[i] = ev[2 * m + 1] - fp3_cur[i];
                        }
                        ColScope::Low => {
                            fp3_cur[i] = ev[0];
                            fp3_step[i] = Fp3::ZERO;
                        }
                    }
                }
                for (i, (w, &sc)) in w_pub.iter().zip(pub_scopes.iter()).enumerate() {
                    let ev = w.evals();
                    match sc {
                        ColScope::Full | ColScope::High => {
                            pub_cur[i] = ev[2 * m];
                            pub_step[i] = ev[2 * m + 1] - pub_cur[i];
                        }
                        ColScope::Low => {
                            pub_cur[i] = ev[0];
                            pub_step[i] = Fp3::ZERO;
                        }
                    }
                }
                for y_slot in &mut ys {
                    *y_slot += eq_cur
                        * eval_batched_constraints(
                            &spec.constraints,
                            &g_pows,
                            &fp_cur,
                            &fp3_cur,
                            &pub_cur,
                        );
                    eq_cur += eq_step;
                    for i in 0..n_fp {
                        fp_cur[i] += fp_step[i];
                    }
                    for i in 0..n_fp3 {
                        fp3_cur[i] += fp3_step[i];
                    }
                    for i in 0..n_pub {
                        pub_cur[i] += pub_step[i];
                    }
                }
            }
        }
        // Forge g_k(0) so g_k(0) + g_k(1) == current_claim passes every round check!
        ys[0] = current_claim - ys[1];
        let poly = UnivariatePoly::interpolate_from_consecutive_evals(&ys).unwrap();
        absorb_round_poly(transcript, &poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        current_claim = poly.eval(r);
        if binding_low {
            eq_low.bind_lsb_in_place(r).unwrap();
            for (w, &sc) in w_fp.iter_mut().zip(spec.fp_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            for (w, &sc) in w_fp3.iter_mut().zip(spec.fp3_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            for (w, &sc) in w_pub.iter_mut().zip(pub_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::Low) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            cur_low_len /= 2;
        } else {
            eq_high.bind_lsb_in_place(r).unwrap();
            for (w, &sc) in w_fp.iter_mut().zip(spec.fp_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            for (w, &sc) in w_fp3.iter_mut().zip(spec.fp3_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            for (w, &sc) in w_pub.iter_mut().zip(pub_scopes.iter()) {
                if matches!(sc, ColScope::Full | ColScope::High) {
                    w.bind_lsb_in_place(r).unwrap();
                }
            }
            cur_high_len /= 2;
        }
        round_polys.push(poly);
        challenges.push(r);
    }

    let r_low = &challenges[..spec.low_vars];
    let r_high = &challenges[spec.low_vars..];
    let fp_evals: Vec<Fp3> = w_fp.iter().map(|w| w.constant_value().unwrap()).collect();
    let mut fp3_limb_evals = Vec::with_capacity(n_fp3);
    for (limbs, &sc) in fp3_cols.iter().zip(spec.fp3_scopes.iter()) {
        let pt: &[Fp3] = match sc {
            ColScope::Full => &challenges,
            ColScope::High => r_high,
            ColScope::Low => r_low,
        };
        fp3_limb_evals.push([
            limbs[0].eval(pt).unwrap(),
            limbs[1].eval(pt).unwrap(),
            limbs[2].eval(pt).unwrap(),
        ]);
    }
    for &e in &fp_evals {
        transcript.absorb_fp3(b"zc_eval_fp", e);
    }
    for limbs in &fp3_limb_evals {
        for &e in limbs {
            transcript.absorb_fp3(b"zc_eval_fp3_limb", e);
        }
    }
    ZeroCheckProof {
        sumcheck: SumcheckProof { round_polys },
        fp_evals,
        fp3_limb_evals,
    }
}

#[cfg(test)]
pub(crate) fn forge_logup_propagating_lie(
    spec: &LogUpSpec,
    queries: &[Vec<MleFp>],
    fake_multiplicity: MleFp,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> (LogUpProof, LogUpWitness) {
    let q_vars = spec.validate().unwrap();
    let n_q = spec.active_masks.len();
    let w = spec.table.width;
    let pre = LogUpPreCommitments {
        query_cols: queries
            .iter()
            .map(|g| g.iter().map(MleFp::digest).collect())
            .collect(),
        multiplicity: fake_multiplicity.digest(),
    };
    absorb_logup_pre_header(transcript, spec, q_vars, &pre, statement_binding);
    let gamma = transcript.squeeze_fp3(b"lu_gamma");
    let alpha = transcript.squeeze_fp3(b"lu_alpha");
    let g_pows = gamma_powers(gamma, w);

    let low_len = 1usize << spec.query_low_vars;
    let high_len = 1usize << spec.query_high_vars;
    let mut h_q_limbs = Vec::with_capacity(n_q);
    for (l, grp) in queries.iter().enumerate() {
        let mask = &spec.active_masks[l];
        let mut evals = Vec::with_capacity(1usize << q_vars);
        for r in 0..high_len {
            for c in 0..low_len {
                let idx = (r << spec.query_low_vars) | c;
                let mut pack = Fp3::ZERO;
                for (j, &gp) in g_pows.iter().enumerate() {
                    pack += gp.mul_base(grp[j].evals()[idx]);
                }
                let inv = (alpha - pack).inv().unwrap();
                let active = match mask {
                    Some(ms) => ms.eval_bool(r, c, spec.query_low_vars),
                    None => Fp::ONE,
                };
                evals.push(inv.mul_base(active));
            }
        }
        h_q_limbs.push(split_mle_fp3_to_limbs(&MleFp3::new(evals).unwrap()).unwrap());
    }
    let t_len = 1usize << spec.table.table_vars;
    let mut h_t_evals = Vec::with_capacity(t_len);
    for y in 0..t_len {
        let mut pack = Fp3::ZERO;
        for (j, &gp) in g_pows.iter().enumerate() {
            pack += gp.mul_base(spec.table.cols[j].evals()[y]);
        }
        let inv = (alpha - pack).inv().unwrap();
        h_t_evals.push(inv.mul_base(fake_multiplicity.evals()[y]));
    }
    let h_t_limbs = split_mle_fp3_to_limbs(&MleFp3::new(h_t_evals).unwrap()).unwrap();
    let witness = LogUpWitness {
        multiplicity: fake_multiplicity,
        h_q_limbs,
        h_t_limbs,
    };
    let helper_commitments = witness.helper_commitments();
    absorb_logup_helper_commitments(transcript, &helper_commitments);

    let q_zc_spec = build_logup_query_zc_spec(spec, gamma, alpha).unwrap();
    let flat_q_cols: Vec<MleFp> = queries.iter().flat_map(|g| g.iter().cloned()).collect();
    let flat_q_coms: Vec<[u8; 32]> = pre.query_cols.iter().flat_map(|g| g.iter().copied()).collect();
    let q_zc_com = ZeroCheckCommitments {
        fp_cols: flat_q_coms,
        fp3_cols: helper_commitments.h_q_limbs.clone(),
    };
    let query_zc = forge_zerocheck_propagating_lie(
        &q_zc_spec,
        &flat_q_cols,
        &witness.h_q_limbs,
        &q_zc_com,
        b"logup-q-zc",
        transcript,
    );

    let t_zc_spec = build_logup_table_zc_spec(spec, gamma, alpha).unwrap();
    let t_zc_com = ZeroCheckCommitments {
        fp_cols: vec![pre.multiplicity],
        fp3_cols: vec![helper_commitments.h_t_limbs],
    };
    let table_zc = forge_zerocheck_propagating_lie(
        &t_zc_spec,
        std::slice::from_ref(&witness.multiplicity),
        std::slice::from_ref(&witness.h_t_limbs),
        &t_zc_com,
        b"logup-t-zc",
        transcript,
    );

    let half_q = vec![Fp3::from_base(Fp::INV_TWO); q_vars];
    let half_t = vec![Fp3::from_base(Fp::INV_TWO); spec.table.table_vars];
    let h_q_half_limbs: Vec<[Fp3; 3]> = witness
        .h_q_limbs
        .iter()
        .map(|l| [l[0].eval(&half_q).unwrap(), l[1].eval(&half_q).unwrap(), l[2].eval(&half_q).unwrap()])
        .collect();
    let h_t_half_limbs = [
        witness.h_t_limbs[0].eval(&half_t).unwrap(),
        witness.h_t_limbs[1].eval(&half_t).unwrap(),
        witness.h_t_limbs[2].eval(&half_t).unwrap(),
    ];
    for limbs in &h_q_half_limbs {
        for &e in limbs {
            transcript.absorb_fp3(b"lu_hq_half", e);
        }
    }
    for &e in &h_t_half_limbs {
        transcript.absorb_fp3(b"lu_ht_half", e);
    }

    (
        LogUpProof {
            helper_commitments,
            query_zc,
            table_zc,
            h_q_half_limbs,
            h_t_half_limbs,
        },
        witness,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck::Blake3Transcript;

    fn sample_point(n: usize, seed: u64) -> Vec<Fp3> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Fp::from_u64_reduce(s)
        };
        (0..n).map(|_| Fp3::new(next(), next(), next())).collect()
    }

    #[test]
    fn public_indicator_evaluators_match_bruteforce_mle_eval() {
        // 1) prefix_lt_eval over 5 vars for every bound 0..=32.
        let r5 = sample_point(5, 11);
        for bound in 0..=32usize {
            let evals: Vec<Fp> = (0..32)
                .map(|i| Fp::from_u64_reduce(u64::from(i < bound)))
                .collect();
            let mle = MleFp::new(evals).unwrap();
            assert_eq!(prefix_lt_eval(&r5, bound).unwrap(), mle.eval(&r5).unwrap());
        }
        assert!(prefix_lt_eval(&r5, 33).is_err());

        // 2) causal_indicator_eval over 4x4 vars for every active_len 0..=16.
        let r_row = sample_point(4, 22);
        let r_col = sample_point(4, 33);
        let mut full_pt = r_col.clone();
        full_pt.extend_from_slice(&r_row);
        for active_len in 0..=16usize {
            let mut evals = vec![Fp::ZERO; 256];
            for t in 0..active_len {
                for s in 0..=t {
                    evals[(t << 4) | s] = Fp::ONE;
                }
            }
            let mle = MleFp::new(evals).unwrap();
            assert_eq!(
                causal_indicator_eval(&r_row, &r_col, active_len).unwrap(),
                mle.eval(&full_pt).unwrap(),
                "causal mismatch at active_len={active_len}"
            );
        }

        // 3) argmax_below_eval with non-zero row_offset (modeling 511..=1022 window).
        let y_star: Vec<u32> = vec![0, 5, 15, 7, 16];
        let row_offset = 3usize;
        let mut below_evals = vec![Fp::ZERO; 256];
        for (i, &y) in y_star.iter().enumerate() {
            let r = row_offset + i;
            for c in 0..y as usize {
                below_evals[(r << 4) | c] = Fp::ONE;
            }
        }
        let mle_b = MleFp::new(below_evals).unwrap();
        assert_eq!(
            argmax_below_eval(&r_row, &r_col, row_offset, &y_star).unwrap(),
            mle_b.eval(&full_pt).unwrap()
        );
    }

    #[test]
    fn zerocheck_and_logup_honest_and_cheating_prover_rejections() {
        // Test LogUp on byte table: honest passes; out-of-range 256 fails; tampered h_q_half fails;
        // forged multiplicity fails.
        let tbl = byte_table();
        let spec = LogUpSpec {
            query_low_vars: 3,
            query_high_vars: 0,
            table: tbl,
            active_masks: vec![None],
        };
        let q = MleFp::new(
            [0u64, 1, 7, 127, 128, 254, 255, 42]
                .into_iter()
                .map(Fp::from_u64_reduce)
                .collect(),
        )
        .unwrap();
        let m = compute_logup_multiplicities(&spec, &[vec![q.clone()]]).unwrap();
        let pre = LogUpPreCommitments {
            query_cols: vec![vec![q.digest()]],
            multiplicity: m.digest(),
        };
        let mut pt = Blake3Transcript::new(b"lu-test");
        let (proof, wit) =
            prove_logup(&spec, &[vec![q.clone()]], m, &pre, b"bind", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"lu-test");
        let _ = verify_logup_against_oracles(&spec, &proof, &[vec![q.clone()]], &wit, b"bind", &mut vt)
            .unwrap();

        // Cheat 1: query contains 256 (outside 0..256) -> prover cannot build valid multiplicities,
        // AND forging fake proof with wrong multiplicity (0 for 256) must fail verify_logup_against_oracles!
        let mut q_bad_vals = q.evals().to_vec();
        q_bad_vals[3] = Fp::from_u64_reduce(256);
        let q_bad = MleFp::new(q_bad_vals).unwrap();
        assert!(compute_logup_multiplicities(&spec, &[vec![q_bad.clone()]]).is_err());

        // Forge LogUp proof with q_bad and wrong multiplicity m_fake: prove_logup itself rejects at sum_q != sum_t!
        let m_fake = wit.multiplicity.clone();
        let pre_bad = LogUpPreCommitments {
            query_cols: vec![vec![q_bad.digest()]],
            multiplicity: m_fake.digest(),
        };
        let mut pt_bad = Blake3Transcript::new(b"lu-test");
        assert_eq!(
            prove_logup(&spec, &[vec![q_bad]], m_fake, &pre_bad, b"bind", &mut pt_bad).unwrap_err(),
            IopError::FinalEvalMismatch
        );

        // Cheat 2: tamper h_q_half_limbs in proof -> verifier rejects with FinalEvalMismatch.
        let mut tampered = proof.clone();
        tampered.h_q_half_limbs[0][0] += Fp3::ONE;
        let mut vt2 = Blake3Transcript::new(b"lu-test");
        assert_eq!(
            verify_logup_against_oracles(&spec, &tampered, &[vec![q]], &wit, b"bind", &mut vt2),
            Err(IopError::FinalEvalMismatch)
        );
    }

    #[test]
    fn bf16_canonical_accepts_valid_and_rejects_inf_nan_negzero_subnormal_and_padding() {
        let (cs, dw) = build_bf16_canonical_circuit(3, 5).unwrap();
        let valid: [u16; 5] = [0x0000, 0x0080, 0x8080, 0x3F80, 0xFF7F];
        let mut wb = WitnessBuilder::for_circuit(&cs);
        for idx in 0..8usize {
            let b = valid.get(idx).copied().unwrap_or(0);
            fill_bf16_canonical(&mut wb, &dw, idx, b).unwrap();
        }
        let cols = wb.finish().unwrap();
        let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
        let mut pt = Blake3Transcript::new(b"bf16-canon");
        let (proof, aux) = prove_circuit(&cs, &cols, &coms, b"canon", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"bf16-canon");
        let _ = verify_circuit_against_witnesses(&cs, &proof, &cols, &aux, b"canon", &mut vt).unwrap();

        // Direct witness mutation cheats (bypassing fill_bf16_canonical to forge invalid BF16):
        // 1) Inf (0x7F80, e=255), 2) NaN (0x7FC0, e=255), 3) -0.0 (0x8000, e=0, s=1),
        // 4) subnormal (0x0001, e=0, f=1), 5) non-zero padding lane (idx 6 = 0x3F80),
        // 6) wrong ord_key.
        for bad_bits in [0x7F80u16, 0x7FC0, 0x8000, 0x0001, 0x807F] {
            assert!(!bf16_is_canonical(bad_bits));
            let mut bad_cols = cols.clone();
            let mut bits_ev = bad_cols[dw.wire.bits.0].evals().to_vec();
            bits_ev[1] = Fp::from_u64_reduce(u64::from(bad_bits));
            bad_cols[dw.wire.bits.0] = MleFp::new(bits_ev).unwrap();
            let bad_coms: Vec<[u8; 32]> = bad_cols.iter().map(MleFp::digest).collect();
            let mut pt_b = Blake3Transcript::new(b"bf16-bad");
            assert!(prove_circuit(&cs, &bad_cols, &bad_coms, b"canon", &mut pt_b).is_err());
        }

        // Explicitly forge a consistent-looking -0.0 (sign=1, exp=0, frac=0, is_zero=1):
        // must STILL be rejected by z * sign == 0!
        let mut neg0_cols = cols.clone();
        let mut b_ev = neg0_cols[dw.wire.bits.0].evals().to_vec();
        let mut s_ev = neg0_cols[dw.wire.sign.0].evals().to_vec();
        b_ev[0] = Fp::from_u64_reduce(0x8000);
        s_ev[0] = Fp::ONE;
        neg0_cols[dw.wire.bits.0] = MleFp::new(b_ev).unwrap();
        neg0_cols[dw.wire.sign.0] = MleFp::new(s_ev).unwrap();
        let neg0_coms: Vec<[u8; 32]> = neg0_cols.iter().map(MleFp::digest).collect();
        let mut pt_n0 = Blake3Transcript::new(b"bf16-neg0");
        assert!(prove_circuit(&cs, &neg0_cols, &neg0_coms, b"canon", &mut pt_n0).is_err());

        // Non-zero canonical BF16 in padding lane idx=6 must be rejected by (1 - I_active)*bits == 0!
        let mut wb_pad = WitnessBuilder::for_circuit(&cs);
        for idx in 0..8usize {
            let b = if idx == 6 {
                0x3F80
            } else {
                valid.get(idx).copied().unwrap_or(0)
            };
            fill_bf16_canonical(&mut wb_pad, &dw, idx, b).unwrap();
        }
        let pad_cols = wb_pad.finish().unwrap();
        let pad_coms: Vec<[u8; 32]> = pad_cols.iter().map(MleFp::digest).collect();
        let mut pt_pad = Blake3Transcript::new(b"bf16-pad");
        assert!(prove_circuit(&cs, &pad_cols, &pad_coms, b"canon", &mut pt_pad).is_err());
    }

    #[test]
    fn round_rne_exact_parity_across_all_edges_and_all_cheating_selectors() {
        // Test full B = 2^61 - 1 covering: 0, +1, -1, ties-to-even (even/odd LSB), carry 255.5 -> 256,
        // FTZ boundary (511 * 2^-135 -> 0.0, 256 * 2^-134 -> 2^-126), max normal 254, large B = 2^61 - 1.
        let spec = RoundRneSpec {
            num_vars: 4,
            active_len: 13,
            bound: MAX_ROUND_RNE_BOUND,
        };
        let cases: [(i128, i32); 13] = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (256 + 1, -1),               // 128.5 -> tie to even 128 -> 0x4300
            (258 + 1, -1),               // 129.5 -> tie to even 130 -> 0x4302
            (511, -1),                   // 255.5 -> carry to 256 -> 0x4380
            (-511, -1),                  // -255.5 -> carry to -256 -> 0xC380
            (511, -135),                 // biased_e = 8 - 135 + 127 = 0 -> FTZ 0x0000
            (256, -134),                 // biased_e = 8 - 134 + 127 = 1 -> min normal 0x0080
            (255, 120),                  // max finite BF16 0x7F7F (e = 254)
            (-255, 120),                 // min finite BF16 0xFF7F (e = 254)
            (i128::from(MAX_ROUND_RNE_BOUND), -36), // max causal P*V accumulator
            (-i128::from(MAX_ROUND_RNE_BOUND), -36),
        ];
        let vals: Vec<i128> = cases.iter().map(|c| c.0).collect();
        let exp2s: Vec<i32> = cases.iter().map(|c| c.1).collect();

        let mut pt = Blake3Transcript::new(b"rr-honest");
        let (proof, cols, aux, out_bits) =
            prove_round_rne(&spec, &vals, &exp2s, b"rr-bind", &mut pt).unwrap();
        for (i, &(v, e2)) in cases.iter().enumerate() {
            assert_eq!(out_bits[i], bf16_round_rne_i128(v, e2).unwrap(), "case {i}");
        }
        let mut vt = Blake3Transcript::new(b"rr-honest");
        let _ = verify_round_rne_against_witnesses(&spec, &proof, &cols, &aux, b"rr-bind", &mut vt)
            .unwrap();

        // Overflow (biased_e == 255 or carry to 255) must be rejected!
        let ov_spec = RoundRneSpec {
            num_vars: 1,
            active_len: 1,
            bound: 1024,
        };
        let mut pt_ov = Blake3Transcript::new(b"rr-ov");
        assert!(prove_round_rne(&ov_spec, &[511], &[119], b"ov", &mut pt_ov).is_err());

        // Cheating-prover verifier-level mutation: flip sign on val=+1 to sign=1, mag=p-1!
        let rc = build_round_rne_circuit(&spec).unwrap();
        let mut cheat_sign = cols.clone();
        let mut s_ev = cheat_sign[rc.wire.sign.0].evals().to_vec();
        let mut m_ev = cheat_sign[rc.wire.mag.0].evals().to_vec();
        s_ev[1] = Fp::ONE;
        m_ev[1] = Fp::ZERO - Fp::ONE; // p - 1 satisfies (1 - 2*1)*(p-1) == 1 mod p, but FAILS mag <= B!
        cheat_sign[rc.wire.sign.0] = MleFp::new(s_ev).unwrap();
        cheat_sign[rc.wire.mag.0] = MleFp::new(m_ev).unwrap();
        // 1) Replaying honest proof against mutated witnesses diverges pre-challenge commitment -> RoundSumMismatch.
        let mut vt_cs = Blake3Transcript::new(b"rr-honest");
        assert!(matches!(
            verify_round_rne_against_witnesses(&spec, &proof, &cheat_sign, &aux, b"rr-bind", &mut vt_cs),
            Err(IopError::RoundSumMismatch { .. })
        ));
        // 2) Genuine propagating-lie ZeroCheck forge committed honestly to cheat_sign MUST fail verifier FinalEvalMismatch!
        let zc_spec = rc.circuit.zerocheck_spec();
        let cs_zc_com = ZeroCheckCommitments::from_witnesses(&cheat_sign, &[]);
        let mut fp_tr = Blake3Transcript::new(b"rr-forge");
        let forged_zc = forge_zerocheck_propagating_lie(&zc_spec, &cheat_sign, &[], &cs_zc_com, b"forged", &mut fp_tr);
        let mut fv_tr = Blake3Transcript::new(b"rr-forge");
        assert_eq!(
            verify_zerocheck_against_witnesses(&zc_spec, &forged_zc, &cheat_sign, &[], b"forged", &mut fv_tr),
            Err(IopError::FinalEvalMismatch)
        );
        // 3) Honest prover also rejects cheat_sign.
        let cheat_coms: Vec<[u8; 32]> = cheat_sign.iter().map(MleFp::digest).collect();
        let mut pt_cs = Blake3Transcript::new(b"rr-cheat-sign");
        assert!(prove_circuit(&rc.circuit, &cheat_sign, &cheat_coms, b"rr-bind", &mut pt_cs).is_err());

        // Cheating prover verifier-level checks for EVERY bidirectional selector:
        // fake is_zero = 1, fake ftz = 1, fake round_up on tie-to-even, dropped carry on 255.5 -> 256.
        for (label, col_id, idx, new_val) in [
            ("fake_is_zero", rc.wire.is_zero, 1usize, Fp::ONE),
            ("fake_ftz", rc.wire.ftz, 1usize, Fp::ONE),
            ("fake_round_up", rc.wire.round_up, 3usize, Fp::ONE),
            ("drop_carry", rc.wire.carry, 5usize, Fp::ZERO),
        ] {
            let mut mutated = cols.clone();
            let mut ev = mutated[col_id.0].evals().to_vec();
            ev[idx] = new_val;
            mutated[col_id.0] = MleFp::new(ev).unwrap();
            let m_com = ZeroCheckCommitments::from_witnesses(&mutated, &[]);
            let mut fpt = Blake3Transcript::new(label.as_bytes());
            let fzc = forge_zerocheck_propagating_lie(&zc_spec, &mutated, &[], &m_com, b"sel", &mut fpt);
            let mut fvt = Blake3Transcript::new(label.as_bytes());
            assert_eq!(
                verify_zerocheck_against_witnesses(&zc_spec, &fzc, &mutated, &[], b"sel", &mut fvt),
                Err(IopError::FinalEvalMismatch),
                "verifier must reject selector cheat {label}"
            );
        }
    }

    #[test]
    fn bf16_add_sub_mul_and_row_alignment_verify_and_reject_mu_inflation() {
        // 1) bf16_add, bf16_sub, bf16_mul parity across edges.
        let a_vals: [u16; 6] = [0x0000, 0x3F80, 0x3F81, 0xBF80, 0x453C, 0x0080];
        let b_vals: [u16; 6] = [0x3F80, 0x3B80, 0x3B80, 0x3F80, 0xC53C, 0x8080];
        let bspec = Bf16BinOpSpec {
            num_vars: 3,
            active_len: 6,
        };
        for subtract in [false, true] {
            let mut pt = Blake3Transcript::new(b"add-test");
            let (proof, cols, aux, out) =
                prove_bf16_add(&bspec, &a_vals, &b_vals, subtract, b"add", &mut pt).unwrap();
            for i in 0..6 {
                let exp = if subtract {
                    bf16_sub_bits(a_vals[i], b_vals[i]).unwrap()
                } else {
                    bf16_add_bits(a_vals[i], b_vals[i]).unwrap()
                };
                assert_eq!(out[i], exp);
            }
            let mut vt = Blake3Transcript::new(b"add-test");
            let _ = verify_bf16_add_against_witnesses(&bspec, subtract, &proof, &cols, &aux, b"add", &mut vt)
                .unwrap();
        }

        let mut pt_m = Blake3Transcript::new(b"mul-test");
        let (mproof, mcols, maux, mout) =
            prove_bf16_mul(&bspec, &a_vals, &b_vals, b"mul", &mut pt_m).unwrap();
        for i in 0..6 {
            assert_eq!(mout[i], bf16_mul_bits(a_vals[i], b_vals[i]).unwrap());
        }
        let mut vt_m = Blake3Transcript::new(b"mul-test");
        let _ = verify_bf16_mul_against_witnesses(&bspec, &mproof, &mcols, &maux, b"mul", &mut vt_m)
            .unwrap();

        // 1b) bf16_sub_bits MUST reject non-canonical -0.0 (0x8000), Inf/NaN, and subnormals in
        // BOTH operand positions (before negation!).
        for bad in [0x8000u16, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC0] {
            assert!(bf16_sub_bits(0x3F80, bad).is_err(), "bf16_sub accepted bad rhs 0x{bad:04X}");
            assert!(bf16_sub_bits(bad, 0x3F80).is_err(), "bf16_sub accepted bad lhs 0x{bad:04X}");
        }

        // 2) Row alignment: 3 rows x 9 cols inside 4 x 16 hypercube explicitly exercising ALL
        // alignment delta regimes at mu = 138 (0x453C): delta=0, delta=16 (0x3D7F/0xBD7F -> +/-255),
        // delta=17 (0x3CFF/0xBCFF -> +/-127 with discarded bit!), delta=23 (0x39FF/0xB9FF -> +/-1),
        // delta=24 (0x397F/0xB97F -> 0), plus an all-zero row and shifted row_offset = 1!
        let rspec = RowAlignmentSpec {
            row_offset: 1,
            real_rows: 3,
            real_cols: 9,
            row_vars: 2,
            col_vars: 4,
            shared_unmasked_input: false,
        };
        let x_rows: Vec<u16> = vec![
            0x453C, 0x3D7F, 0xBD7F, 0x3CFF, 0xBCFF, 0x39FF, 0xB9FF, 0x397F, 0xB97F,
            0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
            0xBF80, 0x3F80, 0xC000, 0x3F81, 0x3B80, 0x0080, 0x8080, 0x0000, 0x3F80,
        ];
        let mut pt_r = Blake3Transcript::new(b"ralign");
        let (rproof, rwit) = prove_row_alignment(&rspec, &x_rows, b"ra", &mut pt_r).unwrap();
        assert_eq!(rwit.mus, vec![138, 0, 128]);
        // Confirm exact truncating right-shift outputs on positive & negative delta=16,17,23,24!
        assert_eq!(rwit.aligned[1], 255);
        assert_eq!(rwit.aligned[2], -255);
        assert_eq!(rwit.aligned[3], 127);
        assert_eq!(rwit.aligned[4], -127);
        assert_eq!(rwit.aligned[5], 1);
        assert_eq!(rwit.aligned[6], -1);
        assert_eq!(rwit.aligned[7], 0);
        assert_eq!(rwit.aligned[8], 0);
        for t in 0..3 {
            for k in 0..9 {
                assert_eq!(
                    rwit.aligned[t * 9 + k],
                    bf16_align_to_mu(x_rows[t * 9 + k], rwit.mus[t])
                );
            }
        }
        let mut vt_r = Blake3Transcript::new(b"ralign");
        let _ = verify_row_alignment_against_witnesses(&rspec, &rproof, &rwit, b"ra", &mut vt_r)
            .unwrap();

        // Cheating prover: inflate mu[row_offset] = 254 to zero out row 0! Must fail attainment!
        let rc = build_row_alignment_circuit(&rspec).unwrap();
        let mut bad_row_wb = WitnessBuilder::for_circuit(&rc.dual.row_circuit);
        let mut bad_cell_wb = WitnessBuilder::for_circuit(&rc.dual.cell_circuit);
        let _ = fill_row_alignment(&rspec, &rc.wire, &mut bad_row_wb, &mut bad_cell_wb, &x_rows).unwrap();
        let t0 = rspec.row_offset;
        bad_row_wb.set(rc.wire.row_mu, t0, Fp::from_u64_reduce(254));
        fill_le_bound(&mut bad_row_wb, &rc.wire.row_mu_bound, t0, 254).unwrap();
        bad_cell_wb.set(rc.wire.cell_mu_high, t0, Fp::from_u64_reduce(254));
        for (k, &xb) in x_rows.iter().enumerate().take(9) {
            let idx = (t0 << rspec.col_vars) | k;
            let _ = fill_align_elem(&mut bad_cell_wb, &rc.wire.align, idx, xb, 254, true).unwrap();
        }
        let bad_rc = bad_row_wb.finish().unwrap();
        let bad_cc = bad_cell_wb.finish().unwrap();
        let bad_coms = DualDomainCommitments {
            row_cols: bad_rc.iter().map(MleFp::digest).collect(),
            col_cols: None,
            cell_cols: bad_cc.iter().map(MleFp::digest).collect(),
        };
        let mut pt_inf = Blake3Transcript::new(b"ralign-inf");
        assert!(
            prove_dual_domain(
                &rc.dual,
                &bad_rc,
                None,
                &bad_cc,
                &bad_coms,
                b"ra",
                &mut pt_inf
            )
            .is_err()
        );
    }

    #[test]
    fn cheat_logup_out_of_table_limb_and_mutation_switch() {
        // Demonstrates load-bearing LogUp soundness: forge `mag = p - 1` (sign-flipping val = +1)
        // WITH limb recombination `limb_0 = p - 1, limb_1.. = 0` so ALL ZeroCheck linear equations
        // `val == (1 - 2*sign)*mag` and `mag == sum 256^k * b_k` PASS ZeroCheck!
        // With LogUp OFF (mutation switch): ZeroCheck verifier ACCEPTS!
        // With LogUp ON: forged LogUp proof (honestly committed to the forged limbs!) REJECTS at verifier!
        let mut cs = CircuitSpec::new(2, 0).unwrap();
        let val_c = cs.alloc_full();
        let sign_c = cs.alloc_full();
        let mag_c = cs.alloc_full();
        cs.add_bool(sign_c);
        let sf = PolyExpr::const_fp(Fp::ONE).sub(&PolyExpr::fp(sign_c.0).scale_fp(Fp::TWO));
        cs.add_constraint(PolyExpr::fp(val_c.0).sub(&sf.mul(&PolyExpr::fp(mag_c.0))));
        let mag_bits = add_u_bits_check(&mut cs, &PolyExpr::fp(mag_c.0), 16).unwrap();

        // Build forged witness: idx 0 has val=+1, sign=1, mag=p-1, limb[0]=p-1, limb[1]=0!
        let mut wb = WitnessBuilder::for_circuit(&cs);
        let neg1 = Fp::ZERO - Fp::ONE;
        wb.set(val_c, 0, Fp::ONE);
        wb.set(sign_c, 0, Fp::ONE);
        wb.set(mag_c, 0, neg1);
        wb.set(mag_bits.limbs[0], 0, neg1); // out of 0..256, yet limb[0] + 256*0 == p - 1 == mag!
        wb.set(mag_bits.limbs[1], 0, Fp::ZERO);
        let cols = wb.finish().unwrap();

        // Mutation switch OFF (ZeroCheck only, LogUp disabled): HONEST ZeroCheck prover succeeds & verifier ACCEPTS!
        let zc_spec = cs.zerocheck_spec();
        let zc_com = ZeroCheckCommitments::from_witnesses(&cols, &[]);
        let mut zpt = Blake3Transcript::new(b"zc-only-pass");
        let zproof = prove_zerocheck(&zc_spec, &cols, &[], &zc_com, b"mut", &mut zpt).unwrap();
        let mut zvt = Blake3Transcript::new(b"zc-only-pass");
        let _ = verify_zerocheck_against_witnesses(&zc_spec, &zproof, &cols, &[], b"mut", &mut zvt)
            .unwrap();

        // Mutation switch ON (LogUp enabled): forge LogUp proof honestly committed to cols with best
        // fake multiplicity -> verifier MUST reject at 2^q * sum(h_q) != 2^t * sum(h_t)!
        let (_, lu_spec, q_ids) = &cs.logup_groups()[0];
        let q_mles: Vec<Vec<MleFp>> = q_ids
            .iter()
            .map(|ids| ids.iter().map(|c| cols[c.0].clone()).collect())
            .collect();
        let mut fake_m = vec![Fp::ZERO; 256];
        fake_m[0] = Fp::from_u64_reduce(8); // total query count = 2*4 = 8, bogusly assigned to row 0
        let fake_m_mle = MleFp::new(fake_m).unwrap();
        let mut lpt = Blake3Transcript::new(b"lu-forge");
        let (lproof, lwit) = forge_logup_propagating_lie(lu_spec, &q_mles, fake_m_mle, b"mut", &mut lpt);
        let mut lvt = Blake3Transcript::new(b"lu-forge");
        assert_eq!(
            verify_logup_against_oracles(lu_spec, &lproof, &q_mles, &lwit, b"mut", &mut lvt),
            Err(IopError::FinalEvalMismatch)
        );
    }

    #[test]
    fn dual_domain_validate_rejects_unwired_high_or_low_column() {
        let mut row_cs = CircuitSpec::new(1, 0).unwrap();
        let _r0 = row_cs.alloc_full();
        row_cs.add_constraint(PolyExpr::zero());
        let mut cell_cs = CircuitSpec::new(1, 1).unwrap();
        let _unwired_high = cell_cs.alloc_high();
        cell_cs.add_constraint(PolyExpr::zero());
        let bad_dual = DualDomainSpec {
            row_circuit: row_cs,
            col_circuit: None,
            cell_circuit: cell_cs,
            high_wires: Vec::new(),
            low_wires: Vec::new(),
            row_sums: Vec::new(),
        };
        assert!(bad_dual.validate().is_err());
    }

    #[test]
    fn cheat_round_rne_tie_force_gt_and_helper_determinism_and_padded_payload() {
        let spec = RoundRneSpec {
            num_vars: 4,
            active_len: 13,
            bound: MAX_ROUND_RNE_BOUND,
        };
        let cases: [(i128, i32); 13] = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (257, -1),   // idx 3: 128.5 exact even tie -> 128 (0x4300)
            (259, -1),   // idx 4: 129.5 exact odd tie -> 130 (0x4302)
            (511, -1),
            (-511, -1),
            (511, -135), // FTZ
            (256, -134),
            (255, 120),
            (-255, 120),
            (i128::from(MAX_ROUND_RNE_BOUND), -36),
            (-i128::from(MAX_ROUND_RNE_BOUND), -36),
        ];
        let vals: Vec<i128> = cases.iter().map(|c| c.0).collect();
        let exp2s: Vec<i32> = cases.iter().map(|c| c.1).collect();
        let rc = build_round_rne_circuit(&spec).unwrap();
        let mut pt = Blake3Transcript::new(b"rr-r2");
        let (_, cols, _, _) = prove_round_rne(&spec, &vals, &exp2s, b"rr-r2", &mut pt).unwrap();

        // 1) Load-bearing RNE tie constraint mutation switch: `ehi * req * rgt == 0`!
        // On idx 3 (128.5), set rem_gt_half = 1, round_up = 1, q = 129, frac_out = 1 (with its
        // byte limb refilled!), out.frac = 1, out.sig = 129, out.bits = 0x4301 (forging 129.0!).
        let mut tie_wb = WitnessBuilder::for_circuit(&rc.circuit);
        for (i, mle) in cols.iter().enumerate() {
            tie_wb.set_col(ColId(i), mle.evals().to_vec()).unwrap();
        }
        tie_wb.set(rc.wire.rem_gt_half, 3, Fp::ONE);
        tie_wb.set(rc.wire.round_up, 3, Fp::ONE);
        tie_wb.set(rc.wire.q, 3, Fp::from_u64_reduce(129));
        tie_wb.set(rc.wire.frac_out, 3, Fp::ONE);
        fill_u_bits(&mut tie_wb, &rc.wire.frac_out_bits, 3, 1).unwrap();
        tie_wb.set(rc.wire.out.frac, 3, Fp::ONE);
        tie_wb.set(rc.wire.out.sig, 3, Fp::from_u64_reduce(129));
        tie_wb.set(rc.wire.out.bits, 3, Fp::from_u64_reduce(0x4301));
        let tie_cols = tie_wb.finish().unwrap();

        // ON: genuine propagating-lie ZeroCheck forge MUST reject with FinalEvalMismatch!
        let zc_on = rc.circuit.zerocheck_spec();
        let tie_com = ZeroCheckCommitments::from_witnesses(&tie_cols, &[]);
        let mut fpt = Blake3Transcript::new(b"rr-tie-on");
        let fzc = forge_zerocheck_propagating_lie(&zc_on, &tie_cols, &[], &tie_com, b"tie", &mut fpt);
        let mut fvt = Blake3Transcript::new(b"rr-tie-on");
        assert_eq!(
            verify_zerocheck_against_witnesses(&zc_on, &fzc, &tie_cols, &[], b"tie", &mut fvt),
            Err(IopError::FinalEvalMismatch)
        );

        // OFF: remove ONLY `ehi * req * rgt == 0` -> EXACT same forged witness ACCEPTS!
        let target_c = PolyExpr::fp(rc.wire.en_hi.0)
            .mul(&PolyExpr::fp(rc.wire.rem_eq_half.0))
            .mul(&PolyExpr::fp(rc.wire.rem_gt_half.0));
        let mut off_circ = rc.circuit.clone();
        let before = off_circ.constraints.len();
        off_circ.constraints.retain(|c| c != &target_c);
        assert_eq!(off_circ.constraints.len(), before - 1);
        let off_coms: Vec<[u8; 32]> = tie_cols.iter().map(MleFp::digest).collect();
        let mut opt = Blake3Transcript::new(b"rr-tie-off");
        let (off_p, off_aux) = prove_circuit(&off_circ, &tie_cols, &off_coms, b"tie", &mut opt).unwrap();
        let mut ovt = Blake3Transcript::new(b"rr-tie-off");
        let _ = verify_circuit_against_witnesses(&off_circ, &off_p, &tie_cols, &off_aux, b"tie", &mut ovt)
            .unwrap();

        // 2) Zero-lane helper determinism: mutating msb=60 (valid MSB_TABLE row 60), ftz=1,
        //    carry=1, frac_out=127, rem_gt_half=1, mag_inv=12345 on padded lane 15 MUST reject!
        let mut m_wb = WitnessBuilder::for_circuit(&rc.circuit);
        for (i, mle) in cols.iter().enumerate() {
            m_wb.set_col(ColId(i), mle.evals().to_vec()).unwrap();
        }
        m_wb.set(rc.wire.msb, 15, Fp::from_u64_reduce(60));
        m_wb.set(rc.wire.pow2_msb, 15, Fp::from_u64_reduce(1u64 << 60));
        m_wb.set(rc.wire.hi_msb, 15, Fp::ONE);
        m_wb.set(rc.wire.pow2_shift, 15, Fp::from_u64_reduce(1u64 << 53));
        m_wb.set(rc.wire.half, 15, Fp::from_u64_reduce(1u64 << 52));
        m_wb.set(rc.wire.pow2_left, 15, Fp::ZERO);
        m_wb.set(rc.wire.ftz, 15, Fp::ONE);
        m_wb.set(rc.wire.carry, 15, Fp::ONE);
        m_wb.set(rc.wire.frac_out, 15, Fp::from_u64_reduce(127));
        fill_u_bits(&mut m_wb, &rc.wire.frac_out_bits, 15, 127).unwrap();
        m_wb.set(rc.wire.rem_gt_half, 15, Fp::ONE);
        m_wb.set(rc.wire.mag_inv, 15, Fp::from_u64_reduce(12345));
        let mal_cols = m_wb.finish().unwrap();
        let mal_com = ZeroCheckCommitments::from_witnesses(&mal_cols, &[]);
        let mut mpt = Blake3Transcript::new(b"rr-mal");
        let mzc = forge_zerocheck_propagating_lie(&zc_on, &mal_cols, &[], &mal_com, b"mal", &mut mpt);
        let mut mvt = Blake3Transcript::new(b"rr-mal");
        assert_eq!(
            verify_zerocheck_against_witnesses(&zc_on, &mzc, &mal_cols, &[], b"mal", &mut mvt),
            Err(IopError::FinalEvalMismatch)
        );

        // 3) Standalone payload padding closure: non-zero val_col[14] or exp2_col[14] MUST reject!
        for (col_id, bad_val) in [(rc.val_col, 0xDEADu64), (rc.exp2_col, 7777u64)] {
            let mut pad_cols = cols.clone();
            let mut ev = pad_cols[col_id.0].evals().to_vec();
            ev[14] = Fp::from_u64_reduce(bad_val);
            pad_cols[col_id.0] = MleFp::new(ev).unwrap();
            let pad_com = ZeroCheckCommitments::from_witnesses(&pad_cols, &[]);
            let mut ppt = Blake3Transcript::new(b"rr-pad-pay");
            let pzc = forge_zerocheck_propagating_lie(&zc_on, &pad_cols, &[], &pad_com, b"pad", &mut ppt);
            let mut pvt = Blake3Transcript::new(b"rr-pad-pay");
            assert_eq!(
                verify_zerocheck_against_witnesses(&zc_on, &pzc, &pad_cols, &[], b"pad", &mut pvt),
                Err(IopError::FinalEvalMismatch)
            );
        }
    }

    #[test]
    fn logup_header_binds_active_masks_and_axis_split() {
        let tbl = byte_table();
        let spec_a = LogUpSpec {
            query_low_vars: 3,
            query_high_vars: 0,
            table: tbl.clone(),
            active_masks: vec![Some(PubColSpec::ColRange { lo: 0, hi: 5 })],
        };
        let spec_b = LogUpSpec {
            query_low_vars: 3,
            query_high_vars: 0,
            table: tbl.clone(),
            active_masks: vec![Some(PubColSpec::ColRange { lo: 0, hi: 6 })],
        };
        let spec_split = LogUpSpec {
            query_low_vars: 2,
            query_high_vars: 1,
            table: tbl,
            active_masks: vec![Some(PubColSpec::ColRange { lo: 0, hi: 5 })],
        };
        assert_ne!(spec_a.digest(), spec_b.digest());
        assert_ne!(spec_a.digest(), spec_split.digest());

        let pre = LogUpPreCommitments {
            query_cols: vec![vec![[7u8; 32]]],
            multiplicity: [9u8; 32],
        };
        let squeeze_gamma = |sp: &LogUpSpec| {
            let mut tr = Blake3Transcript::new(b"lu-bind-test");
            absorb_logup_pre_header(&mut tr, sp, 3, &pre, b"same-binding");
            tr.squeeze_fp3(b"lu_gamma")
        };
        assert_ne!(squeeze_gamma(&spec_a), squeeze_gamma(&spec_b));
        assert_ne!(squeeze_gamma(&spec_a), squeeze_gamma(&spec_split));
    }

    #[test]
    fn e02_bf16_add_shares_nonzero_wpe_at_inactive_slot_and_zeroes_output() {
        // E02 contract: wte[seq_in[t]] (zero-padded at t=3) + committed wpe[t] (genuinely
        // non-zero 0x398C at inactive t=3, matching GPT-2 wpe[1023, 0]!) shares wpe directly
        // without masking wpe, while strictly forcing output[3] == 0!
        let spec = Bf16BinOpSpec {
            num_vars: 2,
            active_len: 3,
        };
        let ac = build_bf16_add_circuit_with_input_masking(&spec, false, true, false).unwrap();
        let wte_vals = [0x3F80u16, 0x4000, 0xBF80, 0x0000];
        let wpe_vals = [0x3E80u16, 0xBE80, 0x3F00, 0x398C]; // genuine non-zero at inactive idx 3!
        let mut wb = WitnessBuilder::for_circuit(&ac.circuit);
        for idx in 0..4usize {
            let active = idx < 3;
            fill_bf16_canonical(&mut wb, &ac.a, idx, wte_vals[idx]).unwrap();
            fill_bf16_canonical(&mut wb, &ac.b, idx, wpe_vals[idx]).unwrap();
            let out = fill_bf16_add(&mut wb, &ac.add, idx, wte_vals[idx], wpe_vals[idx], active).unwrap();
            if active {
                assert_eq!(out, bf16_add_bits(wte_vals[idx], wpe_vals[idx]).unwrap());
            } else {
                assert_eq!(out, 0);
            }
        }
        let cols = wb.finish().unwrap();
        // Confirm b.bits column shares exact unmasked commitment digest with wpe!
        let wpe_mle = MleFp::new(wpe_vals.iter().map(|&v| Fp::from_u64_reduce(u64::from(v))).collect()).unwrap();
        assert_eq!(cols[ac.b.wire.bits.0].digest(), wpe_mle.digest());
        assert_eq!(cols[ac.add.round.out.bits.0].evals()[3], Fp::ZERO);

        let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
        let mut pt = Blake3Transcript::new(b"e02-shared-wpe");
        let (proof, aux) = prove_circuit(&ac.circuit, &cols, &coms, b"e02", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"e02-shared-wpe");
        let _ = verify_circuit_against_witnesses(&ac.circuit, &proof, &cols, &aux, b"e02", &mut vt)
            .unwrap();
    }

    #[test]
    fn check_circuit_witness_locally_catches_nonbase_fp3_constraint_and_empty_rowsum_rejected() {
        // 1) Non-base Fp3 constant constraint `u == 0` must FAIL check_circuit_witness_locally!
        let mut cs = CircuitSpec::new(1, 0).unwrap();
        let _c0 = cs.alloc_full();
        cs.add_constraint(PolyExpr::const_fp3(Fp3::new(Fp::ZERO, Fp::ONE, Fp::ZERO)));
        let cols = vec![MleFp::new(vec![Fp::ZERO; 2]).unwrap()];
        assert!(check_circuit_witness_locally(&cs, &cols).is_err());

        // 2) DualDomain with empty row_sums MUST reject non-empty row_sum_cell_half_evals!
        let mut row_cs = CircuitSpec::new(1, 0).unwrap();
        let r0 = row_cs.alloc_full();
        row_cs.add_constraint(PolyExpr::fp(r0.0));
        let mut cell_cs = CircuitSpec::new(1, 1).unwrap();
        let c0 = cell_cs.alloc_full();
        cell_cs.add_constraint(PolyExpr::fp(c0.0));
        let dd = DualDomainSpec {
            row_circuit: row_cs,
            col_circuit: None,
            cell_circuit: cell_cs,
            high_wires: Vec::new(),
            low_wires: Vec::new(),
            row_sums: Vec::new(),
        };
        let r_mles = vec![MleFp::new(vec![Fp::ZERO; 2]).unwrap()];
        let c_mles = vec![MleFp::new(vec![Fp::ZERO; 4]).unwrap()];
        let coms = DualDomainCommitments {
            row_cols: vec![r_mles[0].digest()],
            col_cols: None,
            cell_cols: vec![c_mles[0].digest()],
        };
        let mut pt = Blake3Transcript::new(b"dd-empty-rs");
        let (mut proof, aux) =
            prove_dual_domain(&dd, &r_mles, None, &c_mles, &coms, b"empty", &mut pt).unwrap();
        proof.row_sum_cell_half_evals.push(Fp3::ZERO);
        let mut vt = Blake3Transcript::new(b"dd-empty-rs");
        assert!(matches!(
            verify_dual_domain_against_witnesses(
                &dd,
                &proof,
                DualDomainWitnessRef {
                    row_cols: &r_mles,
                    col_cols: None,
                    cell_cols: &c_mles,
                    aux: &aux,
                },
                b"empty",
                &mut vt,
            ),
            Err(IopError::DimensionMismatch(_))
        ));

        // 3) LogUpSpec::validate MUST reject undersized and non-boolean ExplicitTableCol masks!
        let tbl = byte_table();
        let undersized = LogUpSpec {
            query_low_vars: 1,
            query_high_vars: 0,
            table: tbl.clone(),
            active_masks: vec![Some(PubColSpec::ExplicitTableCol(
                MleFp::new(vec![Fp::ONE]).unwrap(),
            ))],
        };
        assert!(undersized.validate().is_err());

        let nonbool = LogUpSpec {
            query_low_vars: 1,
            query_high_vars: 0,
            table: tbl,
            active_masks: vec![Some(PubColSpec::ExplicitTableCol(
                MleFp::new(vec![Fp::TWO, Fp::ZERO]).unwrap(),
            ))],
        };
        assert!(nonbool.validate().is_err());
    }
}

