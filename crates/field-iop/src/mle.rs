//! Multilinear extensions (MLEs), `eq` tables, partial evaluation, and zero-padded matrices.
//!
//! Normative indexing convention (little-endian / LSB-first):
//! - For an `n`-variable MLE of length `2^n`, index `idx in 0..2^n` maps to bit vector
//!   `(x_0, x_1, ..., x_{n-1})` where `x_k = (idx >> k) & 1` (`x_0` is LSB, `x_{n-1}` is MSB).
//! - For a 2D matrix of padded shape `(2^row_vars, 2^col_vars)` stored row-major at
//!   `evals[(i << col_vars) | j]`, `r_row` indexes the high bits `col_vars .. col_vars + row_vars`
//!   and `r_col` indexes the low bits `0 .. col_vars`.

use std::fmt;

use crate::field::{FieldError, Fp, Fp3};

/// Conservative safety limit on dense `eq_table` / MLE variable count (`2^28` elements)
/// to prevent out-of-memory DoS from malformed inputs.
pub const MAX_MLE_VARS: usize = 28;

/// Errors returned by MLE, sumcheck, and matrix IOP operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IopError {
    /// Base or extension field error.
    Field(FieldError),
    /// Evaluation vector length was zero, not a power of two, or exceeded `MAX_MLE_VARS`.
    InvalidLength(usize),
    /// Coordinate or matrix dimensions did not match.
    DimensionMismatch(String),
    /// Sumcheck degree was out of valid range (`0` for `n > 0` or `> MAX_SUMCHECK_DEGREE`).
    InvalidDegree(usize),
    /// Sumcheck proof had wrong number of round polynomials.
    RoundCountMismatch {
        /// Expected number of rounds (`num_vars`).
        expected: usize,
        /// Actual number of round polynomials supplied.
        actual: usize,
    },
    /// Round polynomial had wrong number of coefficients (`!= max_degree + 1`).
    RoundPolyDegreeMismatch {
        /// Round index.
        round: usize,
        /// Expected coefficient count.
        expected: usize,
        /// Actual coefficient count.
        actual: usize,
    },
    /// Sumcheck round check `g_i(0) + g_i(1) == current_claim` failed.
    RoundSumMismatch {
        /// Round index where mismatch occurred.
        round: usize,
    },
    /// Final reduced sumcheck claim did not match the oracle evaluation check.
    FinalEvalMismatch,
    /// Public token ID was `>= vocab_size`.
    OutOfRangeToken {
        /// Sequence position.
        pos: usize,
        /// Invalid token ID.
        token: u32,
        /// Exclusive upper bound (`vocab_size`).
        vocab_size: usize,
    },
    /// Matrix or lookup vector contained a non-zero value in a padding lane.
    NonZeroPadding(String),
    /// Empty batch passed to batched protocol.
    EmptyBatch,
}

impl fmt::Display for IopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Field(e) => write!(f, "{e}"),
            Self::InvalidLength(n) => write!(f, "invalid MLE length (must be power of 2): {n}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::InvalidDegree(d) => write!(f, "invalid sumcheck degree: {d}"),
            Self::RoundCountMismatch { expected, actual } => {
                write!(f, "sumcheck round count mismatch: expected {expected}, got {actual}")
            }
            Self::RoundPolyDegreeMismatch {
                round,
                expected,
                actual,
            } => write!(
                f,
                "round {round} polynomial length mismatch: expected {expected}, got {actual}"
            ),
            Self::RoundSumMismatch { round } => {
                write!(f, "sumcheck round {round} failed g(0) + g(1) == claim")
            }
            Self::FinalEvalMismatch => write!(f, "sumcheck final evaluation check failed"),
            Self::OutOfRangeToken {
                pos,
                token,
                vocab_size,
            } => write!(f, "token {token} at position {pos} >= vocab_size {vocab_size}"),
            Self::NonZeroPadding(msg) => write!(f, "non-zero padding lane: {msg}"),
            Self::EmptyBatch => write!(f, "batched protocol requires at least one instance"),
        }
    }
}

impl std::error::Error for IopError {}

impl From<FieldError> for IopError {
    fn from(e: FieldError) -> Self {
        Self::Field(e)
    }
}

/// Evaluates the multilinear equality polynomial
/// `eq(a, b) = prod_{k=0}^{n-1} (a_k * b_k + (1 - a_k) * (1 - b_k))`.
pub fn eq_eval(a: &[Fp3], b: &[Fp3]) -> Result<Fp3, IopError> {
    if a.len() != b.len() {
        return Err(IopError::DimensionMismatch(format!(
            "eq_eval length mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let mut acc = Fp3::ONE;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        // ai*bi + (1 - ai)*(1 - bi) = 1 - ai - bi + 2*ai*bi
        let term = ai * bi + (Fp3::ONE - ai) * (Fp3::ONE - bi);
        acc *= term;
    }
    Ok(acc)
}

/// Evaluates `eq(r, bits_lsb(idx))` in `O(r.len())` time without allocating a full `eq` table.
pub fn eq_eval_point_index(r: &[Fp3], idx: usize) -> Result<Fp3, IopError> {
    if r.len() >= (usize::BITS as usize) {
        return Err(IopError::InvalidLength(r.len()));
    }
    let limit = 1usize << r.len();
    if idx >= limit {
        return Err(IopError::DimensionMismatch(format!(
            "index {idx} out of range for {} vars (limit {limit})",
            r.len()
        )));
    }
    let mut acc = Fp3::ONE;
    for (k, &rk) in r.iter().enumerate() {
        if ((idx >> k) & 1) == 1 {
            acc *= rk;
        } else {
            acc *= Fp3::ONE - rk;
        }
    }
    Ok(acc)
}

/// Builds the full `eq(r, x)` table over `x in {0, 1}^n` in LSB-first index order in `O(2^n)` time.
pub fn eq_table(r: &[Fp3]) -> Result<Vec<Fp3>, IopError> {
    let n = r.len();
    if n > MAX_MLE_VARS {
        return Err(IopError::InvalidLength(n));
    }
    let mut table = Vec::with_capacity(1usize << n);
    table.push(Fp3::ONE);
    for &rk in r {
        let cur_len = table.len();
        let one_minus_rk = Fp3::ONE - rk;
        table.resize(cur_len * 2, Fp3::ZERO);
        // Copy high half (bit k = 1) before scaling low half (bit k = 0) in place.
        for i in 0..cur_len {
            let v = table[i];
            table[i + cur_len] = v * rk;
            table[i] = v * one_minus_rk;
        }
    }
    Ok(table)
}

/// Multilinear extension over base-field evaluations `Fp` (LSB-first indexing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MleFp {
    num_vars: usize,
    evals: Vec<Fp>,
}

impl MleFp {
    /// Constructs an `MleFp` from `2^num_vars` evaluations.
    pub fn new(evals: Vec<Fp>) -> Result<Self, IopError> {
        let len = evals.len();
        if len == 0 || !len.is_power_of_two() {
            return Err(IopError::InvalidLength(len));
        }
        let num_vars = len.trailing_zeros() as usize;
        if num_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(len));
        }
        Ok(Self { num_vars, evals })
    }

    /// Number of boolean variables `n` (`evals.len() == 2^n`).
    #[inline]
    #[must_use]
    pub const fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Read-only slice of hypercube evaluations.
    #[inline]
    #[must_use]
    pub fn evals(&self) -> &[Fp] {
        &self.evals
    }

    /// Canonical domain-separated `BLAKE3` digest of this `MleFp` (used by M2 direct-oracle
    /// tests and verifiers to bind the MLE into the transcript before squeezing challenges).
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-mle-fp-v1");
        h.update(&(self.num_vars as u64).to_le_bytes());
        for &v in &self.evals {
            h.update(&v.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Evaluates the multilinear extension at `point in Fp3^n` (LSB-first coordinates).
    pub fn eval(&self, point: &[Fp3]) -> Result<Fp3, IopError> {
        if point.len() != self.num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "MleFp::eval expected {} coords, got {}",
                self.num_vars,
                point.len()
            )));
        }
        let eq = eq_table(point)?;
        let mut acc = Fp3::ZERO;
        for (&v, &w) in self.evals.iter().zip(eq.iter()) {
            if !v.is_zero() {
                acc += w.mul_base(v);
            }
        }
        Ok(acc)
    }

    /// Evaluates a row-major 2D matrix MLE at `(r_row, r_col)` where `r_row` indexes high bits
    /// and `r_col` indexes low bits (`r_row.len() + r_col.len() == num_vars`).
    pub fn eval_matrix(
        &self,
        r_row: &[Fp3],
        r_col: &[Fp3],
    ) -> Result<Fp3, IopError> {
        if r_row.len() + r_col.len() != self.num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "eval_matrix vars {} + {} != {}",
                r_row.len(),
                r_col.len(),
                self.num_vars
            )));
        }
        let eq_r = eq_table(r_row)?;
        let eq_c = eq_table(r_col)?;
        let n_cols = eq_c.len();
        let mut total = Fp3::ZERO;
        for (i, &wr) in eq_r.iter().enumerate() {
            let row = &self.evals[i * n_cols..(i + 1) * n_cols];
            let mut row_acc = Fp3::ZERO;
            for (&val, &wc) in row.iter().zip(eq_c.iter()) {
                if !val.is_zero() {
                    row_acc += wc.mul_base(val);
                }
            }
            total += wr * row_acc;
        }
        Ok(total)
    }

    /// Fixes the high `r_high.len()` variables (row variables in row-major `[rows, cols]`),
    /// returning the remaining low-variable `MleFp3` of length `2^(num_vars - r_high.len())`:
    /// `out[j] = sum_i eq(r_high, i) * evals[(i << n_low) | j]`.
    pub fn fix_high_vars(&self, r_high: &[Fp3]) -> Result<MleFp3, IopError> {
        if r_high.len() > self.num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "fix_high_vars got {} coords for {}-var MLE",
                r_high.len(),
                self.num_vars
            )));
        }
        let n_low = self.num_vars - r_high.len();
        let low_len = 1usize << n_low;
        let eq_h = eq_table(r_high)?;
        let mut out = vec![Fp3::ZERO; low_len];
        for (i, &w) in eq_h.iter().enumerate() {
            let row = &self.evals[i * low_len..(i + 1) * low_len];
            for (dst, &val) in out.iter_mut().zip(row.iter()) {
                if !val.is_zero() {
                    *dst += w.mul_base(val);
                }
            }
        }
        MleFp3::new(out)
    }

    /// Fixes the low `r_low.len()` variables (column variables in row-major `[rows, cols]`),
    /// returning the remaining high-variable `MleFp3` of length `2^(num_vars - r_low.len())`:
    /// `out[i] = sum_j evals[(i << n_low) | j] * eq(r_low, j)`.
    pub fn fix_low_vars(&self, r_low: &[Fp3]) -> Result<MleFp3, IopError> {
        if r_low.len() > self.num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "fix_low_vars got {} coords for {}-var MLE",
                r_low.len(),
                self.num_vars
            )));
        }
        let n_high = self.num_vars - r_low.len();
        let high_len = 1usize << n_high;
        let eq_l = eq_table(r_low)?;
        let low_len = eq_l.len();
        let mut out = Vec::with_capacity(high_len);
        for i in 0..high_len {
            let row = &self.evals[i * low_len..(i + 1) * low_len];
            let mut acc = Fp3::ZERO;
            for (&val, &w) in row.iter().zip(eq_l.iter()) {
                if !val.is_zero() {
                    acc += w.mul_base(val);
                }
            }
            out.push(acc);
        }
        MleFp3::new(out)
    }

    /// Binds the lowest variable `x_0 = r0`, returning an `(n - 1)`-variable `MleFp3`.
    pub fn bind_lsb(&self, r0: Fp3) -> Result<MleFp3, IopError> {
        if self.num_vars == 0 {
            return Err(IopError::DimensionMismatch(
                "cannot bind variable on 0-var MLE".into(),
            ));
        }
        let half = self.evals.len() / 2;
        let mut out = Vec::with_capacity(half);
        for m in 0..half {
            let lo = self.evals[2 * m];
            let hi = self.evals[2 * m + 1];
            let diff = hi - lo;
            out.push(Fp3::from_base(lo) + r0.mul_base(diff));
        }
        MleFp3::new(out)
    }
}

/// Multilinear extension over extension-field evaluations `Fp3` (LSB-first indexing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MleFp3 {
    num_vars: usize,
    evals: Vec<Fp3>,
}

impl MleFp3 {
    /// Constructs an `MleFp3` from `2^num_vars` evaluations.
    pub fn new(evals: Vec<Fp3>) -> Result<Self, IopError> {
        let len = evals.len();
        if len == 0 || !len.is_power_of_two() {
            return Err(IopError::InvalidLength(len));
        }
        let num_vars = len.trailing_zeros() as usize;
        if num_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(len));
        }
        Ok(Self { num_vars, evals })
    }

    /// Lifts a base-field `MleFp` into `MleFp3`.
    #[must_use]
    pub fn from_mle_fp(mle: &MleFp) -> Self {
        Self {
            num_vars: mle.num_vars,
            evals: mle.evals.iter().map(|&x| Fp3::from_base(x)).collect(),
        }
    }

    /// Number of boolean variables `n` (`evals.len() == 2^n`).
    #[inline]
    #[must_use]
    pub const fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Read-only slice of hypercube evaluations.
    #[inline]
    #[must_use]
    pub fn evals(&self) -> &[Fp3] {
        &self.evals
    }

    /// Evaluates the multilinear extension at `point in Fp3^n` (LSB-first coordinates).
    pub fn eval(&self, point: &[Fp3]) -> Result<Fp3, IopError> {
        if point.len() != self.num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "MleFp3::eval expected {} coords, got {}",
                self.num_vars,
                point.len()
            )));
        }
        let eq = eq_table(point)?;
        let mut acc = Fp3::ZERO;
        for (&v, &w) in self.evals.iter().zip(eq.iter()) {
            acc += v * w;
        }
        Ok(acc)
    }

    /// Binds the lowest variable `x_0 = r0` in place, halving `evals.len()` and decrementing `num_vars`.
    pub fn bind_lsb_in_place(&mut self, r0: Fp3) -> Result<(), IopError> {
        if self.num_vars == 0 {
            return Err(IopError::DimensionMismatch(
                "cannot bind variable on 0-var MleFp3".into(),
            ));
        }
        let half = self.evals.len() / 2;
        for m in 0..half {
            let lo = self.evals[2 * m];
            let hi = self.evals[2 * m + 1];
            self.evals[m] = lo + r0 * (hi - lo);
        }
        self.evals.truncate(half);
        self.num_vars -= 1;
        Ok(())
    }

    /// Returns the single constant value when `num_vars == 0`.
    pub fn constant_value(&self) -> Result<Fp3, IopError> {
        if self.num_vars != 0 {
            return Err(IopError::DimensionMismatch(format!(
                "expected 0-var MleFp3, got {} vars",
                self.num_vars
            )));
        }
        Ok(self.evals[0])
    }
}

/// Zero-padded row-major 2D matrix over `Fp` with validated power-of-two hypercube dimensions.
///
/// Stores real logical dimensions `(real_rows, real_cols)` alongside padded hypercube sizes
/// `(2^row_vars, 2^col_vars)`. Every padding cell `(i >= real_rows || j >= real_cols)` is
/// guaranteed to be `Fp::ZERO`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixFp {
    real_rows: usize,
    real_cols: usize,
    row_vars: usize,
    col_vars: usize,
    mle: MleFp,
}

impl MatrixFp {
    /// Minimum power-of-two variable count covering `n` (`n == 0` -> `0`, `n == 1` -> `0`, `n == 768` -> `10`).
    #[must_use]
    pub const fn vars_for_dim(n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (n - 1).ilog2() as usize + 1
        }
    }

    /// Builds a zero-padded `MatrixFp` from dense row-major `[real_rows, real_cols]` data
    /// using minimal power-of-two hypercube sizes.
    pub fn from_dense_row_major(
        real_rows: usize,
        real_cols: usize,
        data: &[Fp],
    ) -> Result<Self, IopError> {
        let row_vars = Self::vars_for_dim(real_rows);
        let col_vars = Self::vars_for_dim(real_cols);
        Self::from_dense_row_major_with_vars(real_rows, real_cols, row_vars, col_vars, data)
    }

    /// Builds a zero-padded `MatrixFp` from dense row-major `[real_rows, real_cols]` data
    /// inside an explicit `(2^row_vars, 2^col_vars)` hypercube.
    pub fn from_dense_row_major_with_vars(
        real_rows: usize,
        real_cols: usize,
        row_vars: usize,
        col_vars: usize,
        data: &[Fp],
    ) -> Result<Self, IopError> {
        if real_rows == 0 || real_cols == 0 {
            return Err(IopError::DimensionMismatch(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        let total_vars = row_vars
            .checked_add(col_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total_vars));
        }
        let padded_rows = 1usize << row_vars;
        let padded_cols = 1usize << col_vars;
        if real_rows > padded_rows || real_cols > padded_cols {
            return Err(IopError::DimensionMismatch(format!(
                "real shape {real_rows}x{real_cols} exceeds padded {padded_rows}x{padded_cols}"
            )));
        }
        let expected = real_rows
            .checked_mul(real_cols)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if data.len() != expected {
            return Err(IopError::DimensionMismatch(format!(
                "expected {expected} entries for {real_rows}x{real_cols}, got {}",
                data.len()
            )));
        }
        let total_padded = padded_rows
            .checked_mul(padded_cols)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        let mut evals = vec![Fp::ZERO; total_padded];
        for i in 0..real_rows {
            evals[i * padded_cols..i * padded_cols + real_cols]
                .copy_from_slice(&data[i * real_cols..(i + 1) * real_cols]);
        }
        let mle = MleFp::new(evals)?;
        Ok(Self {
            real_rows,
            real_cols,
            row_vars,
            col_vars,
            mle,
        })
    }

    /// Builds a zero-padded `MatrixFp` from already-padded row-major `[2^row_vars, 2^col_vars]`
    /// evaluations, strictly verifying that every padding cell is `Fp::ZERO`.
    pub fn from_padded_checked(
        real_rows: usize,
        real_cols: usize,
        row_vars: usize,
        col_vars: usize,
        evals: Vec<Fp>,
    ) -> Result<Self, IopError> {
        if real_rows == 0 || real_cols == 0 {
            return Err(IopError::DimensionMismatch(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        let total_vars = row_vars
            .checked_add(col_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total_vars));
        }
        let padded_rows = 1usize << row_vars;
        let padded_cols = 1usize << col_vars;
        if real_rows > padded_rows || real_cols > padded_cols {
            return Err(IopError::DimensionMismatch(format!(
                "real shape {real_rows}x{real_cols} exceeds padded {padded_rows}x{padded_cols}"
            )));
        }
        let total_padded = padded_rows
            .checked_mul(padded_cols)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if evals.len() != total_padded {
            return Err(IopError::InvalidLength(evals.len()));
        }
        for i in 0..padded_rows {
            let col_start = if i < real_rows { real_cols } else { 0 };
            for j in col_start..padded_cols {
                if !evals[i * padded_cols + j].is_zero() {
                    return Err(IopError::NonZeroPadding(format!(
                        "non-zero entry at padded coordinate ({i}, {j})"
                    )));
                }
            }
        }
        let mle = MleFp::new(evals)?;
        Ok(Self {
            real_rows,
            real_cols,
            row_vars,
            col_vars,
            mle,
        })
    }

    /// Validates that a `[2^row_vars, 4096]` permuted `QKV` matrix (`E04` / `E04b`,
    /// `lane = sec * 1024 + h * 64 + i` for `sec in 0..3`, `h in 0..12`, `i in 0..64`)
    /// has strictly `Fp::ZERO` in all `1,792` padded columns per row (`[768, 1024)`,
    /// `[1792, 2048)`, `[2816, 4096)`) and all padded rows (`i >= real_rows`).
    pub fn from_qkv_permuted_checked(
        real_rows: usize,
        row_vars: usize,
        evals: Vec<Fp>,
    ) -> Result<Self, IopError> {
        let col_vars = 12usize;
        let padded_cols = 4096usize;
        let real_cols = 2 * 1024 + 12 * 64; // 2816 = highest active lane + 1
        let mat = Self::from_padded_checked(real_rows, real_cols, row_vars, col_vars, evals)?;
        // Additionally validate the 2 internal head-padding gaps [768, 1024) and [1792, 2048)
        // on every active row (rows >= real_rows and cols >= 2816 are already verified zero above).
        let raw = mat.mle.evals();
        for i in 0..real_rows {
            let row_base = i * padded_cols;
            for gap in [768..1024, 1792..2048] {
                for j in gap {
                    if !raw[row_base + j].is_zero() {
                        return Err(IopError::NonZeroPadding(format!(
                            "non-zero entry in internal QKV gap at ({i}, {j})"
                        )));
                    }
                }
            }
        }
        Ok(mat)
    }

    /// Validates a transposed permuted `W_qkv` weight matrix (`[4096, 2^k_vars]`, where row
    /// `lane = sec * 1024 + h * 64 + i` holds column `lane` of `W_qkv`), enforcing strictly
    /// `Fp::ZERO` in all `1,792` padded lane rows (`[768, 1024)`, `[1792, 2048)`, `[2816, 4096)`)
    /// and all padded columns (`k >= real_k`).
    pub fn from_qkv_weights_transposed_checked(
        real_k: usize,
        k_vars: usize,
        evals: Vec<Fp>,
    ) -> Result<Self, IopError> {
        let row_vars = 12usize;
        let real_rows = 2 * 1024 + 12 * 64; // 2816
        let mat = Self::from_padded_checked(real_rows, real_k, row_vars, k_vars, evals)?;
        let padded_cols = 1usize << k_vars;
        let raw = mat.mle.evals();
        for gap in [768..1024, 1792..2048] {
            for lane in gap {
                let row_base = lane * padded_cols;
                for k in 0..real_k {
                    if !raw[row_base + k].is_zero() {
                        return Err(IopError::NonZeroPadding(format!(
                            "non-zero entry in internal transposed QKV weight gap at ({lane}, {k})"
                        )));
                    }
                }
            }
        }
        Ok(mat)
    }

    /// Canonical domain-separated `BLAKE3` digest of this `MatrixFp` (binds shape, padding
    /// variables, and all hypercube evaluations into the transcript before squeezing challenges).
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-matrix-fp-v1");
        h.update(&(self.real_rows as u64).to_le_bytes());
        h.update(&(self.real_cols as u64).to_le_bytes());
        h.update(&(self.row_vars as u64).to_le_bytes());
        h.update(&(self.col_vars as u64).to_le_bytes());
        for &v in self.mle.evals() {
            h.update(&v.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Logical unpadded row count.
    #[inline]
    #[must_use]
    pub const fn real_rows(&self) -> usize {
        self.real_rows
    }

    /// Logical unpadded column count.
    #[inline]
    #[must_use]
    pub const fn real_cols(&self) -> usize {
        self.real_cols
    }

    /// Padded row variable count (`padded_rows == 2^row_vars`).
    #[inline]
    #[must_use]
    pub const fn row_vars(&self) -> usize {
        self.row_vars
    }

    /// Padded column variable count (`padded_cols == 2^col_vars`).
    #[inline]
    #[must_use]
    pub const fn col_vars(&self) -> usize {
        self.col_vars
    }

    /// Underlying padded multilinear extension.
    #[inline]
    #[must_use]
    pub const fn mle(&self) -> &MleFp {
        &self.mle
    }

    /// Reads matrix entry `(i, j)` in padded coordinates.
    #[inline]
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> Fp {
        let padded_rows = 1usize << self.row_vars;
        let padded_cols = 1usize << self.col_vars;
        assert!(
            i < padded_rows && j < padded_cols,
            "MatrixFp::get({i}, {j}) out of bounds for {padded_rows}x{padded_cols}"
        );
        self.mle.evals()[i * padded_cols + j]
    }

    /// Evaluates the matrix MLE at `(r_row, r_col)` (skipping guaranteed-zero padding lanes).
    pub fn eval(&self, r_row: &[Fp3], r_col: &[Fp3]) -> Result<Fp3, IopError> {
        if r_row.len() != self.row_vars || r_col.len() != self.col_vars {
            return Err(IopError::DimensionMismatch(format!(
                "MatrixFp::eval expected ({}, {}) vars, got ({}, {})",
                self.row_vars,
                self.col_vars,
                r_row.len(),
                r_col.len()
            )));
        }
        let eq_r = eq_table(r_row)?;
        let eq_c = eq_table(r_col)?;
        let padded_cols = 1usize << self.col_vars;
        let evals = self.mle.evals();
        let mut total = Fp3::ZERO;
        for (i, &wr) in eq_r.iter().take(self.real_rows).enumerate() {
            let row = &evals[i * padded_cols..i * padded_cols + self.real_cols];
            let mut row_acc = Fp3::ZERO;
            for (&val, &wc) in row.iter().zip(eq_c.iter()) {
                if !val.is_zero() {
                    row_acc += wc.mul_base(val);
                }
            }
            total += wr * row_acc;
        }
        Ok(total)
    }

    /// Fixes row coordinates `r_row`, returning the column `MleFp3` of `col_vars` variables
    /// (skipping guaranteed-zero padding lanes).
    pub fn fix_rows(&self, r_row: &[Fp3]) -> Result<MleFp3, IopError> {
        if r_row.len() != self.row_vars {
            return Err(IopError::DimensionMismatch(format!(
                "fix_rows expected {} vars, got {}",
                self.row_vars,
                r_row.len()
            )));
        }
        let eq_r = eq_table(r_row)?;
        let padded_cols = 1usize << self.col_vars;
        let evals = self.mle.evals();
        let mut out = vec![Fp3::ZERO; padded_cols];
        for (i, &wr) in eq_r.iter().take(self.real_rows).enumerate() {
            let row = &evals[i * padded_cols..i * padded_cols + self.real_cols];
            for (dst, &val) in out.iter_mut().zip(row.iter()) {
                if !val.is_zero() {
                    *dst += wr.mul_base(val);
                }
            }
        }
        MleFp3::new(out)
    }

    /// Fixes column coordinates `r_col`, returning the row `MleFp3` of `row_vars` variables
    /// (skipping guaranteed-zero padding lanes).
    pub fn fix_cols(&self, r_col: &[Fp3]) -> Result<MleFp3, IopError> {
        if r_col.len() != self.col_vars {
            return Err(IopError::DimensionMismatch(format!(
                "fix_cols expected {} vars, got {}",
                self.col_vars,
                r_col.len()
            )));
        }
        let eq_c = eq_table(r_col)?;
        let padded_rows = 1usize << self.row_vars;
        let padded_cols = 1usize << self.col_vars;
        let evals = self.mle.evals();
        let mut out = vec![Fp3::ZERO; padded_rows];
        for (i, dst) in out.iter_mut().take(self.real_rows).enumerate() {
            let row = &evals[i * padded_cols..i * padded_cols + self.real_cols];
            let mut acc = Fp3::ZERO;
            for (&val, &wc) in row.iter().zip(eq_c.iter()) {
                if !val.is_zero() {
                    acc += wc.mul_base(val);
                }
            }
            *dst = acc;
        }
        MleFp3::new(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eq_table_matches_pointwise_eq_eval_and_sums_to_one() {
        let r = [
            Fp3::new(Fp::from_u64_reduce(7), Fp::from_u64_reduce(11), Fp::from_u64_reduce(13)),
            Fp3::new(Fp::from_u64_reduce(19), Fp::from_u64_reduce(23), Fp::from_u64_reduce(29)),
            Fp3::new(Fp::from_u64_reduce(31), Fp::from_u64_reduce(37), Fp::from_u64_reduce(41)),
        ];
        let table = eq_table(&r).unwrap();
        assert_eq!(table.len(), 8);
        let mut sum = Fp3::ZERO;
        for (idx, &val) in table.iter().enumerate() {
            assert_eq!(val, eq_eval_point_index(&r, idx).unwrap());
            let bits = [
                Fp3::from_base(Fp::from_u64_reduce((idx & 1) as u64)),
                Fp3::from_base(Fp::from_u64_reduce(((idx >> 1) & 1) as u64)),
                Fp3::from_base(Fp::from_u64_reduce(((idx >> 2) & 1) as u64)),
            ];
            assert_eq!(val, eq_eval(&r, &bits).unwrap());
            sum += val;
        }
        assert_eq!(sum, Fp3::ONE);
    }

    #[test]
    fn mle_binding_matches_direct_evaluation_and_zero_vars() {
        let mle0 = MleFp::new(vec![Fp::from_u64_reduce(99)]).unwrap();
        assert_eq!(mle0.eval(&[]).unwrap(), Fp3::from_base(Fp::from_u64_reduce(99)));
        assert!(mle0.bind_lsb(Fp3::ONE).is_err());

        let evals: Vec<Fp> = (0..16u64).map(|i| Fp::from_u64_reduce(i * 17 + 3)).collect();
        let mle = MleFp::new(evals).unwrap();
        let r = [
            Fp3::new(Fp::from_u64_reduce(3), Fp::from_u64_reduce(5), Fp::from_u64_reduce(7)),
            Fp3::new(Fp::from_u64_reduce(11), Fp::from_u64_reduce(13), Fp::from_u64_reduce(17)),
            Fp3::new(Fp::from_u64_reduce(19), Fp::from_u64_reduce(23), Fp::from_u64_reduce(29)),
            Fp3::new(Fp::from_u64_reduce(31), Fp::from_u64_reduce(37), Fp::from_u64_reduce(41)),
        ];
        let direct = mle.eval(&r).unwrap();

        // Bind sequentially LSB-first and verify identical final value.
        let mut folded = mle.bind_lsb(r[0]).unwrap();
        for &rk in &r[1..] {
            folded.bind_lsb_in_place(rk).unwrap();
        }
        assert_eq!(folded.constant_value().unwrap(), direct);

        // Matrix evaluation with 2 row vars (high) and 2 col vars (low) must equal direct eval(&[c0,c1,r0,r1]).
        let mat_eval = mle.eval_matrix(&r[2..4], &r[0..2]).unwrap();
        assert_eq!(mat_eval, direct);
        assert_eq!(mle.fix_high_vars(&r[2..4]).unwrap().eval(&r[0..2]).unwrap(), direct);
        assert_eq!(mle.fix_low_vars(&r[0..2]).unwrap().eval(&r[2..4]).unwrap(), direct);
    }

    #[test]
    fn matrix_fp_rejects_nonzero_padding() {
        let mut bad = vec![Fp::ZERO; 16];
        bad[0] = Fp::ONE;
        bad[3] = Fp::TWO; // col 3 is padding when real_cols = 3
        assert!(matches!(
            MatrixFp::from_padded_checked(3, 3, 2, 2, bad),
            Err(IopError::NonZeroPadding(_))
        ));

        // MatrixFp fast zero-skipping methods must match dense MleFp methods identically.
        let r = [
            Fp3::new(Fp::from_u64_reduce(3), Fp::from_u64_reduce(5), Fp::from_u64_reduce(7)),
            Fp3::new(Fp::from_u64_reduce(11), Fp::from_u64_reduce(13), Fp::from_u64_reduce(17)),
            Fp3::new(Fp::from_u64_reduce(19), Fp::from_u64_reduce(23), Fp::from_u64_reduce(29)),
            Fp3::new(Fp::from_u64_reduce(31), Fp::from_u64_reduce(37), Fp::from_u64_reduce(41)),
        ];
        let data: Vec<Fp> = (0..15u64).map(|i| Fp::from_u64_reduce(i * 11 + 5)).collect();
        let mat = MatrixFp::from_dense_row_major(3, 5, &data).unwrap();
        let rr = &r[0..2];
        let rc = &r[1..4];
        assert_eq!(mat.eval(rr, rc).unwrap(), mat.mle().eval_matrix(rr, rc).unwrap());
        assert_eq!(mat.fix_rows(rr).unwrap(), mat.mle().fix_high_vars(rr).unwrap());
        assert_eq!(mat.fix_cols(rc).unwrap(), mat.mle().fix_low_vars(rc).unwrap());

        // Checked arithmetic must reject overflowing variable sums cleanly without panicking.
        assert!(MatrixFp::from_padded_checked(1, 1, usize::MAX, 1, vec![]).is_err());
        assert!(MatrixFp::from_dense_row_major_with_vars(1, 1, usize::MAX, 1, &[Fp::ONE]).is_err());

        // QKV permuted validator rejects non-zero entries in every internal gap and suffix region.
        for bad_col in [768usize, 1023, 1792, 2047, 2816, 3071, 3072, 4095] {
            let mut bad_qkv = vec![Fp::ZERO; 2 * 4096];
            bad_qkv[bad_col] = Fp::ONE;
            assert!(
                matches!(
                    MatrixFp::from_qkv_permuted_checked(2, 1, bad_qkv),
                    Err(IopError::NonZeroPadding(_))
                ),
                "expected NonZeroPadding for QKV col {bad_col}"
            );
            // Transposed W_qkv [4096, 2^k_vars] validator rejects the same internal/suffix lane gaps!
            let mut bad_wqkv_t = vec![Fp::ZERO; 4096 * 4];
            bad_wqkv_t[bad_col * 4] = Fp::ONE;
            assert!(
                matches!(
                    MatrixFp::from_qkv_weights_transposed_checked(3, 2, bad_wqkv_t),
                    Err(IopError::NonZeroPadding(_))
                ),
                "expected NonZeroPadding for transposed QKV weight lane {bad_col}"
            );
        }
    }
}
