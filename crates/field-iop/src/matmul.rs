//! Thaler MatMul sumcheck, batched multi-head MatMul sumcheck, and 16-round sparse `wte`
//! embedding lookup sumcheck (`E01` reusing the exact tied `W_emb` MLE of `E14`).
//!
//! Note on M2 scope: this module implements the bare multilinear IOP algebra over `Fp` / `Fp3`.
//! Polynomial commitments (`p3-whir`, M4) and zero-knowledge masking / committed evaluations (M6)
//! wrap these oracle evaluation claims in later milestones.

use crate::field::{Fp, Fp3};
use crate::mle::{IopError, MAX_MLE_VARS, MatrixFp, MleFp, eq_eval_point_index, eq_table};
use crate::sumcheck::{
    SumcheckProof, Transcript, UnivariatePoly, absorb_round_poly, absorb_sumcheck_header,
    prove_sumcheck_product, verify_sumcheck,
};

/// Dimensions and layout specification for a Thaler MatMul instance.
///
/// - When `right_transposed == false`: proves `C = A * B` with `A: [real_m, real_k]`,
///   `B: [real_k, real_n]`, `C: [real_m, real_n]`.
/// - When `right_transposed == true`: proves `C = A * B^T` with `A: [real_m, real_k]`,
///   `B: [real_n, real_k]`, `C: [real_m, real_n]` (used for `Q * K^T` and tied `H * W_emb^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMulSpec {
    /// Logical rows of `A` and `C`.
    pub real_m: usize,
    /// Logical shared reduction width `K`.
    pub real_k: usize,
    /// Logical columns of `C` (columns of `B` if `!right_transposed`, rows of `B` if `right_transposed`).
    pub real_n: usize,
    /// Padded row variables (`2^row_vars >= real_m`).
    pub row_vars: usize,
    /// Padded reduction variables (`2^k_vars >= real_k`).
    pub k_vars: usize,
    /// Padded column variables (`2^col_vars >= real_n`).
    pub col_vars: usize,
    /// Whether the right-hand matrix `B` is stored transposed `[real_n, real_k]`.
    pub right_transposed: bool,
}

impl MatMulSpec {
    /// Constructs and validates a `MatMulSpec` using minimal power-of-two padded sizes.
    pub fn new(
        real_m: usize,
        real_k: usize,
        real_n: usize,
        right_transposed: bool,
    ) -> Result<Self, IopError> {
        let spec = Self {
            real_m,
            real_k,
            real_n,
            row_vars: MatrixFp::vars_for_dim(real_m),
            k_vars: MatrixFp::vars_for_dim(real_k),
            col_vars: MatrixFp::vars_for_dim(real_n),
            right_transposed,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates all dimensions and power-of-two padding bounds using checked arithmetic.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.real_m == 0 || self.real_k == 0 || self.real_n == 0 {
            return Err(IopError::DimensionMismatch(
                "MatMulSpec dimensions must all be non-zero".into(),
            ));
        }
        for (a, b) in [
            (self.row_vars, self.k_vars),
            (self.k_vars, self.col_vars),
            (self.row_vars, self.col_vars),
        ] {
            let sum = a.checked_add(b).ok_or(IopError::InvalidLength(usize::MAX))?;
            if sum > MAX_MLE_VARS {
                return Err(IopError::InvalidLength(sum));
            }
        }
        if self.real_m > (1usize << self.row_vars)
            || self.real_k > (1usize << self.k_vars)
            || self.real_n > (1usize << self.col_vars)
        {
            return Err(IopError::DimensionMismatch(
                "MatMulSpec real dimensions exceed padded hypercube".into(),
            ));
        }
        Ok(())
    }

    fn validate_matrices(&self, a: &MatrixFp, b: &MatrixFp, c: &MatrixFp) -> Result<(), IopError> {
        self.validate()?;
        if a.real_rows() != self.real_m
            || a.real_cols() != self.real_k
            || a.row_vars() != self.row_vars
            || a.col_vars() != self.k_vars
        {
            return Err(IopError::DimensionMismatch("matrix A shape mismatch".into()));
        }
        if self.right_transposed {
            if b.real_rows() != self.real_n
                || b.real_cols() != self.real_k
                || b.row_vars() != self.col_vars
                || b.col_vars() != self.k_vars
            {
                return Err(IopError::DimensionMismatch(
                    "transposed matrix B shape mismatch".into(),
                ));
            }
        } else if b.real_rows() != self.real_k
            || b.real_cols() != self.real_n
            || b.row_vars() != self.k_vars
            || b.col_vars() != self.col_vars
        {
            return Err(IopError::DimensionMismatch("matrix B shape mismatch".into()));
        }
        if c.real_rows() != self.real_m
            || c.real_cols() != self.real_n
            || c.row_vars() != self.row_vars
            || c.col_vars() != self.col_vars
        {
            return Err(IopError::DimensionMismatch("matrix C shape mismatch".into()));
        }
        Ok(())
    }
}

/// Computes the exact matrix product `C = A * B` (or `A * B^T`) over `Fp` for testing and witness
/// building, preserving explicit (potentially nonminimal) padding variables from `A` and `B`
/// and validating output hypercube bounds before allocation.
pub fn matmul_fp(a: &MatrixFp, b: &MatrixFp, right_transposed: bool) -> Result<MatrixFp, IopError> {
    let m = a.real_rows();
    let k = a.real_cols();
    let (n, b_k_vars, out_col_vars) = if right_transposed {
        if b.real_cols() != k {
            return Err(IopError::DimensionMismatch(format!(
                "A*B^T inner dim mismatch: {} vs {}",
                k,
                b.real_cols()
            )));
        }
        (b.real_rows(), b.col_vars(), b.row_vars())
    } else {
        if b.real_rows() != k {
            return Err(IopError::DimensionMismatch(format!(
                "A*B inner dim mismatch: {} vs {}",
                k,
                b.real_rows()
            )));
        }
        (b.real_cols(), b.row_vars(), b.col_vars())
    };
    if a.col_vars() != b_k_vars {
        return Err(IopError::DimensionMismatch(format!(
            "matmul reduction hypercube vars mismatch: {} vs {b_k_vars}",
            a.col_vars()
        )));
    }
    let out_row_vars = a.row_vars();
    let out_total_vars = out_row_vars
        .checked_add(out_col_vars)
        .ok_or(IopError::InvalidLength(usize::MAX))?;
    if out_total_vars > MAX_MLE_VARS {
        return Err(IopError::InvalidLength(out_total_vars));
    }
    let out_len = m
        .checked_mul(n)
        .ok_or(IopError::InvalidLength(usize::MAX))?;

    let mut out = vec![Fp::ZERO; out_len];
    for i in 0..m {
        for j in 0..n {
            let mut acc = Fp::ZERO;
            for kk in 0..k {
                let bv = if right_transposed {
                    b.get(j, kk)
                } else {
                    b.get(kk, j)
                };
                acc += a.get(i, kk) * bv;
            }
            out[i * n + j] = acc;
        }
    }
    MatrixFp::from_dense_row_major_with_vars(m, n, out_row_vars, out_col_vars, &out)
}

/// Typed commitment digests for all 3 matrices `(A, B, C)` of a Thaler MatMul instance.
///
/// Absorbed into the transcript strictly BEFORE squeezing `(r_row, r_col)`. In M2 direct-oracle
/// verification, built via [`Self::from_matrices`]; in M4+, populated with the `p3-whir` Merkle
/// commitment roots from `vk.bin` and the witness trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMulCommitments {
    /// Commitment/digest of `A`.
    pub a: [u8; 32],
    /// Commitment/digest of `B`.
    pub b: [u8; 32],
    /// Commitment/digest of `C`.
    pub c: [u8; 32],
}

impl MatMulCommitments {
    /// Computes canonical `BLAKE3` digests directly from `(A, B, C)`.
    #[must_use]
    pub fn from_matrices(a: &MatrixFp, b: &MatrixFp, c: &MatrixFp) -> Self {
        Self {
            a: a.digest(),
            b: b.digest(),
            c: c.digest(),
        }
    }
}

/// Typed commitment digests for all `H` heads `(A_h, B_h, C_h)` of a batched MatMul instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedMatMulCommitments {
    /// Per-head commitments/digests of `A_h`.
    pub a: Vec<[u8; 32]>,
    /// Per-head commitments/digests of `B_h`.
    pub b: Vec<[u8; 32]>,
    /// Per-head commitments/digests of `C_h`.
    pub c: Vec<[u8; 32]>,
}

impl BatchedMatMulCommitments {
    /// Computes canonical `BLAKE3` digests directly from `(as_list, bs_list, cs_list)`.
    pub fn from_matrices(
        as_list: &[MatrixFp],
        bs_list: &[MatrixFp],
        cs_list: &[MatrixFp],
    ) -> Result<Self, IopError> {
        if as_list.is_empty() {
            return Err(IopError::EmptyBatch);
        }
        if bs_list.len() != as_list.len() || cs_list.len() != as_list.len() {
            return Err(IopError::DimensionMismatch(
                "batched commitment slice lengths differ".into(),
            ));
        }
        Ok(Self {
            a: as_list.iter().map(MatrixFp::digest).collect(),
            b: bs_list.iter().map(MatrixFp::digest).collect(),
            c: cs_list.iter().map(MatrixFp::digest).collect(),
        })
    }
}

/// Typed commitment digests for all 4 oracles `(W_emb, nu_v, E_raw, nu_tok)` of `E01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseLookupCommitments {
    /// Commitment/digest of tied `W_emb`.
    pub w_emb: [u8; 32],
    /// Commitment/digest of row exponents `nu_v`.
    pub nu_v: [u8; 32],
    /// Commitment/digest of looked-up `E_raw`.
    pub e_raw: [u8; 32],
    /// Commitment/digest of looked-up `nu_tok`.
    pub nu_tok: [u8; 32],
}

impl SparseLookupCommitments {
    /// Computes canonical `BLAKE3` digests directly from `SparseLookupOracles`.
    #[must_use]
    pub fn from_oracles(oracles: SparseLookupOracles<'_>) -> Self {
        Self {
            w_emb: oracles.w_emb.digest(),
            nu_v: oracles.nu_v.digest(),
            e_raw: oracles.e_raw.digest(),
            nu_tok: oracles.nu_tok.digest(),
        }
    }
}

/// Fixed GPT-2 prompt length (`P = 512`).
pub const GPT2_PROMPT_LEN: usize = 512;
/// Fixed GPT-2 reply length (`R = 512`).
pub const GPT2_REPLY_LEN: usize = 512;
/// Fixed GPT-2 active teacher-forced sequence length (`P + R - 1 = 1023`).
pub const GPT2_ACTIVE_SEQ_LEN: usize = GPT2_PROMPT_LEN + GPT2_REPLY_LEN - 1;
/// Fixed GPT-2 vocabulary size (`V = 50_257`).
pub const GPT2_VOCAB_SIZE: usize = 50_257;

/// Statement-level validator checking exact prompt/reply lengths AND that EVERY public token
/// (all `expected_prompt_len + expected_reply_len` tokens, including the final `reply[R - 1]`
/// which enters `E15` and never enters `E01`'s `seq_in`) lies strictly in `0..vocab_size`.
///
/// Returns the canonical `seq_in = prompt || reply[0..R-1]` vector for `E01`. Must be called
/// before initializing proof challenges so the prompt/reply boundary can never shift.
pub fn validate_public_io(
    prompt: &[u32],
    reply: &[u32],
    expected_prompt_len: usize,
    expected_reply_len: usize,
    vocab_size: usize,
) -> Result<Vec<u32>, IopError> {
    if expected_prompt_len == 0 || expected_reply_len == 0 || vocab_size == 0 {
        return Err(IopError::DimensionMismatch(
            "expected prompt/reply lengths and vocab_size must be non-zero".into(),
        ));
    }
    if prompt.len() != expected_prompt_len || reply.len() != expected_reply_len {
        return Err(IopError::DimensionMismatch(format!(
            "public I/O length mismatch: expected ({expected_prompt_len}, {expected_reply_len}), got ({}, {})",
            prompt.len(),
            reply.len()
        )));
    }
    for (pos, &tok) in prompt.iter().chain(reply.iter()).enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(IopError::OutOfRangeToken {
                pos,
                token: tok,
                vocab_size,
            });
        }
    }
    let mut seq_in = Vec::with_capacity(expected_prompt_len + expected_reply_len - 1);
    seq_in.extend_from_slice(prompt);
    seq_in.extend_from_slice(&reply[..expected_reply_len - 1]);
    Ok(seq_in)
}

/// Fixed GPT-2 (`512 + 512`, `V = 50_257`) statement-level validator returning the canonical
/// `1,023`-token `seq_in = prompt[0..512] || reply[0..511]` for `E01`.
pub fn validate_gpt2_public_io(prompt: &[u32], reply: &[u32]) -> Result<Vec<u32>, IopError> {
    validate_public_io(
        prompt,
        reply,
        GPT2_PROMPT_LEN,
        GPT2_REPLY_LEN,
        GPT2_VOCAB_SIZE,
    )
}

/// Typed reference to a fixed-prefix subcube of a parent committed matrix (such as `Q[h]`,
/// `K[h]`, `V[h]` inside `QKV` for `E04b` or `O[h]` inside `CTX` for `E07b`).
///
/// Under LSB-first column indexing, a subcube fixes the high column bits (e.g., `[bits_lsb(h, 4),
/// bits_lsb(sec, 2)]` above the 6-bit local `i` coordinate) and expands any local evaluation
/// coordinate `r_local` into the full parent column point `[r_local..., fixed_high_col_bits...]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubcubeRef {
    /// Commitment/digest of the parent matrix (`QKV` or `CTX`).
    pub parent_root: [u8; 32],
    /// Fixed high column bits in LSB-first order appended above the local column coordinates.
    pub fixed_high_col_bits: Vec<bool>,
}

impl SubcubeRef {
    /// Constructs the exact `E04b` `QKV` subcube reference (`sec in 0..3`, `h in 0..12`, 6-bit `i`).
    pub fn qkv_head(parent_root: [u8; 32], sec: usize, head: usize) -> Result<Self, IopError> {
        if sec >= 3 || head >= 12 {
            return Err(IopError::DimensionMismatch(format!(
                "invalid QKV subcube (sec={sec}, head={head})"
            )));
        }
        let mut bits = Vec::with_capacity(6);
        for b in 0..4 {
            bits.push(((head >> b) & 1) == 1);
        }
        for b in 0..2 {
            bits.push(((sec >> b) & 1) == 1);
        }
        Ok(Self {
            parent_root,
            fixed_high_col_bits: bits,
        })
    }

    /// Constructs the exact `E07b` `CTX` subcube reference (`h in 0..12`, 6-bit `i`).
    pub fn ctx_head(parent_root: [u8; 32], head: usize) -> Result<Self, IopError> {
        if head >= 12 {
            return Err(IopError::DimensionMismatch(format!(
                "invalid CTX subcube head={head}"
            )));
        }
        let bits = (0..4).map(|b| ((head >> b) & 1) == 1).collect();
        Ok(Self {
            parent_root,
            fixed_high_col_bits: bits,
        })
    }

    /// Expands local column coordinates `r_local` into the full parent-matrix column coordinates.
    #[must_use]
    pub fn expand_col_point(&self, r_local: &[Fp3]) -> Vec<Fp3> {
        let mut out = Vec::with_capacity(r_local.len() + self.fixed_high_col_bits.len());
        out.extend_from_slice(r_local);
        for &bit in &self.fixed_high_col_bits {
            out.push(if bit { Fp3::ONE } else { Fp3::ZERO });
        }
        out
    }

    /// Domain-separated commitment digest binding BOTH `parent_root` AND `fixed_high_col_bits`
    /// so distinct heads sharing one parent root can never collide or permute silently.
    #[must_use]
    pub fn addressed_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gpt2-zk-subcube-ref-v1");
        h.update(&self.parent_root);
        h.update(&(self.fixed_high_col_bits.len() as u64).to_le_bytes());
        for &bit in &self.fixed_high_col_bits {
            h.update(&[u8::from(bit)]);
        }
        *h.finalize().as_bytes()
    }
}

/// Non-interactive Thaler MatMul sumcheck proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulProof {
    /// Claimed evaluation `C~(r_row, r_col)`.
    pub claimed_c: Fp3,
    /// `k_vars`-round degree-2 product sumcheck proof.
    pub sumcheck: SumcheckProof,
    /// Claimed evaluation `A~(r_row, r_k)`.
    pub eval_a: Fp3,
    /// Claimed evaluation `B~(r_k, r_col)` (or `B~(r_col, r_k)` if `right_transposed`).
    pub eval_b: Fp3,
}

/// Reduced MLE evaluation points returned by `verify_matmul` for PCS opening checks.
#[must_use = "caller MUST discharge every MatMul oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulOracleClaims {
    /// Random row challenge `r_row`.
    pub r_row: Vec<Fp3>,
    /// Random column challenge `r_col`.
    pub r_col: Vec<Fp3>,
    /// Random reduction challenge `r_k` from sumcheck.
    pub r_k: Vec<Fp3>,
    /// Claimed `C~(r_row, r_col)`.
    pub claimed_c: Fp3,
    /// Claimed `A~(r_row, r_k)`.
    pub eval_a: Fp3,
    /// Claimed `B~(r_k, r_col)` (or `B~(r_col, r_k)` if `right_transposed`).
    pub eval_b: Fp3,
}

fn absorb_matmul_spec(
    transcript: &mut impl Transcript,
    domain: &'static [u8],
    spec: &MatMulSpec,
    batch_count: usize,
    statement_binding: &[u8],
) {
    transcript.absorb_bytes(b"mm_domain", domain);
    transcript.absorb_u64(b"mm_batch", batch_count as u64);
    transcript.absorb_u64(b"mm_real_m", spec.real_m as u64);
    transcript.absorb_u64(b"mm_real_k", spec.real_k as u64);
    transcript.absorb_u64(b"mm_real_n", spec.real_n as u64);
    transcript.absorb_u64(b"mm_row_vars", spec.row_vars as u64);
    transcript.absorb_u64(b"mm_k_vars", spec.k_vars as u64);
    transcript.absorb_u64(b"mm_col_vars", spec.col_vars as u64);
    transcript.absorb_u64(b"mm_transposed", u64::from(spec.right_transposed));
    transcript.absorb_bytes(b"mm_binding", statement_binding);
}

fn squeeze_vec(transcript: &mut impl Transcript, label: &'static [u8], len: usize) -> Vec<Fp3> {
    (0..len).map(|_| transcript.squeeze_fp3(label)).collect()
}

/// Proves `C = A * B` (or `A * B^T`) via Thaler's MatMul sumcheck: `O(MK + KN)` sumcheck
/// folding plus `O(MN)` to evaluate `C~(r_row, r_col)` directly (`O(MK + KN + MN)` total for
/// minimally padded dimensions).
///
/// Absorbs all 3 typed oracle commitments in `commitments` (plus `statement_binding`) strictly
/// before squeezing `(r_row, r_col)`.
pub fn prove_matmul(
    spec: &MatMulSpec,
    a: &MatrixFp,
    b: &MatrixFp,
    c: &MatrixFp,
    commitments: &MatMulCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<MatMulProof, IopError> {
    spec.validate_matrices(a, b, c)?;
    absorb_matmul_spec(transcript, b"thaler-matmul-v1", spec, 1, statement_binding);
    transcript.absorb_bytes(b"mm_com_a", &commitments.a);
    transcript.absorb_bytes(b"mm_com_b", &commitments.b);
    transcript.absorb_bytes(b"mm_com_c", &commitments.c);

    let r_row = squeeze_vec(transcript, b"mm_r_row", spec.row_vars);
    let r_col = squeeze_vec(transcript, b"mm_r_col", spec.col_vars);

    let claimed_c = c.eval(&r_row, &r_col)?;
    transcript.absorb_fp3(b"mm_claimed_c", claimed_c);

    let f = a.fix_rows(&r_row)?;
    let g = if spec.right_transposed {
        b.fix_rows(&r_col)?
    } else {
        b.fix_cols(&r_col)?
    };
    let sc = prove_sumcheck_product(f, g, transcript)?;
    if sc.claimed_sum != claimed_c {
        return Err(IopError::FinalEvalMismatch);
    }
    let eval_a = sc.eval_f;
    let eval_b = sc.eval_g;
    transcript.absorb_fp3(b"mm_eval_a", eval_a);
    transcript.absorb_fp3(b"mm_eval_b", eval_b);

    Ok(MatMulProof {
        claimed_c,
        sumcheck: sc.proof,
        eval_a,
        eval_b,
    })
}

/// Verifies a Thaler MatMul sumcheck proof, returning the 3 oracle evaluation claims for PCS checks.
///
/// Caller MUST supply `commitments` from trusted/verified PCS roots (never unchecked prover data)
/// and MUST discharge all 3 returned claims against those exact commitments.
pub fn verify_matmul(
    spec: &MatMulSpec,
    proof: &MatMulProof,
    commitments: &MatMulCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<MatMulOracleClaims, IopError> {
    spec.validate()?;
    absorb_matmul_spec(transcript, b"thaler-matmul-v1", spec, 1, statement_binding);
    transcript.absorb_bytes(b"mm_com_a", &commitments.a);
    transcript.absorb_bytes(b"mm_com_b", &commitments.b);
    transcript.absorb_bytes(b"mm_com_c", &commitments.c);

    let r_row = squeeze_vec(transcript, b"mm_r_row", spec.row_vars);
    let r_col = squeeze_vec(transcript, b"mm_r_col", spec.col_vars);
    transcript.absorb_fp3(b"mm_claimed_c", proof.claimed_c);

    let ver = verify_sumcheck(proof.claimed_c, spec.k_vars, 2, &proof.sumcheck, transcript)?;
    if proof.eval_a * proof.eval_b != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    transcript.absorb_fp3(b"mm_eval_a", proof.eval_a);
    transcript.absorb_fp3(b"mm_eval_b", proof.eval_b);

    Ok(MatMulOracleClaims {
        r_row,
        r_col,
        r_k: ver.challenges,
        claimed_c: proof.claimed_c,
        eval_a: proof.eval_a,
        eval_b: proof.eval_b,
    })
}

/// Verifies a Thaler MatMul proof directly against `(A, B, C)`, recomputing all 3 oracle digests
/// from the supplied matrices (preventing adaptive post-challenge matrix swaps).
pub fn verify_matmul_against_matrices(
    spec: &MatMulSpec,
    proof: &MatMulProof,
    a: &MatrixFp,
    b: &MatrixFp,
    c: &MatrixFp,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<MatMulOracleClaims, IopError> {
    spec.validate_matrices(a, b, c)?;
    let commitments = MatMulCommitments::from_matrices(a, b, c);
    let claims = verify_matmul(spec, proof, &commitments, statement_binding, transcript)?;
    if c.eval(&claims.r_row, &claims.r_col)? != claims.claimed_c {
        return Err(IopError::FinalEvalMismatch);
    }
    if a.eval(&claims.r_row, &claims.r_k)? != claims.eval_a {
        return Err(IopError::FinalEvalMismatch);
    }
    let expected_b = if spec.right_transposed {
        b.eval(&claims.r_col, &claims.r_k)?
    } else {
        b.eval(&claims.r_k, &claims.r_col)?
    };
    if expected_b != claims.eval_b {
        return Err(IopError::FinalEvalMismatch);
    }
    Ok(claims)
}

/// Non-interactive batched multi-head Thaler MatMul proof (`H` heads proved in ONE sumcheck).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedMatMulProof {
    /// Claimed evaluations `C_h~(r_row, r_col)` for `h in 0..H`.
    pub claimed_cs: Vec<Fp3>,
    /// Single `k_vars`-round degree-2 sumcheck proof over the `alpha`-batched combination.
    pub sumcheck: SumcheckProof,
    /// Claimed evaluations `A_h~(r_row, r_k)` for `h in 0..H`.
    pub eval_as: Vec<Fp3>,
    /// Claimed evaluations `B_h~(r_k, r_col)` (or `B_h~(r_col, r_k)` if transposed) for `h in 0..H`.
    pub eval_bs: Vec<Fp3>,
}

/// Reduced oracle claims returned by `verify_batched_matmul`.
#[must_use = "caller MUST discharge every batched MatMul oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedMatMulOracleClaims {
    /// Shared row challenge `r_row`.
    pub r_row: Vec<Fp3>,
    /// Shared column challenge `r_col`.
    pub r_col: Vec<Fp3>,
    /// Shared reduction challenge `r_k`.
    pub r_k: Vec<Fp3>,
    /// Batching challenge `alpha`.
    pub alpha: Fp3,
    /// Per-head claims `C_h~(r_row, r_col)`.
    pub claimed_cs: Vec<Fp3>,
    /// Per-head claims `A_h~(r_row, r_k)`.
    pub eval_as: Vec<Fp3>,
    /// Per-head claims `B_h~(r_k, r_col)` or `B_h~(r_col, r_k)`.
    pub eval_bs: Vec<Fp3>,
}

/// Proves `H` same-shaped MatMuls (such as GPT-2's 12 attention heads for `Q*K^T` or `P*V`)
/// in a single `k_vars`-round degree-2 sumcheck using powers `1, alpha, ..., alpha^(H-1)`.
///
/// Absorbs all `3 * H` typed oracle commitments in `commitments` strictly before squeezing
/// `(r_row, r_col)`.
pub fn prove_batched_matmul(
    spec: &MatMulSpec,
    as_list: &[MatrixFp],
    bs_list: &[MatrixFp],
    cs_list: &[MatrixFp],
    commitments: &BatchedMatMulCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<BatchedMatMulProof, IopError> {
    let h_count = as_list.len();
    if h_count == 0 {
        return Err(IopError::EmptyBatch);
    }
    if bs_list.len() != h_count
        || cs_list.len() != h_count
        || commitments.a.len() != h_count
        || commitments.b.len() != h_count
        || commitments.c.len() != h_count
    {
        return Err(IopError::DimensionMismatch(
            "batched matmul slice or commitment lengths differ".into(),
        ));
    }
    for h in 0..h_count {
        spec.validate_matrices(&as_list[h], &bs_list[h], &cs_list[h])?;
    }

    absorb_matmul_spec(
        transcript,
        b"thaler-batched-matmul-v1",
        spec,
        h_count,
        statement_binding,
    );
    for h in 0..h_count {
        transcript.absorb_bytes(b"bmm_com_a", &commitments.a[h]);
        transcript.absorb_bytes(b"bmm_com_b", &commitments.b[h]);
        transcript.absorb_bytes(b"bmm_com_c", &commitments.c[h]);
    }
    let r_row = squeeze_vec(transcript, b"bmm_r_row", spec.row_vars);
    let r_col = squeeze_vec(transcript, b"bmm_r_col", spec.col_vars);

    let mut claimed_cs = Vec::with_capacity(h_count);
    for c in cs_list {
        let val = c.eval(&r_row, &r_col)?;
        transcript.absorb_fp3(b"bmm_claimed_c", val);
        claimed_cs.push(val);
    }

    // Squeeze batching challenge strictly AFTER absorbing all per-head claims.
    let alpha = transcript.squeeze_fp3(b"bmm_alpha");
    let mut weights = Vec::with_capacity(h_count);
    let mut cur_pow = Fp3::ONE;
    let mut combined_claim = Fp3::ZERO;
    for &c_val in &claimed_cs {
        weights.push(cur_pow);
        combined_claim += cur_pow * c_val;
        cur_pow *= alpha;
    }

    let mut fs = Vec::with_capacity(h_count);
    let mut gs = Vec::with_capacity(h_count);
    for h in 0..h_count {
        fs.push(as_list[h].fix_rows(&r_row)?);
        let g = if spec.right_transposed {
            bs_list[h].fix_rows(&r_col)?
        } else {
            bs_list[h].fix_cols(&r_col)?
        };
        gs.push(g);
    }

    // Verify exact hypercube sum matches combined_claim before proving.
    let mut check_sum = Fp3::ZERO;
    for h in 0..h_count {
        let mut head_sum = Fp3::ZERO;
        for (&fv, &gv) in fs[h].evals().iter().zip(gs[h].evals().iter()) {
            head_sum += fv * gv;
        }
        check_sum += weights[h] * head_sum;
    }
    if check_sum != combined_claim {
        return Err(IopError::FinalEvalMismatch);
    }

    absorb_sumcheck_header(transcript, spec.k_vars, 2, combined_claim);
    let mut round_polys = Vec::with_capacity(spec.k_vars);
    for _round in 0..spec.k_vars {
        let half = fs[0].evals().len() / 2;
        let mut y0 = Fp3::ZERO;
        let mut y1 = Fp3::ZERO;
        let mut y2 = Fp3::ZERO;
        for h in 0..h_count {
            let w = weights[h];
            let fe = fs[h].evals();
            let ge = gs[h].evals();
            let mut hy0 = Fp3::ZERO;
            let mut hy1 = Fp3::ZERO;
            let mut hy2 = Fp3::ZERO;
            for m in 0..half {
                let f0 = fe[2 * m];
                let f1 = fe[2 * m + 1];
                let g0 = ge[2 * m];
                let g1 = ge[2 * m + 1];
                hy0 += f0 * g0;
                hy1 += f1 * g1;
                hy2 += (f1 + f1 - f0) * (g1 + g1 - g0);
            }
            y0 += w * hy0;
            y1 += w * hy1;
            y2 += w * hy2;
        }
        let poly = UnivariatePoly::interpolate_from_consecutive_evals(&[y0, y1, y2])?;
        absorb_round_poly(transcript, &poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        for h in 0..h_count {
            fs[h].bind_lsb_in_place(r)?;
            gs[h].bind_lsb_in_place(r)?;
        }
        round_polys.push(poly);
    }

    let mut eval_as = Vec::with_capacity(h_count);
    let mut eval_bs = Vec::with_capacity(h_count);
    for h in 0..h_count {
        let ea = fs[h].constant_value()?;
        let eb = gs[h].constant_value()?;
        transcript.absorb_fp3(b"bmm_eval_a", ea);
        transcript.absorb_fp3(b"bmm_eval_b", eb);
        eval_as.push(ea);
        eval_bs.push(eb);
    }

    Ok(BatchedMatMulProof {
        claimed_cs,
        sumcheck: SumcheckProof { round_polys },
        eval_as,
        eval_bs,
    })
}

/// Verifies a batched multi-head Thaler MatMul proof, returning per-head oracle claims.
pub fn verify_batched_matmul(
    spec: &MatMulSpec,
    h_count: usize,
    proof: &BatchedMatMulProof,
    commitments: &BatchedMatMulCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<BatchedMatMulOracleClaims, IopError> {
    spec.validate()?;
    if h_count == 0 {
        return Err(IopError::EmptyBatch);
    }
    if proof.claimed_cs.len() != h_count
        || proof.eval_as.len() != h_count
        || proof.eval_bs.len() != h_count
        || commitments.a.len() != h_count
        || commitments.b.len() != h_count
        || commitments.c.len() != h_count
    {
        return Err(IopError::DimensionMismatch(
            "batched matmul proof or commitment vector length mismatch".into(),
        ));
    }

    absorb_matmul_spec(
        transcript,
        b"thaler-batched-matmul-v1",
        spec,
        h_count,
        statement_binding,
    );
    for h in 0..h_count {
        transcript.absorb_bytes(b"bmm_com_a", &commitments.a[h]);
        transcript.absorb_bytes(b"bmm_com_b", &commitments.b[h]);
        transcript.absorb_bytes(b"bmm_com_c", &commitments.c[h]);
    }
    let r_row = squeeze_vec(transcript, b"bmm_r_row", spec.row_vars);
    let r_col = squeeze_vec(transcript, b"bmm_r_col", spec.col_vars);

    for &val in &proof.claimed_cs {
        transcript.absorb_fp3(b"bmm_claimed_c", val);
    }
    let alpha = transcript.squeeze_fp3(b"bmm_alpha");

    let mut combined_claim = Fp3::ZERO;
    let mut cur_pow = Fp3::ONE;
    for &c_val in &proof.claimed_cs {
        combined_claim += cur_pow * c_val;
        cur_pow *= alpha;
    }

    let ver = verify_sumcheck(combined_claim, spec.k_vars, 2, &proof.sumcheck, transcript)?;

    let mut combined_final = Fp3::ZERO;
    let mut cur_pow = Fp3::ONE;
    for h in 0..h_count {
        combined_final += cur_pow * proof.eval_as[h] * proof.eval_bs[h];
        cur_pow *= alpha;
    }
    if combined_final != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    for h in 0..h_count {
        transcript.absorb_fp3(b"bmm_eval_a", proof.eval_as[h]);
        transcript.absorb_fp3(b"bmm_eval_b", proof.eval_bs[h]);
    }

    Ok(BatchedMatMulOracleClaims {
        r_row,
        r_col,
        r_k: ver.challenges,
        alpha,
        claimed_cs: proof.claimed_cs.clone(),
        eval_as: proof.eval_as.clone(),
        eval_bs: proof.eval_bs.clone(),
    })
}

/// Verifies a batched multi-head MatMul proof AND checks every head directly against `(A_h, B_h, C_h)`.
pub fn verify_batched_matmul_against_matrices(
    spec: &MatMulSpec,
    proof: &BatchedMatMulProof,
    as_list: &[MatrixFp],
    bs_list: &[MatrixFp],
    cs_list: &[MatrixFp],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<BatchedMatMulOracleClaims, IopError> {
    let h_count = as_list.len();
    if h_count == 0 {
        return Err(IopError::EmptyBatch);
    }
    if bs_list.len() != h_count || cs_list.len() != h_count {
        return Err(IopError::DimensionMismatch(
            "batched matmul slice lengths differ".into(),
        ));
    }
    for h in 0..h_count {
        spec.validate_matrices(&as_list[h], &bs_list[h], &cs_list[h])?;
    }
    let commitments = BatchedMatMulCommitments::from_matrices(as_list, bs_list, cs_list)?;
    let claims =
        verify_batched_matmul(spec, h_count, proof, &commitments, statement_binding, transcript)?;
    for h in 0..h_count {
        if cs_list[h].eval(&claims.r_row, &claims.r_col)? != claims.claimed_cs[h] {
            return Err(IopError::FinalEvalMismatch);
        }
        if as_list[h].eval(&claims.r_row, &claims.r_k)? != claims.eval_as[h] {
            return Err(IopError::FinalEvalMismatch);
        }
        let expected_b = if spec.right_transposed {
            bs_list[h].eval(&claims.r_col, &claims.r_k)?
        } else {
            bs_list[h].eval(&claims.r_k, &claims.r_col)?
        };
        if expected_b != claims.eval_bs[h] {
            return Err(IopError::FinalEvalMismatch);
        }
    }
    Ok(claims)
}

/// Dimensions specification for the sparse `wte` embedding lookup (`E01`), reusing the exact
/// tied `(W_emb, nu_v)` table of `lm_head` (`E14`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseLookupSpec {
    /// Active sequence length (`1023` for GPT-2 `512 + 511`; slots `>= active_len` are zero-padded).
    pub active_len: usize,
    /// Padded sequence time variables (`10` for `T = 1024`).
    pub t_vars: usize,
    /// Real vocabulary size (`50_257` for GPT-2).
    pub vocab_size: usize,
    /// Padded vocabulary variables (`16` for `V_pad = 65_536`).
    pub v_vars: usize,
    /// Real embedding width (`768` for GPT-2).
    pub d_real: usize,
    /// Padded embedding variables (`10` for `d_pad = 1024`).
    pub d_vars: usize,
}

impl SparseLookupSpec {
    /// Exact GPT-2 `E01` specification (`active_len = 1023`, `V = 50257 -> 65536`, `d = 768 -> 1024`).
    #[must_use]
    pub const fn gpt2_small() -> Self {
        Self {
            active_len: 1023,
            t_vars: 10,
            vocab_size: 50_257,
            v_vars: 16,
            d_real: 768,
            d_vars: 10,
        }
    }

    /// Validates all lookup dimensions and hypercube limits using checked arithmetic.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.active_len == 0 || self.vocab_size == 0 || self.d_real == 0 {
            return Err(IopError::DimensionMismatch(
                "SparseLookupSpec dimensions must be non-zero".into(),
            ));
        }
        for (a, b) in [(self.v_vars, self.d_vars), (self.t_vars, self.d_vars)] {
            let sum = a.checked_add(b).ok_or(IopError::InvalidLength(usize::MAX))?;
            if sum > MAX_MLE_VARS {
                return Err(IopError::InvalidLength(sum));
            }
        }
        if self.active_len > (1usize << self.t_vars)
            || self.vocab_size > (1usize << self.v_vars)
            || self.d_real > (1usize << self.d_vars)
        {
            return Err(IopError::DimensionMismatch(
                "SparseLookupSpec real dims exceed padded hypercube".into(),
            ));
        }
        Ok(())
    }
}

/// Non-interactive `v_vars`-round (16-round for GPT-2) sparse `wte` lookup proof (`E01`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseLookupProof {
    /// Claimed `E_raw~(r_t, r_j)`.
    pub claimed_e: Fp3,
    /// Claimed `nu_tok~(r_t)`.
    pub claimed_nu: Fp3,
    /// `v_vars`-round degree-2 sumcheck proof over `v in {0, 1}^{v_vars}`.
    pub sumcheck: SumcheckProof,
    /// Claimed `W_emb~(r_v, r_j)` (on the exact same committed matrix as `lm_head`).
    pub eval_w_emb: Fp3,
    /// Claimed `nu_v~(r_v)`.
    pub eval_nu_v: Fp3,
}

/// Reduced oracle claims returned by `verify_sparse_wte_lookup`.
#[must_use = "caller MUST discharge all 4 sparse lookup evaluation claims against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseLookupOracleClaims {
    /// Time challenge `r_t`.
    pub r_t: Vec<Fp3>,
    /// Embedding-dimension challenge `r_j`.
    pub r_j: Vec<Fp3>,
    /// Vocabulary challenge `r_v` from the `v_vars`-round sumcheck.
    pub r_v: Vec<Fp3>,
    /// Claimed `E_raw~(r_t, r_j)`.
    pub claimed_e: Fp3,
    /// Claimed `nu_tok~(r_t)`.
    pub claimed_nu: Fp3,
    /// Claimed `W_emb~(r_v, r_j)`.
    pub eval_w_emb: Fp3,
    /// Claimed `nu_v~(r_v)`.
    pub eval_nu_v: Fp3,
}

fn validate_tokens_and_absorb_lookup(
    spec: &SparseLookupSpec,
    seq_in: &[u32],
    commitments: &SparseLookupCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(), IopError> {
    spec.validate()?;
    if seq_in.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(format!(
            "seq_in len {} != active_len {}",
            seq_in.len(),
            spec.active_len
        )));
    }
    for (pos, &tok) in seq_in.iter().enumerate() {
        if (tok as usize) >= spec.vocab_size {
            return Err(IopError::OutOfRangeToken {
                pos,
                token: tok,
                vocab_size: spec.vocab_size,
            });
        }
    }
    transcript.absorb_bytes(b"lu_domain", b"sparse-wte-lookup-v1");
    transcript.absorb_u64(b"lu_active_len", spec.active_len as u64);
    transcript.absorb_u64(b"lu_t_vars", spec.t_vars as u64);
    transcript.absorb_u64(b"lu_vocab", spec.vocab_size as u64);
    transcript.absorb_u64(b"lu_v_vars", spec.v_vars as u64);
    transcript.absorb_u64(b"lu_d_real", spec.d_real as u64);
    transcript.absorb_u64(b"lu_d_vars", spec.d_vars as u64);
    transcript.absorb_bytes(b"lu_binding", statement_binding);
    transcript.absorb_bytes(b"lu_com_w_emb", &commitments.w_emb);
    transcript.absorb_bytes(b"lu_com_nu_v", &commitments.nu_v);
    transcript.absorb_bytes(b"lu_com_e_raw", &commitments.e_raw);
    transcript.absorb_bytes(b"lu_com_nu_tok", &commitments.nu_tok);
    transcript.absorb_u32_slice(b"lu_seq_in", seq_in);
    Ok(())
}

fn validate_sparse_lookup_oracles(
    spec: &SparseLookupSpec,
    oracles: SparseLookupOracles<'_>,
) -> Result<(), IopError> {
    let SparseLookupOracles {
        w_emb,
        nu_v,
        e_raw,
        nu_tok,
    } = oracles;
    if w_emb.real_rows() != spec.vocab_size
        || w_emb.real_cols() != spec.d_real
        || w_emb.row_vars() != spec.v_vars
        || w_emb.col_vars() != spec.d_vars
    {
        return Err(IopError::DimensionMismatch("W_emb shape mismatch".into()));
    }
    if nu_v.num_vars() != spec.v_vars {
        return Err(IopError::DimensionMismatch("nu_v num_vars mismatch".into()));
    }
    for v in spec.vocab_size..(1usize << spec.v_vars) {
        if !nu_v.evals()[v].is_zero() {
            return Err(IopError::NonZeroPadding(format!("nu_v[{v}] != 0")));
        }
    }
    if e_raw.real_rows() != spec.active_len
        || e_raw.real_cols() != spec.d_real
        || e_raw.row_vars() != spec.t_vars
        || e_raw.col_vars() != spec.d_vars
    {
        return Err(IopError::DimensionMismatch("E_raw shape mismatch".into()));
    }
    if nu_tok.num_vars() != spec.t_vars {
        return Err(IopError::DimensionMismatch("nu_tok num_vars mismatch".into()));
    }
    for t in spec.active_len..(1usize << spec.t_vars) {
        if !nu_tok.evals()[t].is_zero() {
            return Err(IopError::NonZeroPadding(format!("nu_tok[{t}] != 0")));
        }
    }
    Ok(())
}

/// Builds honest zero-padded lookup outputs `(E_raw, nu_tok)` for `seq_in` from `(W_emb, nu_v)`.
pub fn build_wte_lookup_outputs(
    spec: &SparseLookupSpec,
    seq_in: &[u32],
    w_emb: &MatrixFp,
    nu_v: &MleFp,
) -> Result<(MatrixFp, MleFp), IopError> {
    spec.validate()?;
    if seq_in.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(
            "seq_in length != active_len".into(),
        ));
    }
    if w_emb.real_rows() != spec.vocab_size
        || w_emb.real_cols() != spec.d_real
        || w_emb.row_vars() != spec.v_vars
        || w_emb.col_vars() != spec.d_vars
    {
        return Err(IopError::DimensionMismatch("W_emb shape mismatch".into()));
    }
    if nu_v.num_vars() != spec.v_vars {
        return Err(IopError::DimensionMismatch("nu_v num_vars mismatch".into()));
    }

    let padded_t = 1usize << spec.t_vars;
    let padded_d = 1usize << spec.d_vars;
    let mut e_evals = vec![Fp::ZERO; padded_t * padded_d];
    let mut nu_evals = vec![Fp::ZERO; padded_t];

    for (t, &tok) in seq_in.iter().enumerate() {
        let v = tok as usize;
        if v >= spec.vocab_size {
            return Err(IopError::OutOfRangeToken {
                pos: t,
                token: tok,
                vocab_size: spec.vocab_size,
            });
        }
        for j in 0..spec.d_real {
            e_evals[t * padded_d + j] = w_emb.get(v, j);
        }
        nu_evals[t] = nu_v.evals()[v];
    }

    let e_raw = MatrixFp::from_padded_checked(
        spec.active_len,
        spec.d_real,
        spec.t_vars,
        spec.d_vars,
        e_evals,
    )?;
    let nu_tok = MleFp::new(nu_evals)?;
    Ok((e_raw, nu_tok))
}

/// Borrowed witness and committed table oracles for the sparse `wte` lookup (`E01`).
#[derive(Debug, Clone, Copy)]
pub struct SparseLookupOracles<'a> {
    /// Committed tied embedding matrix `W_emb` (`[vocab_size, d_real]` padded to `[2^v_vars, 2^d_vars]`).
    pub w_emb: &'a MatrixFp,
    /// Committed row exponents `nu_v` (`2^v_vars`, zero-padded at `v >= vocab_size`).
    pub nu_v: &'a MleFp,
    /// Claimed looked-up raw mantissas `E_raw` (`[2^t_vars, 2^d_vars]`, zero on `t >= active_len`).
    pub e_raw: &'a MatrixFp,
    /// Claimed looked-up token exponents `nu_tok` (`2^t_vars`, zero on `t >= active_len`).
    pub nu_tok: &'a MleFp,
}

/// Proves `E_raw[t, j] == W_emb[seq_in[t], j]` and `nu_tok[t] == nu_v[seq_in[t]]` for all
/// `t in 0..active_len` (and zero on padded slots `t >= active_len`) in one `v_vars`-round
/// sparse sumcheck. Validates all 4 oracles before mutating the transcript and absorbs all 4
/// typed oracle commitments before squeezing `(r_t, r_j)`.
pub fn prove_sparse_wte_lookup(
    spec: &SparseLookupSpec,
    seq_in: &[u32],
    oracles: SparseLookupOracles<'_>,
    commitments: &SparseLookupCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<SparseLookupProof, IopError> {
    spec.validate()?;
    validate_sparse_lookup_oracles(spec, oracles)?;
    let SparseLookupOracles {
        w_emb,
        nu_v,
        e_raw,
        nu_tok,
    } = oracles;
    validate_tokens_and_absorb_lookup(spec, seq_in, commitments, statement_binding, transcript)?;

    let r_t = squeeze_vec(transcript, b"lu_r_t", spec.t_vars);
    let r_j = squeeze_vec(transcript, b"lu_r_j", spec.d_vars);

    let claimed_e = e_raw.eval(&r_t, &r_j)?;
    let claimed_nu = nu_tok.eval(&r_t)?;
    transcript.absorb_fp3(b"lu_claimed_e", claimed_e);
    transcript.absorb_fp3(b"lu_claimed_nu", claimed_nu);

    // Squeeze batching challenge strictly AFTER absorbing both claimed evaluations.
    let beta = transcript.squeeze_fp3(b"lu_beta");
    let combined_claim = claimed_e + beta * claimed_nu;

    // Sparse selector S[v] = sum_{t < active_len, seq_in[t] == v} eq(r_t, t).
    let eq_t = eq_table(&r_t)?;
    let padded_v = 1usize << spec.v_vars;
    let mut s_vec = vec![Fp3::ZERO; padded_v];
    for (t, &tok) in seq_in.iter().enumerate() {
        s_vec[tok as usize] += eq_t[t];
    }
    let s_mle = crate::mle::MleFp3::new(s_vec)?;

    // Combined table T_comb[v] = W_emb~(v, r_j) + beta * nu_v[v].
    let w_fixed = w_emb.fix_cols(&r_j)?;
    let mut t_vec = Vec::with_capacity(padded_v);
    for (&wv, &nv) in w_fixed.evals().iter().zip(nu_v.evals().iter()) {
        t_vec.push(wv + beta.mul_base(nv));
    }
    let t_mle = crate::mle::MleFp3::new(t_vec)?;

    let sc = prove_sumcheck_product(s_mle, t_mle, transcript)?;
    if sc.claimed_sum != combined_claim {
        return Err(IopError::FinalEvalMismatch);
    }

    // Reuse w_fixed (length 2^v_vars) rather than rescanning full W_emb (2^(v_vars + d_vars)).
    let eval_w_emb = w_fixed.eval(&sc.challenges)?;
    let eval_nu_v = nu_v.eval(&sc.challenges)?;
    if eval_w_emb + beta * eval_nu_v != sc.eval_g {
        return Err(IopError::FinalEvalMismatch);
    }
    transcript.absorb_fp3(b"lu_eval_w_emb", eval_w_emb);
    transcript.absorb_fp3(b"lu_eval_nu_v", eval_nu_v);

    Ok(SparseLookupProof {
        claimed_e,
        claimed_nu,
        sumcheck: sc.proof,
        eval_w_emb,
        eval_nu_v,
    })
}

/// Verifies a sparse `wte` lookup proof (`E01`) in `O(active_len * (t_vars + v_vars) + d_vars)`
/// time and `O(t_vars + d_vars + v_vars)` memory (no `2^t_vars` table allocation), computing
/// `S~(r_v)` directly from public `seq_in` with zero trust in the prover.
pub fn verify_sparse_wte_lookup(
    spec: &SparseLookupSpec,
    seq_in: &[u32],
    proof: &SparseLookupProof,
    commitments: &SparseLookupCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<SparseLookupOracleClaims, IopError> {
    validate_tokens_and_absorb_lookup(spec, seq_in, commitments, statement_binding, transcript)?;

    let r_t = squeeze_vec(transcript, b"lu_r_t", spec.t_vars);
    let r_j = squeeze_vec(transcript, b"lu_r_j", spec.d_vars);

    transcript.absorb_fp3(b"lu_claimed_e", proof.claimed_e);
    transcript.absorb_fp3(b"lu_claimed_nu", proof.claimed_nu);

    let beta = transcript.squeeze_fp3(b"lu_beta");
    let combined_claim = proof.claimed_e + beta * proof.claimed_nu;
    let ver = verify_sumcheck(combined_claim, spec.v_vars, 2, &proof.sumcheck, transcript)?;
    let r_v = ver.challenges;

    // Verifier directly computes S~(r_v) = sum_{t=0}^{active_len-1} eq(r_t, t) * eq(r_v, seq_in[t])
    // in O(active_len * (t_vars + v_vars)) time and O(1) extra memory (no 2^t_vars allocation).
    let mut s_eval = Fp3::ZERO;
    for (t, &tok) in seq_in.iter().enumerate() {
        let eq_t = eq_eval_point_index(&r_t, t)?;
        let eq_v = eq_eval_point_index(&r_v, tok as usize)?;
        s_eval += eq_t * eq_v;
    }

    let expected_final = s_eval * (proof.eval_w_emb + beta * proof.eval_nu_v);
    if expected_final != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    transcript.absorb_fp3(b"lu_eval_w_emb", proof.eval_w_emb);
    transcript.absorb_fp3(b"lu_eval_nu_v", proof.eval_nu_v);

    Ok(SparseLookupOracleClaims {
        r_t,
        r_j,
        r_v,
        claimed_e: proof.claimed_e,
        claimed_nu: proof.claimed_nu,
        eval_w_emb: proof.eval_w_emb,
        eval_nu_v: proof.eval_nu_v,
    })
}

/// Verifies a sparse `wte` lookup proof AND checks all 4 oracle evaluations directly against
/// `(W_emb, nu_v, E_raw, nu_tok)`, explicitly enforcing `E00`/`E17` logical dimensions and
/// zero-padding on all four oracles (`W_emb`, `nu_v`, `E_raw`, `nu_tok`) before mutating the
/// transcript.
pub fn verify_sparse_wte_lookup_against_oracles(
    spec: &SparseLookupSpec,
    seq_in: &[u32],
    proof: &SparseLookupProof,
    oracles: SparseLookupOracles<'_>,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<SparseLookupOracleClaims, IopError> {
    spec.validate()?;
    validate_sparse_lookup_oracles(spec, oracles)?;
    let SparseLookupOracles {
        w_emb,
        nu_v,
        e_raw,
        nu_tok,
    } = oracles;
    let commitments = SparseLookupCommitments::from_oracles(oracles);
    let claims = verify_sparse_wte_lookup(
        spec,
        seq_in,
        proof,
        &commitments,
        statement_binding,
        transcript,
    )?;
    if e_raw.eval(&claims.r_t, &claims.r_j)? != claims.claimed_e {
        return Err(IopError::FinalEvalMismatch);
    }
    if nu_tok.eval(&claims.r_t)? != claims.claimed_nu {
        return Err(IopError::FinalEvalMismatch);
    }
    if w_emb.eval(&claims.r_v, &claims.r_j)? != claims.eval_w_emb {
        return Err(IopError::FinalEvalMismatch);
    }
    if nu_v.eval(&claims.r_v)? != claims.eval_nu_v {
        return Err(IopError::FinalEvalMismatch);
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck::Blake3Transcript;

    /// Generates a deterministic matrix spanning the FULL signed 25-bit `BFP24` range
    /// `[-(2^24 - 1), +(2^24 - 1)]`, explicitly injecting both endpoints when `rows * cols >= 2`.
    fn rand_matrix(rows: usize, cols: usize, seed: u64) -> MatrixFp {
        let max_abs: i64 = (1i64 << 24) - 1;
        let span: u64 = (2 * max_abs + 1) as u64;
        let mut s = seed ^ 0xA076_1D64_78BD_642F;
        let mut data: Vec<Fp> = (0..rows * cols)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let v = ((s % span) as i64) - max_abs;
                Fp::from_signed_i64(v).unwrap()
            })
            .collect();
        if data.len() >= 2 {
            data[0] = Fp::from_signed_i64(max_abs).unwrap();
            data[1] = Fp::from_signed_i64(-max_abs).unwrap();
        }
        MatrixFp::from_dense_row_major(rows, cols, &data).unwrap()
    }

    /// Returns a non-zero base-field kernel vector `d in Fp^4` satisfying
    /// `d[0]*w[0] + d[1]*w[1] + d[2]*w[2] + d[3]*w[3] == 0` in `Fp3` (via Cramer's rule).
    fn kernel4(w: [Fp3; 4]) -> [Fp; 4] {
        let det = |a: Fp3, b: Fp3, c: Fp3| -> Fp {
            let ([a0, a1, a2], [b0, b1, b2], [c0, c1, c2]) = (a.coeffs(), b.coeffs(), c.coeffs());
            a0 * (b1 * c2 - c1 * b2) - b0 * (a1 * c2 - c1 * a2) + c0 * (a1 * b2 - b1 * a2)
        };
        [
            det(w[3], w[1], w[2]),
            det(w[0], w[3], w[2]),
            det(w[0], w[1], w[3]),
            -det(w[0], w[1], w[2]),
        ]
    }

    #[test]
    fn thaler_matmul_standard_and_transposed_verify_and_catch_single_entry_cheats() {
        // Non-power-of-two dimensions (like GPT-2's 768, 3072, 50257).
        let a = rand_matrix(5, 7, 1);
        let b = rand_matrix(7, 6, 2);
        let c = matmul_fp(&a, &b, false).unwrap();
        let spec = MatMulSpec::new(5, 7, 6, false).unwrap();
        let com = MatMulCommitments::from_matrices(&a, &b, &c);

        let mut pt = Blake3Transcript::new(b"mm-std");
        let proof = prove_matmul(&spec, &a, &b, &c, &com, b"vk-v1", &mut pt).unwrap();

        let mut vt = Blake3Transcript::new(b"mm-std");
        assert!(verify_matmul_against_matrices(&spec, &proof, &a, &b, &c, b"vk-v1", &mut vt).is_ok());
        assert_eq!(pt.squeeze_fp3(b"post"), vt.squeeze_fp3(b"post"));

        // Cheat 1: alter 1 output entry of C.
        let mut c_bad_data: Vec<Fp> = (0..5 * 6).map(|idx| c.get(idx / 6, idx % 6)).collect();
        c_bad_data[13] += Fp::ONE;
        let c_bad = MatrixFp::from_dense_row_major(5, 6, &c_bad_data).unwrap();
        let mut vt1 = Blake3Transcript::new(b"mm-std");
        assert!(verify_matmul_against_matrices(&spec, &proof, &a, &b, &c_bad, b"vk-v1", &mut vt1).is_err());
        // Even trying to re-prove with false C and honest commitments fails immediately.
        let com_bad = MatMulCommitments::from_matrices(&a, &b, &c_bad);
        let mut pt_bad = Blake3Transcript::new(b"mm-std");
        assert_eq!(
            prove_matmul(&spec, &a, &b, &c_bad, &com_bad, b"vk-v1", &mut pt_bad),
            Err(IopError::FinalEvalMismatch)
        );

        // Cheat 2: alter 1 weight entry of B.
        let mut b_bad_data: Vec<Fp> = (0..7 * 6).map(|idx| b.get(idx / 6, idx % 6)).collect();
        b_bad_data[19] += Fp::ONE;
        let b_bad = MatrixFp::from_dense_row_major(7, 6, &b_bad_data).unwrap();
        let mut vt2 = Blake3Transcript::new(b"mm-std");
        assert!(verify_matmul_against_matrices(&spec, &proof, &a, &b_bad, &c, b"vk-v1", &mut vt2).is_err());

        // Cheat 3: alter 1 activation entry of A.
        let mut a_bad_data: Vec<Fp> = (0..5 * 7).map(|idx| a.get(idx / 7, idx % 7)).collect();
        a_bad_data[4] += Fp::ONE;
        let a_bad = MatrixFp::from_dense_row_major(5, 7, &a_bad_data).unwrap();
        let mut vt3 = Blake3Transcript::new(b"mm-std");
        assert!(verify_matmul_against_matrices(&spec, &proof, &a_bad, &b, &c, b"vk-v1", &mut vt3).is_err());

        // Cheat 4: different statement_binding (vk mismatch) -> rejected.
        let mut vt4 = Blake3Transcript::new(b"mm-std");
        assert!(verify_matmul_against_matrices(&spec, &proof, &a, &b, &c, b"vk-v2", &mut vt4).is_err());

        // Cheat 5 (Adaptive Cramer 4-cell swap): construct C' != A*B with C'~(r_row, r_col) == C~(r_row, r_col).
        // Because C's commitment digest is absorbed before squeezing (r_row, r_col), swapping C'
        // changes the challenges and is rejected!
        let mut t0 = Blake3Transcript::new(b"mm-std");
        let cl = verify_matmul(&spec, &proof, &com, b"vk-v1", &mut t0).unwrap();
        let cells = [(0usize, 0usize), (0, 1), (1, 0), (2, 3)];
        let w = cells.map(|(i, j)| {
            eq_eval_point_index(&cl.r_row, i).unwrap() * eq_eval_point_index(&cl.r_col, j).unwrap()
        });
        let d = kernel4(w);
        assert!(d.iter().any(|x| !x.is_zero()));
        let mut c_swap_data: Vec<Fp> = (0..30).map(|idx| c.get(idx / 6, idx % 6)).collect();
        for (n, &(i, j)) in cells.iter().enumerate() {
            c_swap_data[i * 6 + j] += d[n];
        }
        let c_swap = MatrixFp::from_dense_row_major(5, 6, &c_swap_data).unwrap();
        assert_ne!(c_swap, c);
        assert_eq!(c_swap.eval(&cl.r_row, &cl.r_col).unwrap(), cl.claimed_c);
        let mut vt_swap = Blake3Transcript::new(b"mm-std");
        assert!(
            verify_matmul_against_matrices(&spec, &proof, &a, &b, &c_swap, b"vk-v1", &mut vt_swap)
                .is_err()
        );

        // Transposed layout C = A * B^T (as used in Q*K^T and tied lm_head = H * W_emb^T).
        let bt = rand_matrix(9, 7, 3);
        let ct = matmul_fp(&a, &bt, true).unwrap();
        let spec_t = MatMulSpec::new(5, 7, 9, true).unwrap();
        let com_t = MatMulCommitments::from_matrices(&a, &bt, &ct);
        let mut pt_t = Blake3Transcript::new(b"mm-trans");
        let proof_t = prove_matmul(&spec_t, &a, &bt, &ct, &com_t, b"vk-t", &mut pt_t).unwrap();
        let mut vt_t = Blake3Transcript::new(b"mm-trans");
        assert!(verify_matmul_against_matrices(&spec_t, &proof_t, &a, &bt, &ct, b"vk-t", &mut vt_t).is_ok());
    }

    #[test]
    fn batched_12_head_attention_matmul_verifies_and_catches_single_head_and_adaptive_cheats() {
        let spec = MatMulSpec::new(6, 8, 6, true).unwrap(); // Q[h] * K[h]^T
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut ss = Vec::new();
        for h in 0..12u64 {
            let q = rand_matrix(6, 8, 100 + h);
            let k = rand_matrix(6, 8, 200 + h);
            let s = matmul_fp(&q, &k, true).unwrap();
            qs.push(q);
            ks.push(k);
            ss.push(s);
        }
        let com = BatchedMatMulCommitments::from_matrices(&qs, &ks, &ss).unwrap();

        let mut pt = Blake3Transcript::new(b"heads");
        let proof = prove_batched_matmul(&spec, &qs, &ks, &ss, &com, b"layer0-e05", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"heads");
        assert!(
            verify_batched_matmul_against_matrices(&spec, &proof, &qs, &ks, &ss, b"layer0-e05", &mut vt)
                .is_ok()
        );

        // Adaptive Cramer 4-cell swap on head 7's output -> rejected because commitments bind C_7!
        let mut t0 = Blake3Transcript::new(b"heads");
        let cl = verify_batched_matmul(&spec, 12, &proof, &com, b"layer0-e05", &mut t0).unwrap();
        let cells = [(0usize, 0usize), (0, 1), (1, 0), (2, 3)];
        let w = cells.map(|(i, j)| {
            eq_eval_point_index(&cl.r_row, i).unwrap() * eq_eval_point_index(&cl.r_col, j).unwrap()
        });
        let d = kernel4(w);
        let mut ss_swap = ss.clone();
        let mut bad_s7: Vec<Fp> = (0..36).map(|idx| ss[7].get(idx / 6, idx % 6)).collect();
        for (n, &(i, j)) in cells.iter().enumerate() {
            bad_s7[i * 6 + j] += d[n];
        }
        ss_swap[7] = MatrixFp::from_dense_row_major(6, 6, &bad_s7).unwrap();
        assert_ne!(ss_swap[7], ss[7]);
        assert_eq!(ss_swap[7].eval(&cl.r_row, &cl.r_col).unwrap(), cl.claimed_cs[7]);
        let mut vt_bad = Blake3Transcript::new(b"heads");
        assert!(
            verify_batched_matmul_against_matrices(
                &spec,
                &proof,
                &qs,
                &ks,
                &ss_swap,
                b"layer0-e05",
                &mut vt_bad
            )
            .is_err()
        );
    }

    #[test]
    fn sparse_wte_lookup_reuses_tied_lm_head_matrix_and_rejects_cheats() {
        let vocab_size = 53usize; // padded to 64 (v_vars = 6)
        let d_real = 10usize; // padded to 16 (d_vars = 4)
        let active_len = 7usize; // padded to 8 (t_vars = 3), slot 7 is zero-padded!
        let spec = SparseLookupSpec {
            active_len,
            t_vars: 3,
            vocab_size,
            v_vars: 6,
            d_real,
            d_vars: 4,
        };

        let w_emb = rand_matrix(vocab_size, d_real, 777);
        let mut nu_vals = vec![Fp::ZERO; 1 << spec.v_vars];
        for (v, slot) in nu_vals.iter_mut().take(vocab_size).enumerate() {
            *slot = Fp::from_u64_reduce(110 + (v as u64 % 30));
        }
        let nu_v = MleFp::new(nu_vals).unwrap();
        let seq_in = [0u32, 52, 13, 52, 7, 1, 33];

        let (e_raw, nu_tok) = build_wte_lookup_outputs(&spec, &seq_in, &w_emb, &nu_v).unwrap();

        let oracles = SparseLookupOracles {
            w_emb: &w_emb,
            nu_v: &nu_v,
            e_raw: &e_raw,
            nu_tok: &nu_tok,
        };
        let com = SparseLookupCommitments::from_oracles(oracles);

        // 1) Honest E01 sparse lookup verifies.
        let mut pt = Blake3Transcript::new(b"e01");
        let proof = prove_sparse_wte_lookup(&spec, &seq_in, oracles, &com, b"vk", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"e01");
        assert!(
            verify_sparse_wte_lookup_against_oracles(&spec, &seq_in, &proof, oracles, b"vk", &mut vt)
                .is_ok()
        );

        // 2) Exact same W_emb matrix powers E14 tied lm_head = H * W_emb^T.
        let h_final = rand_matrix(4, d_real, 888);
        let logits = matmul_fp(&h_final, &w_emb, true).unwrap();
        let lm_spec = MatMulSpec::new(4, d_real, vocab_size, true).unwrap();
        let lm_com = MatMulCommitments::from_matrices(&h_final, &w_emb, &logits);
        let mut pt_lm = Blake3Transcript::new(b"e14");
        let lm_proof =
            prove_matmul(&lm_spec, &h_final, &w_emb, &logits, &lm_com, b"vk", &mut pt_lm).unwrap();
        let mut vt_lm = Blake3Transcript::new(b"e14");
        assert!(
            verify_matmul_against_matrices(&lm_spec, &lm_proof, &h_final, &w_emb, &logits, b"vk", &mut vt_lm)
                .is_ok()
        );

        // 3) Cheat: out-of-range token (>= vocab_size) -> rejected immediately!
        let bad_seq = [0u32, 53, 13, 52, 7, 1, 33];
        let mut vt_oor = Blake3Transcript::new(b"e01");
        assert!(matches!(
            verify_sparse_wte_lookup(&spec, &bad_seq, &proof, &com, b"vk", &mut vt_oor),
            Err(IopError::OutOfRangeToken { pos: 1, token: 53, vocab_size: 53 })
        ));

        // 4) Cheat (Adaptive Cramer 4-cell swap on nu_tok over ACTIVE slots 0..4, preserving zero padding!):
        // Defeated specifically by pre-challenge commitment binding even with valid padding!
        let mut t0 = Blake3Transcript::new(b"e01");
        let cl = verify_sparse_wte_lookup(&spec, &seq_in, &proof, &com, b"vk", &mut t0).unwrap();
        let active_slots = [0usize, 1, 2, 3];
        let d_act = kernel4(active_slots.map(|t| eq_eval_point_index(&cl.r_t, t).unwrap()));
        let mut forged_act_ev = nu_tok.evals().to_vec();
        for (n, &t) in active_slots.iter().enumerate() {
            forged_act_ev[t] += d_act[n];
        }
        let forged_act_nu = MleFp::new(forged_act_ev).unwrap();
        assert!(forged_act_nu.evals()[7].is_zero());
        assert_eq!(forged_act_nu.eval(&cl.r_t).unwrap(), cl.claimed_nu);
        let forged_act_oracles = SparseLookupOracles {
            nu_tok: &forged_act_nu,
            ..oracles
        };
        let mut vt_forged_act = Blake3Transcript::new(b"e01");
        assert!(
            verify_sparse_wte_lookup_against_oracles(
                &spec,
                &seq_in,
                &proof,
                forged_act_oracles,
                b"vk",
                &mut vt_forged_act
            )
            .is_err()
        );

        // 4b) Cheat (Adaptive Cramer 4-cell swap on nu_tok including padding slot 7!):
        let slots = [4usize, 5, 6, 7];
        let d = kernel4(slots.map(|t| eq_eval_point_index(&cl.r_t, t).unwrap()));
        let mut forged_ev = nu_tok.evals().to_vec();
        for (n, &t) in slots.iter().enumerate() {
            forged_ev[t] += d[n];
        }
        let forged_nu = MleFp::new(forged_ev).unwrap();
        assert!(!forged_nu.evals()[7].is_zero());
        assert_eq!(forged_nu.eval(&cl.r_t).unwrap(), cl.claimed_nu);
        let forged_oracles = SparseLookupOracles {
            nu_tok: &forged_nu,
            ..oracles
        };
        let mut vt_forged = Blake3Transcript::new(b"e01");
        assert!(matches!(
            verify_sparse_wte_lookup_against_oracles(
                &spec,
                &seq_in,
                &proof,
                forged_oracles,
                b"vk",
                &mut vt_forged
            ),
            Err(IopError::NonZeroPadding(_))
        ));

        // 5) Genuine cheating-prover tests for padding violations:
        // (i) Forger propagates the shift across EVERY round (`g_i = h_i + (claim_i - honest_i)/2`)
        // so all v_vars round-consistency checks PASS, while holding eval_w_emb/eval_nu_v at their
        // true values -> `verify_sparse_wte_lookup` MUST fail with EXACT `Err(FinalEvalMismatch)`!
        let forge_propagated_lookup_proof =
            |bad_oracles: SparseLookupOracles<'_>| -> (SparseLookupProof, SparseLookupCommitments) {
                let bad_com = SparseLookupCommitments::from_oracles(bad_oracles);
                let mut ft = Blake3Transcript::new(b"e01");
                validate_tokens_and_absorb_lookup(&spec, &seq_in, &bad_com, b"vk", &mut ft).unwrap();
                let r_t = squeeze_vec(&mut ft, b"lu_r_t", spec.t_vars);
                let r_j = squeeze_vec(&mut ft, b"lu_r_j", spec.d_vars);
                let claimed_e = bad_oracles.e_raw.eval(&r_t, &r_j).unwrap();
                let claimed_nu = bad_oracles.nu_tok.eval(&r_t).unwrap();
                ft.absorb_fp3(b"lu_claimed_e", claimed_e);
                ft.absorb_fp3(b"lu_claimed_nu", claimed_nu);
                let beta = ft.squeeze_fp3(b"lu_beta");
                let mut cur_claim = claimed_e + beta * claimed_nu;

                let eq_t = eq_table(&r_t).unwrap();
                let padded_v = 1usize << spec.v_vars;
                let mut s_vec = vec![Fp3::ZERO; padded_v];
                for (t, &tok) in seq_in.iter().enumerate() {
                    s_vec[tok as usize] += eq_t[t];
                }
                let mut s_mle = crate::mle::MleFp3::new(s_vec).unwrap();
                let w_fixed = bad_oracles.w_emb.fix_cols(&r_j).unwrap();
                let mut t_vec = Vec::with_capacity(padded_v);
                for (&wv, &nv) in w_fixed.evals().iter().zip(bad_oracles.nu_v.evals().iter()) {
                    t_vec.push(wv + beta.mul_base(nv));
                }
                let mut t_mle = crate::mle::MleFp3::new(t_vec).unwrap();

                absorb_sumcheck_header(&mut ft, spec.v_vars, 2, cur_claim);
                let mut round_polys = Vec::with_capacity(spec.v_vars);
                let mut r_v = Vec::with_capacity(spec.v_vars);
                for _round in 0..spec.v_vars {
                    let se = s_mle.evals();
                    let te = t_mle.evals();
                    let half = se.len() / 2;
                    let (mut y0, mut y1, mut y2) = (Fp3::ZERO, Fp3::ZERO, Fp3::ZERO);
                    for m in 0..half {
                        let (s0, s1) = (se[2 * m], se[2 * m + 1]);
                        let (t0, t1) = (te[2 * m], te[2 * m + 1]);
                        y0 += s0 * t0;
                        y1 += s1 * t1;
                        y2 += (s1 + s1 - s0) * (t1 + t1 - t0);
                    }
                    let mut poly =
                        UnivariatePoly::interpolate_from_consecutive_evals(&[y0, y1, y2]).unwrap();
                    // Propagate residual error cleanly in EVERY round so g_i(0) + g_i(1) == cur_claim!
                    let diff = cur_claim - (y0 + y1);
                    poly.coeffs[0] += diff.mul_base(Fp::INV_TWO);
                    absorb_round_poly(&mut ft, &poly);
                    let r = ft.squeeze_fp3(b"sc_r");
                    cur_claim = poly.eval(r);
                    s_mle.bind_lsb_in_place(r).unwrap();
                    t_mle.bind_lsb_in_place(r).unwrap();
                    round_polys.push(poly);
                    r_v.push(r);
                }
                let eval_w_emb = w_fixed.eval(&r_v).unwrap();
                let eval_nu_v = bad_oracles.nu_v.eval(&r_v).unwrap();
                (
                    SparseLookupProof {
                        claimed_e,
                        claimed_nu,
                        sumcheck: SumcheckProof { round_polys },
                        eval_w_emb,
                        eval_nu_v,
                    },
                    bad_com,
                )
            };

        // 5a) All round checks pass, final S~(r_v) check fails with EXACT FinalEvalMismatch (nu_tok[7] != 0)!
        let mut pad_nu_evals = nu_tok.evals().to_vec();
        pad_nu_evals[active_len] = Fp::ONE;
        let pad_nu_tok = MleFp::new(pad_nu_evals).unwrap();
        let (forged_pad_nu, com_pad_nu) = forge_propagated_lookup_proof(SparseLookupOracles {
            nu_tok: &pad_nu_tok,
            ..oracles
        });
        let mut vt_pad_nu = Blake3Transcript::new(b"e01");
        assert_eq!(
            verify_sparse_wte_lookup(&spec, &seq_in, &forged_pad_nu, &com_pad_nu, b"vk", &mut vt_pad_nu),
            Err(IopError::FinalEvalMismatch)
        );

        // 5b) All round checks pass, final S~(r_v) check fails with EXACT FinalEvalMismatch (E_raw[7, 0] != 0)!
        let mut pad_e_t = e_raw.mle().evals().to_vec();
        pad_e_t[active_len * (1 << spec.d_vars)] = Fp::ONE;
        let pad_e_t_mat = MatrixFp::from_padded_checked(
            1 << spec.t_vars,
            1 << spec.d_vars,
            spec.t_vars,
            spec.d_vars,
            pad_e_t,
        )
        .unwrap();
        let (forged_pad_et, com_pad_et) = forge_propagated_lookup_proof(SparseLookupOracles {
            e_raw: &pad_e_t_mat,
            ..oracles
        });
        let mut vt_pad_et = Blake3Transcript::new(b"e01");
        assert_eq!(
            verify_sparse_wte_lookup(&spec, &seq_in, &forged_pad_et, &com_pad_et, b"vk", &mut vt_pad_et),
            Err(IopError::FinalEvalMismatch)
        );

        // 5c) All round checks pass, final S~(r_v) check fails with EXACT FinalEvalMismatch (E_raw[0, d_real] != 0)!
        let mut pad_e_j = e_raw.mle().evals().to_vec();
        pad_e_j[d_real] = Fp::ONE;
        let pad_e_j_mat = MatrixFp::from_padded_checked(
            1 << spec.t_vars,
            1 << spec.d_vars,
            spec.t_vars,
            spec.d_vars,
            pad_e_j,
        )
        .unwrap();
        let (forged_pad_ej, com_pad_ej) = forge_propagated_lookup_proof(SparseLookupOracles {
            e_raw: &pad_e_j_mat,
            ..oracles
        });
        let mut vt_pad_ej = Blake3Transcript::new(b"e01");
        assert_eq!(
            verify_sparse_wte_lookup(&spec, &seq_in, &forged_pad_ej, &com_pad_ej, b"vk", &mut vt_pad_ej),
            Err(IopError::FinalEvalMismatch)
        );

        // 5d) Deferred-opening contract test: a bare IOP proof with honest oracles absorbed under
        // `com_pad_nu` passes `verify_sparse_wte_lookup`, and is caught ONLY when the caller
        // discharges the returned `#[must_use]` opening obligation against `pad_nu_tok`!
        let mut pt_def = Blake3Transcript::new(b"e01");
        let def_proof =
            prove_sparse_wte_lookup(&spec, &seq_in, oracles, &com_pad_nu, b"vk", &mut pt_def)
                .unwrap();
        let mut vt_def = Blake3Transcript::new(b"e01");
        let def_claims =
            verify_sparse_wte_lookup(&spec, &seq_in, &def_proof, &com_pad_nu, b"vk", &mut vt_def)
                .unwrap();
        assert_ne!(pad_nu_tok.eval(&def_claims.r_t).unwrap(), def_claims.claimed_nu);

        // 6) Statement-level validate_gpt2_public_io enforces fixed 512+512 lengths AND catches
        // both out-of-range reply[511] AND a 511+513 prompt/reply boundary shift!
        let prompt_ok: Vec<u32> = (0..512u32).map(|i| (i * 97) % 50_257).collect();
        let mut reply_ok = vec![2u32; 512];
        let seq_ok = validate_gpt2_public_io(&prompt_ok, &reply_ok).unwrap();
        assert_eq!(seq_ok.len(), GPT2_ACTIVE_SEQ_LEN);

        // Boundary shift: 511 prompt + 513 reply -> rejected!
        let p_star = prompt_ok[..511].to_vec();
        let mut r_star = vec![prompt_ok[511]];
        r_star.extend_from_slice(&reply_ok);
        assert!(matches!(
            validate_gpt2_public_io(&p_star, &r_star),
            Err(IopError::DimensionMismatch(_))
        ));

        // Out-of-range reply[511] -> rejected!
        reply_ok[511] = 50_300;
        assert_eq!(
            validate_gpt2_public_io(&prompt_ok, &reply_ok),
            Err(IopError::OutOfRangeToken {
                pos: 1023,
                token: 50_300,
                vocab_size: 50_257
            })
        );

        // 7) Verify prover and verifier transcripts stay synchronized after returning.
        assert_eq!(pt.squeeze_fp3(b"post"), vt.squeeze_fp3(b"post"));
    }

    #[test]
    fn batched_pv_nonminimal_padding_checked_dims_and_all_36_qkv_subcubes() {
        // 1) Non-transposed 12-head P * V (E07).
        let spec_pv = MatMulSpec::new(6, 6, 8, false).unwrap();
        let mut ps = Vec::new();
        let mut vs = Vec::new();
        let mut os = Vec::new();
        for h in 0..12u64 {
            let p = rand_matrix(6, 6, 300 + h);
            let v = rand_matrix(6, 8, 400 + h);
            let o = matmul_fp(&p, &v, false).unwrap();
            ps.push(p);
            vs.push(v);
            os.push(o);
        }
        let com_pv = BatchedMatMulCommitments::from_matrices(&ps, &vs, &os).unwrap();
        let mut pt = Blake3Transcript::new(b"e07");
        let proof = prove_batched_matmul(&spec_pv, &ps, &vs, &os, &com_pv, b"layer0-e07", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"e07");
        assert!(
            verify_batched_matmul_against_matrices(&spec_pv, &proof, &ps, &vs, &os, b"layer0-e07", &mut vt)
                .is_ok()
        );
        assert_eq!(pt.squeeze_fp3(b"post"), vt.squeeze_fp3(b"post"));

        // 2) 1x1x1 (zero-variable) and explicit nonminimal padding preservation for BOTH orientations.
        let a_nm = MatrixFp::from_dense_row_major_with_vars(1, 1, 1, 0, &[Fp::from_u64_reduce(7)]).unwrap();
        let b_nm = MatrixFp::from_dense_row_major_with_vars(1, 1, 0, 2, &[Fp::from_u64_reduce(11)]).unwrap();
        let c_nm = matmul_fp(&a_nm, &b_nm, false).unwrap();
        assert_eq!((c_nm.row_vars(), c_nm.col_vars()), (1, 2));
        let spec_nm = MatMulSpec {
            real_m: 1,
            real_k: 1,
            real_n: 1,
            row_vars: 1,
            k_vars: 0,
            col_vars: 2,
            right_transposed: false,
        };
        let com_nm = MatMulCommitments::from_matrices(&a_nm, &b_nm, &c_nm);
        let mut pt_nm = Blake3Transcript::new(b"nm-std");
        let pr_nm = prove_matmul(&spec_nm, &a_nm, &b_nm, &c_nm, &com_nm, b"nm", &mut pt_nm).unwrap();
        let mut vt_nm = Blake3Transcript::new(b"nm-std");
        assert!(verify_matmul_against_matrices(&spec_nm, &pr_nm, &a_nm, &b_nm, &c_nm, b"nm", &mut vt_nm).is_ok());

        // Transposed nonminimal padding preservation: A [1x1 padded 2x1] * B [1x1 padded 4x1]^T -> C [1x1 padded 2x4].
        let bt_nm = MatrixFp::from_dense_row_major_with_vars(1, 1, 2, 0, &[Fp::from_u64_reduce(13)]).unwrap();
        let ct_nm = matmul_fp(&a_nm, &bt_nm, true).unwrap();
        assert_eq!((ct_nm.row_vars(), ct_nm.col_vars()), (1, 2));
        let spec_nmt = MatMulSpec {
            right_transposed: true,
            ..spec_nm
        };
        let com_nmt = MatMulCommitments::from_matrices(&a_nm, &bt_nm, &ct_nm);
        let mut pt_nmt = Blake3Transcript::new(b"nm-trans");
        let pr_nmt =
            prove_matmul(&spec_nmt, &a_nm, &bt_nm, &ct_nm, &com_nmt, b"nmt", &mut pt_nmt).unwrap();
        let mut vt_nmt = Blake3Transcript::new(b"nm-trans");
        assert!(
            verify_matmul_against_matrices(&spec_nmt, &pr_nmt, &a_nm, &bt_nm, &ct_nm, b"nmt", &mut vt_nmt)
                .is_ok()
        );

        // Checked arithmetic rejects overflowing spec vars and oversized matmul outputs cleanly.
        let bad_mm_spec = MatMulSpec {
            real_m: 1,
            real_k: 1,
            real_n: 1,
            row_vars: usize::MAX,
            k_vars: 1,
            col_vars: 0,
            right_transposed: false,
        };
        assert!(bad_mm_spec.validate().is_err());
        let bad_lu_spec = SparseLookupSpec {
            active_len: 1,
            t_vars: usize::MAX,
            vocab_size: 1,
            v_vars: 0,
            d_real: 1,
            d_vars: 1,
        };
        assert!(bad_lu_spec.validate().is_err());
        // Output 2^15 x 2^15 = 2^30 > MAX_MLE_VARS (28) rejected before allocation!
        let a_big = MatrixFp::from_dense_row_major_with_vars(1, 1, 15, 0, &[Fp::ONE]).unwrap();
        let b_big = MatrixFp::from_dense_row_major_with_vars(1, 1, 0, 15, &[Fp::ONE]).unwrap();
        assert!(matches!(matmul_fp(&a_big, &b_big, false), Err(IopError::InvalidLength(30))));

        // 3) Exhaustive E04b permuted QKV subcube check: validate all 1,792 zero-padded cols AND
        // verify ALL 36 active head-section subcubes (sec in 0..3, h in 0..12) match their MLEs!
        let t_real = 3usize;
        let t_vars = 2usize;
        let qkv_pad = 4096usize;
        let mut qkv_evals = vec![Fp::ZERO; (1 << t_vars) * qkv_pad];
        let mut subcubes: Vec<MatrixFp> = Vec::with_capacity(36);
        for sec in 0..3usize {
            for h in 0..12usize {
                let mut sub = vec![Fp::ZERO; t_real * 64];
                for t in 0..t_real {
                    for i in 0..64usize {
                        let val = Fp::from_u64_reduce(
                            ((t * 10_000 + sec * 1_000 + h * 70 + i + 1) as u64) * 3,
                        );
                        qkv_evals[t * qkv_pad + sec * 1024 + h * 64 + i] = val;
                        sub[t * 64 + i] = val;
                    }
                }
                subcubes.push(MatrixFp::from_dense_row_major_with_vars(t_real, 64, t_vars, 6, &sub).unwrap());
            }
        }
        let qkv = MatrixFp::from_qkv_permuted_checked(t_real, t_vars, qkv_evals).unwrap();
        let mut tr = Blake3Transcript::new(b"e04b-all36");
        let r_t = squeeze_vec(&mut tr, b"rt", t_vars);
        let r_i = squeeze_vec(&mut tr, b"ri", 6);
        let qkv_root = qkv.digest();
        for sec in 0..3usize {
            for h in 0..12usize {
                let sub_ref = SubcubeRef::qkv_head(qkv_root, sec, h).unwrap();
                let r_col = sub_ref.expand_col_point(&r_i);
                assert_eq!(
                    qkv.eval(&r_t, &r_col).unwrap(),
                    subcubes[sec * 12 + h].eval(&r_t, &r_i).unwrap(),
                    "subcube mismatch at sec={sec}, h={h}"
                );
            }
        }
        // Cheat: swapping K[3] and K[4] under a shared QKV root is rejected when the verifier
        // uses SubcubeRef::addressed_digest() + expand_col_point() for each head!
        let qs_sub: Vec<MatrixFp> = subcubes[0..12].to_vec();
        let mut ks_sub: Vec<MatrixFp> = subcubes[12..24].to_vec();
        let mut ss_swapped = Vec::with_capacity(12);
        ks_sub.swap(3, 4);
        for h in 0..12 {
            ss_swapped.push(matmul_fp(&qs_sub[h], &ks_sub[h], true).unwrap());
        }
        let e05_sub_spec = MatMulSpec {
            real_m: t_real,
            real_k: 64,
            real_n: t_real,
            row_vars: t_vars,
            k_vars: 6,
            col_vars: t_vars,
            right_transposed: true,
        };
        let shared_sub_com = BatchedMatMulCommitments {
            a: (0..12).map(|h| SubcubeRef::qkv_head(qkv_root, 0, h).unwrap().addressed_digest()).collect(),
            b: (0..12).map(|h| SubcubeRef::qkv_head(qkv_root, 1, h).unwrap().addressed_digest()).collect(),
            c: ss_swapped.iter().map(MatrixFp::digest).collect(),
        };
        let mut pt_swap = Blake3Transcript::new(b"e05-subcube");
        let swap_proof = prove_batched_matmul(
            &e05_sub_spec,
            &qs_sub,
            &ks_sub,
            &ss_swapped,
            &shared_sub_com,
            b"l0-e05",
            &mut pt_swap,
        )
        .unwrap();
        let mut vt_swap = Blake3Transcript::new(b"e05-subcube");
        let swap_claims = verify_batched_matmul(
            &e05_sub_spec,
            12,
            &swap_proof,
            &shared_sub_com,
            b"l0-e05",
            &mut vt_swap,
        )
        .unwrap();
        // Opening head 3's K claim against parent QKV at SubcubeRef::qkv_head(qkv_root, 1, 3) MUST fail!
        let k3_ref = SubcubeRef::qkv_head(qkv_root, 1, 3).unwrap();
        let parent_k3_eval = qkv
            .eval(&swap_claims.r_col, &k3_ref.expand_col_point(&swap_claims.r_k))
            .unwrap();
        assert_ne!(parent_k3_eval, swap_claims.eval_bs[3]);
        // Silence unused mut warning cleanly via drop/read.
        assert_eq!(qs_sub.len(), 12);
    }

    #[test]
    fn gpt2_scale_16_round_sparse_wte_lookup_proves_and_verifies_fast() {
        // Real GPT-2 vocabulary and active sequence dimensions: V = 50_257 -> 65_536 (16 rounds),
        // T_active = 1023 -> 1024, smaller d_real = 8 -> 8 so unit test runs in milliseconds.
        let spec = SparseLookupSpec {
            active_len: 1023,
            t_vars: 10,
            vocab_size: 50_257,
            v_vars: 16,
            d_real: 8,
            d_vars: 3,
        };
        let w_emb = rand_matrix(spec.vocab_size, spec.d_real, 2026);
        let mut nu_vals = vec![Fp::ZERO; 1 << spec.v_vars];
        for (v, slot) in nu_vals.iter_mut().take(spec.vocab_size).enumerate() {
            *slot = Fp::from_u64_reduce(120 + (v as u64 % 16));
        }
        let nu_v = MleFp::new(nu_vals).unwrap();
        let seq_in: Vec<u32> = (0..1023u32).map(|t| (t * 97 + 13) % 50_257).collect();
        let (e_raw, nu_tok) = build_wte_lookup_outputs(&spec, &seq_in, &w_emb, &nu_v).unwrap();

        let oracles = SparseLookupOracles {
            w_emb: &w_emb,
            nu_v: &nu_v,
            e_raw: &e_raw,
            nu_tok: &nu_tok,
        };
        let com = SparseLookupCommitments::from_oracles(oracles);
        let mut pt = Blake3Transcript::new(b"gpt2-e01");
        let proof = prove_sparse_wte_lookup(&spec, &seq_in, oracles, &com, b"gpt2-vk", &mut pt).unwrap();
        assert_eq!(proof.sumcheck.round_polys.len(), 16);

        let mut vt = Blake3Transcript::new(b"gpt2-e01");
        assert!(
            verify_sparse_wte_lookup_against_oracles(&spec, &seq_in, &proof, oracles, b"gpt2-vk", &mut vt)
                .is_ok()
        );
    }
}
