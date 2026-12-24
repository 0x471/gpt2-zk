//! Complete bit-exact `BFP24 + BF16` GPT-2 model: safetensors loading, causal teacher-forced
//! forward pass, KV-cached greedy decoding (`ignore_eos = true`), and witness extraction.

use std::fmt;
use std::path::Path;

use crate::bf16::{
    Bf16, NumericError, align_bf16_to_mu, bf16_add, bf16_mul, bf16_sub, round_scaled_i128_to_bf16,
};
use crate::bfp24::{
    AlignedMatrix, BFP24_MAX_ABS, GOLDILOCKS_HALF, align_bf16_row, bfp24_dot_validated,
    bfp24_matmul,
};
use crate::poly::{exp_nonpos_bf16, gelu_new_bf16, recip_bf16, rsqrt_bf16};
use crate::safetensors::{SafetensorsError, SafetensorsFile};

/// Fixed-point shift for causal attention context `O = P * V` (`P` in `Q16`, `V` in `Q20`).
const PV_P_SHIFT: i32 = 16;
const PV_V_SHIFT: i32 = 20;
/// Maximum biased exponent accepted for `V` in causal `P * V` (`e <= 141` => `|V| < 32_768`,
/// guaranteeing `|V_q20| < 2^35` and `|acc| < 1024 * 2^16 * 2^35 = 2^61 < GOLDILOCKS_HALF`).
const PV_V_MAX_EXP: u8 = 141;

/// Errors produced during GPT-2 model loading or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// Safetensors parsing or tensor mismatch error.
    Safetensors(SafetensorsError),
    /// Arithmetic overflow, non-finite value, or domain violation.
    Numeric(NumericError),
    /// Invalid configuration, sequence length, or out-of-range token ID.
    InvalidInput(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Safetensors(e) => write!(f, "{e}"),
            Self::Numeric(e) => write!(f, "{e}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<SafetensorsError> for ModelError {
    fn from(e: SafetensorsError) -> Self {
        Self::Safetensors(e)
    }
}

impl From<NumericError> for ModelError {
    fn from(e: NumericError) -> Self {
        Self::Numeric(e)
    }
}

/// Architecture hyperparameters for GPT-2 (and smaller synthetic test models).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gpt2Config {
    /// Number of Transformer blocks (`L = 12`).
    pub n_layers: usize,
    /// Residual stream width (`d = 768`).
    pub d_model: usize,
    /// MLP hidden dimension (`d_ff = 3072`).
    pub d_ff: usize,
    /// Number of attention heads (`H = 12`).
    pub n_heads: usize,
    /// Vocabulary size (`V = 50_257`).
    pub vocab_size: usize,
    /// Maximum context window (`T = 1024`).
    pub max_ctx: usize,
}

impl Gpt2Config {
    /// Exact configuration of `openai-community/gpt2` (124M).
    #[must_use]
    pub const fn gpt2_small() -> Self {
        Self {
            n_layers: 12,
            d_model: 768,
            d_ff: 3072,
            n_heads: 12,
            vocab_size: 50_257,
            max_ctx: 1024,
        }
    }

    /// Head dimension (`d_h = d_model / n_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Exact power-of-2 shift `s` such that `1 / sqrt(d_h) = 2^(-s)` (`d_h = 4^s`).
    /// For GPT-2 (`d_h = 64`), returns `Ok(3)`.
    pub fn attn_scale_shift(&self) -> Result<i32, ModelError> {
        if self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return Err(ModelError::InvalidInput(
                "d_model must be divisible by n_heads".into(),
            ));
        }
        let dh = self.head_dim();
        if !dh.is_power_of_two() || !dh.trailing_zeros().is_multiple_of(2) {
            return Err(ModelError::InvalidInput(format!(
                "head_dim ({dh}) must be an even power of 2 so 1/sqrt(d_h) is exact"
            )));
        }
        Ok((dh.trailing_zeros() / 2) as i32)
    }

    /// Validates architecture dimensions and Goldilocks non-wraparound limits.
    pub fn validate(&self) -> Result<(), ModelError> {
        let _ = self.attn_scale_shift()?;
        if self.n_layers == 0 || self.d_ff == 0 || self.vocab_size == 0 || self.max_ctx == 0 {
            return Err(ModelError::InvalidInput(
                "n_layers, d_ff, vocab_size, and max_ctx must all be non-zero".into(),
            ));
        }
        // Conservative Goldilocks non-wraparound bounds matching docs/spec.md Section 2:
        // - MatMul: max(d_model, d_ff) * (2^24 - 1)^2 < GOLDILOCKS_HALF (holds up to 32_767)
        // - LayerNorm: d_model * (2^25 - 2)^2 < GOLDILOCKS_HALF (holds up to 8_191)
        // - Causal P*V: max_ctx * 2^16 * (255 * 2^27) < GOLDILOCKS_HALF (holds up to 4_096)
        if self.d_model > 4096 || self.d_ff > 16_384 || self.max_ctx > 2048 {
            return Err(ModelError::InvalidInput(
                "model dimensions exceed Goldilocks non-wraparound bounds".into(),
            ));
        }
        Ok(())
    }
}

/// LayerNorm parameters (`gamma` scale, `beta` shift) in canonical `Bf16`.
#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    /// Learned scale `gamma` (`len == d_model`).
    pub gamma: Vec<Bf16>,
    /// Learned shift `beta` (`len == d_model`).
    pub beta: Vec<Bf16>,
}

/// Weights for one GPT-2 Transformer block.
#[derive(Debug, Clone)]
pub struct BlockWeights {
    /// Pre-attention LayerNorm (`ln_1`).
    pub ln_1: LayerNormWeights,
    /// Fused `[Q | K | V]` projection (`[d_model, 3 * d_model]`).
    pub c_attn: AlignedMatrix,
    /// Attention output projection (`[d_model, d_model]`).
    pub c_proj: AlignedMatrix,
    /// Pre-MLP LayerNorm (`ln_2`).
    pub ln_2: LayerNormWeights,
    /// MLP up-projection (`[d_model, d_ff]`).
    pub mlp_fc: AlignedMatrix,
    /// MLP down-projection (`[d_ff, d_model]`).
    pub mlp_proj: AlignedMatrix,
}

/// Complete committed weights for GPT-2 in `BFP24 + BF16` form.
#[derive(Debug, Clone)]
pub struct Gpt2Weights {
    /// Model architecture dimensions.
    pub config: Gpt2Config,
    /// Tied token embedding / LM head matrix (`out_dim = vocab_size`, `in_dim = d_model`).
    pub wte: AlignedMatrix,
    /// Learned absolute positional embeddings (`len = max_ctx * d_model`).
    pub wpe: Vec<Bf16>,
    /// Transformer blocks `0..n_layers`.
    pub blocks: Vec<BlockWeights>,
    /// Final LayerNorm (`ln_f`).
    pub ln_f: LayerNormWeights,
}

impl Gpt2Weights {
    /// Loads `openai-community/gpt2` (or any matching GPT-2 checkpoint) from a `.safetensors` file.
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        config: Gpt2Config,
    ) -> Result<Self, ModelError> {
        let st = SafetensorsFile::from_file(path)?;
        Self::from_safetensors(&st, config)
    }

    /// Loads GPT-2 weights from a parsed `SafetensorsFile`.
    ///
    /// Automatically detects optional `"transformer."` tensor name prefix and ignores the
    /// static `h.{l}.attn.bias` causal mask buffers.
    pub fn from_safetensors(st: &SafetensorsFile, config: Gpt2Config) -> Result<Self, ModelError> {
        config.validate()?;
        let prefix = if st.tensor_info("wte.weight").is_some() {
            ""
        } else if st.tensor_info("transformer.wte.weight").is_some() {
            "transformer."
        } else {
            return Err(ModelError::Safetensors(SafetensorsError::MissingTensor(
                "wte.weight".into(),
            )));
        };

        if st.tensor_info("lm_head.weight").is_some()
            || st.tensor_info("transformer.lm_head.weight").is_some()
        {
            return Err(ModelError::Safetensors(SafetensorsError::Mismatch(
                "unexpected untied lm_head.weight; GPT-2 ties lm_head to wte.weight".into(),
            )));
        }

        let d = config.d_model;
        let d_ff = config.d_ff;
        let v = config.vocab_size;
        let t = config.max_ctx;

        let wte_f32 = st.read_f32(&format!("{prefix}wte.weight"), &[v, d])?;
        let wte = AlignedMatrix::from_row_major_out_in_f32(&wte_f32, v, d)?;

        let wpe_f32 = st.read_f32(&format!("{prefix}wpe.weight"), &[t, d])?;
        let wpe = f32_slice_to_bf16(&wpe_f32)?;

        let mut blocks = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let bp = format!("{prefix}h.{l}.");
            let ln_1 = load_ln(st, &format!("{bp}ln_1"), d)?;

            let c_attn_w = st.read_f32(&format!("{bp}attn.c_attn.weight"), &[d, 3 * d])?;
            let c_attn_b = st.read_f32(&format!("{bp}attn.c_attn.bias"), &[3 * d])?;
            let c_attn = AlignedMatrix::from_conv1d_f32(&c_attn_w, d, 3 * d, Some(&c_attn_b))?;

            let c_proj_w = st.read_f32(&format!("{bp}attn.c_proj.weight"), &[d, d])?;
            let c_proj_b = st.read_f32(&format!("{bp}attn.c_proj.bias"), &[d])?;
            let c_proj = AlignedMatrix::from_conv1d_f32(&c_proj_w, d, d, Some(&c_proj_b))?;

            let ln_2 = load_ln(st, &format!("{bp}ln_2"), d)?;

            let mlp_fc_w = st.read_f32(&format!("{bp}mlp.c_fc.weight"), &[d, d_ff])?;
            let mlp_fc_b = st.read_f32(&format!("{bp}mlp.c_fc.bias"), &[d_ff])?;
            let mlp_fc = AlignedMatrix::from_conv1d_f32(&mlp_fc_w, d, d_ff, Some(&mlp_fc_b))?;

            let mlp_proj_w = st.read_f32(&format!("{bp}mlp.c_proj.weight"), &[d_ff, d])?;
            let mlp_proj_b = st.read_f32(&format!("{bp}mlp.c_proj.bias"), &[d])?;
            let mlp_proj =
                AlignedMatrix::from_conv1d_f32(&mlp_proj_w, d_ff, d, Some(&mlp_proj_b))?;

            blocks.push(BlockWeights {
                ln_1,
                c_attn,
                c_proj,
                ln_2,
                mlp_fc,
                mlp_proj,
            });
        }

        let ln_f = load_ln(st, &format!("{prefix}ln_f"), d)?;

        Ok(Self {
            config,
            wte,
            wpe,
            blocks,
            ln_f,
        })
    }

    /// Perturbs one committed weight in block 0 (`h.0.attn.c_proj.weight[0, 0]`) by 1 LSB
    /// in the committed `BFP24` representation (staying strictly within `[-BFP24_MAX_ABS, BFP24_MAX_ABS]`).
    pub fn perturb_one_weight(&mut self) -> Result<(i32, i32), ModelError> {
        let block0 = self
            .blocks
            .first_mut()
            .ok_or_else(|| ModelError::InvalidInput("model has 0 layers".into()))?;
        Ok(block0.c_proj.perturb_entry(0, 0)?)
    }

    /// Reads canonical `BF16` token embedding row `tok` directly from committed `wte`.
    pub fn embed_token_bf16(&self, tok: u32, pos: usize) -> Result<Vec<Bf16>, ModelError> {
        let tok_idx = tok as usize;
        if tok_idx >= self.config.vocab_size {
            return Err(ModelError::InvalidInput(format!(
                "token id {tok} out of range 0..{}",
                self.config.vocab_size
            )));
        }
        if pos >= self.config.max_ctx {
            return Err(ModelError::InvalidInput(format!(
                "position {pos} out of range 0..{}",
                self.config.max_ctx
            )));
        }
        let d = self.config.d_model;
        let wte_row = self.wte.col(tok_idx);
        let nu = i32::from(self.wte.col_exps()[tok_idx]);
        let wpe_row = &self.wpe[pos * d..(pos + 1) * d];
        let mut out = Vec::with_capacity(d);
        for j in 0..d {
            let e_tok = if wte_row[j] == 0 {
                Bf16::ZERO
            } else {
                round_scaled_i128_to_bf16(i128::from(wte_row[j]), nu - 150)?
            };
            out.push(bf16_add(e_tok, wpe_row[j])?);
        }
        Ok(out)
    }
}

fn f32_slice_to_bf16(vals: &[f32]) -> Result<Vec<Bf16>, NumericError> {
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {
        out.push(Bf16::from_f32_rne(v)?);
    }
    Ok(out)
}

fn load_ln(
    st: &SafetensorsFile,
    name: &str,
    d_model: usize,
) -> Result<LayerNormWeights, ModelError> {
    let g = st.read_f32(&format!("{name}.weight"), &[d_model])?;
    let b = st.read_f32(&format!("{name}.bias"), &[d_model])?;
    Ok(LayerNormWeights {
        gamma: f32_slice_to_bf16(&g)?,
        beta: f32_slice_to_bf16(&b)?,
    })
}

/// Intermediate layer activations captured during a teacher-forced pass for M2-M5 proving.
#[derive(Debug, Clone)]
pub struct BlockWitness {
    /// Residual input to the block (`[T, d_model]`).
    pub x_in: Vec<Bf16>,
    /// Output of `ln_1` (`[T, d_model]`).
    pub ln1_out: Vec<Bf16>,
    /// Output of `c_attn` (`[T, 3 * d_model]`).
    pub qkv: Vec<Bf16>,
    /// Attention context output before `c_proj` (`[T, d_model]`).
    pub attn_ctx: Vec<Bf16>,
    /// Residual stream after attention + `c_proj` (`[T, d_model]`).
    pub res1: Vec<Bf16>,
    /// Output of `ln_2` (`[T, d_model]`).
    pub ln2_out: Vec<Bf16>,
    /// Output of `mlp.c_fc` (`[T, d_ff]`).
    pub mlp_fc_out: Vec<Bf16>,
    /// Output of `gelu_new` (`[T, d_ff]`).
    pub gelu_out: Vec<Bf16>,
    /// Residual stream output of the block (`[T, d_model]`).
    pub x_out: Vec<Bf16>,
}

/// Output of a teacher-forced forward pass.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Logits for the requested positions (`[n_logit_pos, vocab_size]`).
    pub logits: Vec<Bf16>,
    /// Strict lowest-index greedy `argmax` token ID for each requested position.
    pub top_tokens: Vec<u32>,
    /// Optional per-layer intermediate activations (populated when `capture_witness == true`).
    pub blocks: Vec<BlockWitness>,
    /// Final LayerNorm outputs for the requested logit positions (`[n_logit_pos, d_model]`).
    pub ln_f_out: Vec<Bf16>,
}

/// Strict lowest-index greedy `argmax` over canonical `Bf16` logits.
#[must_use]
pub fn argmax_bf16(logits: &[Bf16]) -> u32 {
    assert!(!logits.is_empty());
    let mut best_idx = 0usize;
    let mut best_key = logits[0].ord_key();
    for (i, &val) in logits.iter().enumerate().skip(1) {
        let key = val.ord_key();
        if key > best_key {
            best_key = key;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Exact integer-mean and integer-variance LayerNorm on one token row of length `d_model`.
pub fn layernorm_row(
    x: &[Bf16],
    ln: &LayerNormWeights,
) -> Result<Vec<Bf16>, NumericError> {
    let d = x.len();
    if d == 0 || d > 8_191 {
        return Err(NumericError::DomainError);
    }
    assert_eq!(ln.gamma.len(), d);
    assert_eq!(ln.beta.len(), d);
    let d_i64 = d as i64;
    let d_i128 = d as i128;

    let (mu, m) = align_bf16_row(x);
    let sum_m: i64 = m.iter().map(|&v| i64::from(v)).sum();
    let q = sum_m.div_euclid(d_i64);
    let r = sum_m.rem_euclid(d_i64);
    debug_assert!(r >= 0 && r < d_i64);
    debug_assert_eq!(d_i64 * q + r, sum_m);
    debug_assert!(q.abs() <= i64::from(BFP24_MAX_ABS));

    let mut z = Vec::with_capacity(d);
    let mut sum_sq: i128 = 0;
    for &mj in &m {
        let zj = i64::from(mj) - q;
        z.push(zj);
        sum_sq += i128::from(zj) * i128::from(zj);
    }
    debug_assert!(sum_sq < i128::from(GOLDILOCKS_HALF));

    let v_int = sum_sq.div_euclid(d_i128);
    let r_v = sum_sq.rem_euclid(d_i128);
    debug_assert!(r_v >= 0 && r_v < d_i128);
    debug_assert_eq!(d_i128 * v_int + r_v, sum_sq);

    let mu_i32 = i32::from(mu);
    let var_bf = if v_int == 0 {
        Bf16::ZERO
    } else {
        round_scaled_i128_to_bf16(v_int, 2 * (mu_i32 - 150))?
    };
    let var_plus_eps = bf16_add(var_bf, Bf16::LN_EPS)?;
    let inv_std = rsqrt_bf16(var_plus_eps)?;

    let mut out = Vec::with_capacity(d);
    for j in 0..d {
        let z_bf = if z[j] == 0 {
            Bf16::ZERO
        } else {
            round_scaled_i128_to_bf16(i128::from(z[j]), mu_i32 - 150)?
        };
        let x_hat = bf16_mul(z_bf, inv_std)?;
        let scaled = bf16_mul(x_hat, ln.gamma[j])?;
        out.push(bf16_add(scaled, ln.beta[j])?);
    }
    Ok(out)
}

/// Converts a canonical `Bf16` attention value `v` to a fixed-scale signed `Q20` integer (`|v_q20| < 2^35`)
/// so causal `O = P * V` has zero dependence on future tokens and fits safely inside Goldilocks.
fn bf16_to_v_q20(v: Bf16) -> Result<i64, NumericError> {
    if v.is_zero() {
        return Ok(0);
    }
    let e = v.exp();
    if e > PV_V_MAX_EXP {
        return Err(NumericError::FixedPointRangeExceeded);
    }
    let sig = i64::from(v.significand());
    // val = (-1)^s * sig * 2^(e - 134); val * 2^20 = (-1)^s * sig * 2^(e - 114).
    let shift = i32::from(e) - 114;
    let mag = if shift >= 0 {
        sig << (shift as u32)
    } else if -shift >= 8 {
        0
    } else {
        sig >> ((-shift) as u32)
    };
    Ok(if v.sign() != 0 { -mag } else { mag })
}

/// Converts a probability `p in [0, 1]` to a fixed-scale `Q16` integer in `[0, 65536]`.
#[inline]
fn bf16_prob_to_q16(p: Bf16) -> Result<i64, NumericError> {
    if p.is_zero() {
        return Ok(0);
    }
    if p.sign() != 0 || p.to_bits() > Bf16::ONE.to_bits() {
        return Err(NumericError::DomainError);
    }
    let m24 = align_bf16_to_mu(p, 127);
    Ok(i64::from(m24 >> 7))
}

/// Computes exact causal attention for one query token `t` against cached keys `k_hist[0..=t]`
/// and values `v_hist_q20[0..=t]` for one head `h`.
///
/// Used identically by both `forward_teacher_forced` and `generate_greedy_kv` to guarantee
/// bit-for-bit equality between prefill and KV-cached decoding.
fn attend_head_step(
    q_vec: &[Bf16],
    k_aligned: &[(u8, Vec<i32>)],
    v_q20_rows: &[Vec<i64>],
    attn_scale_shift: i32,
) -> Result<Vec<Bf16>, NumericError> {
    let n_keys = k_aligned.len();
    debug_assert_eq!(n_keys, v_q20_rows.len());
    let dh = q_vec.len();

    let (mu_q, mq) = align_bf16_row(q_vec);
    let mu_q_i32 = i32::from(mu_q);

    // 1) Causal attention scores S[s] = (Q . K[s]) * 2^(-attn_scale_shift)
    let mut scores = Vec::with_capacity(n_keys);
    let mut row_max = Bf16::ZERO;
    for (s, (mu_k, mk)) in k_aligned.iter().enumerate() {
        let acc = bfp24_dot_validated(&mq, mk);
        let score = if acc == 0 {
            Bf16::ZERO
        } else {
            round_scaled_i128_to_bf16(
                i128::from(acc),
                mu_q_i32 + i32::from(*mu_k) - 300 - attn_scale_shift,
            )?
        };
        if s == 0 || score.ord_key() > row_max.ord_key() {
            row_max = score;
        }
        scores.push(score);
    }

    // 2) Exact Softmax: exp(S[s] - row_max), integer denominator sum, recip, normalize
    let mut exps = Vec::with_capacity(n_keys);
    let mut denom_int: i64 = 0;
    for &sc in &scores {
        let diff = bf16_sub(sc, row_max)?;
        let e_val = exp_nonpos_bf16(diff)?;
        denom_int += i64::from(align_bf16_to_mu(e_val, 127));
        exps.push(e_val);
    }
    debug_assert!(denom_int >= (1i64 << 23));
    debug_assert!(denom_int < GOLDILOCKS_HALF);
    let denom_bf = round_scaled_i128_to_bf16(i128::from(denom_int), -23)?;
    let inv_denom = recip_bf16(denom_bf)?;

    let mut p_q16 = Vec::with_capacity(n_keys);
    for &e_val in &exps {
        let prob = bf16_mul(e_val, inv_denom)?;
        p_q16.push(bf16_prob_to_q16(prob)?);
    }

    // 3) Context vector O[i] = sum_{s=0..=t} P_q16[s] * V_q20[s, i] * 2^(-(16+20))
    let mut accs = vec![0i128; dh];
    for (&ps, v_row) in p_q16.iter().zip(v_q20_rows.iter()) {
        let ps128 = i128::from(ps);
        for (acc, &vi) in accs.iter_mut().zip(v_row.iter()) {
            *acc += ps128 * i128::from(vi);
        }
    }
    let mut out = Vec::with_capacity(dh);
    for acc in accs {
        debug_assert!(acc.unsigned_abs() < (GOLDILOCKS_HALF as u128));
        let o_val = if acc == 0 {
            Bf16::ZERO
        } else {
            round_scaled_i128_to_bf16(acc, -(PV_P_SHIFT + PV_V_SHIFT))?
        };
        out.push(o_val);
    }
    Ok(out)
}

/// Bit-exact `BFP24 + BF16` GPT-2 inference engine with immutable validated weights.
#[derive(Debug, Clone)]
pub struct Gpt2Model {
    weights: Gpt2Weights,
    attn_scale_shift: i32,
}

impl Gpt2Model {
    /// Constructs a `Gpt2Model` from committed weights after validating all shapes, bias
    /// presence rules (required on all 4 block projections, forbidden on tied `wte`), and
    /// Goldilocks non-wraparound limits.
    pub fn new(weights: Gpt2Weights) -> Result<Self, ModelError> {
        let cfg = weights.config;
        cfg.validate()?;
        let attn_scale_shift = cfg.attn_scale_shift()?;
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;

        let check_mat = |name: &str,
                         m: &AlignedMatrix,
                         exp_in: usize,
                         exp_out: usize,
                         expect_bias: bool|
         -> Result<(), ModelError> {
            if m.in_dim() != exp_in || m.out_dim() != exp_out {
                return Err(ModelError::InvalidInput(format!("{name}: matrix shape mismatch")));
            }
            match (expect_bias, m.bias()) {
                (true, None) => {
                    return Err(ModelError::InvalidInput(format!("{name}: missing required bias")));
                }
                (false, Some(_)) => {
                    return Err(ModelError::InvalidInput(format!("{name}: unexpected bias on bias-free matrix")));
                }
                _ => {}
            }
            Ok(())
        };
        let check_ln = |name: &str, ln: &LayerNormWeights| -> Result<(), ModelError> {
            if ln.gamma.len() != d || ln.beta.len() != d {
                return Err(ModelError::InvalidInput(format!("{name}: layernorm shape mismatch")));
            }
            Ok(())
        };

        check_mat("wte", &weights.wte, d, cfg.vocab_size, false)?;
        if weights.wpe.len() != cfg.max_ctx * d {
            return Err(ModelError::InvalidInput("wpe length mismatch".into()));
        }
        if weights.blocks.len() != cfg.n_layers {
            return Err(ModelError::InvalidInput("blocks count mismatch".into()));
        }
        for (l, b) in weights.blocks.iter().enumerate() {
            check_ln(&format!("h.{l}.ln_1"), &b.ln_1)?;
            check_mat(&format!("h.{l}.c_attn"), &b.c_attn, d, 3 * d, true)?;
            check_mat(&format!("h.{l}.c_proj"), &b.c_proj, d, d, true)?;
            check_ln(&format!("h.{l}.ln_2"), &b.ln_2)?;
            check_mat(&format!("h.{l}.mlp_fc"), &b.mlp_fc, d, d_ff, true)?;
            check_mat(&format!("h.{l}.mlp_proj"), &b.mlp_proj, d_ff, d, true)?;
        }
        check_ln("ln_f", &weights.ln_f)?;

        Ok(Self {
            weights,
            attn_scale_shift,
        })
    }

    /// Read-only view of the validated model weights.
    #[must_use]
    pub const fn weights(&self) -> &Gpt2Weights {
        &self.weights
    }

    /// Perturbs one committed weight by 1 LSB in-place while preserving all `BFP24` invariants.
    pub fn perturb_one_weight(&mut self) -> Result<(i32, i32), ModelError> {
        self.weights.perturb_one_weight()
    }

    /// Runs one causal teacher-forced pass over `seq` (`1 <= seq.len() <= max_ctx`) and computes
    /// logits + lowest-index greedy `argmax` for positions `logit_start..seq.len()`.
    pub fn forward_teacher_forced(
        &self,
        seq: &[u32],
        logit_start: usize,
        capture_witness: bool,
    ) -> Result<ForwardOutput, ModelError> {
        self.forward_teacher_forced_range(seq, logit_start, seq.len(), capture_witness)
    }

    /// Runs one causal teacher-forced pass over `seq` (`1 <= seq.len() <= max_ctx`) and computes
    /// logits + lowest-index greedy `argmax` strictly for positions `logit_start..logit_end`.
    pub fn forward_teacher_forced_range(
        &self,
        seq: &[u32],
        logit_start: usize,
        logit_end: usize,
        capture_witness: bool,
    ) -> Result<ForwardOutput, ModelError> {
        let cfg = self.weights.config;
        let t_len = seq.len();
        if t_len == 0 || t_len > cfg.max_ctx {
            return Err(ModelError::InvalidInput(format!(
                "sequence length {t_len} outside 1..={}",
                cfg.max_ctx
            )));
        }
        if logit_start >= logit_end || logit_end > t_len {
            return Err(ModelError::InvalidInput(format!(
                "invalid logit range {logit_start}..{logit_end} for seq len {t_len}"
            )));
        }

        let d = cfg.d_model;
        let h_count = cfg.n_heads;
        let dh = cfg.head_dim();

        // E01 + E02: Token + Positional Embeddings
        let mut x = Vec::with_capacity(t_len * d);
        for (pos, &tok) in seq.iter().enumerate() {
            x.extend_from_slice(&self.weights.embed_token_bf16(tok, pos)?);
        }

        let mut block_witnesses = if capture_witness {
            Vec::with_capacity(cfg.n_layers)
        } else {
            Vec::new()
        };

        for block in &self.weights.blocks {
            let x_in = if capture_witness { x.clone() } else { Vec::new() };

            // E03: ln_1
            let mut ln1_out = Vec::with_capacity(t_len * d);
            for t in 0..t_len {
                ln1_out.extend_from_slice(&layernorm_row(&x[t * d..(t + 1) * d], &block.ln_1)?);
            }

            // E04: c_attn -> [Q | K | V]
            let qkv = bfp24_matmul(&ln1_out, t_len, &block.c_attn)?;

            // E05 + E06 + E07: Causal Multi-Head Attention
            let mut attn_ctx = vec![Bf16::ZERO; t_len * d];
            for h in 0..h_count {
                let mut k_aligned = Vec::with_capacity(t_len);
                let mut v_q20_rows = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                    let q_slice = &row[h * dh..(h + 1) * dh];
                    let k_slice = &row[d + h * dh..d + (h + 1) * dh];
                    let v_slice = &row[2 * d + h * dh..2 * d + (h + 1) * dh];

                    k_aligned.push(align_bf16_row(k_slice));
                    let mut v_row = Vec::with_capacity(dh);
                    for &vv in v_slice {
                        v_row.push(bf16_to_v_q20(vv)?);
                    }
                    v_q20_rows.push(v_row);

                    let head_out =
                        attend_head_step(q_slice, &k_aligned, &v_q20_rows, self.attn_scale_shift)?;
                    attn_ctx[t * d + h * dh..t * d + (h + 1) * dh].copy_from_slice(&head_out);
                }
            }

            // E08: c_proj + Residual 1
            let proj_out = bfp24_matmul(&attn_ctx, t_len, &block.c_proj)?;
            let mut res1 = Vec::with_capacity(t_len * d);
            for (&a, &b) in x.iter().zip(proj_out.iter()) {
                res1.push(bf16_add(a, b)?);
            }

            // E09: ln_2
            let mut ln2_out = Vec::with_capacity(t_len * d);
            for t in 0..t_len {
                ln2_out.extend_from_slice(&layernorm_row(&res1[t * d..(t + 1) * d], &block.ln_2)?);
            }

            // E10: mlp.c_fc
            let mlp_fc_out = bfp24_matmul(&ln2_out, t_len, &block.mlp_fc)?;

            // E11: gelu_new
            let mut gelu_out = Vec::with_capacity(mlp_fc_out.len());
            for &v in &mlp_fc_out {
                gelu_out.push(gelu_new_bf16(v)?);
            }

            // E12: mlp.c_proj + Residual 2
            let mlp_proj_out = bfp24_matmul(&gelu_out, t_len, &block.mlp_proj)?;
            let mut x_out = Vec::with_capacity(t_len * d);
            for (&a, &b) in res1.iter().zip(mlp_proj_out.iter()) {
                x_out.push(bf16_add(a, b)?);
            }

            if capture_witness {
                block_witnesses.push(BlockWitness {
                    x_in,
                    ln1_out,
                    qkv,
                    attn_ctx,
                    res1,
                    ln2_out,
                    mlp_fc_out,
                    gelu_out,
                    x_out: x_out.clone(),
                });
            }
            x = x_out;
        }

        // E14: ln_f + tied lm_head strictly on logit_start..logit_end
        let n_logit_pos = logit_end - logit_start;
        let mut ln_f_out = Vec::with_capacity(n_logit_pos * d);
        for t in logit_start..logit_end {
            ln_f_out.extend_from_slice(&layernorm_row(&x[t * d..(t + 1) * d], &self.weights.ln_f)?);
        }
        let logits = bfp24_matmul(&ln_f_out, n_logit_pos, &self.weights.wte)?;

        // E15: Strict lowest-index argmax
        let v = cfg.vocab_size;
        let mut top_tokens = Vec::with_capacity(n_logit_pos);
        for p in 0..n_logit_pos {
            top_tokens.push(argmax_bf16(&logits[p * v..(p + 1) * v]));
        }

        Ok(ForwardOutput {
            logits,
            top_tokens,
            blocks: block_witnesses,
            ln_f_out,
        })
    }

    /// Enforces the exact teacher-forced reply contract: runs one causal forward pass over the
    /// `P + R - 1` active tokens `seq_in = prompt || reply[..R - 1]` (matching the exact set of
    /// positions evaluated by `generate_greedy_kv`), validates every token in `prompt` and `reply`
    /// is `< vocab_size`, computes logits strictly on `[P - 1 .. P + R - 1)`, and checks
    /// `top_tokens == reply`.
    pub fn verify_teacher_forced_reply(
        &self,
        prompt: &[u32],
        reply: &[u32],
        capture_witness: bool,
    ) -> Result<ForwardOutput, ModelError> {
        if prompt.is_empty() || reply.is_empty() {
            return Err(ModelError::InvalidInput(
                "prompt and reply must both be non-empty".into(),
            ));
        }
        let total_len = prompt
            .len()
            .checked_add(reply.len())
            .ok_or_else(|| ModelError::InvalidInput("prompt + reply length overflow".into()))?;
        if total_len > self.weights.config.max_ctx {
            return Err(ModelError::InvalidInput(format!(
                "prompt ({}) + reply ({}) exceeds max_ctx ({})",
                prompt.len(),
                reply.len(),
                self.weights.config.max_ctx
            )));
        }
        let vocab_size = self.weights.config.vocab_size;
        for &tok in reply {
            if (tok as usize) >= vocab_size {
                return Err(ModelError::InvalidInput(format!(
                    "reply token id {tok} out of range 0..{vocab_size}"
                )));
            }
        }
        let mut seq_in = Vec::with_capacity(total_len - 1);
        seq_in.extend_from_slice(prompt);
        seq_in.extend_from_slice(&reply[..reply.len() - 1]);
        let out = self.forward_teacher_forced_range(
            &seq_in,
            prompt.len() - 1,
            seq_in.len(),
            capture_witness,
        )?;
        if out.top_tokens != reply {
            return Err(ModelError::InvalidInput(
                "teacher-forced greedy argmax does not match claimed reply".into(),
            ));
        }
        Ok(out)
    }

    /// Enforces the exact GPT-2 512+512 contract (`P = 512`, `R = 512`, `T = 1024`,
    /// checking exactly the 512 reply-predicting positions `511..=1022`).
    pub fn verify_512_512(
        &self,
        prompt: &[u32],
        reply: &[u32],
        capture_witness: bool,
    ) -> Result<ForwardOutput, ModelError> {
        if prompt.len() != 512 || reply.len() != 512 {
            return Err(ModelError::InvalidInput(format!(
                "verify_512_512 requires exactly 512 prompt and 512 reply tokens, got {} + {}",
                prompt.len(),
                reply.len()
            )));
        }
        self.verify_teacher_forced_reply(prompt, reply, capture_witness)
    }

    /// Generates `n_reply` greedy reply tokens (`ignore_eos = true`, strict lowest-index argmax)
    /// using an exact KV cache that matches `forward_teacher_forced` bit-for-bit.
    pub fn generate_greedy_kv(
        &self,
        prompt: &[u32],
        n_reply: usize,
    ) -> Result<Vec<u32>, ModelError> {
        let (reply, _) = self.generate_greedy_kv_with_logits(prompt, n_reply)?;
        Ok(reply)
    }

    /// Generates `n_reply` greedy reply tokens AND returns the raw canonical `Bf16` winning logit
    /// for each step so callers can verify bit-exact logit equality against teacher-forced prefill.
    pub fn generate_greedy_kv_with_logits(
        &self,
        prompt: &[u32],
        n_reply: usize,
    ) -> Result<(Vec<u32>, Vec<Bf16>), ModelError> {
        let cfg = self.weights.config;
        if prompt.is_empty() {
            return Err(ModelError::InvalidInput("prompt must be non-empty".into()));
        }
        let total_len = prompt
            .len()
            .checked_add(n_reply)
            .ok_or_else(|| ModelError::InvalidInput("prompt + reply length overflow".into()))?;
        if total_len > cfg.max_ctx {
            return Err(ModelError::InvalidInput(format!(
                "prompt ({}) + reply ({n_reply}) exceeds max_ctx ({})",
                prompt.len(),
                cfg.max_ctx
            )));
        }
        if n_reply == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let d = cfg.d_model;
        let h_count = cfg.n_heads;
        let dh = cfg.head_dim();

        type AlignedKey = (u8, Vec<i32>);
        type LayerHeadKeys = Vec<Vec<AlignedKey>>;
        type LayerHeadVals = Vec<Vec<Vec<i64>>>;

        // Per-layer, per-head KV caches storing pre-aligned K and Q20 V.
        let mut k_cache: Vec<LayerHeadKeys> = (0..cfg.n_layers)
            .map(|_| (0..h_count).map(|_| Vec::with_capacity(total_len)).collect())
            .collect();
        let mut v_cache: Vec<LayerHeadVals> = (0..cfg.n_layers)
            .map(|_| (0..h_count).map(|_| Vec::with_capacity(total_len)).collect())
            .collect();

        // Prefill prompt tokens in one batch while populating KV caches.
        let p_len = prompt.len();
        let mut x = Vec::with_capacity(p_len * d);
        for (pos, &tok) in prompt.iter().enumerate() {
            x.extend_from_slice(&self.weights.embed_token_bf16(tok, pos)?);
        }

        for (l, block) in self.weights.blocks.iter().enumerate() {
            let mut ln1_out = Vec::with_capacity(p_len * d);
            for t in 0..p_len {
                ln1_out.extend_from_slice(&layernorm_row(&x[t * d..(t + 1) * d], &block.ln_1)?);
            }
            let qkv = bfp24_matmul(&ln1_out, p_len, &block.c_attn)?;

            let mut attn_ctx = vec![Bf16::ZERO; p_len * d];
            for h in 0..h_count {
                for t in 0..p_len {
                    let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                    let q_slice = &row[h * dh..(h + 1) * dh];
                    let k_slice = &row[d + h * dh..d + (h + 1) * dh];
                    let v_slice = &row[2 * d + h * dh..2 * d + (h + 1) * dh];

                    k_cache[l][h].push(align_bf16_row(k_slice));
                    let mut v_row = Vec::with_capacity(dh);
                    for &vv in v_slice {
                        v_row.push(bf16_to_v_q20(vv)?);
                    }
                    v_cache[l][h].push(v_row);

                    let head_out = attend_head_step(
                        q_slice,
                        &k_cache[l][h],
                        &v_cache[l][h],
                        self.attn_scale_shift,
                    )?;
                    attn_ctx[t * d + h * dh..t * d + (h + 1) * dh].copy_from_slice(&head_out);
                }
            }

            let proj_out = bfp24_matmul(&attn_ctx, p_len, &block.c_proj)?;
            let mut res1 = Vec::with_capacity(p_len * d);
            for (&a, &b) in x.iter().zip(proj_out.iter()) {
                res1.push(bf16_add(a, b)?);
            }
            let mut ln2_out = Vec::with_capacity(p_len * d);
            for t in 0..p_len {
                ln2_out.extend_from_slice(&layernorm_row(&res1[t * d..(t + 1) * d], &block.ln_2)?);
            }
            let mlp_fc_out = bfp24_matmul(&ln2_out, p_len, &block.mlp_fc)?;
            let mut gelu_out = Vec::with_capacity(mlp_fc_out.len());
            for &v in &mlp_fc_out {
                gelu_out.push(gelu_new_bf16(v)?);
            }
            let mlp_proj_out = bfp24_matmul(&gelu_out, p_len, &block.mlp_proj)?;
            x.clear();
            for (&a, &b) in res1.iter().zip(mlp_proj_out.iter()) {
                x.push(bf16_add(a, b)?);
            }
        }

        let last_hidden = &x[(p_len - 1) * d..p_len * d];
        let ln_f = layernorm_row(last_hidden, &self.weights.ln_f)?;
        let first_logits = bfp24_matmul(&ln_f, 1, &self.weights.wte)?;
        let mut reply = Vec::with_capacity(n_reply);
        let mut top_logits = Vec::with_capacity(n_reply);
        let first_tok = argmax_bf16(&first_logits);
        reply.push(first_tok);
        top_logits.push(first_logits[first_tok as usize]);

        // Decode remaining n_reply - 1 tokens one by one using the KV cache.
        for step in 1..n_reply {
            let pos = p_len + step - 1;
            let tok = *reply.last().unwrap();
            let mut cur = self.weights.embed_token_bf16(tok, pos)?;

            for (l, block) in self.weights.blocks.iter().enumerate() {
                let ln1 = layernorm_row(&cur, &block.ln_1)?;
                let qkv = bfp24_matmul(&ln1, 1, &block.c_attn)?;

                let mut attn_ctx = vec![Bf16::ZERO; d];
                for h in 0..h_count {
                    let q_slice = &qkv[h * dh..(h + 1) * dh];
                    let k_slice = &qkv[d + h * dh..d + (h + 1) * dh];
                    let v_slice = &qkv[2 * d + h * dh..2 * d + (h + 1) * dh];

                    k_cache[l][h].push(align_bf16_row(k_slice));
                    let mut v_row = Vec::with_capacity(dh);
                    for &vv in v_slice {
                        v_row.push(bf16_to_v_q20(vv)?);
                    }
                    v_cache[l][h].push(v_row);

                    let head_out = attend_head_step(
                        q_slice,
                        &k_cache[l][h],
                        &v_cache[l][h],
                        self.attn_scale_shift,
                    )?;
                    attn_ctx[h * dh..(h + 1) * dh].copy_from_slice(&head_out);
                }

                let proj = bfp24_matmul(&attn_ctx, 1, &block.c_proj)?;
                let mut res1 = Vec::with_capacity(d);
                for (&a, &b) in cur.iter().zip(proj.iter()) {
                    res1.push(bf16_add(a, b)?);
                }
                let ln2 = layernorm_row(&res1, &block.ln_2)?;
                let fc = bfp24_matmul(&ln2, 1, &block.mlp_fc)?;
                let mut gelu = Vec::with_capacity(fc.len());
                for &v in &fc {
                    gelu.push(gelu_new_bf16(v)?);
                }
                let down = bfp24_matmul(&gelu, 1, &block.mlp_proj)?;
                cur.clear();
                for (&a, &b) in res1.iter().zip(down.iter()) {
                    cur.push(bf16_add(a, b)?);
                }
            }

            let ln_f = layernorm_row(&cur, &self.weights.ln_f)?;
            let logits = bfp24_matmul(&ln_f, 1, &self.weights.wte)?;
            let next_tok = argmax_bf16(&logits);
            reply.push(next_tok);
            top_logits.push(logits[next_tok as usize]);
        }

        Ok((reply, top_logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tiny_model(seed: u64) -> Gpt2Model {
        let cfg = Gpt2Config {
            n_layers: 2,
            d_model: 8,
            d_ff: 32,
            n_heads: 2,
            vocab_size: 16,
            max_ctx: 16,
        };
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = |scale: f32| -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f32(scale)).collect() };

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let wte = AlignedMatrix::from_row_major_out_in_f32(&gen_vec(cfg.vocab_size * d, 0.5), cfg.vocab_size, d).unwrap();
        let wpe = f32_slice_to_bf16(&gen_vec(cfg.max_ctx * d, 0.2)).unwrap();

        let mut blocks = Vec::new();
        for _ in 0..cfg.n_layers {
            blocks.push(BlockWeights {
                ln_1: LayerNormWeights {
                    gamma: vec![Bf16::ONE; d],
                    beta: vec![Bf16::ZERO; d],
                },
                c_attn: AlignedMatrix::from_conv1d_f32(&gen_vec(d * 3 * d, 0.3), d, 3 * d, Some(&gen_vec(3 * d, 0.05))).unwrap(),
                c_proj: AlignedMatrix::from_conv1d_f32(&gen_vec(d * d, 0.3), d, d, Some(&gen_vec(d, 0.05))).unwrap(),
                ln_2: LayerNormWeights {
                    gamma: vec![Bf16::ONE; d],
                    beta: vec![Bf16::ZERO; d],
                },
                mlp_fc: AlignedMatrix::from_conv1d_f32(&gen_vec(d * d_ff, 0.3), d, d_ff, Some(&gen_vec(d_ff, 0.05))).unwrap(),
                mlp_proj: AlignedMatrix::from_conv1d_f32(&gen_vec(d_ff * d, 0.3), d_ff, d, Some(&gen_vec(d, 0.05))).unwrap(),
            });
        }
        let ln_f = LayerNormWeights {
            gamma: vec![Bf16::ONE; d],
            beta: vec![Bf16::ZERO; d],
        };

        Gpt2Model::new(Gpt2Weights {
            config: cfg,
            wte,
            wpe,
            blocks,
            ln_f,
        })
        .unwrap()
    }

    #[test]
    fn kv_cache_decode_matches_teacher_forced_pass_bit_for_bit() {
        let model = synthetic_tiny_model(42);
        let prompt = [3u32, 7, 1, 12, 0];
        let (reply, kv_top_logits) = model.generate_greedy_kv_with_logits(&prompt, 8).unwrap();
        assert_eq!(reply.len(), 8);
        assert_eq!(kv_top_logits.len(), 8);

        // Full prompt || reply sequence verified on exact reply-predicting range [4..12) = 8 positions.
        let tf = model.verify_teacher_forced_reply(&prompt, &reply, true).unwrap();
        assert_eq!(tf.top_tokens, reply);
        assert_eq!(tf.blocks.len(), 2);
        let v = model.weights().config.vocab_size;
        for (i, (&tok, &kv_logit)) in reply.iter().zip(kv_top_logits.iter()).enumerate() {
            assert_eq!(tf.logits[i * v + tok as usize].to_bits(), kv_logit.to_bits());
        }

        // Mutating a single reply token must fail verification.
        let mut bad_reply = reply.clone();
        bad_reply[3] = (bad_reply[3] + 1) % (v as u32);
        assert!(model.verify_teacher_forced_reply(&prompt, &bad_reply, false).is_err());
    }

    #[test]
    fn argmax_enforces_strict_lowest_index_tie_breaking() {
        let x = Bf16::from_f32_rne(2.5).unwrap();
        let low = Bf16::from_f32_rne(-1.0).unwrap();
        // Equal maxima at indices 1, 3, 4 -> must pick index 1.
        assert_eq!(argmax_bf16(&[low, x, low, x, x]), 1);
    }

    #[test]
    fn perturb_one_weight_mutates_committed_bfp24_entry_within_bounds() {
        let mut model = synthetic_tiny_model(99);
        let before_entry = model.weights().blocks[0].c_proj.col(0)[0];
        let (old, new) = model.perturb_one_weight().unwrap();
        assert_eq!(old, before_entry);
        assert_ne!(old, new);
        assert_eq!((old - new).abs(), 1);
        assert!(new.unsigned_abs() <= BFP24_MAX_ABS as u32);
        assert_eq!(model.weights().blocks[0].c_proj.col(0)[0], new);
        // Forward pass still succeeds cleanly on the perturbed model; commitment-level rejection
        // against external vk.bin (even when rounded logits coincide) is tested in M4/M5.
        let seq = [1u32, 4, 2, 9];
        assert!(model.forward_teacher_forced(&seq, 0, false).is_ok());
    }

    #[test]
    fn causal_mask_prevents_future_tokens_from_affecting_earlier_logits() {
        let model = synthetic_tiny_model(7);
        let seq_a = [1u32, 4, 2, 9, 5];
        let seq_b = [1u32, 4, 2, 15, 0];
        let out_a = model.forward_teacher_forced(&seq_a, 0, false).unwrap();
        let out_b = model.forward_teacher_forced(&seq_b, 0, false).unwrap();
        let v = model.weights().config.vocab_size;
        // Positions 0, 1, 2 share the exact same prefix [1, 4, 2] -> logits must be bit-identical.
        assert_eq!(&out_a.logits[0..3 * v], &out_b.logits[0..3 * v]);
        // Position 3 differs in input token -> logits must differ.
        assert_ne!(&out_a.logits[3 * v..4 * v], &out_b.logits[3 * v..4 * v]);
    }

    #[test]
    fn bf16_prob_to_q16_and_v_q20_enforce_exact_fixed_point_bounds() {
        assert_eq!(bf16_prob_to_q16(Bf16::ZERO).unwrap(), 0);
        assert_eq!(bf16_prob_to_q16(Bf16::ONE).unwrap(), 65_536);
        assert_eq!(
            bf16_prob_to_q16(Bf16::from_bits_canonical(0x3F81).unwrap()),
            Err(NumericError::DomainError)
        );
        assert_eq!(
            bf16_prob_to_q16(Bf16::from_bits_canonical(0x3FC7).unwrap()),
            Err(NumericError::DomainError)
        );
        assert_eq!(
            bf16_prob_to_q16(Bf16::ONE.neg()),
            Err(NumericError::DomainError)
        );

        // V_q20 accepts 32_640.0 (0x46FF, e = 141) and rejects 32_768.0 (0x4700, e = 142).
        assert!(bf16_to_v_q20(Bf16::from_bits_canonical(0x46FF).unwrap()).is_ok());
        assert_eq!(
            bf16_to_v_q20(Bf16::from_bits_canonical(0x4700).unwrap()),
            Err(NumericError::FixedPointRangeExceeded)
        );
    }

    #[test]
    fn model_construction_and_decode_reject_invalid_biases_and_length_overflow() {
        let model = synthetic_tiny_model(11);
        // usize::MAX reply length must return Err cleanly instead of overflowing.
        assert!(model.generate_greedy_kv(&[1], usize::MAX).is_err());

        // Missing required projection bias must be rejected by Gpt2Model::new.
        let mut bad_w = model.weights().clone();
        let d = bad_w.config.d_model;
        bad_w.blocks[0].c_proj = AlignedMatrix::from_conv1d_f32(&vec![0.1; d * d], d, d, None).unwrap();
        assert!(Gpt2Model::new(bad_w).is_err());

        // Adding a bias to tied wte must be rejected by Gpt2Model::new.
        let mut bad_wte = model.weights().clone();
        let v = bad_wte.config.vocab_size;
        bad_wte.wte = AlignedMatrix::from_conv1d_f32(&vec![0.1; d * v], d, v, Some(&vec![0.0; v])).unwrap();
        assert!(Gpt2Model::new(bad_wte).is_err());
    }

    #[test]
    fn layernorm_enforces_left_to_right_bf16_mul_associativity() {
        // Non-associativity counterexample: (0x3F81 * 0x3F81) * 0x3FC0 == 0x3FC3,
        // whereas 0x3F81 * (0x3F81 * 0x3FC0) == 0x3FC4.
        let z = Bf16::from_bits_canonical(0x3F81).unwrap();
        let inv = z;
        let g = Bf16::from_bits_canonical(0x3FC0).unwrap();
        assert_eq!(bf16_mul(bf16_mul(z, inv).unwrap(), g).unwrap().to_bits(), 0x3FC3);
        assert_eq!(bf16_mul(z, bf16_mul(inv, g).unwrap()).unwrap().to_bits(), 0x3FC4);
    }

    #[test]
    fn kv_decode_and_teacher_forced_reply_share_exact_same_domain_at_last_position() {
        // Regression test for position T-1 completeness asymmetry: putting max finite BF16
        // in wpe[T-1] never affects predictions at 0..=T-2, so both generate_greedy_kv and
        // verify_teacher_forced_reply must accept identically.
        let base = synthetic_tiny_model(42);
        let mut w = base.weights().clone();
        let d = w.config.d_model;
        let last = w.config.max_ctx - 1;
        w.wpe[last * d] = Bf16::from_bits_canonical(0x7F7F).unwrap();
        let model = Gpt2Model::new(w).unwrap();
        let prompt = [3u32, 7, 1, 12, 0, 5, 9, 2]; // P = 8, R = 8, T = 16
        let reply = model.generate_greedy_kv(&prompt, 8).unwrap();
        let tf = model.verify_teacher_forced_reply(&prompt, &reply, false).unwrap();
        assert_eq!(tf.top_tokens, reply);
    }
}
