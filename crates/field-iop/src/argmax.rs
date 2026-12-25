//! Strict lowest-index greedy `argmax` multilinear IOP over canonical `BF16` logits (`E15`).
//!
//! For each active row `t = row_offset + i` (`i in 0..real_rows`, e.g. `t in 511..=1022` in GPT-2)
//! and public claimed winning token `y_star[i] in 0..vocab_size`, proves ALL FOUR conditions:
//! 1. `y_star[i] < vocab_size` for every `i` (rejects padded vocab indices before touching the transcript).
//! 2. `win_bits[t] == logits_bits[t, y_star[t - row_offset]]` (and `0` outside active rows) via a
//!    single `(p_vars + v_vars)`-round sparse product sumcheck with `O(real_rows * (p_vars + v_vars))`
//!    verifier time.
//! 3. Canonical `BF16` + monotonic `ord_key` on both `win_bits[t]` and `logits_bits[t, v]` (banning
//!    `Inf`, `NaN`, `-0.0`, subnormals, and non-zero padding lanes).
//! 4. Strict lowest-index dominance on every `(t, v)` in the active vocab box:
//!    `diff[t, v] = I_active_vocab[t, v] * (win_ord[t] - logit_ord[t, v] - I_below[t, v]) in [0, 65535]`,
//!    where the verifier evaluates `I_active_vocab` and `I_below` directly via `Prefix_{< Y}~` in
//!    `O(real_rows * (p_vars + v_vars))` time without trusting any prover mask.

use crate::bits::{
    Bf16DecompWire, CircuitSpec, ColId, CrossDomainWire, DualDomainAuxWitness,
    DualDomainCommitments, DualDomainOracleClaims, DualDomainProof, DualDomainSpec,
    DualDomainWitnessRef, PolyExpr, PubColSpec, UBitsWire, WitnessBuilder, add_bf16_canonical,
    add_u_bits_check, bf16_is_canonical, bf16_ord_key, fill_bf16_canonical, fill_u_bits,
    prove_dual_domain, verify_dual_domain, verify_dual_domain_against_witnesses,
};
use crate::field::{Fp, Fp3};
use crate::mle::{IopError, MAX_MLE_VARS, MleFp, MleFp3, eq_eval_point_index, eq_table};
use crate::sumcheck::{SumcheckProof, Transcript, prove_sumcheck_product, verify_sumcheck};

/// Specification for strict lowest-index `argmax` over `[real_rows, vocab_size]` placed at
/// rows `row_offset..row_offset + real_rows` inside a `[2^p_vars, 2^v_vars]` hypercube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArgmaxSpec {
    /// Starting row index inside `0..2^p_vars` (`0` for compacted rows, `511` for GPT-2 `E14`/`E15`).
    pub row_offset: usize,
    /// Number of active reply-predicting rows (`512` for GPT-2).
    pub real_rows: usize,
    /// Padded row variables (`2^p_vars >= row_offset + real_rows`).
    pub p_vars: usize,
    /// Logical vocabulary size (`50_257` for GPT-2).
    pub vocab_size: usize,
    /// Padded vocabulary variables (`2^v_vars >= vocab_size`, `16` for GPT-2).
    pub v_vars: usize,
}

impl ArgmaxSpec {
    /// Validates shapes, power-of-two bounds, and every public `y_star[i] < vocab_size`.
    pub fn validate(&self, y_star: &[u32]) -> Result<(), IopError> {
        let total = self
            .p_vars
            .checked_add(self.v_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total));
        }
        let end_row = self
            .row_offset
            .checked_add(self.real_rows)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if self.real_rows == 0
            || self.vocab_size == 0
            || end_row > (1usize << self.p_vars)
            || self.vocab_size > (1usize << self.v_vars)
        {
            return Err(IopError::DimensionMismatch(
                "ArgmaxSpec dimensions outside padded hypercube".into(),
            ));
        }
        if y_star.len() != self.real_rows {
            return Err(IopError::DimensionMismatch(format!(
                "ArgmaxSpec y_star len {} != real_rows {}",
                y_star.len(),
                self.real_rows
            )));
        }
        for (i, &tok) in y_star.iter().enumerate() {
            if (tok as usize) >= self.vocab_size {
                return Err(IopError::OutOfRangeToken {
                    pos: i,
                    token: tok,
                    vocab_size: self.vocab_size,
                });
            }
        }
        Ok(())
    }
}

/// Deterministic `argmax` dual-domain circuit handles (`E15`).
#[derive(Debug, Clone)]
pub struct ArgmaxCircuit {
    /// Coupled 1D `win_bits` + 2D `logits_bits` dual-domain spec.
    pub dual: DualDomainSpec,
    /// Row-domain canonical decomposition of `win_bits[t]` (with `ord_key`).
    pub win: Bf16DecompWire,
    /// Cell-domain `High`-wired `win_ord[t]`.
    pub cell_win_ord_high: ColId,
    /// Cell-domain canonical decomposition of `logits_bits[t, v]` (with `ord_key`).
    pub logits: Bf16DecompWire,
    /// Dominance slack `diff[t, v] = I_active_vocab * (win_ord - logit_ord - I_below)` in `[0, 65535]`.
    pub diff: ColId,
    /// 16-bit byte-limb range check for `diff`.
    pub diff_bits: UBitsWire,
}

/// Builds the deterministic `ArgmaxCircuit` purely from `(spec, y_star)`.
pub fn build_argmax_circuit(
    spec: &ArgmaxSpec,
    y_star: &[u32],
) -> Result<ArgmaxCircuit, IopError> {
    spec.validate(y_star)?;
    let row_hi = spec.row_offset + spec.real_rows;

    let mut row_cs = CircuitSpec::new(spec.p_vars, 0)?;
    let row_act = row_cs.add_pub(PubColSpec::ColRange {
        lo: spec.row_offset,
        hi: row_hi,
    });
    let win_bits = row_cs.alloc_full();
    let win = add_bf16_canonical(&mut row_cs, win_bits, Some(row_act), true)?;

    let mut cell_cs = CircuitSpec::new(spec.v_vars, spec.p_vars)?;
    let active_vocab_pub = cell_cs.add_pub(PubColSpec::ActiveRect {
        row_lo: spec.row_offset,
        row_hi,
        col_lo: 0,
        col_hi: spec.vocab_size,
    });
    let below_pub = cell_cs.add_pub(PubColSpec::ArgmaxBelow {
        row_offset: spec.row_offset,
        y_star: y_star.to_vec(),
    });

    let logits_bits = cell_cs.alloc_full();
    let logits = add_bf16_canonical(&mut cell_cs, logits_bits, Some(active_vocab_pub), true)?;

    let cell_win_ord_high = cell_cs.alloc_high();
    let diff = cell_cs.alloc_full();
    // diff == I_active_vocab * (win_ord - logit_ord - I_below)  (deg 2!)
    let gap = PolyExpr::fp(cell_win_ord_high.0)
        .sub(&PolyExpr::fp(logits.ord.unwrap().0))
        .sub(&PolyExpr::pub_col(below_pub.0));
    cell_cs.add_constraint(PolyExpr::fp(diff.0).sub(&PolyExpr::pub_col(active_vocab_pub.0).mul(&gap)));
    let diff_bits = add_u_bits_check(&mut cell_cs, &PolyExpr::fp(diff.0), 16)?;

    let dual = DualDomainSpec {
        row_circuit: row_cs,
        col_circuit: None,
        cell_circuit: cell_cs,
        high_wires: vec![CrossDomainWire {
            cell_col: cell_win_ord_high,
            source_col: win.ord.unwrap(),
        }],
        low_wires: Vec::new(),
        row_sums: Vec::new(),
    };

    Ok(ArgmaxCircuit {
        dual,
        win,
        cell_win_ord_high,
        logits,
        diff,
        diff_bits,
    })
}

/// Non-interactive strict lowest-index `argmax` proof (`E15`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgmaxProof {
    /// Claimed `win_bits~(r_p)`.
    pub claimed_win: Fp3,
    /// `(p_vars + v_vars)`-round sparse product sumcheck binding `win_bits[t] == logits_bits[t, y*]`.
    pub lookup_sumcheck: SumcheckProof,
    /// Claimed `logits_bits~(r_t_sc, r_v_sc)` from the winner lookup sumcheck.
    pub eval_logits_bits: Fp3,
    /// Dual-domain canonical `BF16` + `ord_key` + strict dominance proof.
    pub dual_proof: DualDomainProof,
}

/// Witness container for a proved `Argmax` instance.
#[derive(Debug, Clone)]
pub struct ArgmaxWitness {
    /// Row-domain witness columns (index `win.wire.bits.0` is `win_bits`).
    pub row_cols: Vec<MleFp>,
    /// Cell-domain witness columns (index `logits.wire.bits.0` is `logits_bits`).
    pub cell_cols: Vec<MleFp>,
    /// Auxiliary `LogUp` witnesses.
    pub aux: DualDomainAuxWitness,
}

/// Reduced oracle opening obligations returned by `verify_argmax`.
#[must_use = "caller MUST discharge every Argmax oracle evaluation claim against bound PCS commitments"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgmaxOracleClaims {
    /// Random row challenge `r_p` (`p_vars` coords) where `win_bits` is opened.
    pub r_p: Vec<Fp3>,
    /// Claimed `win_bits~(r_p)`.
    pub claimed_win: Fp3,
    /// Sumcheck challenge `[r_v_sc (v_vars), r_t_sc (p_vars)]` where `logits_bits` is opened.
    pub r_lookup_full: Vec<Fp3>,
    /// Claimed `logits_bits~(r_lookup_full)`.
    pub eval_logits_bits: Fp3,
    /// Dual-domain canonicality + dominance opening obligations.
    pub dual_claims: DualDomainOracleClaims,
}

/// Computes exact strict lowest-index `argmax` over canonical `BF16` logits `[vocab_size]`.
pub fn eval_strict_lowest_argmax(logits_row: &[u16]) -> Result<u32, IopError> {
    if logits_row.is_empty() {
        return Err(IopError::DimensionMismatch("empty logits row".into()));
    }
    if !bf16_is_canonical(logits_row[0]) {
        return Err(IopError::DimensionMismatch(format!(
            "non-canonical logit 0x{:04X}",
            logits_row[0]
        )));
    }
    let mut best_idx = 0usize;
    let mut best_ord = bf16_ord_key(logits_row[0]);
    for (v, &bits) in logits_row.iter().enumerate().skip(1) {
        if !bf16_is_canonical(bits) {
            return Err(IopError::DimensionMismatch(format!(
                "non-canonical logit at {v}: 0x{bits:04X}"
            )));
        }
        let ord = bf16_ord_key(bits);
        if ord > best_ord {
            best_ord = ord;
            best_idx = v;
        }
    }
    Ok(best_idx as u32)
}

fn absorb_argmax_header(
    transcript: &mut impl Transcript,
    spec: &ArgmaxSpec,
    y_star: &[u32],
    commitments: &DualDomainCommitments,
    statement_binding: &[u8],
) {
    transcript.absorb_bytes(b"am_domain", b"strict-lowest-argmax-v1");
    transcript.absorb_u64(b"am_row_offset", spec.row_offset as u64);
    transcript.absorb_u64(b"am_real_rows", spec.real_rows as u64);
    transcript.absorb_u64(b"am_p_vars", spec.p_vars as u64);
    transcript.absorb_u64(b"am_vocab_size", spec.vocab_size as u64);
    transcript.absorb_u64(b"am_v_vars", spec.v_vars as u64);
    transcript.absorb_u32_slice(b"am_y_star", y_star);
    transcript.absorb_bytes(b"am_binding", statement_binding);
    for c in &commitments.row_cols {
        transcript.absorb_bytes(b"am_com_row", c);
    }
    for c in &commitments.cell_cols {
        transcript.absorb_bytes(b"am_com_cell", c);
    }
}

/// Evaluates `Sel_{r_p}~(r_t_sc, r_v_sc) = sum_i eq(r_p, row_offset + i) * eq(r_t_sc, row_offset + i) * eq(r_v_sc, y_star[i])`
/// in `O(real_rows * (p_vars + v_vars))` time.
fn eval_winner_selector(
    r_p: &[Fp3],
    r_t_sc: &[Fp3],
    r_v_sc: &[Fp3],
    row_offset: usize,
    y_star: &[u32],
) -> Result<Fp3, IopError> {
    let mut acc = Fp3::ZERO;
    for (i, &y) in y_star.iter().enumerate() {
        let t = row_offset + i;
        let eq_p = eq_eval_point_index(r_p, t)?;
        let eq_t = eq_eval_point_index(r_t_sc, t)?;
        let eq_v = eq_eval_point_index(r_v_sc, y as usize)?;
        acc += eq_p * eq_t * eq_v;
    }
    Ok(acc)
}

/// Proves that `y_star[0..real_rows]` are the exact strict lowest-index greedy `argmax` winners
/// of canonical `BF16` `logits_rows` (`[real_rows * vocab_size]`), placed at rows
/// `spec.row_offset..spec.row_offset + spec.real_rows`.
pub fn prove_argmax(
    spec: &ArgmaxSpec,
    logits_rows: &[u16],
    y_star: &[u32],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(ArgmaxProof, ArgmaxWitness), IopError> {
    let ac = build_argmax_circuit(spec, y_star)?;
    let expected_len = spec
        .real_rows
        .checked_mul(spec.vocab_size)
        .ok_or(IopError::InvalidLength(usize::MAX))?;
    if logits_rows.len() != expected_len {
        return Err(IopError::DimensionMismatch(format!(
            "prove_argmax logits len {} != {}",
            logits_rows.len(),
            expected_len
        )));
    }

    let padded_rows = 1usize << spec.p_vars;
    let padded_vocab = 1usize << spec.v_vars;
    let mut row_wb = WitnessBuilder::for_circuit(&ac.dual.row_circuit);
    let mut cell_wb = WitnessBuilder::for_circuit(&ac.dual.cell_circuit);

    let mut win_ords = vec![0u16; padded_rows];
    for (t, wo_slot) in win_ords.iter_mut().enumerate() {
        let active = t >= spec.row_offset && t < spec.row_offset + spec.real_rows;
        let win_b = if active {
            let i = t - spec.row_offset;
            let y = y_star[i] as usize;
            logits_rows[i * spec.vocab_size + y]
        } else {
            0
        };
        fill_bf16_canonical(&mut row_wb, &ac.win, t, win_b)?;
        let wo = bf16_ord_key(win_b);
        *wo_slot = wo;
        cell_wb.set(ac.cell_win_ord_high, t, Fp::from_u64_reduce(u64::from(wo)));
    }

    for t in 0..padded_rows {
        let row_active = t >= spec.row_offset && t < spec.row_offset + spec.real_rows;
        let wo = i64::from(win_ords[t]);
        let y_row = if row_active {
            y_star[t - spec.row_offset] as usize
        } else {
            0
        };
        for v in 0..padded_vocab {
            let idx = (t << spec.v_vars) | v;
            let active = row_active && v < spec.vocab_size;
            let bits = if active {
                logits_rows[(t - spec.row_offset) * spec.vocab_size + v]
            } else {
                0
            };
            fill_bf16_canonical(&mut cell_wb, &ac.logits, idx, bits)?;
            let diff_val: u64 = if active {
                let lo = i64::from(bf16_ord_key(bits));
                let below = i64::from(v < y_row);
                let d = wo - lo - below;
                if !(0..=65_535).contains(&d) {
                    return Err(IopError::DimensionMismatch(format!(
                        "argmax violated at row {t} (i={}), v={v}, y*={y_row}: win_ord={wo}, logit_ord={lo}, below={below}",
                        t - spec.row_offset
                    )));
                }
                d as u64
            } else {
                0
            };
            cell_wb.set(ac.diff, idx, Fp::from_u64_reduce(diff_val));
            fill_u_bits(&mut cell_wb, &ac.diff_bits, idx, diff_val)?;
        }
    }

    let row_cols = row_wb.finish()?;
    let cell_cols = cell_wb.finish()?;
    let commitments = DualDomainCommitments {
        row_cols: row_cols.iter().map(MleFp::digest).collect(),
        col_cols: None,
        cell_cols: cell_cols.iter().map(MleFp::digest).collect(),
    };

    absorb_argmax_header(transcript, spec, y_star, &commitments, statement_binding);

    // 1) Winner lookup sumcheck: win_bits~(r_p) == sum_{t, v} Sel_{r_p}(t, v) * logits_bits[t, v].
    let r_p: Vec<Fp3> = (0..spec.p_vars)
        .map(|_| transcript.squeeze_fp3(b"am_r_p"))
        .collect();
    let win_mle = &row_cols[ac.win.wire.bits.0];
    let logits_mle = &cell_cols[ac.logits.wire.bits.0];
    let claimed_win = win_mle.eval(&r_p)?;
    transcript.absorb_fp3(b"am_claimed_win", claimed_win);

    let eq_p = eq_table(&r_p)?;
    let mut sel_evals = vec![Fp3::ZERO; padded_rows * padded_vocab];
    for (i, &y) in y_star.iter().enumerate() {
        let t = spec.row_offset + i;
        sel_evals[(t << spec.v_vars) | (y as usize)] = eq_p[t];
    }
    let sel_mle = MleFp3::new(sel_evals)?;
    let logits_fp3 = MleFp3::from_mle_fp(logits_mle);
    let sc = prove_sumcheck_product(sel_mle, logits_fp3, transcript)?;
    if sc.claimed_sum != claimed_win {
        return Err(IopError::FinalEvalMismatch);
    }
    let eval_logits_bits = sc.eval_g;
    transcript.absorb_fp3(b"am_eval_logits", eval_logits_bits);

    // 2) Dual-domain canonical BF16 + ord_key + strict lowest-index dominance proof.
    let (dual_proof, aux) = prove_dual_domain(
        &ac.dual,
        &row_cols,
        None,
        &cell_cols,
        &commitments,
        b"am-dual",
        transcript,
    )?;

    Ok((
        ArgmaxProof {
            claimed_win,
            lookup_sumcheck: sc.proof,
            eval_logits_bits,
            dual_proof,
        },
        ArgmaxWitness {
            row_cols,
            cell_cols,
            aux,
        },
    ))
}

/// Verifies a strict lowest-index `argmax` proof given trusted commitments, returning
/// `#[must_use]` oracle opening obligations (`O(real_rows * (p_vars + v_vars))` verifier time).
pub fn verify_argmax(
    spec: &ArgmaxSpec,
    y_star: &[u32],
    proof: &ArgmaxProof,
    commitments: &DualDomainCommitments,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<ArgmaxOracleClaims, IopError> {
    let ac = build_argmax_circuit(spec, y_star)?;
    if commitments.row_cols.len() != ac.dual.row_circuit.col_scopes.len()
        || commitments.cell_cols.len() != ac.dual.cell_circuit.col_scopes.len()
        || commitments.col_cols.is_some()
    {
        return Err(IopError::DimensionMismatch(
            "verify_argmax commitment count mismatch".into(),
        ));
    }

    absorb_argmax_header(transcript, spec, y_star, commitments, statement_binding);

    let r_p: Vec<Fp3> = (0..spec.p_vars)
        .map(|_| transcript.squeeze_fp3(b"am_r_p"))
        .collect();
    transcript.absorb_fp3(b"am_claimed_win", proof.claimed_win);

    let total_vars = spec.p_vars + spec.v_vars;
    let ver = verify_sumcheck(
        proof.claimed_win,
        total_vars,
        2,
        &proof.lookup_sumcheck,
        transcript,
    )?;
    let r_v_sc = &ver.challenges[..spec.v_vars];
    let r_t_sc = &ver.challenges[spec.v_vars..];
    let sel_eval = eval_winner_selector(&r_p, r_t_sc, r_v_sc, spec.row_offset, y_star)?;
    if sel_eval * proof.eval_logits_bits != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    transcript.absorb_fp3(b"am_eval_logits", proof.eval_logits_bits);

    let dual_claims = verify_dual_domain(
        &ac.dual,
        &proof.dual_proof,
        commitments,
        b"am-dual",
        transcript,
    )?;

    Ok(ArgmaxOracleClaims {
        r_p,
        claimed_win: proof.claimed_win,
        r_lookup_full: ver.challenges,
        eval_logits_bits: proof.eval_logits_bits,
        dual_claims,
    })
}

/// Verifies an `argmax` proof directly against witness columns and auxiliary witnesses,
/// recomputing ALL commitments and discharging every opening claim.
pub fn verify_argmax_against_witnesses(
    spec: &ArgmaxSpec,
    y_star: &[u32],
    proof: &ArgmaxProof,
    witness: &ArgmaxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<ArgmaxOracleClaims, IopError> {
    let ac = build_argmax_circuit(spec, y_star)?;
    if witness.row_cols.len() != ac.dual.row_circuit.col_scopes.len()
        || witness.cell_cols.len() != ac.dual.cell_circuit.col_scopes.len()
    {
        return Err(IopError::DimensionMismatch(
            "verify_argmax_against_witnesses column count mismatch".into(),
        ));
    }
    for (i, (mle, &sc)) in witness
        .row_cols
        .iter()
        .zip(ac.dual.row_circuit.col_scopes.iter())
        .enumerate()
    {
        if mle.num_vars() != ac.dual.row_circuit.expected_vars(sc) {
            return Err(IopError::DimensionMismatch(format!(
                "argmax row_col[{i}] num_vars mismatch"
            )));
        }
    }
    for (i, (mle, &sc)) in witness
        .cell_cols
        .iter()
        .zip(ac.dual.cell_circuit.col_scopes.iter())
        .enumerate()
    {
        if mle.num_vars() != ac.dual.cell_circuit.expected_vars(sc) {
            return Err(IopError::DimensionMismatch(format!(
                "argmax cell_col[{i}] num_vars mismatch"
            )));
        }
    }
    let commitments = DualDomainCommitments {
        row_cols: witness.row_cols.iter().map(MleFp::digest).collect(),
        col_cols: None,
        cell_cols: witness.cell_cols.iter().map(MleFp::digest).collect(),
    };

    // Clone transcript before running verify_argmax so we also verify dual_proof directly against
    // witness aux commitments without duplicating transcript logic: instead, run step by step!
    absorb_argmax_header(transcript, spec, y_star, &commitments, statement_binding);

    let r_p: Vec<Fp3> = (0..spec.p_vars)
        .map(|_| transcript.squeeze_fp3(b"am_r_p"))
        .collect();
    transcript.absorb_fp3(b"am_claimed_win", proof.claimed_win);

    let total_vars = spec.p_vars + spec.v_vars;
    let ver = verify_sumcheck(
        proof.claimed_win,
        total_vars,
        2,
        &proof.lookup_sumcheck,
        transcript,
    )?;
    let r_v_sc = &ver.challenges[..spec.v_vars];
    let r_t_sc = &ver.challenges[spec.v_vars..];
    let sel_eval = eval_winner_selector(&r_p, r_t_sc, r_v_sc, spec.row_offset, y_star)?;
    if sel_eval * proof.eval_logits_bits != ver.final_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    transcript.absorb_fp3(b"am_eval_logits", proof.eval_logits_bits);

    // Discharge lookup openings directly against bound witness MLEs.
    if witness.row_cols[ac.win.wire.bits.0].eval(&r_p)? != proof.claimed_win {
        return Err(IopError::FinalEvalMismatch);
    }
    if witness.cell_cols[ac.logits.wire.bits.0].eval(&ver.challenges)? != proof.eval_logits_bits {
        return Err(IopError::FinalEvalMismatch);
    }

    let dual_claims = verify_dual_domain_against_witnesses(
        &ac.dual,
        &proof.dual_proof,
        DualDomainWitnessRef {
            row_cols: &witness.row_cols,
            col_cols: None,
            cell_cols: &witness.cell_cols,
            aux: &witness.aux,
        },
        b"am-dual",
        transcript,
    )?;

    Ok(ArgmaxOracleClaims {
        r_p,
        claimed_win: proof.claimed_win,
        r_lookup_full: ver.challenges,
        eval_logits_bits: proof.eval_logits_bits,
        dual_claims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::{
        ZeroCheckCommitments, forge_zerocheck_propagating_lie, verify_zerocheck_against_witnesses,
    };
    use crate::sumcheck::Blake3Transcript;

    #[test]
    fn strict_lowest_argmax_verifies_ties_negatives_and_shifted_window() {
        // Shifted window crossing the MSB boundary: row_offset = 3, real_rows = 4 inside p_vars = 3 (8 rows),
        // vocab_size = 11 inside v_vars = 4 (16 cols).
        // Row 3 (reply[0]): ties at v=2 and v=7 (both +2.0 = 0x4000) -> lowest index winner MUST be 2!
        // Row 4 (reply[1]): ALL NEGATIVE logits (-10.0..-1.0), winner -1.0 (0xBF80) at v=10 (last vocab slot,
        //   while padded v=11..16 are +0.0 = 0x0000 which would beat -1.0 if not excluded!).
        // Row 5 (reply[2]): winner +0.0 (0x0000) at v=0 against negative competitors.
        // Row 6 (reply[3]): all equal -2.0 (0xC000) -> lowest index winner MUST be 0!
        let spec = ArgmaxSpec {
            row_offset: 3,
            real_rows: 4,
            p_vars: 3,
            vocab_size: 11,
            v_vars: 4,
        };
        let mut logits = vec![0xC120u16; 4 * 11]; // -10.0
        // Row 0 (t=3): tie at v=2 and v=7 = +2.0
        logits[2] = 0x4000;
        logits[7] = 0x4000;
        logits[1] = 0x3F80;
        // Row 1 (t=4): all negative, best is -1.0 at v=10
        logits[11 + 10] = 0xBF80;
        // Row 2 (t=5): +0.0 at v=0 beats -10.0
        logits[22] = 0x0000;
        // Row 3 (t=6): all equal -2.0
        for v in 0..11 {
            logits[33 + v] = 0xC000;
        }
        let y_star: Vec<u32> = (0..4)
            .map(|i| eval_strict_lowest_argmax(&logits[i * 11..(i + 1) * 11]).unwrap())
            .collect();
        assert_eq!(y_star, vec![2, 10, 0, 0]);

        let mut pt = Blake3Transcript::new(b"am-honest");
        let (proof, wit) = prove_argmax(&spec, &logits, &y_star, b"am-e15", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"am-honest");
        let _ = verify_argmax_against_witnesses(&spec, &y_star, &proof, &wit, b"am-e15", &mut vt)
            .unwrap();
        // Also verify abstract verify_argmax matches exact transcript state!
        let coms = DualDomainCommitments {
            row_cols: wit.row_cols.iter().map(MleFp::digest).collect(),
            col_cols: None,
            cell_cols: wit.cell_cols.iter().map(MleFp::digest).collect(),
        };
        let mut vt_abs = Blake3Transcript::new(b"am-honest");
        let _ = verify_argmax(&spec, &y_star, &proof, &coms, b"am-e15", &mut vt_abs).unwrap();
        assert_eq!(vt.squeeze_fp3(b"end"), vt_abs.squeeze_fp3(b"end"));

        // Cheat 1: higher-index tie! Claim y_star[0] = 7 (same logit +2.0 as v=2!) -> MUST reject!
        let mut y_tie_hi = y_star.clone();
        y_tie_hi[0] = 7;
        let mut pt_tie = Blake3Transcript::new(b"am-tie");
        assert!(prove_argmax(&spec, &logits, &y_tie_hi, b"am-e15", &mut pt_tie).is_err());
        // Verifier-level check: build circuit for y_tie_hi and forge propagating-lie ZeroCheck on cell_circuit!
        let ac_tie = build_argmax_circuit(&spec, &y_tie_hi).unwrap();
        let zc_tie = ac_tie.dual.cell_circuit.zerocheck_spec();
        let com_tie = ZeroCheckCommitments::from_witnesses(&wit.cell_cols, &[]);
        let mut fpt = Blake3Transcript::new(b"am-tie-forge");
        let fzc = forge_zerocheck_propagating_lie(&zc_tie, &wit.cell_cols, &[], &com_tie, b"tie", &mut fpt);
        let mut fvt = Blake3Transcript::new(b"am-tie-forge");
        assert_eq!(
            verify_zerocheck_against_witnesses(&zc_tie, &fzc, &wit.cell_cols, &[], b"tie", &mut fvt),
            Err(IopError::FinalEvalMismatch)
        );

        // Cheat 2: `cheat_wrong_reply0_honest_suffix` (tamper ONLY reply[0] at row_offset=3, before MSB flip 3->4)!
        let mut y_bad0 = y_star.clone();
        y_bad0[0] = 1; // +1.0 < +2.0, while reply[1..4] are honest!
        let mut pt_bad0 = Blake3Transcript::new(b"am-bad0");
        assert!(prove_argmax(&spec, &logits, &y_bad0, b"am-e15", &mut pt_bad0).is_err());
        // Replaying honest proof against y_bad0 fails verifier!
        let mut vt_bad0 = Blake3Transcript::new(b"am-honest");
        assert!(
            verify_argmax_against_witnesses(&spec, &y_bad0, &proof, &wit, b"am-e15", &mut vt_bad0)
                .is_err()
        );

        // Cheat 3: `cheat_reply511_padded_vocab` (claim padded vocab index >= vocab_size on all-negative logits)!
        let mut y_pad = y_star.clone();
        y_pad[1] = 13; // 13 >= vocab_size (11), padded +0.0 > all negative logits!
        let mut vt_pad = Blake3Transcript::new(b"am-honest");
        assert_eq!(
            verify_argmax_against_witnesses(&spec, &y_pad, &proof, &wit, b"am-e15", &mut vt_pad),
            Err(IopError::OutOfRangeToken {
                pos: 1,
                token: 13,
                vocab_size: 11
            })
        );

        // Cheat 4: swap win_bits to true max (+2.0) while claiming y_star[0] = 1 (+1.0) -> lookup sumcheck fails!
        // Build a valid dual_proof for y_bad0? Even simpler: mutate proof.claimed_win or win_bits directly and verify!
        let mut bad_wit = wit.clone();
        let ac = build_argmax_circuit(&spec, &y_star).unwrap();
        let mut win_ev = bad_wit.row_cols[ac.win.wire.bits.0].evals().to_vec();
        win_ev[3] = Fp::from_u64_reduce(0x4080); // lie about win_bits[3] = 4.0 instead of 2.0!
        bad_wit.row_cols[ac.win.wire.bits.0] = MleFp::new(win_ev).unwrap();
        let mut vt_sw = Blake3Transcript::new(b"am-honest");
        assert!(
            verify_argmax_against_witnesses(&spec, &y_star, &proof, &bad_wit, b"am-e15", &mut vt_sw)
                .is_err()
        );

        // Cheat 5: non-canonical `-0.0` (0x8000) logit at v=0 trying to tie `+0.0` at v=0!
        let mut logits_neg0 = logits.clone();
        logits_neg0[22] = 0x8000;
        let mut pt_n0 = Blake3Transcript::new(b"am-neg0");
        assert!(prove_argmax(&spec, &logits_neg0, &y_star, b"am-e15", &mut pt_n0).is_err());
    }

    #[test]
    fn argmax_gpt2_crossing_t511_boundary_window() {
        // Explicitly test the exact GPT-2 t = 511 -> 512 MSB flip boundary (`row_offset = 511`,
        // `p_vars = 10` = 1024 time slots, 4 reply rows `t = 511..=514`, small vocab 19 inside 32).
        let spec = ArgmaxSpec {
            row_offset: 511,
            real_rows: 4,
            p_vars: 10,
            vocab_size: 19,
            v_vars: 5,
        };
        let mut logits = vec![0xC080u16; 4 * 19]; // -4.0
        logits[5] = 0x4120;         // t=511 (reply[0]): +10.0 at v=5
        logits[19 + 18] = 0xBF00;   // t=512 (reply[1]): all negative, best -0.5 at v=18
        logits[38] = 0x3F80;        // t=513 (reply[2]): tie +1.0 at v=0 and v=12 -> winner 0
        logits[38 + 12] = 0x3F80;
        logits[57 + 9] = 0x4040;    // t=514 (reply[3]): +3.0 at v=9
        let y_star = vec![5u32, 18, 0, 9];

        let mut pt = Blake3Transcript::new(b"am-t511");
        let (proof, wit) = prove_argmax(&spec, &logits, &y_star, b"gpt2-e15", &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"am-t511");
        let _ = verify_argmax_against_witnesses(&spec, &y_star, &proof, &wit, b"gpt2-e15", &mut vt)
            .unwrap();

        // cheat_wrong_reply0_honest_suffix at exact t = 511!
        let y_bad0 = vec![6u32, 18, 0, 9];
        let mut pt_bad = Blake3Transcript::new(b"am-t511-bad0");
        assert!(prove_argmax(&spec, &logits, &y_bad0, b"gpt2-e15", &mut pt_bad).is_err());

        // cheat_reply511_padded_vocab at last reply slot!
        let y_pad = vec![5u32, 18, 0, 25];
        let mut vt_pad = Blake3Transcript::new(b"am-t511");
        assert_eq!(
            verify_argmax_against_witnesses(&spec, &y_pad, &proof, &wit, b"gpt2-e15", &mut vt_pad),
            Err(IopError::OutOfRangeToken {
                pos: 3,
                token: 25,
                vocab_size: 19
            })
        );
    }

    #[test]
    fn argmax_full_512_reply_window_511_to_1022() {
        // Exercises the COMPLETE 512-row GPT-2 E15 prediction window (t = 511..=1022 inside
        // p_vars = 10 = 1024 slots, with t = 510 and t = 1023 strictly inactive), including
        // reply[511] at exact row t = 1022 adjacent to padded slot 1023!
        let spec = ArgmaxSpec {
            row_offset: 511,
            real_rows: 512,
            p_vars: 10,
            vocab_size: 11,
            v_vars: 4,
        };
        let mut logits = vec![0xC120u16; 512 * 11]; // -10.0 everywhere
        let mut y_star = vec![0u32; 512];
        for r in 0..512usize {
            let win = (r * 7 + 3) % 11;
            logits[r * 11 + win] = 0x3F80; // +1.0
            y_star[r] = win as u32;
        }
        // Row 0 (t = 511): tie +2.0 at v=2 and v=9 -> lowest-index winner 2!
        logits[2] = 0x4000;
        logits[9] = 0x4000;
        y_star[0] = 2;
        // Row 511 (t = 1022, exact final reply adjacent to inactive t = 1023): ALL negative logits,
        // tie -0.5 (0xBF00) at v=4 and v=10 -> lowest-index winner 4!
        for v in 0..11 {
            logits[511 * 11 + v] = 0xC120;
        }
        logits[511 * 11 + 4] = 0xBF00;
        logits[511 * 11 + 10] = 0xBF00;
        y_star[511] = 4;

        let mut pt = Blake3Transcript::new(b"am-full-512");
        let (proof, wit) = prove_argmax(&spec, &logits, &y_star, b"e15-512", &mut pt).unwrap();
        let ac = build_argmax_circuit(&spec, &y_star).unwrap();
        // Inactive boundary rows 510 and 1023 are zeroed in win.bits and logits.bits!
        for inactive_row in [0usize, 510, 1023] {
            assert_eq!(wit.row_cols[ac.win.wire.bits.0].evals()[inactive_row], Fp::ZERO);
            for v in 0..16usize {
                assert_eq!(
                    wit.cell_cols[ac.logits.wire.bits.0].evals()[(inactive_row << spec.v_vars) | v],
                    Fp::ZERO
                );
            }
        }
        // Final active row t = 1022 carries winning logit 0xBF00 (-0.5)!
        assert_eq!(
            wit.row_cols[ac.win.wire.bits.0].evals()[1022],
            Fp::from_u64_reduce(0xBF00)
        );
        let mut vt = Blake3Transcript::new(b"am-full-512");
        let _ = verify_argmax_against_witnesses(&spec, &y_star, &proof, &wit, b"e15-512", &mut vt)
            .unwrap();

        // Cheat A on final reply[511] (t = 1022): claim higher-index tie v = 10 instead of 4!
        let mut y_tie1022 = y_star.clone();
        y_tie1022[511] = 10;
        let mut pt_t1022 = Blake3Transcript::new(b"am-tie-1022");
        assert!(prove_argmax(&spec, &logits, &y_tie1022, b"e15-512", &mut pt_t1022).is_err());

        // Cheat B on final reply[511] (t = 1022): claim padded vocab v = 13 >= 11 on all-negative row!
        let mut y_pad1022 = y_star.clone();
        y_pad1022[511] = 13;
        let mut vt_p1022 = Blake3Transcript::new(b"am-full-512");
        assert_eq!(
            verify_argmax_against_witnesses(&spec, &y_pad1022, &proof, &wit, b"e15-512", &mut vt_p1022),
            Err(IopError::OutOfRangeToken {
                pos: 511,
                token: 13,
                vocab_size: 11
            })
        );

        // Full-vocab GPT-2 E15 spec boundary check at reply[511]: accept 50_256, reject 50_300!
        let gpt2_spec = ArgmaxSpec {
            row_offset: 511,
            real_rows: 512,
            p_vars: 10,
            vocab_size: 50_257,
            v_vars: 16,
        };
        let mut y_gpt2_ok = vec![0u32; 512];
        y_gpt2_ok[511] = 50_256;
        assert!(gpt2_spec.validate(&y_gpt2_ok).is_ok());
        let mut y_gpt2_bad = y_gpt2_ok;
        y_gpt2_bad[511] = 50_300;
        assert_eq!(
            gpt2_spec.validate(&y_gpt2_bad),
            Err(IopError::OutOfRangeToken {
                pos: 511,
                token: 50_300,
                vocab_size: 50_257
            })
        );
    }
}
