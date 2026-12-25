//! Goldilocks finite field, multilinear extensions, sumcheck, Thaler MatMul, sparse `wte` lookup,
//! `ZeroCheck`, `LogUp`, canonical `BF16` / `round_rne`, nonlinearities, `LayerNorm`, causal
//! `Softmax`, `V_q20`, and strict lowest-index `argmax`.

pub mod argmax;
pub mod bits;
pub mod field;
pub mod matmul;
pub mod mle;
pub mod nonlin;
pub mod sumcheck;

/// Goldilocks prime modulus: `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// Maximum signed magnitude embeddable strictly inside `(-p/2, p/2)`.
pub const GOLDILOCKS_HALF: u64 = GOLDILOCKS_MODULUS / 2;

pub use argmax::{
    ArgmaxCircuit, ArgmaxOracleClaims, ArgmaxProof, ArgmaxSpec, ArgmaxWitness,
    build_argmax_circuit, eval_strict_lowest_argmax, prove_argmax, verify_argmax,
    verify_argmax_against_witnesses,
};
pub use bits::{
    AlignElemWire, Bf16AddCircuit, Bf16AddWire, Bf16BinOpSpec, Bf16DecompWire, Bf16MulCircuit,
    Bf16MulWire, Bf16Wire, CircuitAuxWitness, CircuitOracleClaims, CircuitProof, CircuitSpec,
    ColId, ColScope, CrossDomainWire, DualDomainAuxWitness, DualDomainCommitments,
    DualDomainOracleClaims, DualDomainProof, DualDomainSpec, DualDomainWitnessRef, LeBoundWire,
    LogUpHelperCommitments, LogUpOracleClaims, LogUpPreCommitments, LogUpProof, LogUpSpec,
    LogUpTable, LogUpWitness, LookupQuery, MAX_ROUND_RNE_BOUND, Monomial, PolyExpr, PubColSpec,
    PubId, RoundRneCircuit, RoundRneSpec, RoundRneWire, RowAlignmentCircuit, RowAlignmentSpec,
    RowAlignmentWire, RowAlignmentWitness, RowSumIdentity, TableId, UBitsWire, VarRef,
    WitnessBuilder, ZeroCheckCommitments, ZeroCheckOracleClaims, ZeroCheckProof, ZeroCheckSpec,
    add_align_elem, add_bf16_add, add_bf16_canonical, add_bf16_mul, add_le_bound_check,
    add_ord_key_from_wire, add_round_rne, add_row_alignment_to_dual, add_u_bits_check,
    align_delta_table, argmax_below_eval, bf16_add_bits, bf16_align_to_mu, bf16_is_canonical,
    bf16_mul_bits, bf16_neg_bits, bf16_ord_key, bf16_round_rne_i128, bf16_sub_bits,
    build_bf16_add_circuit, build_bf16_add_circuit_with_input_masking,
    build_bf16_canonical_circuit, build_bf16_mul_circuit,
    build_round_rne_circuit, build_row_alignment_circuit, byte_table, causal_indicator_eval,
    check_circuit_witness_locally, combine_fp3_limb_evals, compute_logup_multiplicities,
    fill_align_elem, fill_bf16_add,
    fill_bf16_canonical, fill_bf16_mul, fill_le_bound, fill_round_rne, fill_row_alignment,
    fill_row_alignment_full,
    fill_u_bits, join_limbs_to_mle_fp3, msb_table, prefix_lt_eval, prove_bf16_add, prove_bf16_mul,
    prove_circuit, prove_dual_domain, prove_logup, prove_round_rne, prove_row_alignment,
    prove_zerocheck, range_indicator_eval, split_mle_fp3_to_limbs,
    verify_bf16_add_against_witnesses, verify_bf16_mul_against_witnesses, verify_circuit,
    verify_circuit_against_witnesses, verify_dual_domain, verify_dual_domain_against_witnesses,
    verify_logup, verify_logup_against_oracles, verify_round_rne_against_witnesses,
    verify_row_alignment_against_witnesses, verify_zerocheck, verify_zerocheck_against_witnesses,
};
pub use field::{FieldError, Fp, Fp3};
pub use matmul::{
    BatchedMatMulCommitments, BatchedMatMulOracleClaims, BatchedMatMulProof, GPT2_ACTIVE_SEQ_LEN,
    GPT2_PROMPT_LEN, GPT2_REPLY_LEN, GPT2_VOCAB_SIZE, MatMulCommitments, MatMulOracleClaims,
    MatMulProof, MatMulSpec, SparseLookupCommitments, SparseLookupOracleClaims,
    SparseLookupOracles, SparseLookupProof, SparseLookupSpec, SubcubeRef, build_wte_lookup_outputs,
    matmul_fp, prove_batched_matmul, prove_matmul, prove_sparse_wte_lookup,
    validate_gpt2_public_io, validate_public_io, verify_batched_matmul,
    verify_batched_matmul_against_matrices, verify_matmul, verify_matmul_against_matrices,
    verify_sparse_wte_lookup, verify_sparse_wte_lookup_against_oracles,
};
pub use mle::{IopError, MAX_MLE_VARS, MatrixFp, MleFp, MleFp3, eq_eval, eq_eval_point_index, eq_table};
pub use nonlin::{
    BF16_LN_EPS_BITS, BF16_ONE_BITS, CausalSoftmaxCircuit, CausalSoftmaxSpec, CausalSoftmaxWitness,
    EXP_NEG_COEFFS, ExpNonposCircuit, ExpNonposWire, GELU_G_COEFFS, GeluNewCircuit, GeluNewWire,
    LN2_Q24, LayerNormCircuit, LayerNormSpec, LayerNormWitness, PV_V_MAX_EXP, Q_EXP, Q_GELU,
    Q_MANT, RECIP_COEFFS, RSQRT_EVEN_COEFFS, RSQRT_ODD_COEFFS, RecipCircuit, RecipWire,
    RsqrtCircuit, RsqrtWire, UnaryOpSpec, Vq20Circuit, Vq20Wire, add_exp_nonpos, add_gelu_new,
    add_recip, add_rsqrt, add_v_q20, build_causal_softmax_circuit, build_exp_nonpos_circuit,
    build_gelu_new_circuit, build_layernorm_circuit, build_recip_circuit, build_rsqrt_circuit,
    build_v_q20_circuit, eval_exp_nonpos_bf16_bits, eval_gelu_new_bf16_bits,
    eval_layernorm_row_bits, eval_recip_bf16_bits, eval_rsqrt_bf16_bits, eval_v_q20,
    exp_coeff_table, exp_exp_table, exp_frac_table, fill_exp_nonpos, fill_gelu_new, fill_recip,
    fill_rsqrt, fill_v_q20, gelu_coeff_table, gelu_exp_table, prove_causal_softmax,
    prove_exp_nonpos, prove_gelu_new, prove_layernorm, prove_layernorm_with_shared_input,
    prove_recip, prove_rsqrt, prove_v_q20,
    recip_coeff_table, rsqrt_coeff_table, rsqrt_exp_table, v_q20_exp_table,
    verify_causal_softmax_against_witnesses, verify_exp_nonpos_against_witnesses,
    verify_gelu_new_against_witnesses, verify_layernorm_against_witnesses,
    verify_recip_against_witnesses, verify_rsqrt_against_witnesses, verify_v_q20_against_witnesses,
};
pub use sumcheck::{
    Blake3Transcript, GeneralSumcheckOutput, MAX_SUMCHECK_DEGREE, ProductSumcheckOutput,
    SumcheckProof, SumcheckVerification, Transcript, UnivariatePoly, prove_sumcheck_general,
    prove_sumcheck_product, verify_sumcheck,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfp24_matmul_layernorm_and_softmax_never_overflow_goldilocks() {
        // MatMul: K_max = 3072 (mlp.c_proj), |m|, |w| <= 2^24 - 1
        let max_elem: u128 = (1u128 << 24) - 1;
        let max_matmul_acc: u128 = 3072u128 * max_elem * max_elem;
        assert!(max_matmul_acc < u128::from(GOLDILOCKS_HALF));
        assert!(max_matmul_acc * 10 < u128::from(GOLDILOCKS_HALF));

        // LayerNorm: d = 768, |z| <= 2^25 - 2
        let max_centered: u128 = (1u128 << 25) - 2;
        let max_ln_var_sum: u128 = 768u128 * max_centered * max_centered;
        assert!(max_ln_var_sum < u128::from(GOLDILOCKS_HALF));
        assert!(max_ln_var_sum * 10 < u128::from(GOLDILOCKS_HALF));

        // Softmax denominator: T = 1024, aligned exp <= 2^23
        let max_softmax_denom: u128 = 1024u128 * (1u128 << 23);
        assert!(max_softmax_denom < u128::from(GOLDILOCKS_HALF));
    }
}
