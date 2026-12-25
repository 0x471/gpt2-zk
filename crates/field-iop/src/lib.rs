//! Goldilocks finite field, multilinear extensions, sumcheck, Thaler MatMul, and sparse `wte` lookup.

pub mod field;
pub mod matmul;
pub mod mle;
pub mod sumcheck;

/// Goldilocks prime modulus: `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// Maximum signed magnitude embeddable strictly inside `(-p/2, p/2)`.
pub const GOLDILOCKS_HALF: u64 = GOLDILOCKS_MODULUS / 2;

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
