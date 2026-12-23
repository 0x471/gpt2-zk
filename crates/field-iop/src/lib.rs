//! Goldilocks finite field, multilinear sumcheck, bit-level traces, and `p3-whir` PCS.

/// Goldilocks prime modulus: `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

/// Maximum signed magnitude embeddable strictly inside `(-p/2, p/2)`.
pub const GOLDILOCKS_HALF: u64 = GOLDILOCKS_MODULUS / 2;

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
