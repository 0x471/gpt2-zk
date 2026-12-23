//! Bit-exact `BFP24 + BF16` GPT-2 inference, safetensors loading, and witness extraction.

pub mod bf16;
pub mod bfp24;
pub mod model;
pub mod poly;
pub mod safetensors;

pub use bf16::{Bf16, NumericError, bf16_add, bf16_mul, bf16_sub};
pub use bfp24::{AlignedMatrix, align_bf16_row, align_fp32_col, bfp24_dot, bfp24_matmul};
pub use model::{
    BlockWeights, BlockWitness, ForwardOutput, Gpt2Config, Gpt2Model, Gpt2Weights,
    LayerNormWeights, ModelError, argmax_bf16, layernorm_row,
};
pub use safetensors::{SafetensorsError, SafetensorsFile, TensorInfo};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_small_dimensions_match_spec() {
        let cfg = Gpt2Config::gpt2_small();
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.attn_scale_shift().unwrap(), 3);
        assert_eq!(cfg.d_model * 4, cfg.d_ff);
        assert_eq!(cfg.max_ctx, 1024);
    }
}
