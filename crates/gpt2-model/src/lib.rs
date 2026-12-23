//! Bit-exact `BFP24 + BF16` GPT-2 inference, safetensors loading, and witness extraction.

/// Fixed architecture constants for `openai-community/gpt2` (124M).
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
    /// Returns the exact configuration of `openai-community/gpt2`.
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

    /// Head dimension (`d_h = d_model / n_heads = 64`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_small_dimensions_match_spec() {
        let cfg = Gpt2Config::gpt2_small();
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.d_model * 4, cfg.d_ff);
        assert_eq!(cfg.max_ctx, 1024);
    }
}
