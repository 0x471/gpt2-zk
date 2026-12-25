# gpt2-zk

I'm building a zero-knowledge prover and standalone CPU verifier for GPT-2 (124M) in Rust and CUDA.

The goal is simple: commit to the weights of `openai-community/gpt2` once, generate a 512-token greedy reply from a 512-token prompt (1,024 tokens total, ignoring EOS), and produce one non-interactive proof that every reply token came from the committed model's exact argmax. Anyone should be able to verify that proof on a normal CPU without having the model weights on disk.

## Why I built it this way

Running GPT-2 inside a general RISC-V or MIPS zkVM blows up fast because you end up committing ~116B individual MACs. Instead, I'm running fast KV-cached greedy decoding with the exact proved arithmetic first, and then proving a single 1,024-token teacher-forced causal pass so the 124.4M weights only get opened once per reply.

For the arithmetic, plain 16-bit fixed-point runs into GPT-2's late-layer outliers (some channels spike to ~3,000), and full multi-slice Ozaki wastes 10-21x proving work that only makes sense on 8-bit Tensor Cores. Since everything runs in Goldilocks (`p = 2^64 - 2^32 + 1`), a single 24-bit row/column-aligned slice (`BFP24`) fits natively with zero overflow (`3072 * (2^24)^2 < 2^60`, well under `p / 2`). Activations between ops stay in canonical `BF16`, and weight column exponents (`nu_j`) stay private inside the weight commitment so nothing fitted to the weights gets published.

On the crypto side, I'm keeping the protocol down to 2 primitives:
1) Zero-knowledge multilinear sumcheck over cubic Goldilocks (`F_{p^3}`, around `2^192`), covering Thaler MatMul sumchecks, a 16-round sparse `wte` lookup that reuses the tied `lm_head` matrix, and bit-packed `0/1` traces with degree-3 piecewise polynomials for `gelu_new`, `exp`, `rsqrt`, `recip`, and lowest-index `argmax`.
2) `p3-whir` (`HidingWhirPcs` with `BLAKE3` Merkle trees) for transparent polynomial commitments with no trusted setup and fast CPU verification.

## Repo layout

- `docs/spec.md` has the exact `BFP24` / `BF16` arithmetic rules, Goldilocks overflow bounds, GPT-2 tensor quirks, and the binding edge registry (`E00`-`E17`).
- `docs/statement.md` lays out what the verifier guarantees, what is still unimplemented, and what stays visible.
- `docs/experiments.md` tracks post-baseline research experiments (Hadamard outlier rotation, microscaling BFP, 31-bit CRT Ozaki-II, and sampled hardware-aligned emulation) scheduled after M5-M7.
- `crates/gpt2-model` holds the bit-exact `BFP24 + BF16` GPT-2 model, `safetensors` loader, and witness extractor.
- `crates/field-iop` holds Goldilocks / `Fp3`, masked sumcheck, bit-level traces, and `p3-whir`.
- `crates/prover-cli` runs `commit`, `prove`, `perturb`, and `score`.
- `crates/verifier-cli` is the standalone CPU verifier. Its `Cargo.toml` intentionally doesn't depend on `gpt2-model` or any GPU crate, so weight-free CPU verification is enforced at compile time.
- `scripts/cross_review.py` runs blind adversarial reviews at each milestone gate using Claude Code (trying to forge proofs) and OpenAI Codex (auditing bounds and spec math).

## Current status and plan

- M0 (done): workspace scaffold, locked arithmetic spec, overflow tests, and cross-review harness (`gate0`).
- M1 (done): pure-Rust `safetensors` loader, bit-exact `BFP24 + BF16` GPT-2 engine with pure-integer piecewise polynomials, 512+512 bit-exact KV-cache vs teacher-forced verification, PyTorch FP32/BF16 oracle check (97.92% teacher-forced top-1 agreement, matching stock `torch.bfloat16`), and `gate1` audit fixes.
- M2 (done): Goldilocks `Fp` and cubic trinomial `Fp3` (`X^3 - X - 1`), LSB-first MLEs, `BLAKE3` Fiat-Shamir transcript with unbiased rejection sampling, general sumcheck, Thaler MatMul (standard + transposed), 12-head batched MatMul, 16-round sparse `wte` lookup reusing tied `W_emb`, pure-Python oracle parity, and full-scale GPT-2 layer checks (`gate2`).
- M3 (next): bit-packed traces, degree-3 piecewise polynomials, LayerNorm, and tie-broken `argmax` (`gate3`).
- M4: `p3-whir` (`BLAKE3`) commitments and labeled Fiat-Shamir transcript (`gate4`).
- M5: full 12-layer GPT-2 CPU prover + standalone `verifier-cli` + red-team edge tests covering `E00`-`E17` (`gate5`).
- M6: `HidingWhirPcs` + masked sumcheck ZK blinding, simulator test, and `soundness_calc.py` (`gate6`).
- M7: CUDA kernels for BLAKE3 Merkle, NTT, MLE sumcheck, and matmul folding (`gate7`).

## Running checks

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
python3 oracles/m2_sumcheck_oracle.py
python3 scripts/cross_review.py gate2 --dry-run
```

## License

Apache-2.0. See [LICENSE](LICENSE).
