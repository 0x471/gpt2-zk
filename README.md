# gpt2-zk

I'm building a zero-knowledge prover and standalone CPU verifier for GPT-2 (124M) in Rust and CUDA.

The goal is simple: commit to the weights of `openai-community/gpt2` once, generate a 512-token greedy reply from a 512-token prompt (1,024 tokens total, ignoring EOS), and produce one non-interactive proof that every reply token came from the committed model's exact argmax. Anyone should be able to verify that proof on a normal CPU without having the model weights on disk.

## Why I built it this way

Running GPT-2 inside a general RISC-V or MIPS zkVM blows up fast because you end up committing ~116B individual MACs. Instead, I'm running fast KV-cached greedy decoding with the exact proved arithmetic first, and then proving a single 1,023-position teacher-forced causal pass (inside a 1,024-slot hypercube with `t = 1023` zero-padded) so the 124.4M weights only get opened once per reply.

For the arithmetic, plain 16-bit fixed-point runs into GPT-2's late-layer outliers (some channels spike to ~3,000), and full multi-slice Ozaki wastes 10-21x proving work that only makes sense on 8-bit Tensor Cores. Since everything runs in Goldilocks (`p = 2^64 - 2^32 + 1`), a single 24-bit row/column-aligned slice (`BFP24`) fits natively with zero overflow (`3072 * (2^24)^2 < 2^60`, well under `p / 2`). Activations between ops stay in canonical `BF16`, and weight column exponents (`nu_j`) will stay private inside the weight commitment (M4-M6) so nothing fitted to the weights gets published.

On the crypto side, the target protocol stays down to 2 primitives:
1) Multilinear sumcheck over cubic Goldilocks (`F_{p^3}`, around `2^192`), covering Thaler MatMul sumchecks, a 16-round sparse `wte` lookup that reuses the tied `lm_head` matrix, and bit-packed `0/1` traces with `ZeroCheck`, `LogUp`, and degree-3 piecewise polynomials for `gelu_new`, `exp`, `rsqrt`, `recip`, `LayerNorm`, causal `Softmax`, `V_q20`, and lowest-index `argmax` (bare IOPs implemented in M2-M3; ZK sumcheck masking planned for M6).
2) `p3-whir` (`HidingWhirPcs` with `BLAKE3` Merkle trees) for transparent polynomial commitments with no trusted setup and fast CPU verification (planned for M4-M6; not implemented yet).

## Repo layout

- `docs/spec.md` has the exact `BFP24` / `BF16` arithmetic rules, Goldilocks overflow bounds, GPT-2 tensor quirks, and the binding edge registry (`E00`-`E17`).
- `docs/statement.md` lays out what the verifier will guarantee once M5-M6 land, what is still unimplemented, and what stays visible.
- `docs/experiments.md` tracks post-baseline research experiments (Hadamard outlier rotation, microscaling BFP, 31-bit CRT Ozaki-II, and sampled hardware-aligned emulation) scheduled after M5-M7.
- `crates/gpt2-model` holds the bit-exact `BFP24 + BF16` GPT-2 model, `safetensors` loader, and witness extractor (M1, implemented).
- `crates/field-iop` holds Goldilocks / `Fp3`, sumcheck, Thaler MatMul, sparse `wte` lookup, `ZeroCheck`, `LogUp`, and M3 bit/nonlinearity/argmax IOPs (M2-M3 implemented; `p3-whir` and ZK sumcheck masking are M4/M6 targets).
- `crates/prover-cli` currently runs `generate`, `teacher-forced`, `m2-oracle-dump`, `m2-gpt2-check`, `m3-oracle-dump`, and `m3-gpt2-check` (M1-M3). `commit`, `prove`, `perturb`, and `score` are planned M4-M6 subcommands and are not implemented yet.
- `crates/verifier-cli` is currently a non-accepting stub that always exits `2` until M5 wires up real proof verification. Its `Cargo.toml` omits `gpt2-model` and any GPU crate to keep verifier dependencies decoupled from model-loading code (runtime weight-free behavior will be verified once M5 implements `verify`).
- `scripts/cross_review.py` runs blind adversarial reviews at each milestone gate using Claude Code (trying to forge proofs) and OpenAI Codex (auditing bounds and spec math).

## Current status and plan

- M0 (done): workspace scaffold, locked arithmetic spec, overflow tests, and cross-review harness (`gate0`).
- M1 (done): pure-Rust `safetensors` loader, bit-exact `BFP24 + BF16` GPT-2 engine with pure-integer piecewise polynomials, 512+512 bit-exact KV-cache vs teacher-forced verification, PyTorch FP32/BF16 oracle check (97.92% teacher-forced top-1 agreement, matching stock `torch.bfloat16`), and `gate1` audit fixes.
- M2 (done): Goldilocks `Fp` and cubic trinomial `Fp3` (`X^3 - X - 1`), LSB-first MLEs, `BLAKE3` Fiat-Shamir transcript with unbiased rejection sampling, general sumcheck, Thaler MatMul (standard + transposed), 12-head batched MatMul, 16-round sparse `wte` lookup reusing tied `W_emb`, pure-Python oracle parity, and full-scale GPT-2 layer checks (`gate2`).
- M3 (done): multilinear `ZeroCheck` (`max_degree <= 4`), batched Habock `LogUp` public-table lookups, zero-round `(1/2,...,1/2)` sum equality and `RowSumCheck`, canonical `BF16` + `ord_key`, normative bidirectional `round_rne`, `bf16_add`/`bf16_mul`, `BFP24` row alignment and `LayerNorm` with shifted `row_offset` (`E14` `[511, 1023)` window), all 4 pure-integer Chebyshev curves (`rsqrt`, `recip`, `exp_nonpos`, `gelu_new`, exhaustively checked across all `162,562` domain inputs), causal `Softmax` + `P_q16`, `V_q20`, strict lowest-index `argmax` with `Prefix_{< Y}~`, canonical spec-digest Fiat-Shamir binding, pure-Python oracle parity + mutation switches, and real GPT-2 layer + full-vocab `V=50257` checks (`gate3`).
- M4 (next): `p3-whir` (`BLAKE3`) commitments and labeled Fiat-Shamir transcript (`gate4`).
- M5: full 12-layer GPT-2 CPU prover + standalone `verifier-cli` + red-team edge tests covering `E00`-`E17` (`gate5`).
- M6: `HidingWhirPcs` + masked sumcheck ZK blinding, simulator test, and `soundness_calc.py` (`gate6`).
- M7: CUDA kernels for BLAKE3 Merkle, NTT, MLE sumcheck, and matmul folding (`gate7`).

## Running checks

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
python3 -O oracles/m2_sumcheck_oracle.py
python3 -O oracles/m3_gadgets_oracle.py
python3 scripts/cross_review.py gate3 --dry-run
```

## License

Apache-2.0. See [LICENSE](LICENSE).
