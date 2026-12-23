# Security Statement (Draft - M1)

Right now this repo is at M1 (`crates/gpt2-model` implements and checks the exact `BFP24 + BF16` GPT-2 arithmetic against stock PyTorch FP32/BF16). None of the prover or verifier crypto is implemented yet, and `verifier-cli` exits non-zero (`2`) until real proof verification lands in M5. Everything marked `[TARGET]` below is what I'm aiming for, and I'll only treat it as real once the code, cheating-prover tests, `scripts/soundness_calc.py`, and gate audits actually pass.

## What `verify` is supposed to prove `[TARGET]`

If `verifier-cli verify` exits 0 (`ACCEPT`) given an external commitment file `vk.bin` (made by `prover-cli commit`, never read out of `proof.bin`), a 512-token prompt, a 512-token claimed reply, and `proof.bin`, then every single token in the reply is the committed `BFP24 + BF16` GPT-2 model's strict lowest-index greedy `argmax` continuation (with `ignore_eos = true`), up to the protocol's stated soundness error.

## Soundness target `[TARGET]`

The proof compiles a multilinear sumcheck IOP and `p3-whir` over Goldilocks (`p = 2^64 - 2^32 + 1`, cubic extension challenges `|F_{p^3}| ~ 2^192`) using `BLAKE3` Fiat-Shamir. I'm targeting provable Johnson / unique-decoding WHIR parameters with every union-bound error term `<= 2^-128` against any classical PPT prover. Once M6 locks the real verifier constants, `scripts/soundness_calc.py` will recompute every term directly from code so docs and binaries can't drift.

## Trust assumptions `[TARGET]`

Soundness rests only on `BLAKE3` in the random-oracle model. There is no trusted setup and no setup secret, and anyone can check a proof on a regular CPU without the model weights or a GPU.

## What stays hidden vs visible `[TARGET]`

Weight and activation hiding will use `p3-whir`'s `HidingWhirPcs` (ePrint 2026/391), masked sumcheck round polynomials, and private weight column exponents `nu_j`.

Things that stay visible:
- Statement I/O: the prompt token IDs, the claimed reply token IDs, and accept/reject.
- Architecture and arithmetic: fixed GPT-2 dimensions (`L=12, d=768, d_ff=3072, H=12, V=50257, T=1024`) and the `BFP24 + BF16` rules.
- Side channels: proving time and fixed proof byte size.
- Weight-fitted public files: none. I'm keeping `nu_j` private inside the weight commitment instead of publishing calibration tables or weight sums in `vk.bin`.

## Formal verification

None for v1. Right now I'm relying on a small ~500-800 LOC verifier, cheating-prover mutation tests on all 16 binding edges, independent Python oracles, and cross-model audits.
