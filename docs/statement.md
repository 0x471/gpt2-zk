# Security Statement (Draft - M2)

Right now this repo is at M2: `crates/gpt2-model` implements and checks the exact `BFP24 + BF16` GPT-2 arithmetic against stock PyTorch FP32/BF16, and `crates/field-iop` implements the bare multilinear IOP layer (Goldilocks `Fp`, cubic `Fp3`, LSB-first MLEs, `BLAKE3` Fiat-Shamir transcript, general sumcheck, Thaler MatMul, batched multi-head MatMul, and 16-round sparse `wte` lookup). None of the M3 bit-level constraints, M4 `p3-whir` polynomial commitments, M5 full-model prover/verifier wiring, or M6 ZK hiding are implemented yet, and `verifier-cli` exits non-zero (`2`) until real proof verification lands in M5. Everything marked `[TARGET]` below is what I'm aiming for, and I'll only treat it as real once the code, cheating-prover tests, `scripts/soundness_calc.py`, and gate audits actually pass.

## What `verify` is supposed to prove `[TARGET]`

If `verifier-cli verify` exits 0 (`ACCEPT`) given an external commitment file `vk.bin` (made by `prover-cli commit`, never read out of `proof.bin`), a 512-token prompt, a 512-token claimed reply, and `proof.bin`, then every single token in the reply is the exact strict lowest-index greedy `argmax` continuation (with `ignore_eos = true`) of **the `BFP24 + BF16` GPT-2-shaped model committed in `vk.bin`**, up to the protocol's stated soundness error.

Two distinct commitment modes exist and are never conflated:
- **Private-weights mode (ZK default):** `vk.bin` is a hiding commitment (`HidingWhirPcs`) plus a one-time commit well-formedness proof enforcing `|w| <= 2^24 - 1`, `nu <= 254`, `nu == 0 => col == 0`, canonical `BF16` scalars, and zero padding. `verify` proves faithful execution of the committed model (not identity with public `openai-community/gpt2`).
- **Public-checkpoint mode (auditable GPT-2 124M reproducibility):** offline `prover-cli commit --mode public` checks `model.safetensors` against the pinned checkpoint SHA-256 (`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`) and builds a deterministic canonical unblinded `vk.bin`; weight-free `verifier-cli` authenticates `vk.bin`'s bytes against the separately pinned `vk_public_sha256` reference digest (weights are public, so no weight-hiding claim applies).

## Soundness target `[TARGET]`

The proof compiles a multilinear sumcheck IOP and `p3-whir` over Goldilocks (`p = 2^64 - 2^32 + 1`, cubic extension challenges `|F_{p^3}| ~ 2^192`) using `BLAKE3` Fiat-Shamir. Because Fiat-Shamir allows a prover making `T` hash queries to restart any round (including re-sampling ZK masks), soundness is accounted by **round-by-round / state-restoration error** rather than an interactive union bound alone: I'm targeting provable Johnson / unique-decoding WHIR parameters (with explicit grinding bits via the WHIR Fiat-Shamir theorem) such that `max_i eps_i_rbr <= 2^-128` (128 bits of non-interactive security counted as `T / eps`). Once M6 locks the real verifier constants, `scripts/soundness_calc.py` will recompute every round-by-round term directly from code so docs and binaries can't drift.

## Trust assumptions `[TARGET]`

Soundness rests only on `BLAKE3` in the random-oracle model, plus well-formedness of the external commitment `vk.bin` (either produced by a trusted/auditable `prover-cli commit` on the pinned checkpoint, or accompanied by a one-time commit well-formedness proof enforcing `|w| <= 2^24 - 1`, `nu <= 254`, canonical `BF16` scalars, and zero padding). There is no trusted setup and no setup secret, and anyone can check a proof on a regular CPU without the model weights or a GPU.

## What stays hidden vs visible `[TARGET]`

In private-weights mode, weight and activation hiding (up to a strict per-`vk.bin` proof budget `N_max`, including repeated identical prompts and the one-time `vk.bin` well-formedness proof) will use:
- an extended bounded-use hiding WHIR commitment layer built on `p3-whir` (ePrint 2026/391): since stock `p3-whir 0.8.0` `HidingWhirPcs` sizes commit-time randomness only for a single opening round (`q * 2^k`) and opens folded/final polynomials and evaluations directly, M6 commits a fresh per-proof random masking polynomial `g`, draws `rho` after `g` is committed, and runs all WHIR folding/sumcheck/final-poly rounds on `vk_poly + rho * g` so that ONLY initial-codeword leaf queries consume `vk.bin`'s per-polynomial commit-time mask degrees of freedom `M_poly >= N_max * q * 2^k + q_wf * 2^k + D_other_total` (`D_other_total` is the cumulative total across the well-formedness proof and all `N_max` inference proofs, with adjusted RS rates computed by `scripts/soundness_calc.py`; rotating `vk.bin` after `N_max` proofs is required, and unbounded single-`vk.bin` reuse requires an outer ZK recursion layer out of scope for v1),
- zero-knowledge masked sumcheck round polynomials with fresh per-proof randomness,
- committed/masked final evaluations for ALL secret-dependent MLEs (weights, `nu_j`, activations, exponents, LayerNorm intermediates, selectors, bit columns, and lookup multiplicities - zero plaintext evaluations revealed), and
- private weight column exponents `nu_j`.

Things that stay visible:
- Statement I/O: the prompt token IDs, the claimed reply token IDs, and accept/reject.
- Architecture and arithmetic: fixed GPT-2 dimensions (`L=12, d=768, d_ff=3072, H=12, V=50257, T=1024`) and the `BFP24 + BF16` rules.
- Side channels: proving time, fixed proof byte size, and (in private-weights mode) prover failure on inputs whose activations exceed the finite `BF16` or `e_V <= 141` numerical domain.
- Weight-fitted public files: none. I'm keeping `nu_j` private inside the weight commitment instead of publishing calibration tables or weight sums in `vk.bin`.

## Formal verification and current test status

None for v1.

- **Implemented right now (M1 + M2):** `crates/verifier-cli` is still a 17-line stub exiting `2` (zero proof verification, zero weight loading). Implemented checks cover M1's reference `BFP24 + BF16` engine (`cargo test` + `oracles/m1_pytorch_gpt2.py`) and M2's bare multilinear IOP algebra (`crates/field-iop` unit tests, `oracles/m2_sumcheck_oracle.py` covering small + 16-round `V=50257` fixtures and 9 single-entry + adaptive Cramer 4-cell forgery mutations, plus `prover-cli m2-gpt2-check` on real GPT-2 layer matrices).
- **End-to-end target `[TARGET - M5/M6]`:** a small ~500-800 LOC standalone CPU verifier, full cheating-prover mutation tests covering all binding edges (`E00`-`E17`, each gated on a passing honest end-to-end verification), `scripts/soundness_calc.py`, and cross-model gate audits.
