# Security Statement (Draft - M3)

Right now this repo is at M3: `crates/gpt2-model` implements and checks the exact `BFP24 + BF16` GPT-2 arithmetic against stock PyTorch FP32/BF16, and `crates/field-iop` implements both the M2 linear multilinear IOP layer (Goldilocks `Fp`, cubic `Fp3`, LSB-first MLEs, `BLAKE3` Fiat-Shamir transcript, general sumcheck, Thaler MatMul, batched multi-head MatMul, and 16-round sparse `wte` lookup) and the M3 nonlinear/bit-level IOP layer (`ZeroCheck`, `LogUp`, `RowSumCheck`, canonical `BF16` + `ord_key`, normative `round_rne`, `bf16_add`/`bf16_mul`, `BFP24` row alignment, `rsqrt`/`recip`/`exp_nonpos`/`gelu_new`, `LayerNorm`, causal `Softmax` + `P_q16`, `V_q20`, and strict lowest-index `argmax`). None of the M4 `p3-whir` polynomial commitments, M5 full-model prover/verifier wiring, or M6 ZK hiding are implemented yet, and `verifier-cli` exits non-zero (`2`) until real proof verification lands in M5. Everything marked `[TARGET]` below is what I'm aiming for, and I'll only treat it as real once the code, cheating-prover tests, `scripts/soundness_calc.py`, and gate audits actually pass.

## What `verify` is supposed to prove `[TARGET]`

If `verifier-cli verify` exits 0 (`ACCEPT`) given an external commitment file `vk.bin` (made by `prover-cli commit`, never read out of `proof.bin`), a 512-token prompt, a 512-token claimed reply, and `proof.bin`, then every single token in the reply is the exact strict lowest-index greedy `argmax` continuation (with `ignore_eos = true`) of **the `BFP24 + BF16` GPT-2-shaped model committed in `vk.bin`**, up to the protocol's stated soundness error.

Two distinct commitment modes exist and are never conflated:
- **Private-weights mode (ZK default):** `vk.bin` is a hiding commitment (`HidingWhirPcs`) plus a one-time commit well-formedness proof enforcing `|w| <= 2^24 - 1`, `nu <= 254`, `nu == 0 => col == 0`, canonical `BF16` scalars, and zero padding. `verify` proves faithful execution of the committed model (not identity with public `openai-community/gpt2`).
- **Public-checkpoint mode (auditable GPT-2 124M reproducibility):** offline `prover-cli commit --mode public` checks `model.safetensors` against the pinned checkpoint SHA-256 (`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`) and builds a deterministic canonical unblinded `vk.bin`; weight-free `verifier-cli` authenticates `vk.bin`'s bytes against the separately pinned `vk_public_sha256` reference digest (weights are public, so no weight-hiding claim applies).

## Soundness target `[TARGET]`

The proof compiles a multilinear sumcheck IOP and `p3-whir` over Goldilocks (`p = 2^64 - 2^32 + 1`, cubic extension challenges `|F_{p^3}| ~ 2^192`) using `BLAKE3` Fiat-Shamir. Because Fiat-Shamir allows a prover making `T` hash queries to restart any round (including re-sampling ZK masks), soundness is accounted by **round-by-round / state-restoration error** rather than an interactive union bound alone: I'm targeting provable Johnson / unique-decoding WHIR parameters (with explicit grinding bits via the WHIR Fiat-Shamir theorem) such that `max_i eps_i_rbr <= 2^-128` (128 bits of non-interactive security counted as `T / eps`). Once M6 locks the real verifier constants, `scripts/soundness_calc.py` will recompute every round-by-round term directly from code so docs and binaries can't drift.

## Trust assumptions `[TARGET]`

Two distinct claims carry separate assumptions:
- **Committed-model execution soundness (both modes):** rests on `BLAKE3` in the random-oracle model, plus well-formedness of the external commitment `vk.bin` (either produced by an auditable `prover-cli commit --mode public` run, or accompanied by the one-time commit well-formedness proof enforcing `|w| <= 2^24 - 1`, `nu <= 254`, `nu == 0 => col == 0`, canonical `BF16` scalars, and zero padding). There is no trusted setup and no setup secret, and anyone can verify a proof on a regular CPU without model weights or a GPU.
- **Public-checkpoint identity (`public` mode only):** linking `vk.bin` back to the pinned `openai-community/gpt2` FP32 file rests additionally on `SHA-256` collision resistance (authenticating both `model.safetensors` bytes and canonical `vk.bin` bytes), correctness of the deterministic FP32-to-`BFP24` conversion in `commit --mode public`, and trusted out-of-band distribution of the published `vk_public_sha256` digest. Note that one-weight perturbation acceptance tests mutate a committed quantized `BFP24` weight entry (`perturb_one_weight`), since an FP32 1-ULP tweak below the column's `BFP24` rounding grid (e.g., `wte[0, 0]` `0xBDE17DB0` vs `0xBDE17DB1` at `delta = 4`) can quantize to the identical committed integer.

## What stays hidden vs visible `[TARGET]`

In private-weights mode, weight and activation hiding (up to a strict inference-proof budget of `N_max` inference proofs PLUS the 1 one-time `vk.bin` well-formedness proof -- `N_max + 1` total proofs under a single `vk.bin`, including repeated identical prompts) will use:
- an extended bounded-use hiding WHIR commitment layer built on `p3-whir 0.8.0` (ePrint 2026/391): stock `HidingWhirPcs` already masks in-WHIR sumchecks, pads OOD answers, and blinds the terminal polynomial via `f_star = g_tilde + gamma * f`, but leaves requested evaluation values unblinded and sizes initial encoding randomness (`q * 2^k`) only for a single opening round. M6 targets adding a masked-evaluation interface, fresh per-proof `vk_poly + rho * g` masking, and enlarged static encoding randomness meeting the proposed sizing condition `M_poly >= N_max * q * 2^k + q_wf * 2^k + D_other_total` (backed by a joint multi-proof simulator and effective randomized rate `(m + t) / height` accounting in `scripts/soundness_calc.py`; rotating `vk.bin` after `N_max` proofs is required, and unbounded single-`vk.bin` reuse requires an outer ZK recursion layer out of scope for v1),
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

- **Implemented right now (M1 + M2 + M3):** `crates/verifier-cli` is still a 17-line stub exiting `2` (zero proof verification, zero weight loading). Implemented checks cover M1's reference `BFP24 + BF16` engine (`cargo test` + `oracles/m1_pytorch_gpt2.py`), M2's bare linear multilinear IOP algebra (`oracles/m2_sumcheck_oracle.py` + `prover-cli m2-gpt2-check`), and M3's bit-level/nonlinearity/argmax IOP gadgets (`crates/field-iop` unit, shifted `E14`/`E15` full 512-row `[511, 1023)` window with direct shared unmasked `X^(12)` / `wpe` inputs, exhaustive `162,562`-input nonlinear circuit witness + `ZeroCheck` + `LogUp` satisfaction, and honest-commitment propagating-lie / mutation-switch forgery tests; `oracles/m3_gadgets_oracle.py` covering all 12 M3 gadgets + independent table/constraint/output-column audits + 16 adversarial/truncation/mutation-switch tests + exhaustive `65,025` canonical `BF16` scalar parity with M1; plus `prover-cli m3-gpt2-check` on real GPT-2 Layer 0 `ln_1`, shifted-window LayerNorm, `gelu_new`, full-padded `E06`->`E07` causal `Softmax` + `P_q16` + `V_q20` over non-power-of-two `T=7` inside `8x8`, and full-vocab `V=50257` `argmax`).
- **End-to-end target `[TARGET - M5/M6]`:** a small ~500-800 LOC standalone CPU verifier, full cheating-prover mutation tests covering all binding edges (`E00`-`E17`, each gated on a passing honest end-to-end verification), `scripts/soundness_calc.py`, and cross-model gate audits.
