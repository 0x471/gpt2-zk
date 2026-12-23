# GPT-2 ZK Protocol Spec (`BFP24` + `BF16` over Goldilocks)

This spec locks down the exact arithmetic, dimensions, Goldilocks overflow bounds, and binding edges for `gpt2-zk`. Right now M1 (`crates/gpt2-model`, the bit-exact `BFP24 + BF16` reference engine and safetensors loader) is implemented: KV-cache decoding and full teacher-forced replay match bit-for-bit on the specified arithmetic, and stock PyTorch FP32/BF16 agreement is measured separately via `oracles/m1_pytorch_gpt2.py`. All cryptographic proving, commitments (`vk.bin`), Fiat-Shamir transcript (`transcript_schedule.txt`), M3 Goldilocks constraint correspondence, `p3-whir`, zero-knowledge hiding, and `verifier-cli` verification remain unimplemented (`[TARGET]`, planned for M2-M6).

## 1. Model and sequence layout

I'm targeting `openai-community/gpt2` at Hugging Face revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` (FP32 `model.safetensors`).

Exact dimensions:
- Layers: `L = 12`
- Residual width: `d = 768`
- MLP inner width: `d_ff = 3072`
- Attention heads: `H = 12`, head dim `d_h = 64`
- Vocab: `V = 50257` (padded to `V_pad = 65536 = 2^16` for power-of-2 hypercubes; indices `>= 50257` are rejected on every public input token `seq[t] < 50257` for `t in 0..1024` and excluded from `argmax`)
- Context window: `T = 1024 = 2^10` (`P = 512` prompt tokens + `R = 512` reply tokens)
- Parameter count: `124,439,808` real weights + `12,582,912` static causal mask buffers (`h.{0..11}.attn.bias`, shape `1x1x1024x1024`) = `137,022,720` entries in `model.safetensors`. Those 12 static mask buffers aren't secret weights, so `commit` ignores them and the proof enforces a public upper-triangular causal mask instead.

GPT-2 `model.safetensors` quirks to watch out for:
- Projection weights (`attn.c_attn.weight`, `attn.c_proj.weight`, `mlp.c_fc.weight`, `mlp.c_proj.weight`) are stored in HuggingFace `Conv1D` layout `[in_features, out_features]`, which is transposed relative to `torch.nn.Linear`.
- `attn.c_attn.weight` (`[768, 2304]`) and `attn.c_attn.bias` (`[2304]`) produce `[Q | K | V]` concatenated along the last axis:
  - `Q[h, t, i] = QKV[t, h * 64 + i]`
  - `K[h, t, i] = QKV[t, 768 + h * 64 + i]`
  - `V[h, t, i] = QKV[t, 1536 + h * 64 + i]`
  for `h in 0..12`, `t in 0..1024`, `i in 0..64`.
- Every linear projection has a bias vector (`c_attn.bias`, `c_proj.bias`, `c_fc.bias`, `mlp.c_proj.bias`).
- `lm_head.weight` is tied directly to `wte.weight` (`[50257, 768]`).
- Learned positional embeddings `wpe.weight` (`[1024, 768]`) get added directly to `wte[tok[t]]` at positions `t in 0..1024`.
- LayerNorm (`ln_1`, `ln_2`, `ln_f`) uses `eps = 1e-5` with learned `gamma` and `beta`.
- The MLP activation is `gelu_new`:
  `gelu_new(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.

Decoding contract:
- Greedy decoding runs for all `R = 512` reply tokens with `ignore_eos = true`. If token `50256` wins `argmax`, emit `50256` and keep going to 512 tokens.
- Tie-breaking is strictly lowest-index: at every reply-predicting position `t in 511..1023` (predicting `y*_t = seq[t + 1] in 0..50257`):
  - `ord(logit[t, y*_t]) > ord(logit[t, v])` for all `0 <= v < y*_t`
  - `ord(logit[t, y*_t]) >= ord(logit[t, v])` for all `y*_t < v < 50257`
- Instead of proving 512 autoregressive steps, I run one single teacher-forced causal pass over `seq = prompt[0..512] || reply[0..512]` (`T = 1024`) and verify all 512 reply tokens together.

## 2. Field and overflow proofs

Base field is Goldilocks: `p = 2^64 - 2^32 + 1 = 18,446,744,069,414,584,321`. Signed integers in `(-p/2, p/2)` map to `x mod p`, where `floor(p / 2) = 9,223,372,034,707,292,160`. Challenge randomness comes from the cubic extension `F_{p^3}` (`|F_{p^3}| ~ 2^192`).

Every integer sum and modular division checked modulo `p` has to stay strictly below `floor(p / 2)` (with explicit quotient/remainder range bounds) so a cheating prover can't wrap around:
1) MatMul accumulation (`K_max = d_ff = 3072`): every aligned activation satisfies `|m_{i,k}| <= 2^24 - 1`, and every aligned weight satisfies `|w_{k,j}| <= 2^24 - 1`. So:
   `|sum_{k=0}^{3071} m_{i,k} * w_{k,j}| <= 3072 * (2^24 - 1)^2 = 864,691,025,375,923,200 < 3 * 2^58 < 0.1 * floor(p / 2)`.
2) LayerNorm mean and variance (`d = 768`): because `768` divides `p - 1` (`768 * (p - 1) / 768 == -1 mod p`), a division identity modulo `p` is only unique when BOTH quotient and remainder are explicitly range-checked. With `|m_{t,j}| <= 2^24 - 1`, enforcing `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` WITH explicit range checks `|q_t| <= 2^24 - 1` and `r_t in 0..768` keeps `768 * |q_t| + r_t < 2^34 << floor(p / 2)` and forces the unique integer Euclidean quotient. Centered residuals `z_{t,j} = m_{t,j} - q_t` satisfy `|z_{t,j}| <= 2^25 - 2`, so:
   `sum_{j=0}^{767} z_{t,j}^2 <= 768 * (2^25 - 2)^2 < 3 * 2^58 < 0.1 * floor(p / 2)`.
   Variance division `sum z_{t,j}^2 = 768 * v_int + r_v` explicitly enforces `0 <= v_int < 2^50` (50-bit check, never relying on a wider rounder) and `r_v in 0..768`, guaranteeing `768 * v_int + r_v < 3 * 2^58 << floor(p / 2)`.
3) Causal attention Softmax denominator (`T = 1024`): with aligned `exp` outputs `e_tilde_{h,t,s} in [0, 2^23]`:
   `sum_{s=0}^{t} e_tilde_{h,t,s} <= 1024 * 2^23 = 2^33 << floor(p / 2)`.
4) Causal attention context `O = P * V` (`T = 1024`): `P` probabilities satisfy `0 <= P <= 1.0` (`u16 <= 0x3F80`), so fixed `Q16` probabilities lie in `[0, 2^16]`, and `V` values are quantized to fixed causal `Q20` (`e_V <= 141`, so `|V| < 32,768` and `|V_q20| <= 255 * 2^27`), ensuring zero future-token dependency so KV-cached decode matches teacher-forced prefill bit-for-bit:
   `|sum_{s=0}^{t} P_q16[s] * V_q20[s, i]| <= 1024 * 2^16 * (255 * 2^27) = 255 * 2^53 = 2,296,835,809,958,952,960 < 0.25 * floor(p / 2)`.

## 3. Exact `BFP24` + `BF16` arithmetic rules

### 3.1 Canonical `BF16`

Every activation passed between ops is a finite IEEE-754 `BF16` (`u16`: sign `s in {0, 1}`, biased exponent `e in 0..=254`, fraction `f in 0..=127`).
- `Inf` and `NaN` (`e = 255`) are rejected by prover and verifier constraints (`e <= 254`).
- Subnormals (`e = 0`) flush to `+0.0` (`0x0000`), and `-0.0` (`0x8000`) canonicalizes to `+0.0` (`0x0000`). Specifically, when rounding any scaled integer `val * 2^exp2` to `BF16`, any non-zero value whose unrounded magnitude is `< 2^-126` (`biased_e <= 0`) flushes to `0x0000`, matching `from_f32_rne` on FP32 subnormals. Any rounded result with `biased_e >= 255` is rejected as overflow.
- Any non-zero canonical `BF16` has exact real value `(-1)^s * (128 + f) * 2^(e - 134)` (since `127 + 7 = 134`).
- To compare `BF16` values without floating-point gadgets, I map canonical `u16` bits to a strictly monotonic unsigned key `ord_key(u16) -> u16`:
  - If `s = 0`: `ord(u) = u ^ 0x8000` (exact canonical set `{0x8000} union 0x8080..=0xFF7F`; positive subnormals `0x8001..=0x807F` are forbidden)
  - If `s = 1`: `ord(u) = !u` (exact canonical range `0x0080..=0x7F7F`; `-0.0` at `0x7FFF` and negative subnormals `0x7F80..=0x7FFE` are forbidden)
- `bf16_add(a, b) -> BF16` is shared across `wte + wpe`, linear biases, LayerNorm `var + eps` and `gamma * x_hat + beta`, and residual adds. It proves exact `e_max = max(e_a, e_b)` via `e_max >= e_a`, `e_max >= e_b`, and `(e_max - e_a) * (e_max - e_b) == 0`, aligns both operands to `e_max` as 24-bit signed ints, adds them in Goldilocks (`|sum| < 2^25`), and rounds once via IEEE-754 Round-to-Nearest-Even (RNE) back to canonical `BF16`.

### 3.2 Row/column-aligned `BFP24` matmul

Activation row alignment (used by every linear matmul, LayerNorm, and both `Q` and `K` in `E05`): for each row `i` of length `K >= 1` of a `BF16` matrix `A`, the prover commits a private row-max exponent `mu_i in 0..=254` plus a boolean attainment selector `is_max[i, k] in {0, 1}` and proves ALL 3 conditions:
1) `mu_i >= e_{i,k}` for all `k in 0..K`,
2) `sum_{k=0}^{K-1} is_max[i, k] == 1`, and
3) `is_max[i, k] * (mu_i - e_{i,k}) == 0` for all `k in 0..K`.
This forces `mu_i = max_k e_{i,k}` uniquely as a value (when multiple entries tie for the max, any valid one-hot `is_max` yields the same `mu_i`; the reference prover selects the first attaining index, e.g., `k = 0` on all-zero rows), preventing a prover from inflating `mu_i` to zero out or truncate activations.
- Zero/subnormal priority: if `mu_i == 0` or `e_{i,k} == 0`, set `m_{i,k} = 0` FIRST (before checking `delta`).
- Otherwise (`e_{i,k} > 0`), let `delta = mu_i - e_{i,k} >= 0`:
  - If `delta >= 24`: `m_{i,k} = 0`.
  - If `0 <= delta <= 16`: `m_{i,k} = (-1)^s * ((128 + f) << (16 - delta))`. Notice there is zero rounding error across a 65,536x intra-row outlier range.
  - If `17 <= delta <= 23`: `m_{i,k} = (-1)^s * ((128 + f) >> (delta - 16))` (magnitude truncation toward zero).
- Bound: `|m_{i,k}| <= 255 * 65536 = 16,711,680 < 2^24`. Scale identity: `a_{i,k} ~ m_{i,k} * 2^(mu_i - 150)`.

Weight column alignment (offline in `commit`, with private `nu_j`): for each output column `j` of an FP32 weight matrix `W`, compute `nu_j = max_k e_fp32_{k,j} in 0..=254`.
- Zero/subnormal priority: if `nu_j == 0` or `e_fp32 == 0`, set `w_{k,j} = 0` FIRST (before checking `delta_w`).
- Otherwise (`e_fp32 > 0`), with `delta_w = nu_j - e_fp32_{k,j}`, quantize to the nearest RNE signed integer:
  - `delta_w == 0`: `w_{k,j} = (-1)^s * (2^23 + f_fp32)` (`<= 2^24 - 1`, exact).
  - `1 <= delta_w <= 24`: `w_{k,j} = (-1)^s * rne_shift_right(2^23 + f_fp32, delta_w)` (`<= 2^23`).
  - `delta_w >= 25`: `w_{k,j} = 0`.
- Bound: `|w_{k,j}| <= 2^24 - 1`. Scale identity: `W_{k,j} ~ w_{k,j} * 2^(nu_j - 150)`.
- For `wte` (`[50257, 768]`), I align per vocabulary row `v` with private `nu_v`. Since `lm_head` computes `H * W_emb^T`, row `v` of `wte` is column `v` of `lm_head`, so one committed matrix `(W_emb, nu_v)` handles both. For the input embedding lookup (E01/E02), each entry `W_emb[tok, j] * 2^(nu_tok - 150)` is rounded once via RNE to canonical `BF16` and added to committed `wpe[pos, j]` via `bf16_add`.
- All `nu_j` stay private inside the blinded weight commitment and never appear in plaintext in `vk.bin`.

Dot product, rounding, and bias addition:
1) Compute exact integer `C_tilde[i,j] = sum_k m_{i,k} * w_{k,j}` in Goldilocks (`|C_tilde| < 2^60`).
2) If `C_tilde[i,j] == 0`, output `dot_bf16[i,j] = 0x0000`. Otherwise round `C_tilde[i,j] * 2^(mu_i + nu_j - 300)` once via RNE to canonical `BF16`.
3) Add the committed `BF16` bias separately via `bf16_add(dot_bf16[i,j], bias_bf16[j])`. Keeping bias outside the 60-bit dot product matters because a tiny activation row norm combined with a ~1.0 bias would otherwise need a huge shift and could overflow Goldilocks.

### 3.3 LayerNorm (`ln_1`, `ln_2`, `ln_f`)

1) Align the 768-element `BF16` token row `x_t` to exact row-max `mu_t` (with attainment selector `is_max`) into `m_{t,j}`.
2) Exact integer mean: `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` WITH explicit range checks `|q_t| <= 2^24 - 1` (checked via unsigned `q_t + (2^24 - 1) in 0..(2^25 - 1)`) and `r_t in 0..768`.
3) Centered residuals: `z_{t,j} = m_{t,j} - q_t` (`|z_{t,j}| <= 2^25 - 2`).
4) Exact integer variance: `sum_{j=0}^{767} z_{t,j}^2 = 768 * v_int + r_v` WITH explicit range checks `v_int in 0..2^50` (explicit 50-bit check) and `r_v in 0..768`.
5) Round `v_int * 2^(2 * (mu_t - 150))` once via RNE to canonical `BF16` (`var_bf16`).
6) Add `eps_bf16 = bf16(1e-5)` (`0x3728`) via `bf16_add`, then compute `inv_std = rsqrt_bf16(var_plus_eps)`.
7) Round `z_{t,j} * 2^(mu_t - 150)` to `BF16`, multiply by `inv_std` and committed `gamma_j` (canonical `BF16` mul), and add committed `beta_j` via `bf16_add`.

### 3.4 Attention and nonlinearities

- Attention scores (`E05`): each head `h in 0..12` aligns its 64-element query row `Q[h, t, :]` and key row `K[h, s, :]` independently using canonical `BF16` row alignment (`align_bf16_row` with exact attainment selectors for `mu_q[h, t]` and `mu_k[h, s]`). The `1 / sqrt(64) = 2^(-3)` scaling is folded directly into the dot-product rounding exponent (`mu_q + mu_k - 303`) BEFORE rounding, subnormal flushing, and overflow checks (so there is no separate post-BF16 exponent subtraction that could underflow or reject valid scaled scores).
- Causal Softmax (`E06`): uses a public upper-triangular mask forcing `P[h, t, s] = 0` for `s > t`. For `s <= t`, the prover commits private `row_max[h, t]` plus a causal attainment selector `sel[h, t, s] in {0, 1}` (`sel = 0` for `s > t`) and proves:
  1) `ord(row_max[h, t]) >= ord(S[h, t, s])` for all `s <= t`,
  2) `sum_{s=0}^{t} sel[h, t, s] == 1`, and
  3) `sel[h, t, s] * (row_max[h, t] - S[h, t, s]) == 0` for all `s <= t`.
  Then compute `d = bf16_sub(S[h, t, s], row_max[h, t]) <= 0`, sum aligned `e_tilde = align(exp(d), 127)` in Goldilocks, round `denom_int * 2^(-23)` once via RNE to canonical `BF16` (`denom_bf16`), take `recip_bf16(denom_bf16)`, multiply to get `P`, and enforce `0 <= P <= 1.0` (`sign = 0` and `u16 <= 0x3F80`).
- Causal context `O = P * V` (`E07`): uses fixed `Q16` probabilities `P_q16 = align_bf16_to_mu(P, 127) >> 7` (integer in `[0, 65536]`, guarded by `P <= 1.0`) and fixed `Q20` values `V_q20` (`e_V <= 141`, so `|V| < 32,768` and `|V_q20| <= 255 * 2^27`: `(-1)^s * (sig << (e_V - 114))` for `114 <= e_V <= 141`, `(-1)^s * (sig >> (114 - e_V))` for `107 <= e_V <= 113`, and `0` for `e_V <= 106`), then rounds `acc * 2^(-36)` once via RNE to canonical `BF16`. Because neither grid depends on future tokens `s > t`, KV-cached decoding (`0..=1022`) and 1,024-token teacher-forced prefill (`0..=1023`, whose unused final position `1023` fills the power-of-2 hypercube) match bit-for-bit on all 512 predicted tokens and logits whenever the full sequence stays within the finite numerical domain (`e_V <= 141`, which holds for all valid sequences on the pinned `openai-community/gpt2` checkpoint).
- All 4 nonlinearities use pure-integer bit-sliced interval selection plus degree-3 Chebyshev polynomials (zero floating-point arithmetic inside the evaluators, designed to match M3's future `[TARGET]` Goldilocks constraints bit-for-bit). The exact integer tables in `crates/gpt2-model/src/poly.rs` (`RSQRT_EVEN_COEFFS`, `RSQRT_ODD_COEFFS`, `RECIP_COEFFS`, `EXP_NEG_COEFFS`, `GELU_G_COEFFS`, and `LN2_Q24 = 11_629_080`) are normative:
  - `rsqrt_bf16(x > 0)`: exact exponent halving + 8 intervals (`idx = f >> 4`, `u = f & 15`, `Q = 28`, segment 0 pins `c0 = 2^28`), 100% bit-exact (`0` ULP) on all `32,512` positive canonical `BF16` inputs.
  - `recip_bf16(x > 0)`: exact exponent negation + 8 intervals (`idx = f >> 4`, `u = f & 15`, `Q = 28`, segment 0 pins `c0 = 2^28`), 100% bit-exact (`0` ULP) on all `32,512` positive canonical `BF16` inputs (including `recip(2^126) = 2^-126`).
  - `exp_nonpos_bf16(d <= 0)`: `1.0` for `e < 110`, `0.0` for `|d| >= 88.0`, else pure-integer range reduction `mag_q24 = q * 11_629_080 + rem_q24` WITH explicit range checks `0 <= q <= 126` and `0 <= rem_q24 < 11_629_080`, `u12 = rem_q24 >> 12`, 3 intervals (`idx = u12 >> 10`, `u = u12 & 1023`, `Q = 46`), `<= 1` ULP on all `32,513` non-positive `BF16` inputs.
  - `gelu_new_bf16(x)`: factored `x * g(x)`; `0.0` for `x <= -4.0`, `x` for `x >= 4.0`, else truncate magnitude toward zero via `x_q10 = sign(x) * floor(|x| * 1024)` (`sig << (e - 124)` for `124 <= e <= 128`, `sig >> (124 - e)` for `117 <= e <= 123`, `0` for `e <= 116`), shift `x_sh = x_q10 + 4096`, split into 16 intervals (`idx = x_sh >> 9`, `u = x_sh & 511`, `Q = 44`, strictly positive `min > 0` with `A0[8] = 2^43` so `g(0) = 0.5` is exact), and compute single-round product `(-1)^s * sig * p * 2^(e - 134 - 44)` (`|sig * p| < 2^52 << floor(p / 2)`). Accuracy against IEEE-754 `f64`-rounded-to-`BF16` is `<= 1` canonical step for all `x >= -3.5` (note: at `x = -2^-125` (`0x8100`), `gelu_new_bf16` matches `f64` at `-2^-126` (`0x8080`), whereas exact-real pre-round FTZ would flush to `0.0` because `|gelu_new(-2^-125)| = (1 - O(2^-125)) * 2^-126`).

## 4. Binding edge registry (`E01` - `E16`)

Every wire below needs 3 things: an explicit verifier check, a targeted cheating-prover test, and a test-only mutation switch proving the forge passes if and only if that check is turned off.

| Edge | From -> To | Enforced Mechanism |
|---|---|---|
| **E01** | Public `seq[0..1024]` -> `wte[seq[t]]` | Verifier checks `seq[t] < 50257` for all `t in 0..1024` (both `prompt[0..512]` and `reply[0..512]`) + 16-round sparse sumcheck into committed `(W_emb, nu_v)` |
| **E02** | `wte[seq[t]] + wpe[t]` -> Layer 0 input `X^(0)` | `bf16_add` check against committed `wpe` |
| **E03** | `X^(l)` -> `ln_1` output | Row alignment (with `is_max` attainment) + `sum=768q+r` (`|q| <= 2^24 - 1`, `r < 768`) + variance `sum=768v+r_v` (`v < 2^50`, `r_v < 768`) + `rsqrt` poly + affine |
| **E04** | `ln_1` out -> `Q, K, V` | Row alignment (`is_max`) + Thaler MatMul sumcheck against committed `(W_qkv, nu)` + `bf16_add(b_qkv)` |
| **E05** | `Q, K` -> scores `S = QK^T * 2^-3` | Row alignment (`is_max`) on both `Q` and `K` + batched 12-head Thaler MatMul sumcheck with `-3` folded into rounding exponent (`mu_q + mu_k - 303`) |
| **E06** | `S` -> causal Softmax `P` | Public mask (`s > t => P=0`) + exact `row_max` (upper bound + causal `sel` attainment) + `exp` poly (`0 <= q <= 126`, `rem_q24 < LN2_Q24`) + `recip` poly + `P <= 1.0` |
| **E07** | `P, V` -> context `O = PV` | Fixed `Q16` `P` x fixed causal `Q20` `V` (`e_V <= 141`) batched 12-head Thaler MatMul sumcheck |
| **E08** | `O` -> `c_proj` + Residual 1 | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_proj, nu)` + `bf16_add(b_proj)` + residual `bf16_add` |
| **E09** | Residual 1 -> `ln_2` | Same as E03 against committed `ln_2` (`gamma`, `beta`) |
| **E10** | `ln_2` out -> `mlp.c_fc` | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_fc, nu)` + `bf16_add(b_fc)` |
| **E11** | `mlp.c_fc` out -> `gelu_new` | Bit-decomposed degree-3 piecewise `gelu_new` sumcheck |
| **E12** | `gelu_new` out -> `mlp.c_proj` + Residual 2 | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_mlp_proj, nu)` + `bf16_add(b_mlp_proj)` + residual `bf16_add` |
| **E13** | Layer `l` out -> Layer `l+1` in | Shared multilinear witness commitment across layer boundaries |
| **E14** | Layer 11 out `[511..=1022]` -> `ln_f` -> tied `lm_head` logits | `ln_f` check (same as E03) + row alignment (`is_max`) + Thaler MatMul sumcheck against committed `(W_emb, nu_v)` (same matrix as E01; 512 reply-predicting positions, position 1023 holds `reply[511]` to fill `T = 1024` and its output logit is unused) |
| **E15** | `lm_head` logits `[511..=1022]` -> public `reply[0..512]` | Bit-decomposed monotonic `ord_key` strict lowest-index `argmax` over `0..50257` for each `t in 511..=1022` predicting `reply[t - 511] = seq[t + 1]` |
| **E16** | `vk.bin` + public `prompt`/`reply` (`< 50257`) + witness roots -> challenges | Strict chronological `transcript_schedule.txt` + `p3-whir` opening |
