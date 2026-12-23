# GPT-2 ZK Protocol Spec (`BFP24` + `BF16` over Goldilocks)

This is the M0 spec I'm locking down before writing the model engine or crypto. Every dimension, rounding rule, Goldilocks overflow proof, and binding edge is written down here so the Rust prover, the verifier, and the independent Python oracles all match bit-for-bit.

## 1. Model and sequence layout

I'm targeting `openai-community/gpt2` at Hugging Face revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` (FP32 `model.safetensors`).

Exact dimensions:
- Layers: `L = 12`
- Residual width: `d = 768`
- MLP inner width: `d_ff = 3072`
- Attention heads: `H = 12`, head dim `d_h = 64`
- Vocab: `V = 50257` (padded to `V_pad = 65536 = 2^16` for power-of-2 hypercubes; indices `>= 50257` are excluded from `argmax`)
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

Every integer sum checked modulo `p` has to stay strictly below `floor(p / 2)` so a cheating prover can't wrap around:
1) MatMul accumulation (`K_max = d_ff = 3072`): every aligned activation satisfies `|m_{i,k}| <= 2^24 - 1`, and every aligned weight satisfies `|w_{k,j}| <= 2^24 - 1`. So:
   `|sum_{k=0}^{3071} m_{i,k} * w_{k,j}| <= 3072 * (2^24 - 1)^2 < 3072 * 2^48 = 3 * 2^58 < 2^60 < 0.1 * floor(p / 2)`.
2) LayerNorm mean and variance (`d = 768`): with `|m_{t,j}| <= 2^24 - 1`, exact floor division `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` (`r_t in 0..768`) keeps `|q_t| <= 2^24 - 1`. Centered residuals `z_{t,j} = m_{t,j} - q_t` satisfy `|z_{t,j}| <= 2^25 - 2 < 2^25`, so:
   `sum_{j=0}^{767} z_{t,j}^2 < 768 * 2^50 = 3 * 2^58 < 2^60 < 0.1 * floor(p / 2)`.
3) Causal attention Softmax denominator (`T = 1024`): with aligned `exp` outputs `e_tilde_{h,t,s} in [0, 2^23]`:
   `sum_{s=0}^{t} e_tilde_{h,t,s} <= 1024 * 2^23 = 2^33 << floor(p / 2)`.

## 3. Exact `BFP24` + `BF16` arithmetic rules

### 3.1 Canonical `BF16`

Every activation passed between ops is a finite IEEE-754 `BF16` (`u16`: sign `s in {0, 1}`, biased exponent `e in 0..=254`, fraction `f in 0..=127`).
- `Inf` and `NaN` (`e = 255`) are rejected by prover and verifier constraints (`e <= 254`).
- Subnormals (`e = 0`) flush to `+0.0` (`0x0000`), and `-0.0` (`0x8000`) canonicalizes to `+0.0` (`0x0000`).
- Any non-zero canonical `BF16` has exact real value `(-1)^s * (128 + f) * 2^(e - 134)` (since `127 + 7 = 134`).
- To compare `BF16` values without floating-point gadgets, I map canonical `u16` bits to a strictly monotonic unsigned key `ord_key(u16) -> u16`:
  - If `s = 0`: `ord(u) = u ^ 0x8000` (range `0x8000..=0xFF7F`)
  - If `s = 1`: `ord(u) = !u` (range `0x0080..=0x7FFF`)
- `bf16_add(a, b) -> BF16` is shared across `wte + wpe`, linear biases, LayerNorm `var + eps` and `gamma * x_hat + beta`, and residual adds. It aligns both operands to `e_max = max(e_a, e_b)` as 24-bit signed ints, adds them in Goldilocks (`|sum| < 2^25`), and rounds once via IEEE-754 Round-to-Nearest-Even (RNE) back to canonical `BF16`.

### 3.2 Row/column-aligned `BFP24` matmul

Activation row alignment: for each row `i` of a `BF16` matrix `A`, the prover commits a private row-max exponent `mu_i = max_k e_{i,k} in 0..=254` and proves `mu_i >= e_{i,k}` for all `k`.
- If `mu_i == 0` (all-zero row), every `m_{i,k} = 0`.
- Otherwise, let `delta = mu_i - e_{i,k} >= 0`:
  - If `e_{i,k} == 0` or `delta >= 24`: `m_{i,k} = 0`.
  - If `0 <= delta <= 16`: `m_{i,k} = (-1)^s * ((128 + f) << (16 - delta))`. Notice there is zero rounding error across a 65,536x intra-row outlier range.
  - If `17 <= delta <= 23`: `m_{i,k} = (-1)^s * ((128 + f) >> (delta - 16))` (magnitude truncation toward zero).
- Bound: `|m_{i,k}| <= 255 * 65536 = 16,711,680 < 2^24`. Scale identity: `a_{i,k} ~ m_{i,k} * 2^(mu_i - 150)`.

Weight column alignment (offline in `commit`, with private `nu_j`): for each output column `j` of an FP32 weight matrix `W`, compute `nu_j = max_k e_fp32_{k,j} in 0..=254`.
- If `nu_j == 0`, every `w_{k,j} = 0`.
- Otherwise, with `delta_w = nu_j - e_fp32_{k,j}`, quantize to the nearest RNE signed integer:
  - `delta_w == 0`: `w_{k,j} = (-1)^s * (2^23 + f_fp32)` (`<= 2^24 - 1`, exact).
  - `1 <= delta_w <= 24`: `w_{k,j} = (-1)^s * rne_shift_right(2^23 + f_fp32, delta_w)` (`<= 2^23`).
  - `delta_w >= 25` or `e_fp32 == 0`: `w_{k,j} = 0`.
- Bound: `|w_{k,j}| <= 2^24 - 1`. Scale identity: `W_{k,j} ~ w_{k,j} * 2^(nu_j - 150)`.
- For `wte` (`[50257, 768]`), I align per vocabulary row `v` with private `nu_v`. Since `lm_head` computes `H * W_emb^T`, row `v` of `wte` is column `v` of `lm_head`, so one committed matrix `(W_emb, nu_v)` handles both.
- All `nu_j` stay private inside the blinded weight commitment and never appear in plaintext in `vk.bin`.

Dot product, rounding, and bias addition:
1) Compute exact integer `C_tilde[i,j] = sum_k m_{i,k} * w_{k,j}` in Goldilocks (`|C_tilde| < 2^60`).
2) If `C_tilde[i,j] == 0`, output `dot_bf16[i,j] = 0x0000`. Otherwise round `C_tilde[i,j] * 2^(mu_i + nu_j - 300)` once via RNE to canonical `BF16`.
3) Add the committed `BF16` bias separately via `bf16_add(dot_bf16[i,j], bias_bf16[j])`. Keeping bias outside the 60-bit dot product matters because a tiny activation row norm combined with a ~1.0 bias would otherwise need a huge shift and could overflow Goldilocks.

### 3.3 LayerNorm (`ln_1`, `ln_2`, `ln_f`)

1) Align the 768-element `BF16` token row `x_t` to row-max `mu_t` into `m_{t,j}`.
2) Exact integer mean: `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` with `r_t in 0..768`.
3) Centered residuals: `z_{t,j} = m_{t,j} - q_t`.
4) Exact integer variance: `sum_{j=0}^{767} z_{t,j}^2 = 768 * v_int + r_v` with `r_v in 0..768` (`v_int < 2^50`).
5) Round `v_int * 2^(2 * (mu_t - 150))` once via RNE to canonical `BF16` (`var_bf16`).
6) Add `eps_bf16 = bf16(1e-5)` (`0x3727`) via `bf16_add`, then compute `inv_std = rsqrt_bf16(var_plus_eps)`.
7) Round `z_{t,j} * 2^(mu_t - 150)` to `BF16`, multiply by `inv_std` and committed `gamma_j` (canonical `BF16` mul), and add committed `beta_j` via `bf16_add`.

### 3.4 Attention and nonlinearities

- Attention scaling `1 / sqrt(64) = 1 / 8 = 2^(-3)` is just an exact exponent subtraction of `3`.
- Causal Softmax uses a public upper-triangular mask forcing `P[h, t, s] = 0` for `s > t`. For `s <= t`, the prover commits private `row_max[h, t] = max_{s <= t} S[h, t, s]`, checks `ord(row_max) >= ord(S[h, t, s])`, and computes `d = bf16_sub(S[h, t, s], row_max[h, t]) <= 0`. Anything with `d < -24.0` clamps to `0x0000` (since `exp(-24) ~ 3.8e-11`, way below `BF16` ULP).
- Instead of heavy lookup product trees, all 4 nonlinearities use bit-decomposed interval selection plus degree-3 Chebyshev piecewise polynomials directly inside sumcheck:
  - `gelu_new(x)` on `[-8.0, 8.0]` (`0` below `-8.0`, `x` above `8.0`)
  - `exp(d)` on `[-24.0, 0.0]`
  - `rsqrt(m)` on mantissa `[1.0, 4.0)` (exponent halved exactly)
  - `recip(m)` on mantissa `[1.0, 2.0)` (exponent negated exactly)
  Exact intervals and coefficients get locked in M1 after checking against stock PyTorch FP32.

## 4. Binding edge registry (`E01` - `E16`)

Every wire below needs 3 things: an explicit verifier check, a targeted cheating-prover test, and a test-only mutation switch proving the forge passes if and only if that check is turned off.

| Edge | From -> To | Enforced Mechanism |
|---|---|---|
| **E01** | Public `seq[0..1024]` -> `wte[seq[t]]` | 16-round sparse sumcheck into committed `(W_emb, nu_v)` |
| **E02** | `wte[seq[t]] + wpe[t]` -> Layer 0 input `X^(0)` | `bf16_add` check against committed `wpe` |
| **E03** | `X^(l)` -> `ln_1` output | Row alignment + `sum=768q+r` + variance `sum=768v+r_v` + `rsqrt` poly + affine |
| **E04** | `ln_1` out -> `Q, K, V` | Thaler MatMul sumcheck against committed `(W_qkv, nu)` + `bf16_add(b_qkv)` |
| **E05** | `Q, K` -> scores `S = QK^T * 2^-3` | Batched 12-head Thaler MatMul sumcheck + `-3` exponent shift |
| **E06** | `S` -> causal Softmax `P` | Public mask (`s > t => P=0`) + row-max check + `exp` poly + `recip` poly |
| **E07** | `P, V` -> context `O = PV` | Batched 12-head Thaler MatMul sumcheck |
| **E08** | `O` -> `c_proj` + Residual 1 | Thaler MatMul sumcheck against `(W_proj, nu)` + `bf16_add(b_proj)` + residual `bf16_add` |
| **E09** | Residual 1 -> `ln_2` | Same as E03 against committed `ln_2` (`gamma`, `beta`) |
| **E10** | `ln_2` out -> `mlp.c_fc` | Thaler MatMul sumcheck against `(W_fc, nu)` + `bf16_add(b_fc)` |
| **E11** | `mlp.c_fc` out -> `gelu_new` | Bit-decomposed degree-3 piecewise `gelu_new` sumcheck |
| **E12** | `gelu_new` out -> `mlp.c_proj` + Residual 2 | Thaler MatMul sumcheck against `(W_mlp_proj, nu)` + `bf16_add(b_mlp_proj)` + residual `bf16_add` |
| **E13** | Layer `l` out -> Layer `l+1` in | Shared multilinear witness commitment across layer boundaries |
| **E14** | Layer 11 out `[511..1023]` -> `ln_f` -> tied `lm_head` logits | `ln_f` check + Thaler MatMul sumcheck against committed `(W_emb, nu_v)` (same matrix as E01) |
| **E15** | `lm_head` logits `[511..1022]` -> public `reply[0..512]` | Bit-decomposed monotonic `ord_key` strict lowest-index `argmax` over `0..50257` |
| **E16** | `vk.bin` + public `prompt`/`reply` + witness roots -> challenges | Strict chronological `transcript_schedule.txt` + `p3-whir` opening |
