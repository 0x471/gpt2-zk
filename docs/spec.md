# GPT-2 ZK Protocol Spec (`BFP24` + `BF16` over Goldilocks)

This spec locks down the exact arithmetic, dimensions, Goldilocks overflow bounds, and binding edges for `gpt2-zk`. Right now M1 (`crates/gpt2-model`, the bit-exact `BFP24 + BF16` reference engine and safetensors loader) is implemented: KV-cache decoding and full teacher-forced replay match bit-for-bit on the specified arithmetic, and stock PyTorch FP32/BF16 agreement is measured separately via `oracles/m1_pytorch_gpt2.py`. All cryptographic proving, commitments (`vk.bin`), Fiat-Shamir transcript (`transcript_schedule.txt`), M3 Goldilocks constraint correspondence, `p3-whir`, zero-knowledge hiding, and `verifier-cli` verification remain unimplemented (`[TARGET]`, planned for M2-M6).

## 1. Model and sequence layout

I'm targeting `openai-community/gpt2` at Hugging Face revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` (FP32 `model.safetensors`).

Exact dimensions and power-of-2 hypercube padding (used in M2-M5 sumchecks):
- Layers: `L = 12` (unrolled sequentially across 12 blocks; no cross-layer hypercube padding)
- Residual width: `d = 768`, padded to `d_pad = 1024 = 2^10` (lanes `768..1024` padded)
- Fused QKV width: `3 * d = 2304`, padded to `qkv_pad = 4096 = 2^12` using a power-of-2 per-section layout: at commit time, `W_qkv` and `b_qkv` columns are permuted to `lane = sec * 1024 + h * 64 + i` (`sec = 0` for `Q`, `sec = 1` for `K`, `sec = 2` for `V`; `h in 0..12`, `i in 0..64`), with zero columns on padded lanes `h in 12..16` and `sec = 3`. That makes each head's `Q[h]`, `K[h]`, `V[h]` an exact fixed-prefix subcube `QKV~(t, sec, h, i)` of `E04`'s output with no separate wiring commitment.
- MLP inner width: `d_ff = 3072`, padded to `d_ff_pad = 4096 = 2^12` (lanes `3072..4096` padded)
- Attention heads: `H = 12` explicit head instances (`h in 0..12`, no dummy padded heads, avoiding any `sum == 1` or `recip(0)` contradiction on all-zero heads); head dim `d_h = 64 = 2^6`
- Vocab: `V = 50257`, padded to `V_pad = 65536 = 2^16` (indices `>= 50257` are rejected on every public input token `prompt[0..512]` and `reply[0..512]` and excluded from `argmax`)
- Context window: `T = 1024 = 2^10` (`P = 512` prompt tokens + `R = 512` reply tokens). The teacher-forced forward pass executes the `1023` active positions `t in 0..1023` (`seq_in = prompt[0..512] || reply[0..511]`), predicting `reply[0..512]` at positions `511..=1022`. Position `t = 1023` is a padded hypercube time slot (zeroed under `E17`, with every per-position constraint gated by `1_{t < 1023}`), so KV-cached decoding and teacher-forced verification share the exact same `1023`-position numerical domain.
- Padding discipline (normative for M2-M5, Edge `E17`): every witness polynomial over a padded axis (`d_pad`, `qkv_pad`, `d_ff_pad`, `V_pad`, and time slot `t = 1023`) is explicitly constrained to `0` on all padding lanes (`(1 - I_active) * w == 0`, covering activation bits/exponents, aligned mantissas `m`, LayerNorm centered residuals `z`, and `is_max`), AND every defining relation on a padded or masked lane is multiplied by its public active indicator `I_active` (`I_active * (defining_eq) == 0`) so padded zeros never contradict defining equations like `z = m - q` or `d = S - row_max`. On active rows `t < 1023`, `K >= 1` real lanes remain, so `sum_{k=0}^{K-1} is_max[t, k] == 1` is always satisfiable while padding lanes can never alter `mu_i`, `sum m`, `sum z^2`, or any dot product.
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
- Instead of proving 512 autoregressive steps, I run one single teacher-forced causal pass over the `1023` active tokens `prompt[0..512] || reply[0..511]` (padded at `t = 1023` to fill `T = 1024`) and verify all 512 reply tokens `reply[0..512]` at positions `511..=1022` together.

## 2. Field and overflow proofs

Base field is Goldilocks: `p = 2^64 - 2^32 + 1 = 18,446,744,069,414,584,321`. Signed integers in `(-p/2, p/2)` map to `x mod p`, where `floor(p / 2) = 9,223,372,034,707,292,160`. Challenge randomness comes from the cubic extension `F_{p^3}` (`|F_{p^3}| ~ 2^192`).

Every integer sum and modular division checked modulo `p` has to stay strictly below `floor(p / 2)` (with explicit quotient/remainder range bounds) so a cheating prover can't wrap around:
1) MatMul accumulation (`K_max = d_ff = 3072`): every aligned activation satisfies `|m_{i,k}| <= 2^24 - 1`, and every aligned weight satisfies `|w_{k,j}| <= 2^24 - 1`. So:
   `|sum_{k=0}^{3071} m_{i,k} * w_{k,j}| <= 3072 * (2^24 - 1)^2 = 864,691,025,375,923,200 < 3 * 2^58 < 0.1 * floor(p / 2)`.
2) LayerNorm mean and variance (`d = 768`): over any prime field `F_p` (`768` is invertible mod `p`), a division identity modulo `p` has `p` solutions unless BOTH quotient and remainder are explicitly range-checked (and in Goldilocks, `768` even divides `p - 1`, giving `768 * ((p - 1) / 768) == -1 mod p`). With `|m_{t,j}| <= 2^24 - 1`, enforcing `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` WITH explicit range checks `|q_t| <= 2^24 - 1` and `r_t in 0..768` keeps `768 * |q_t| + r_t < 2^34 << floor(p / 2)` and forces the unique integer Euclidean quotient. Centered residuals `z_{t,j} = m_{t,j} - q_t` satisfy `|z_{t,j}| <= 2^25 - 2`, so:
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
- `bf16_add(a, b) -> BF16` is shared across `wte + wpe`, linear biases, LayerNorm `var + eps` and `gamma * x_hat + beta`, and residual adds. It proves exact `e_max = max(e_a, e_b)` via `e_max >= e_a`, `e_max >= e_b`, and `(e_max - e_a) * (e_max - e_b) == 0`, aligns both operands to `e_max` as 24-bit signed ints, adds them in Goldilocks (`|sum| < 2^25`), and rounds once via `round_rne` back to canonical `BF16`.

### 3.1.1 Normative Goldilocks `round_rne`, `bf16_mul`, branch selectors, and shift constraints `[TARGET - M3]`

Bounding the true integer `val` below `floor(p / 2)` is NOT sufficient by itself over `F_p`, because both `(sign = 0, mag = val)` and `(sign = 1, mag = p - val)` satisfy `val == (1 - 2 * sign) * mag (mod p)`. Furthermore, EVERY case split / branch selector MUST be bidirectional (so a prover can never falsely trigger a zero, FTZ, or shortcut branch to gate off constraints). Every `round_rne(val, exp2, B)` invocation in M3 MUST enforce ALL of the following with a call-site absolute bound `B < floor(p / 2)`:
- Complete call-site `B` table:
  - `bf16_mul`: `B = 2^16 - 1` (`255^2 = 65,025`)
  - `wte` embedding (`E01`): `B = 2^24 - 1`
  - `bf16_add`: `B = 2^25 - 1` (`2 * 16,711,680 = 33,423,360`)
  - LayerNorm `z_bf16`: `B = 2^25 - 1` (`2 * (2^24 - 1) = 33,554,430`)
  - `rsqrt_bf16` and `recip_bf16`: `B = 2^29 - 1` (`max p = 2^28`)
  - Softmax `denom_bf16`: `B = 2^33` (`1024 * 2^23`)
  - `exp_nonpos_bf16`: `B = 2^46 - 1` (`max p = 70,368,663,463,571 < 2^46`)
  - LayerNorm `v_int`: `B = 2^50 - 1`
  - `gelu_new_bf16`: `B = 2^52 - 1` (`max |sig * p| = 4,485,945,706,904,730`)
  - Linear and `Q * K^T` MatMul: `B = 2^60 - 1` (`max 864,691,025,375,923,200`)
  - Causal `P * V`: `B = 2^61 - 1` (`max 2,296,835,809,958,952,960`)

1) **Sign/magnitude split + bidirectional zero selector:** commit `sign in {0, 1}`, `is_zero in {0, 1}`, `inv in F_p`, and bit-decomposed `0 <= mag <= B`, enforcing:
   - `val == (1 - 2 * sign) * mag (mod p)`,
   - `is_zero * mag == 0` and `mag * inv == 1 - is_zero` (exact bidirectional `IsZero` gadget: `is_zero == 1 <=> mag == 0`),
   - `is_zero * sign == 0` and `is_zero * out_bits == 0`.
2) **MSB normalization (gated by `1 - is_zero`):** commit `msb in 0..=msb_max` with `pow2_msb = 2^msb` from a fixed public table and prove `(1 - is_zero) => pow2_msb <= mag < 2 * pow2_msb`.
3) **Exact RNE shift with bidirectional `msb > 7` selector:** commit `hi_msb in {0, 1}` and prove `(1 - is_zero) => hi_msb * (msb - 8) + (1 - hi_msb) * (7 - msb) in [0, 64)`.
   - When `hi_msb == 1` (`msb > 7`): `shift = msb - 7 >= 1` (`pow2_shift = 2^shift`, `half = 2^(shift - 1)` from fixed table). Commit `base in 128..=255`, `rem`, and `round_up in {0, 1}`, enforcing `mag == base * pow2_shift + rem`, `0 <= rem < pow2_shift`, and bidirectional `round_up == 1 <=> (rem > half) OR (rem == half AND (base & 1) == 1)`. Set `q = base + round_up`.
   - When `hi_msb == 0` (`msb <= 7`): exact left shift `q = mag * 2^(7 - msb)` (`q in 128..=255`, `round_up = 0`).
4) **Bidirectional FTZ, carry, and overflow (gated by `1 - is_zero`):** let signed integer `biased_e = msb + exp2 + 127`. Commit `ftz in {0, 1}`, `carry in {0, 1}`, and `frac_out in 0..128`, enforcing:
   - Bidirectional FTZ sign check: `(1 - is_zero) => t_ftz = ftz * (-biased_e) + (1 - ftz) * (biased_e - 1)` lies in `[0, 2^10)` (forces `ftz == 1 <=> biased_e <= 0`), and `ftz * out_bits == 0`.
   - Bidirectional carry decomposition: `(1 - is_zero) * (1 - ftz) => q - 128 == frac_out + 128 * carry` with `frac_out in 0..128` (forces `carry == 1 <=> q == 256`).
   - Overflow bound: `(1 - is_zero) * (1 - ftz) => 1 <= biased_e + carry <= 254` (rejects `>= 255`), and `out_bits == (sign << 15) | ((biased_e + carry) << 7) | frac_out`.
5) **Normative `bf16_mul(a, b)`:** enforce `is_zero_a = IsZero(e_a)`, `is_zero_b = IsZero(e_b)`, `sig_a = (1 - is_zero_a) * (128 + frac_a)`, `sig_b = (1 - is_zero_b) * (128 + frac_b)`, `sign_p = sign_a + sign_b - 2 * sign_a * sign_b`, `signed_prod = (1 - 2 * sign_p) * sig_a * sig_b`, and `round_rne(signed_prod, e_a + e_b - 268, 2^16 - 1)`.
6) **Bidirectional branch selectors and truncating shifts in alignment, `V_q20`, and nonlinearities:**
   - Every truncating right shift `x >> s` (row alignment `delta in 17..=23`, `V_q20` `e_V in 107..=113`, `P_q16` `>> 7`, `exp_nonpos` `rem_q24 >> 12`, `gelu_new` `x_q10` `e in 117..=123`) is constrained as Euclidean division `x == q * 2^s + r` with explicit bit-decomposed range checks `0 <= r < 2^s` and `0 <= q < 2^(w - s)`.
   - Row alignment branch selectors (`e == 0`, `mu == 0`, `delta >= 24`, `delta <= 16` vs `17..=23`) are derived bidirectionally via `IsZero` gadgets on `e` and `mu` plus signed-difference range checks (`delta - 24` vs `23 - delta`, `16 - delta` vs `delta - 17`).
   - `V_q20` branch selection (`e_V <= 106 => 0`, `107..=113 => right shift`, `114..=141 => left shift`) is derived uniquely from a public lookup table keyed by `e_V` that ONLY admits `e_V in 0..=141` (simultaneously rejecting `e_V > 141` and preventing any fake zero branch on `e_V >= 107`).
   - `exp_nonpos_bf16` shortcut branches (`e < 110`, `|d| >= 88.0`, in-range) and `gelu_new_bf16` saturation branches (`x <= -4.0`, `x >= 4.0`, in-range) are determined uniquely by a public lookup on the bit-decomposed `(sign, e, f)` input (so the prover has zero freedom to pick a shortcut branch).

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
- Commitment scope and well-formedness (`vk.bin` trust boundary): the formal statement proved by `verifier-cli verify(vk.bin, prompt, reply, proof.bin)` is strictly that **the model weights committed in `vk.bin`** (with GPT-2 dimensions and `BFP24 + BF16` rules) produce `reply` from `prompt`. Two distinct commitment modes exist and are never conflated:
  1) **Private-weights mode (ZK default):** `vk.bin` is a hiding commitment (`HidingWhirPcs`) accompanied by a one-time commit well-formedness proof enforcing `|w_{k,j}| <= 2^24 - 1`, `nu_j <= 254`, `nu_j == 0 => col j == 0`, canonical `BF16` for all biases/`wpe`/`gamma`/`beta`, and exact zero padding. In this mode `verifier-cli` proves execution of the committed model (not identity with public `openai-community/gpt2`), and prover failure on out-of-domain inputs (e.g., `e_V > 141` or `BF16` overflow) is an inherent completeness-domain leak of private weights.
  2) **Public-checkpoint mode (auditable GPT-2 124M reproducibility):** `commit` verifies `model.safetensors` against the pinned SHA-256 (`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`) and builds a deterministic (unblinded) `vk.bin` that any verifier can recompute from the public checkpoint. In this mode weights are public (no weight-hiding claim), and the pinned-checkpoint completeness bound (`|V| <= 6,372 < 32,768`) applies.

Dot product, rounding, and bias addition:
1) Compute exact integer `C_tilde[i,j] = sum_k m_{i,k} * w_{k,j}` in Goldilocks (`|C_tilde| < 2^60`).
2) If `C_tilde[i,j] == 0`, output `dot_bf16[i,j] = 0x0000`. Otherwise round `C_tilde[i,j] * 2^(mu_i + nu_j - 300)` once via RNE to canonical `BF16`.
3) Add the committed `BF16` bias separately via `bf16_add(dot_bf16[i,j], bias_bf16[j])`. Keeping bias outside the 60-bit dot product matters because a tiny activation row norm combined with a ~1.0 bias would otherwise need a huge shift and could overflow Goldilocks.

### 3.3 LayerNorm (`ln_1`, `ln_2`, `ln_f`)

1) Align the 768-element `BF16` token row `x_t` to exact row-max `mu_t` (with attainment selector `is_max`) into `m_{t,j}`.
2) Exact integer mean: `sum_{j=0}^{767} m_{t,j} = 768 * q_t + r_t` WITH explicit range checks `|q_t| <= 2^24 - 1` (checked via unsigned `q_t + (2^24 - 1) in 0..(2^25 - 1)`) and `r_t in 0..768`.
3) Centered residuals (gated on active lanes `j < 768`): enforce BOTH `1_{j < 768} * (z_{t,j} - m_{t,j} + q_t) == 0` AND `(1 - 1_{j < 768}) * z_{t,j} == 0` (keeping `|z_{t,j}| <= 2^25 - 2` on active lanes and exact `0` on padded lanes `768..1024` without contradicting `-q_t != 0`).
4) Exact integer variance: `sum_{j=0}^{767} z_{t,j}^2 = 768 * v_int + r_v` WITH explicit range checks `v_int in 0..2^50` (explicit 50-bit check) and `r_v in 0..768`.
5) Round `v_int * 2^(2 * (mu_t - 150))` once via RNE to canonical `BF16` (`var_bf16`).
6) Add `eps_bf16 = bf16(1e-5)` (`0x3728`) via `bf16_add`, then compute `inv_std = rsqrt_bf16(var_plus_eps)`.
7) Round `z_{t,j} * 2^(mu_t - 150)` once via `round_rne` to canonical `BF16` (`z_bf16`), then apply exact left-to-right canonical `BF16` arithmetic (each step rounding once):
   - `x_hat = bf16_mul(z_bf16, inv_std)`
   - `scaled = bf16_mul(x_hat, gamma_j)`
   - `out_j = bf16_add(scaled, beta_j)`
   (Do NOT associate as `bf16_mul(z_bf16, bf16_mul(inv_std, gamma_j))`, because rounded `BF16` multiplication is non-associative.)

### 3.4 Attention and nonlinearities

- Attention scores (`E05`): each head `h in 0..12` aligns its 64-element query row `Q[h, t, :]` and key row `K[h, s, :]` independently using canonical `BF16` row alignment (`align_bf16_row` with exact attainment selectors for `mu_q[h, t]` and `mu_k[h, s]`). The `1 / sqrt(64) = 2^(-3)` scaling is folded directly into the dot-product rounding exponent (`mu_q + mu_k - 303`) BEFORE rounding, subnormal flushing, and overflow checks (so there is no separate post-BF16 exponent subtraction that could underflow or reject valid scaled scores). Crucially, `E05`'s `round_rne` constraints (including `biased_e + carry <= 254`) are gated by the public causal indicator `1_{s <= t < 1023}`, with `S[h, t, s] = 0` enforced for `s > t` or `t == 1023`, so future-pair dot products never introduce spurious overflow failures absent from `attend_head_step`.
- Causal Softmax (`E06`): uses a public causal indicator `I_causal = 1_{s <= t < 1023}`. On masked/padded pairs `(1 - I_causal)`, force ALL THREE of `P[h, t, s] = 0`, `e_tilde[h, t, s] = 0`, and `sel[h, t, s] = 0`. Every per-pair defining gadget (`ord(row_max) >= ord(S)`, `d = bf16_sub(S, row_max) <= 0`, `exp_nonpos` lookup/reduction/poly, `e_tilde = align(exp(d), 127)`, `P = bf16_mul(e, inv_denom)`, `0 <= P <= 1.0`, and `P_q16 = align(P, 127) >> 7`) is explicitly multiplied/gated by `I_causal` so masked pairs (`S = 0` with `row_max < 0` or `row_max > 0`) never contradict `e_tilde = 0` or the `exp_nonpos` non-positive domain. On active pairs `s <= t < 1023`, the prover commits private `row_max[h, t]` plus causal attainment selector `sel[h, t, s] in {0, 1}` and proves:
  1) `I_causal * (ord(row_max[h, t]) >= ord(S[h, t, s]))`,
  2) `1_{t < 1023} * (sum_{s=0}^{1023} sel[h, t, s] - 1) == 0`, and
  3) `I_causal * sel[h, t, s] * (row_max[h, t] - S[h, t, s]) == 0`.
  Then sum `e_tilde` across `s in 0..1024`, round `denom_int * 2^(-23)` once via `round_rne` (`B = 2^33`) to canonical `BF16` (`denom_bf16`), take `recip_bf16(denom_bf16)`, and compute `P` on `I_causal`.
- Causal context `O = P * V` (`E07`): uses fixed `Q16` probabilities `P_q16 = align_bf16_to_mu(P, 127) >> 7` (integer in `[0, 65536]`, guarded by `P <= 1.0`) and fixed `Q20` values `V_q20` (`e_V <= 141`, so `|V| < 32,768` and `|V_q20| <= 255 * 2^27`: `(-1)^s * (sig << (e_V - 114))` for `114 <= e_V <= 141`, `(-1)^s * (sig >> (114 - e_V))` for `107 <= e_V <= 113`, and `0` for `e_V <= 106`), then rounds `acc * 2^(-36)` once via `round_rne` to canonical `BF16`. Because neither grid depends on future tokens `s > t` and BOTH KV-cached decoding and teacher-forced verification execute the exact same `1023` active positions `0..=1022` (with hypercube time slot `1023` padded to zero under `E17`), both paths share the exact same numerical domain and match bit-for-bit on all 512 predicted tokens and logits for every well-formed model. (On the pinned `openai-community/gpt2` checkpoint, conservative weight-norm bounds `||x_hat||_2 < 40`, `|ln_1| <= 43`, and `max_j ||W_V[:, j]||_1 < 146` keep `|V| <= 6,372 < 32,768` for every valid 1,023-token input.)
- All 4 nonlinearities use pure-integer bit-sliced interval selection plus degree-3 Chebyshev polynomials (zero floating-point arithmetic inside the evaluators, designed to match M3's future `[TARGET]` Goldilocks constraints bit-for-bit). The exact integer tables in `crates/gpt2-model/src/poly.rs` (`RSQRT_EVEN_COEFFS`, `RSQRT_ODD_COEFFS`, `RECIP_COEFFS`, `EXP_NEG_COEFFS`, `GELU_G_COEFFS`, and `LN2_Q24 = 11_629_080`) are normative:
  - `rsqrt_bf16(x > 0)`: exact exponent halving + 8 intervals (`idx = f >> 4`, `u = f & 15`, `Q = 28`, segment 0 pins `c0 = 2^28`), 100% bit-exact (`0` ULP) on all `32,512` positive canonical `BF16` inputs.
  - `recip_bf16(x > 0)`: exact exponent negation + 8 intervals (`idx = f >> 4`, `u = f & 15`, `Q = 28`, segment 0 pins `c0 = 2^28`), 100% bit-exact (`0` ULP) on all `32,512` positive canonical `BF16` inputs (including `recip(2^126) = 2^-126`).
  - `exp_nonpos_bf16(d <= 0)`: `1.0` for `e < 110`, `0.0` for `|d| >= 88.0`, else pure-integer range reduction `mag_q24 = q * 11_629_080 + rem_q24` WITH explicit range checks `0 <= q <= 126` and `0 <= rem_q24 < 11_629_080`, `u12 = rem_q24 >> 12`, 3 intervals (`idx = u12 >> 10`, `u = u12 & 1023`, `Q = 46`), `<= 1` ULP on all `32,513` non-positive `BF16` inputs.
  - `gelu_new_bf16(x)`: factored `x * g(x)`; `0.0` for `x <= -4.0`, `x` for `x >= 4.0`, else truncate magnitude toward zero via `x_q10 = sign(x) * floor(|x| * 1024)` (`sig << (e - 124)` for `124 <= e <= 128`, `sig >> (124 - e)` for `117 <= e <= 123`, `0` for `e <= 116`), shift `x_sh = x_q10 + 4096`, split into 16 intervals (`idx = x_sh >> 9`, `u = x_sh & 511`, `Q = 44`, strictly positive `min > 0` with `A0[8] = 2^43` so `g(0) = 0.5` is exact), and compute single-round product `(-1)^s * sig * p * 2^(e - 134 - 44)` (`|sig * p| < 2^52 << floor(p / 2)`). Accuracy against IEEE-754 `f64`-rounded-to-`BF16` is `<= 1` canonical step for all `x >= -3.5` (note: at `x = -2^-125` (`0x8100`), `gelu_new_bf16` matches `f64` at `-2^-126` (`0x8080`), whereas exact-real pre-round FTZ would flush to `0.0` because `|gelu_new(-2^-125)| = (1 - O(2^-125)) * 2^-126`).

## 4. Binding edge registry (`E00` - `E17`)

Every wire below needs 3 things: an explicit verifier check, a targeted cheating-prover test, and a test-only mutation switch proving the forge passes if and only if that check is turned off.

| Edge | From -> To | Enforced Mechanism |
|---|---|---|
| **E00** | External `vk.bin` -> valid committed `BFP24 + BF16` weights & mode | `vk.bin` carries an explicit mode tag (`private` or `public`). In `private` mode, `verifier-cli` checks the commit well-formedness proof against the exact weight commitment in `vk.bin` (`|w| <= 2^24 - 1`, `nu <= 254`, `nu == 0 => col == 0`, canonical `BF16` scalars, zero padding) or matches a locally pinned pre-verified `vk.bin` digest. In `public` mode, `verifier-cli` checks `vk.bin` against the deterministic digest of pinned `model.safetensors`. `verifier-cli` prints the verified mode on `ACCEPT`. |
| **E01** | Public `prompt[0..512]`, `reply[0..512]` -> `wte[seq_in[t]]` (`t < 1023`) | Verifier checks `< 50257` on all 1,024 public tokens (`prompt` and `reply`) + 16-round sparse sumcheck into committed `(W_emb, nu_v)` for active `t in 0..1023` (`t = 1023` zero-padded) + `round_rne` (`B = 2^24 - 1`) |
| **E02** | `wte[seq_in[t]] + wpe[t]` -> Layer 0 input `X^(0)` | `bf16_add` (`e_max` attainment + `round_rne` `B = 2^25 - 1`) against committed `wpe` (gated by `1_{t < 1023}`) |
| **E03** | `X^(l)` -> `ln_1` output | Row alignment (`is_max` attainment + bidirectional branch/shift checks) + `sum=768q+r` (`|q| <= 2^24 - 1`, `r < 768`) + variance `sum=768v+r_v` (`v < 2^50`, `r_v < 768`) + `round_rne` + `rsqrt` poly + exact left-to-right `((z_bf * inv_std) * gamma) + beta` (`bf16_mul` `B = 2^16 - 1`) |
| **E04** | `ln_1` out -> padded `QKV` (`lane = sec*1024 + h*64 + i`) | Row alignment (`is_max`) + Thaler MatMul sumcheck against permuted committed `(W_qkv, nu)` + `round_rne` (`B = 2^60 - 1`) + `bf16_add(b_qkv)` |
| **E04b** | Padded `QKV` -> per-head `Q[h], K[h], V[h]` (`h in 0..12`) | Direct subcube binding `Q[h] = QKV~(t, 0, h, i)`, `K[h] = QKV~(t, 1, h, i)`, `V[h] = QKV~(t, 2, h, i)` (zero columns on `h in 12..16` and `sec = 3`; mutation test flips one `K`/`V` entry without changing `QKV`) |
| **E05** | `Q[h], K[h]` -> scores `S = QK^T * 2^-3` (`h in 0..12`) | Row alignment (`is_max`) on both `Q[h]` and `K[h]` + 12 explicit head Thaler MatMul sumchecks + causally gated `round_rne` (`1_{s <= t < 1023}`, `B = 2^60 - 1`, `-3` folded into `mu_q + mu_k - 303`; `S = 0` for `s > t` or `t == 1023`) |
| **E06** | `S` -> causal Softmax `P` (`h in 0..12`) | Public causal mask (`s > t => P = 0, e_tilde = 0, sel = 0`) + exact `row_max` (upper bound + causal `sel` attainment) + `exp` poly (public branch lookup + `0 <= q <= 126`, `rem_q24 < LN2_Q24`, shift bounds, `B = 2^46 - 1`) + `denom` `round_rne` (`B = 2^33`) + `recip` poly (`B = 2^29 - 1`) + `P <= 1.0` |
| **E07** | `P[h], V[h]` -> context `O[h] = P[h] V[h]` (`h in 0..12`) | Fixed `Q16` `P` (shift check) x fixed causal `Q20` `V` (public `e_V in 0..=141` branch lookup + shift check) 12 explicit head Thaler MatMul sumchecks + `round_rne` (`B = 2^61 - 1`) |
| **E07b** | Per-head `O[h]` (`h in 0..12`) -> merged `CTX` (`d_pad = 1024`) | Direct subcube binding `O[h] = CTX~(t, h, i)` for `h in 0..12` with lanes `768..1024` (`h in 12..16`) constrained to `0` (mutation test alters one `CTX` entry without changing `O[h]`) |
| **E08** | `CTX` -> `c_proj` + Residual 1 | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_proj, nu)` + `round_rne` + `bf16_add(b_proj)` + residual `bf16_add` |
| **E08b** | Layer input `X^(l)` -> Residual 1 skip operand | Shared committed MLE (or evaluation-equality check) binding the exact same `X^(l)` that feeds `ln_1` (`E03`) to the skip operand of Residual 1 (`E08`) (mutation test alters Residual 1's skip input without changing `ln_1`'s input) |
| **E09** | Residual 1 -> `ln_2` | Same as E03 against committed `ln_2` (`gamma`, `beta`) |
| **E10** | `ln_2` out -> `mlp.c_fc` | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_fc, nu)` + `round_rne` + `bf16_add(b_fc)` |
| **E11** | `mlp.c_fc` out -> `gelu_new` | Bit-decomposed degree-3 piecewise `gelu_new` sumcheck (public branch lookup + `x_q10` shift bounds + `round_rne` `B = 2^52 - 1`) |
| **E12** | `gelu_new` out -> `mlp.c_proj` + Residual 2 | Row alignment (`is_max`) + Thaler MatMul sumcheck against `(W_mlp_proj, nu)` + `round_rne` + `bf16_add(b_mlp_proj)` + residual `bf16_add` |
| **E12b** | Residual 1 -> Residual 2 skip operand | Shared committed MLE (or evaluation-equality check) binding the exact same `Res1^(l)` that feeds `ln_2` (`E09`) to the skip operand of Residual 2 (`E12`) (mutation test alters Residual 2's skip input without changing `ln_2`'s input) |
| **E13** | Layer `l` out -> Layer `l+1` in | Shared multilinear witness commitment across layer boundaries |
| **E14** | Layer 11 out `[511..=1022]` -> `ln_f` -> tied `lm_head` logits | Kept in original `t in 0..1024` coordinates gated by the verifier-evaluated public indicator `1_{511 <= t <= 1022}` (no silent drop of `t = 511` across the top time bit; if compacted to `p = t - 511`, an explicit shift edge `H[p] = X^(12)[511 + p]` is required) + `ln_f` check (`E03`) + row alignment (`is_max`) + Thaler MatMul sumcheck against committed `(W_emb, nu_v)` + `round_rne` |
| **E15** | `lm_head` logits `[511..=1022]` -> public `reply[0..512]` | Bit-decomposed monotonic `ord_key` strict lowest-index `argmax` over `0..50257` gated by public `1_{511 <= t <= 1022}` predicting `reply[t - 511]` (including mandatory M5 test `cheat_wrong_reply0_honest_suffix()` checking row `t = 511`) |
| **E16** | Full public statement + every prover message -> challenges | Strict chronological `BLAKE3` Fiat-Shamir (`docs/transcript_schedule.txt`): before challenge 1, absorb protocol/version tag, commitment mode tag (`private`/`public`), all model dimensions, field/extension/PCS parameters, full `vk.bin`, and length-delimited `prompt` and `reply` (all `< 50257`); thereafter absorb EVERY prover message (witness commitments, sumcheck round polynomials `g_i`, claimed evaluations, batching claims, and PCS round messages) strictly before squeezing any challenge that depends on it |
| **E17** | Padded hypercube lanes & bidirectional `round_rne`/branch/shift bounds | Zero-padding (`(1 - I_active) * w == 0`) paired with active-lane gating (`I_active * defining_eq == 0`) across `d_pad` (including LayerNorm `z`), `qkv_pad`, `d_ff_pad`, `V_pad`, `t = 1023`, and causal `E06` (`I_causal = 1_{s <= t < 1023}`, `e_tilde = sel = P = 0` off-triangle) + Section 3.1.1 bidirectional zero/FTZ/carry/`msb`/alignment/`V_q20`/nonlinearity branch selectors, sign/magnitude `0 <= mag <= B < floor(p / 2)`, `bf16_mul`, and shift quotient/remainder bounds (mutation tests covering each selector, deleting each gate, and deleting each zero check) |

## 5. Zero-knowledge hiding protocol `[TARGET - M6]`

A hiding polynomial commitment (`HidingWhirPcs`) alone does NOT hide model weights or activations if (a) the interactive protocol reveals plaintext sumcheck round polynomials or raw MLE evaluations (opening `gamma~(r)` recovers `ln_f.gamma` in ~256 proofs; opening deterministic trace evaluations `mu~(r_t)` on repeated identical prompts recovers `mu_t` in ~341 proofs), OR (b) too many direct WHIR openings are issued against a single fixed `vk.bin` Merkle/RS codeword (whose commit-time mask has a fixed number of degrees of freedom `M`: once total distinct revealed codeword leaves across proofs exceed `M`, linear functionals leak, and past `N + M` full RS interpolation decodes the weights).

To prevent weight or activation recovery in both inference proofs and the one-time `vk.bin` well-formedness proof, M6 will enforce a bounded-use hiding protocol for v1:
1) **Zero-knowledge sumcheck:** every sumcheck over weight-dependent or activation-dependent polynomials adds a fresh committed random masking polynomial per proof (Libra / Chiesa-Forbes-Spooner masked sumcheck) so round polynomials reveal zero information about the underlying trace or weights.
2) **Zero plaintext evaluations for ALL secret-dependent MLEs:** NO raw evaluation of ANY secret-dependent polynomial - weights, `nu_j`, activations (`X^(l)`, `QKV`, `CTX`, etc.), row exponents `mu_t`, LayerNorm intermediates (`q_t`, `var_bf16`, `inv_std`), selectors (`is_max`, `sel`), bit columns, or lookup multiplicities - is revealed in plaintext to the verifier. All final evaluation claims (including those in the `vk.bin` well-formedness proof) remain committed / masked and are checked in zero knowledge so every transcript element is simulatable.
3) **Bounded-use `vk.bin` leaf budget (and fresh per-proof witness commitments):** per-proof witness and mask commitments use fresh randomness in every proof (`HidingWhirPcs`, ePrint 2026/391). The fixed `vk.bin` commitment does NOT get fresh per-proof randomness; instead, v1 fixes a strict proof-use cap `N_max` per private `vk.bin`, sizes the commit-time mask degrees of freedom `M >= N_max * q * 2^k * (#vk_polys) + wf_proof_queries`, enforces `N_max` in `prover-cli`, and requires rotating `vk.bin` with fresh blinding after `N_max` proofs. (Unbounded proof reuse under a single fixed `vk.bin` is out of scope for v1 and would require wrapping `vk.bin` openings inside an outer ZK recursion proof.)
4) **Multi-proof simulator check:** M6 will document the simulator argument up to `N_max` proofs under a single `vk.bin` (including repeated identical prompts and the total leaf-opening budget from the well-formedness proof + `N_max` inference proofs) and verify transcript indistinguishability in automated tests.
