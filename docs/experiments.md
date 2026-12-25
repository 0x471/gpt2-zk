# Post-Baseline Research Experiments

Right now the main path stays focused on shipping one working, audited, end-to-end `BFP24 + BF16` prover and CPU verifier for GPT-2 (M3-M7) without scope creep. Once the full baseline works (real prove time, proof size, verify time, and PyTorch accuracy measured end-to-end), I want to test 4 specific ideas against that baseline to see which ones actually improve proving cost or hardware alignment in practice.

Each experiment below has a fixed slot in the build order, a concrete hypothesis, the specific things I expect might break, and a go/no-go metric.

---

## Experiment 1: Hadamard / Orthogonal Outlier Rotation (`QuaRot` / `SpinQuant`)

**When to run:** Accuracy-only test right after M5 (no prover rewrite needed first). If accuracy holds, benchmark the ZK cost right before M7 GPU optimization.

**Idea:** GPT-2's late layers have ~3,000x activation outliers in a few channels, which is the main reason I need 25-bit signed `BFP24` mantissas instead of narrower `INT8` or `INT10`. Multiplying activations and weights by an orthogonal Walsh-Hadamard matrix `Q` (`(X Q)(Q^T W) = X W`) spreads those outlier spikes evenly across all channels so every coordinate has roughly the same scale.

**Why it looks interesting for ZK:**
- `Q^T W` gets folded offline into the committed weights during `commit` at zero proving cost.
- For a power-of-2 Walsh-Hadamard matrix `H_{2^n}[i, j] = (-1)^{<i, j>}`, its multilinear extension factors in `O(n)` verifier time: `H~(r_row, r_col) = prod_{k=0}^{n-1} (1 - 2 * r_row[k] * r_col[k])`. That means proving `X_rot = X * H` takes one `n`-round Thaler sumcheck with zero commitment to `H`, and computing `X * H` uses `O(d log d)` additions/subtractions with no multiplications.

**What could break:**
- GPT-2's `d = 768` and `d_ff = 3072` are not powers of 2 (`3 * 256` and `3 * 1024`), so I either need padded `H_1024` / `H_4096` (increasing padded weight width) or block-diagonal `I_3 kron H_256` (which only smears outliers inside each 256-wide block).
- Unlike Llama's `RMSNorm`, GPT-2 uses `LayerNorm` (mean subtraction plus `beta`) and elementwise `gelu_new`, so `Q` does not commute across the whole residual stream and has to be applied right before linear projections.
- Rounding `X_rot` down to `INT8` or `INT10` after the rotation still adds a rounding step and might lose accuracy on GPT-2 without fine-tuning.

**Go/no-go criteria:** Stay at `>= 97%` teacher-forced top-1 agreement against PyTorch FP32 (matching stock `torch.bfloat16`) while shrinking activation bit-width from 25 bits down to `<= 10` bits and cutting total M5 prove time by at least `1.5x`.

---

## Experiment 2: Microscaling Block Floating Point (`MXFP8` / `MXFP6` / sub-row BFP)

**When to run:** Right after M5, benchmarked side-by-side against `BFP24` and Experiment 1 on the same prover.

**Idea:** Instead of one shared exponent `mu_i` per entire 768-element row (our `BFP24`), split each row into smaller blocks (OCP `MXFP8` uses 32-element blocks, matching native NVIDIA Blackwell hardware) with one 8-bit shared exponent per block and narrow 6-to-10-bit mantissas.

**What could break:**
- In `BFP24`, every term in `sum_{k=0}^{767} m[i, k] * w[k, j]` shares a single scale `2^(mu_i + nu_j - 300)`, so one Thaler MatMul sumcheck and one `round_rne` cover the entire inner dimension `K`.
- With 32-element blocks (`768 / 32 = 24` blocks), each block `b` has a different scale `2^(mu_{i, b} + nu_{b, j})`. You can't sum across blocks in Goldilocks without first aligning the 24 partial block sums per output cell `(i, j)`. On Blackwell GPUs that happens inside registers for free, but in ZK committing 24x more partial sums per MatMul could easily erase the savings from smaller activation bits.
- It is worth testing larger block sizes too (e.g., 4 blocks of 192 or 8 blocks of 96) to see if there is a sweet spot between `BFP24` (1 block) and `MXFP8` (24 blocks).

**Go/no-go criteria:** Measure exact total witness columns (bit-decompositions plus intermediate partial block sums) and real M5 prove time. Only adopt if total witness + commitment + sumcheck time beats single-slice `BFP24` at equivalent PyTorch accuracy.

---

## Experiment 3: Ozaki Scheme II (CRT across 31-bit Plonky3 fields)

**When to run:** After M5/M6 profiling (and before locking M7 CUDA kernels), once we know what fraction of wall-clock time is actually spent in 64-bit Goldilocks `p3-whir` NTTs and sumcheck folding vs bit-level constraints.

**Idea:** Plonky3's 31-bit primes (`p3-baby-bear` `p_1 = 2^31 - 2^27 + 1` and `p3-koala-bear` `p_2 = 2^31 - 2^24 + 1`) run ~2-4x faster per field element on AVX2/AVX-512 and GPUs than 64-bit Goldilocks. A single 31-bit field overflows on 60-bit `BFP24` dot products, but reducing `A` and `B` modulo two coprime 31-bit primes (Ozaki Scheme II / Chinese Remainder Theorem) gives `p_1 * p_2 ~ 4.29 * 10^18 ~ 2^61.9`, enough to reconstruct every 60-bit linear dot product (`max 8.65 * 10^17`) in 2 matmuls instead of 6+ bit-sliced Ozaki-I matmuls.

**What could break:**
- `P * V` (`E07`) has worst-case accumulator `2.30 * 10^18`, which exceeds `floor(p_1 * p_2 / 2) = 2.14 * 10^18` by ~7%, so `E07` would either need `e_V <= 140` (`|V| < 16,384`, still above GPT-2's `6,372` bound!) or a third small prime (e.g., `Mersenne31`).
- You have to bind the exact same committed `(m, w)` integers across BOTH prime fields so a cheating prover cannot feed different inputs to the `p_1` and `p_2` sumchecks, plus pay for 2x MatMul sumchecks and a CRT reconstruction constraint before `round_rne`.

**Go/no-go criteria:** Only pursue if M5/M6 profiling shows Goldilocks field arithmetic and `p3-whir` NTTs account for `> 50%` of total prove time AND a prototype 2-prime CRT MatMul + cross-field binding beats Goldilocks wall-clock time by at least `1.4x` on real GPT-2 shapes.

---

## Experiment 4: Fine-Grained Random Sampling + Hardware-Aligned Emulation (Lucid / Hawkeye style)

**When to run:** Post-M7 as a separate comparison mode/branch after the exhaustive M7 GPU prover is working and benchmarked.

**Idea:** Instead of proving 100% of every layer exhaustively, run standard GPU `BF16` inference (`cuBLAS` + `FlashAttention-2`), hash coarse per-token intermediates and KV rows in place on GPU with keyed `BLAKE3` (`~0.2-0.5%` overhead), let the verifier sample random tokens for fine-grained Round-2 commitments, and prove only ~2,302 random sub-elements bit-for-bit against a Hawkeye-style exact Tensor Core emulator.

**What this trades away vs the main path:**
- **Soundness model:** Exhaustive `gpt2-zk` catches even a single flipped entry or single altered token with probability `1 - 2^-128`. Sampling gives statistical deterrence against systematic cheating (e.g., 2,302 samples -> `90%` confidence that `< 0.1%` of FLOPs deviate), which does not rule out rare needle-in-a-haystack tampering or hidden prompt prefixes without extra spot checks.
- **Portability:** Exact hardware emulation is tied to a specific GPU architecture (e.g., H100 vs B200) and cuBLAS kernel dispatch table, whereas `BFP24 + BF16` is hardware-independent.

**Go/no-go criteria:** Not a replacement for exhaustive verification, but a direct side-by-side benchmark on the exact same GPT-2 checkpoint comparing: (1) exhaustive `BFP24 + BF16` GPU prove time and proof size (M7) vs (2) `0.1%`-bound sampled hardware-aligned `BF16` online overhead and proving cost.
