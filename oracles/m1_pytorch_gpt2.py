#!/usr/bin/env python3
"""Independent PyTorch FP32 GPT-2 oracle for cross-checking crates/gpt2-model (M1).

Loads `openai-community/gpt2` `model.safetensors` directly with `safetensors` + `torch`,
runs stock FP32 GPT-2 (no shared Rust code), and compares:
  1) Greedy token generation: PyTorch FP32 vs Rust BFP24+BF16 (`prover-cli generate`)
  2) Bit-exactness: Rust KV-cache decode vs Rust single-pass teacher-forced prefill
  3) Teacher-forced top-1 token agreement and top-1 logit error vs PyTorch FP32
"""

from __future__ import annotations

import argparse
import math
import pathlib
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def gelu_new_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class PyTorchGpt2:
    """Minimal exact FP32 GPT-2 matching openai-community/gpt2 safetensors layout."""

    def __init__(self, safetensors_path: str) -> None:
        sd = load_file(safetensors_path, device="cpu")
        prefix = "" if "wte.weight" in sd else "transformer."
        self.sd = sd
        self.p = prefix
        self.wte = sd[f"{prefix}wte.weight"].float()
        self.wpe = sd[f"{prefix}wpe.weight"].float()
        self.n_layers = 12
        self.n_heads = 12
        self.d_model = 768
        self.head_dim = 64

    @torch.no_grad()
    def forward(self, seq: list[int], dtype: torch.dtype = torch.float32) -> torch.Tensor:
        t_len = len(seq)
        idx = torch.tensor(seq, dtype=torch.long)
        pos = torch.arange(t_len, dtype=torch.long)
        wte = self.wte.to(dtype)
        wpe = self.wpe.to(dtype)
        x = wte[idx] + wpe[pos]

        causal_mask = torch.triu(torch.full((t_len, t_len), float("-inf"), dtype=dtype), diagonal=1)
        for l in range(self.n_layers):
            bp = f"{self.p}h.{l}."
            # ln_1
            h = F.layer_norm(
                x,
                (self.d_model,),
                self.sd[f"{bp}ln_1.weight"].to(dtype),
                self.sd[f"{bp}ln_1.bias"].to(dtype),
                eps=1e-5,
            )
            # c_attn (Conv1D layout [d, 3d])
            qkv = h @ self.sd[f"{bp}attn.c_attn.weight"].to(dtype) + self.sd[f"{bp}attn.c_attn.bias"].to(dtype)
            q, k, v = qkv.split(self.d_model, dim=-1)
            q = q.view(t_len, self.n_heads, self.head_dim).transpose(0, 1)
            k = k.view(t_len, self.n_heads, self.head_dim).transpose(0, 1)
            v = v.view(t_len, self.n_heads, self.head_dim).transpose(0, 1)

            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + causal_mask
            probs = F.softmax(scores, dim=-1)
            ctx = (probs @ v).transpose(0, 1).contiguous().view(t_len, self.d_model)

            attn_out = ctx @ self.sd[f"{bp}attn.c_proj.weight"].to(dtype) + self.sd[f"{bp}attn.c_proj.bias"].to(dtype)
            x = x + attn_out

            # ln_2 + MLP
            h2 = F.layer_norm(
                x,
                (self.d_model,),
                self.sd[f"{bp}ln_2.weight"].to(dtype),
                self.sd[f"{bp}ln_2.bias"].to(dtype),
                eps=1e-5,
            )
            fc = h2 @ self.sd[f"{bp}mlp.c_fc.weight"].to(dtype) + self.sd[f"{bp}mlp.c_fc.bias"].to(dtype)
            act = gelu_new_torch(fc.float()).to(dtype)
            mlp_out = act @ self.sd[f"{bp}mlp.c_proj.weight"].to(dtype) + self.sd[f"{bp}mlp.c_proj.bias"].to(dtype)
            x = x + mlp_out

        x = F.layer_norm(
            x,
            (self.d_model,),
            self.sd[f"{self.p}ln_f.weight"].to(dtype),
            self.sd[f"{self.p}ln_f.bias"].to(dtype),
            eps=1e-5,
        )
        return (x @ wte.T).float()

    @torch.no_grad()
    def generate_greedy(self, prompt: list[int], n_reply: int) -> list[int]:
        seq = list(prompt)
        reply: list[int] = []
        for _ in range(n_reply):
            logits = self.forward(seq)[-1]
            nxt = int(torch.argmax(logits).item())
            reply.append(nxt)
            seq.append(nxt)
        return reply


def run_rust_cli(binary: pathlib.Path, args: list[str]) -> dict[str, str]:
    proc = subprocess.run(
        [str(binary), *args],
        text=True,
        capture_output=True,
        check=True,
    )
    out: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-check Rust BFP24+BF16 GPT-2 against PyTorch FP32.")
    parser.add_argument("model_safetensors", type=pathlib.Path)
    parser.add_argument("--prover-cli", type=pathlib.Path, default=pathlib.Path("target/release/prover-cli"))
    parser.add_argument("--n-reply", type=int, default=32, help="Greedy reply tokens per prompt.")
    args = parser.parse_args()

    print(f"Loading PyTorch FP32 GPT-2 from {args.model_safetensors}...")
    pt_model = PyTorchGpt2(str(args.model_safetensors))

    # Diverse real GPT-2 BPE token prompts (prose, code, math, repetition).
    prompts = [
        ("prose", [464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13]),
        ("wiki", [1212, 318, 257, 1332, 286, 262, 402, 11571, 12, 17, 3303, 2746, 13]),
        ("code", [4299, 1068, 290, 62, 1215, 7, 77, 8, 25, 198, 220, 220, 220, 220, 1441]),
    ]

    total_tf_agree = 0
    total_bf16_agree = 0
    total_tf_pos = 0
    for name, prompt in prompts:
        t0 = time.time()
        pt_reply = pt_model.generate_greedy(prompt, args.n_reply)
        pt_sec = time.time() - t0

        csv_prompt = ",".join(str(x) for x in prompt)
        t1 = time.time()
        rs_gen = run_rust_cli(args.prover_cli, ["generate", str(args.model_safetensors), csv_prompt, str(args.n_reply)])
        rs_reply = [int(x) for x in rs_gen["reply"].split(",")]
        rs_gen_bits = rs_gen["top_bits"].split(",")
        rs_sec = time.time() - t1

        if len(rs_reply) != args.n_reply or len(rs_gen_bits) != args.n_reply:
            print(f"FAIL [{name}]: expected {args.n_reply} generated tokens, got {len(rs_reply)}")
            return 1

        # Verify Rust full-sequence teacher-forced pass (prompt || reply, exact range [P-1 .. P+R-1))
        # matches Rust KV-cache decode BIT-FOR-BIT on both token IDs and raw BF16 winning logits.
        full_rs = prompt + rs_reply
        csv_tf = ",".join(str(x) for x in full_rs)
        rs_tf_out = run_rust_cli(
            args.prover_cli,
            [
                "teacher-forced",
                str(args.model_safetensors),
                csv_tf,
                str(len(prompt) - 1),
                str(len(full_rs) - 1),
            ],
        )
        rs_tf_top = [int(x) for x in rs_tf_out["top"].split(",")]
        rs_tf_bits = rs_tf_out["top_bits"].split(",")
        if rs_tf_top != rs_reply or rs_tf_bits != rs_gen_bits:
            print(f"FAIL [{name}]: Rust KV-cache vs teacher-forced MISMATCH!")
            print("  kv_top:", rs_reply)
            print("  tf_top:", rs_tf_top)
            print("  kv_bits:", rs_gen_bits[:8])
            print("  tf_bits:", rs_tf_bits[:8])
            return 1

        # Greedy matched leading prefix vs PyTorch FP32
        prefix_match = 0
        for a, b in zip(pt_reply, rs_reply):
            if a == b:
                prefix_match += 1
            else:
                break

        # Teacher-forced top-1 agreement on PyTorch FP32's reference trajectory (plus stock PyTorch BF16 baseline)
        full_pt = prompt + pt_reply
        pt_logits = pt_model.forward(full_pt[:-1], torch.float32)[len(prompt) - 1 :]
        pt_bf16_logits = pt_model.forward(full_pt[:-1], torch.bfloat16)[len(prompt) - 1 :]
        pt_top = [int(x) for x in torch.argmax(pt_logits, dim=-1).tolist()]
        pt_bf16_top = [int(x) for x in torch.argmax(pt_bf16_logits, dim=-1).tolist()]
        pt_top_vals = [float(pt_logits[i, tok].item()) for i, tok in enumerate(pt_top)]

        csv_pt = ",".join(str(x) for x in full_pt[:-1])
        rs_on_pt = run_rust_cli(
            args.prover_cli,
            ["teacher-forced", str(args.model_safetensors), csv_pt, str(len(prompt) - 1)],
        )
        rs_on_pt_top = [int(x) for x in rs_on_pt["top"].split(",")]
        rs_on_pt_vals = [float(x) for x in rs_on_pt["top_logits"].split(",")]

        tf_agree = sum(1 for a, b in zip(pt_top, rs_on_pt_top) if a == b)
        bf16_agree = sum(1 for a, b in zip(pt_top, pt_bf16_top) if a == b)
        max_logit_err = max(abs(a - b) for a, b in zip(pt_top_vals, rs_on_pt_vals))
        total_tf_agree += tf_agree
        total_bf16_agree += bf16_agree
        total_tf_pos += len(pt_top)

        print(
            f"[{name:5s}] kv==tf: EXACT | greedy_prefix={prefix_match}/{args.n_reply} "
            f"| rs_vs_fp32={tf_agree}/{len(pt_top)} ({100*tf_agree/len(pt_top):.1f}%) "
            f"| pt_bf16_vs_fp32={bf16_agree}/{len(pt_top)} ({100*bf16_agree/len(pt_top):.1f}%) "
            f"| max_top_logit_err={max_logit_err:.4f} | pt={pt_sec:.2f}s rs={rs_sec:.2f}s"
        )

    pct = 100.0 * total_tf_agree / max(total_tf_pos, 1)
    bf16_pct = 100.0 * total_bf16_agree / max(total_tf_pos, 1)
    print(
        f"OVERALL teacher-forced top-1 agreement vs FP32 PyTorch: "
        f"rust={total_tf_agree}/{total_tf_pos} ({pct:.2f}%) | "
        f"stock_pt_bf16={total_bf16_agree}/{total_tf_pos} ({bf16_pct:.2f}%)"
    )
    if pct < 90.0:
        print("FAIL: teacher-forced agreement below 90% threshold!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
