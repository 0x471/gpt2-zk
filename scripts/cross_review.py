#!/usr/bin/env python3
"""Blind adversarial cross-model review harness for gpt2-zk.

Assembles a cold, self-contained review packet for a milestone gate (excluding
chat history and author rationalizations) and invokes:
  - Claude Code (`claude -p`) as an adversarial exploit-writing forger
  - OpenAI Codex (`codex exec`) as an independent math/spec/soundness auditor

Reports are written to `reviews/<gate>/{claude,codex}.md`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Each gate includes ONLY the cold spec, source, transcript, and soundness files
# relevant to that milestone. Never include chat history or author notes.
GATES: dict[str, list[str]] = {
    "gate0": [
        "docs/spec.md",
        "docs/statement.md",
    ],
    "gate1": [
        "docs/spec.md",
        "docs/statement.md",
        "crates/gpt2-model/src/**/*.rs",
        "oracles/m1_*.py",
    ],
    "gate2": [
        "docs/spec.md",
        "docs/statement.md",
        "crates/field-iop/src/lib.rs",
        "crates/field-iop/src/field.rs",
        "crates/field-iop/src/mle.rs",
        "crates/field-iop/src/sumcheck.rs",
        "crates/field-iop/src/matmul.rs",
        "oracles/m2_*.py",
    ],
    "gate3": [
        "docs/spec.md",
        "docs/statement.md",
        "crates/field-iop/src/lib.rs",
        "crates/field-iop/src/bits.rs",
        "crates/field-iop/src/nonlin.rs",
        "crates/field-iop/src/argmax.rs",
        "oracles/m3_*.py",
    ],
    "gate4": [
        "docs/spec.md",
        "crates/field-iop/src/transcript.rs",
        "crates/field-iop/src/pcs.rs",
        "docs/transcript_schedule.txt",
    ],
    "gate5": [
        "docs/spec.md",
        "docs/statement.md",
        "docs/transcript_schedule.txt",
        "crates/verifier-cli/src/**/*.rs",
        "crates/field-iop/src/**/*.rs",
    ],
    "gate6": [
        "docs/spec.md",
        "docs/statement.md",
        "docs/transcript_schedule.txt",
        "scripts/soundness_calc.py",
        "crates/verifier-cli/src/**/*.rs",
        "crates/field-iop/src/**/*.rs",
    ],
    "gate7": [
        "docs/spec.md",
        "docs/statement.md",
        "crates/verifier-cli/src/**/*.rs",
        "crates/cuda-kernels/src/**/*",
    ],
}


def resolve_files(patterns: list[str]) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for pat in patterns:
        matches = sorted(REPO_ROOT.glob(pat))
        for path in matches:
            if path.is_file() and path not in seen:
                seen.add(path)
                found.append(path)
    return found


def build_packet(gate: str, files: list[pathlib.Path]) -> str:
    parts = [
        f"# Blind Review Packet: {gate}",
        f"Generated UTC: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"Files included ({len(files)}):",
    ]
    for path in files:
        parts.append(f"- `{path.relative_to(REPO_ROOT)}`")
    parts.append("")
    for path in files:
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8", errors="replace")
        parts.append(f"===== BEGIN FILE: {rel} =====")
        parts.append(text.rstrip())
        parts.append(f"===== END FILE: {rel} =====\n")
    return "\n".join(parts)


def run_claude(
    prompt: str,
    out_file: pathlib.Path,
    model: str | None,
    effort: str,
    mode: str,
) -> tuple[str, int, str]:
    cmd = [
        "claude",
        "-p",
        "--no-session-persistence",
        "--effort",
        effort,
    ]
    if mode == "blind":
        cmd.extend(["--tools", ""])
    else:
        cmd.extend(["--permission-mode", "plan", "--tools", "Read,Grep,Glob"])
    if model:
        cmd.extend(["--model", model])

    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=False,
    )
    output = proc.stdout if proc.stdout.strip() else proc.stderr
    out_file.write_text(output, encoding="utf-8")
    return ("claude", proc.returncode, str(out_file))


def run_codex(
    prompt: str,
    out_file: pathlib.Path,
    model: str | None,
) -> tuple[str, int, str]:
    cmd = [
        "codex",
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "-C",
        str(REPO_ROOT),
        "-o",
        str(out_file),
        "-",
    ]
    if model:
        cmd.extend(["-m", model])

    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=False,
    )
    if not out_file.exists() or not out_file.read_text(encoding="utf-8").strip():
        fallback = proc.stdout or proc.stderr or f"codex exited with code {proc.returncode}"
        out_file.write_text(fallback, encoding="utf-8")
    return ("codex", proc.returncode, str(out_file))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run blind cross-model review for a gate.")
    parser.add_argument("gate", choices=sorted(GATES.keys()), help="Milestone gate to audit.")
    parser.add_argument(
        "--only",
        choices=["all", "claude", "codex"],
        default="all",
        help="Which reviewer(s) to run.",
    )
    parser.add_argument(
        "--mode",
        choices=["blind", "repo"],
        default="blind",
        help="blind = zero tool access (stdin packet only); repo = read-only repo tools.",
    )
    parser.add_argument("--claude-model", default=None, help="Optional Claude model override.")
    parser.add_argument("--claude-effort", default="high", help="Claude effort level (default: high).")
    parser.add_argument("--codex-model", default=None, help="Optional Codex model override.")
    parser.add_argument("--dry-run", action="store_true", help="Assemble packet and print stats only.")
    args = parser.parse_args()

    files = resolve_files(GATES[args.gate])
    if not files:
        print(f"ERROR: No files matched for {args.gate}: {GATES[args.gate]}", file=sys.stderr)
        return 2

    packet = build_packet(args.gate, files)
    out_dir = REPO_ROOT / "reviews" / args.gate
    out_dir.mkdir(parents=True, exist_ok=True)
    packet_file = out_dir / "packet.md"
    packet_file.write_text(packet, encoding="utf-8")

    print(
        f"[{args.gate}] Packet assembled: {len(files)} files, {len(packet.encode('utf-8')):,} bytes -> {packet_file}"
    )
    if args.dry_run:
        return 0

    claude_sys = (REPO_ROOT / "scripts/prompts/claude_forger.md").read_text(encoding="utf-8")
    codex_sys = (REPO_ROOT / "scripts/prompts/codex_auditor.md").read_text(encoding="utf-8")

    claude_prompt = f"{claude_sys}\n\n---\n\n{packet}"
    codex_prompt = f"{codex_sys}\n\n---\n\n{packet}"

    futures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        if args.only in ("all", "claude"):
            futures.append(
                pool.submit(
                    run_claude,
                    claude_prompt,
                    out_dir / "claude.md",
                    args.claude_model,
                    args.claude_effort,
                    args.mode,
                )
            )
        if args.only in ("all", "codex"):
            futures.append(
                pool.submit(
                    run_codex,
                    codex_prompt,
                    out_dir / "codex.md",
                    args.codex_model,
                )
            )

        exit_code = 0
        for fut in concurrent.futures.as_completed(futures):
            name, code, path = fut.result()
            status = "OK" if code == 0 else f"FAILED (exit {code})"
            print(f"[{args.gate}] {name}: {status} -> {path}")
            if code != 0:
                exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
