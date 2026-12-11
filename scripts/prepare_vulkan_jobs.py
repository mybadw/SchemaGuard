"""Prepare deterministic Vulkan runner job manifests from sealed SchemaGuard benchmarks.

Generates exact chat-formatted prompts (for Qwen3, SmolLM2, Qwen2.5, Llama-3.1),
GBNF grammars with conformance fixtures, and candidate first keys for the
Logit-Level Prefix-Branch Lock-in Probe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemaguard.grammar import build_conformance_fixtures, build_gbnf, build_prompt_messages


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def format_prompt_for_family(messages: list[dict[str, str]], family: str) -> str:
    sys_msg = messages[0]["content"]
    usr_msg = messages[1]["content"]
    if family == "qwen3":
        return (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    if family in ("smol", "qwen25"):
        return (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    if family == "llama3":
        return (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_msg}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{usr_msg}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    if family == "gemma":
        return (
            f"<bos><start_of_turn>user\n{sys_msg}\n\n{usr_msg}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    raise ValueError(f"Unsupported chat family: {family}")


def parse_arms(spec: str) -> list[tuple[str, str]]:
    if spec == "smoke":
        return [
            ("legacy", "last"),
            ("omit_last", "last"),
            ("omit_first", "last"),
            ("omit_first", "first"),
            ("omit_free", "last"),
            ("nullable_last", "last"),
            ("nullable_first", "last"),
        ]
    if spec == "full":
        return [
            ("legacy", "last"),
            ("omit_last", "last"),
            ("omit_first", "last"),
            ("omit_first", "first"),
            ("omit_free", "last"),
            ("nullable_last", "last"),
            ("nullable_first", "last"),
            ("nullable_first", "first"),
        ]
    out: list[tuple[str, str]] = []
    for tok in spec.split(","):
        a, p = tok.strip().split(":")
        out.append((a, p))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Vulkan job JSON for run_vulkan.mjs")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--family", required=True, choices=["qwen3", "smol", "qwen25", "llama3", "gemma"])
    parser.add_argument("--arms", default="smoke")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    records = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    arm_specs = parse_arms(args.arms)

    grammars: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for rec in records:
        core_keys = [f["name"] for f in rec["core"]]
        nested = rec.get("nested_wrapper")
        added_keys = [nested["name"]] if nested else [f["name"] for f in rec["extensions"]]
        probe_keys = core_keys + added_keys

        arm_entries: list[dict[str, Any]] = []
        for arm, pord in arm_specs:
            gbnf = build_gbnf(rec, arm)
            ghash = sha256_str(gbnf)
            if ghash not in grammars:
                fixtures = {txt: ok for txt, ok, _ in build_conformance_fixtures(rec, arm)}
                grammars[ghash] = {"source": gbnf, "fixtures": fixtures}
            msgs = build_prompt_messages(rec, arm, prompt_order=pord)
            prompt = format_prompt_for_family(msgs, args.family)
            arm_entries.append(
                {
                    "arm": arm,
                    "prompt_order": pord,
                    "grammar_hash": ghash,
                    "prompt": prompt,
                }
            )
        rows.append(
            {
                "id": rec["id"],
                "corpus": rec["corpus"],
                "regime": rec["regime"],
                "group": rec["group"],
                "probe_keys": probe_keys,
                "arms": arm_entries,
            }
        )

    payload = {
        "dataset": args.dataset.name,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "family": args.family,
        "context": args.context,
        "max_tokens": args.max_tokens,
        "grammars": grammars,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(rows)} rows x {len(arm_specs)} arms ({len(grammars)} unique grammars) -> {args.out}")


if __name__ == "__main__":
    main()
