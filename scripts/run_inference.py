"""Unified Constrained-Decoding Runner + Logit-Level Prefix-Branch Lock-in Probe.

Supports Hugging Face Transformers + XGrammar (CUDA/CPU) across arbitrary model scales
(1B, 4B, 8B, 14B in bf16 or 8-bit quantization).

Key scientific capabilities:
  1. Evaluates all backward-compatible schema arms:
       legacy, omit_last, omit_first, omit_free, nullable_last, nullable_first
     across both prompt_order in ('last', 'first').
  2. Built-in Logit-Level Prefix-Branch Lock-in Probe (--probe-logits):
       Computes unconstrained next-token/sequence log-probabilities for competing
       first keys right after the opening '{' token (e.g., '"total"' vs '"company"'),
       quantifying whether an omission was caused by grammar prefix-branch lock-in
       rather than unconstrained omission preference.
  3. Crash-safe resumable JSONL output + SHA-256 sealing (.seal.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemaguard.grammar import build_gbnf, build_prompt_messages
from schemaguard.metrics import score_response


DEFAULT_ARMS = [
    ("legacy", "last"),
    ("omit_last", "last"),
    ("omit_first", "last"),
    ("omit_first", "first"),
    ("omit_free", "last"),
    ("nullable_last", "last"),
    ("nullable_first", "last"),
    ("nullable_first", "first"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]], model_id: str) -> str:
    """Apply tokenizer chat template cleanly, disabling Qwen3 thinking blocks for direct JSON extraction."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if "qwen3" in model_id.lower():
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
            if not prompt.rstrip().endswith("</think>"):
                prompt = prompt + "<think>\n\n</think>\n\n"
            return prompt
    return tokenizer.apply_chat_template(messages, **kwargs)


def probe_first_key_logprobs(
    model: Any,
    tokenizer: Any,
    prompt_ids: Any,
    candidate_keys: list[str],
) -> dict[str, Any]:
    """Measure unconstrained sequence log-probability of emitting each candidate key right after '{'.

    Computes log P( '"{key}":' | prompt + '{' ) under the raw (unmasked) model logits.
    This isolates the model's unconstrained key-ordering prior from XGrammar's FSM masking.
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    open_ids = tokenizer.encode("{", add_special_tokens=False)
    base_prefix = torch.cat(
        [prompt_ids, torch.tensor([open_ids], dtype=torch.long, device=device)], dim=1
    )

    scores: dict[str, float] = {}
    with torch.no_grad():
        for key in candidate_keys:
            key_str = f'"{key}":'
            key_ids = tokenizer.encode(key_str, add_special_tokens=False)
            if not key_ids:
                scores[key] = float("-inf")
                continue
            full_ids = torch.cat(
                [base_prefix, torch.tensor([key_ids], dtype=torch.long, device=device)], dim=1
            )
            out = model(input_ids=full_ids)
            logits = out.logits[0]  # [seq_len, vocab]
            start_pos = base_prefix.shape[1] - 1
            log_prob = 0.0
            for idx, tid in enumerate(key_ids):
                step_lp = F.log_softmax(logits[start_pos + idx].float(), dim=-1)[tid].item()
                log_prob += step_lp
            scores[key] = round(log_prob, 5)

    # Convert log-probs among candidate keys into normalized softmax probabilities
    valid_vals = [v for v in scores.values() if math.isfinite(v)]
    probs: dict[str, float] = {}
    if valid_vals:
        mx = max(valid_vals)
        exps = {k: math.exp(v - mx) if math.isfinite(v) else 0.0 for k, v in scores.items()}
        denom = sum(exps.values()) or 1.0
        probs = {k: round(v / denom, 6) for k, v in exps.items()}

    top_key = max(probs.items(), key=lambda kv: kv[1])[0] if probs else None
    return {
        "candidate_logprobs": scores,
        "candidate_probs": probs,
        "unconstrained_top_first_key": top_key,
    }


def run_xgrammar_experiment(
    model_id: str,
    dataset_path: Path,
    out_path: Path,
    arm_specs: list[tuple[str, str]],
    max_new_tokens: int = 256,
    probe_logits: bool = True,
    load_in_8bit: bool = False,
    limit: int | None = None,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import xgrammar as xgr

    records = load_jsonl(dataset_path)
    if limit is not None:
        records = records[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[str, str, str]] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            completed.add((row["id"], row["arm"], row["prompt_order"]))

    print(f"[SchemaGuard] Loading tokenizer & model: {model_id} (8bit={load_in_8bit})")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if load_in_8bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()

    vocab_size = model.config.vocab_size
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    compiler = xgr.GrammarCompiler(tokenizer_info)
    compiled_cache: dict[str, Any] = {}

    def _get_compiled(gbnf_str: str) -> Any:
        h = hashlib.sha256(gbnf_str.encode("utf-8")).hexdigest()
        if h not in compiled_cache:
            compiled_cache[h] = compiler.compile_grammar(gbnf_str)
        return compiled_cache[h]

    total_jobs = len(records) * len(arm_specs)
    done_now = len(completed)
    print(f"[SchemaGuard] Dataset={dataset_path.name} ({len(records)} rows), Arms={len(arm_specs)}, Completed={done_now}/{total_jobs}")

    device = next(model.parameters()).device
    t_start = time.perf_counter()

    with out_path.open("a", encoding="utf-8", newline="\n") as fout:
        for r_idx, rec in enumerate(records):
            core_keys = [f["name"] for f in rec["core"]]
            nested = rec.get("nested_wrapper")
            added_keys = [nested["name"]] if nested else [f["name"] for f in rec["extensions"]]
            probe_keys = core_keys + added_keys

            for arm, prompt_order in arm_specs:
                key_tuple = (rec["id"], arm, prompt_order)
                if key_tuple in completed:
                    continue

                messages = build_prompt_messages(rec, arm, prompt_order=prompt_order)
                prompt_text = format_chat_prompt(tokenizer, messages, model_id)
                gbnf_text = build_gbnf(rec, arm)
                compiled = _get_compiled(gbnf_text)

                inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
                prompt_len = int(inputs["input_ids"].shape[1])

                logit_probe_data = None
                if probe_logits and arm != "legacy":
                    logit_probe_data = probe_first_key_logprobs(model, tokenizer, inputs["input_ids"], probe_keys)

                xgr_proc = xgr.contrib.hf.LogitsProcessor(compiled)
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        logits_processor=[xgr_proc],
                        pad_token_id=tokenizer.eos_token_id,
                    )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                new_ids = gen_ids[0][prompt_len:]
                gen_tokens = int(new_ids.shape[0])
                raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                hit_cap = gen_tokens >= max_new_tokens

                score = score_response(rec, arm, raw_text)
                row_out = {
                    "id": rec["id"],
                    "corpus": rec["corpus"],
                    "regime": rec["regime"],
                    "group": rec["group"],
                    "model_id": model_id,
                    "arm": arm,
                    "prompt_order": prompt_order,
                    "prompt_tokens": prompt_len,
                    "generated_tokens": gen_tokens,
                    "hit_token_cap": hit_cap,
                    "latency_ms": elapsed_ms,
                    "raw_output": raw_text,
                    "score": score,
                    "logit_probe": logit_probe_data,
                }
                fout.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                fout.flush()
                completed.add(key_tuple)
                done_now += 1

            if (r_idx + 1) % 10 == 0 or (r_idx + 1) == len(records):
                el = time.perf_counter() - t_start
                print(f"  Progress: {r_idx+1}/{len(records)} records ({done_now}/{total_jobs} calls) in {el:.1f}s")

    # Write provenance seal
    seal = {
        "model_id": model_id,
        "dataset": str(dataset_path.name),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "output_file": out_path.name,
        "output_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "total_calls": len(completed),
        "max_new_tokens": max_new_tokens,
        "load_in_8bit": load_in_8bit,
        "probe_logits": probe_logits,
        "arms": arm_specs,
    }
    seal_path = out_path.with_suffix(".seal.json")
    seal_path.write_text(json.dumps(seal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SchemaGuard] Completed & sealed -> {seal_path}")


def parse_arms(spec: str) -> list[tuple[str, str]]:
    if spec == "default":
        return list(DEFAULT_ARMS)
    if spec == "smoke":
        return [
            ("legacy", "last"),
            ("omit_last", "last"),
            ("omit_first", "last"),
            ("omit_free", "last"),
            ("nullable_last", "last"),
            ("nullable_first", "last"),
        ]
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        arm, pord = item.strip().split(":")
        out.append((arm, pord))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="SchemaGuard Unified Constrained Decoding & Logit Probe Runner")
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to sealed benchmark JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--arms", default="default", help="'default', 'smoke', or comma list like 'omit_last:last,omit_first:last'")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-probe-logits", action="store_true", help="Disable unconstrained first-key logit probing")
    parser.add_argument("--load-in-8bit", action="store_true", help="Use bitsandbytes 8-bit quantization (for 14B on 24GB 4090)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of records")
    args = parser.parse_args()

    run_xgrammar_experiment(
        model_id=args.model,
        dataset_path=args.dataset,
        out_path=args.out,
        arm_specs=parse_arms(args.arms),
        max_new_tokens=args.max_new_tokens,
        probe_logits=not args.no_probe_logits,
        load_in_8bit=args.load_in_8bit,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
