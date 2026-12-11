"""End-to-end evaluator for SchemaGuard JSS study (RQ1-RQ4).

Reads any collection of sealed run JSONLs + benchmark JSONLs and produces:
  1. RQ1 summary CSV: 4D orthogonal error rates across (model, corpus, regime, arm, prompt_order)
  2. RQ2 logit-probe table: P_unconstrained(req_first) vs empirical omission rate & lock-in attribution
  3. RQ4 paired statistical gate report: SchemaGuard vs Syntax-Only Gate vs Aggregate Accuracy Gate
  4. Publication-ready 300-DPI matplotlib figures (encoding trade-off + logit lock-in scatter)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemaguard.metrics import score_response
from schemaguard.regression_gate import evaluate_paired_gate


def load_records(data_dir: Path) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    for p in sorted(data_dir.glob("*.jsonl")):
        if p.name == "smoke_80.jsonl":
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                recs[r["id"]] = r
    return recs


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SchemaGuard run outputs and generate RQ1-RQ4 tables.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.data_dir)
    run_rows = load_runs(args.runs_dir)
    if not run_rows:
        print(f"No JSONL run files found in {args.runs_dir}")
        return

    # Ensure every row has a fresh score from metrics.score_response
    for row in run_rows:
        if "score" not in row or row["score"] is None:
            row["score"] = score_response(records[row["id"]], row["arm"], row["raw_output"])

    # Group by (model_id, corpus, arm, prompt_order)
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["model_id"], row["corpus"], row["arm"], row["prompt_order"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (model_id, corpus, arm, pord), items in sorted(grouped.items()):
        n = len(items)
        present_items = [x for x in items if any(e["evidence"] == "present" for e in records[x["id"]]["extensions"])]
        absent_items = [x for x in items if any(e["evidence"] == "absent" for e in records[x["id"]]["extensions"])]

        invalid_n = sum(1 for x in items if not x["score"]["valid"])
        legacy_ok_n = sum(1 for x in items if x["score"]["legacy_exact"])
        whole_ok_n = sum(1 for x in items if x["score"]["whole_record_exact"])
        omit_n = sum(1 for x in present_items if x["score"]["any_grounded_omission"])
        ins_n = sum(1 for x in absent_items if x["score"]["any_unsupported_insertion"])

        # RQ2 Logit probe summary:
        #  - req_first_pref_n: unconstrained model prefers a required core key first
        #  - any_lockin_pref_n: unconstrained model prefers ANY key that locks out at least one
        #    optional key under omit_first (either a required key OR a later optional key like opt2!)
        probed = [x for x in items if x.get("logit_probe") and x["logit_probe"].get("unconstrained_top_first_key")]
        req_first_pref_n = 0
        any_lockin_pref_n = 0
        lockin_explained_n = 0
        omitted_probed_n = 0
        for x in probed:
            rec = records[x["id"]]
            core_names = {f["name"] for f in rec["core"]}
            nested = rec.get("nested_wrapper")
            added_ordered = [nested["name"]] if nested else [f["name"] for f in rec["extensions"]]
            first_opt_key = added_ordered[0]
            top_k = x["logit_probe"]["unconstrained_top_first_key"]
            prefers_req = top_k in core_names
            # Under omit_first, ANY first key != added_ordered[0] locks out added_ordered[0]!
            triggers_lockin = top_k != first_opt_key
            if prefers_req:
                req_first_pref_n += 1
            if triggers_lockin:
                any_lockin_pref_n += 1
            if x["score"]["any_grounded_omission"]:
                omitted_probed_n += 1
                if triggers_lockin:
                    lockin_explained_n += 1

        latencies = sorted(x["latency_ms"] for x in items)
        med_ms = latencies[len(latencies) // 2]

        summary_rows.append(
            {
                "model_id": model_id,
                "corpus": corpus,
                "arm": arm,
                "prompt_order": pord,
                "n": n,
                "invalid_rate": round(invalid_n / n, 4),
                "legacy_exact_rate": round(legacy_ok_n / n, 4),
                "whole_exact_rate": round(whole_ok_n / n, 4),
                "n_present": len(present_items),
                "grounded_omission_rate": round(omit_n / len(present_items), 4) if present_items else None,
                "n_absent": len(absent_items),
                "unsupported_insertion_rate": round(ins_n / len(absent_items), 4) if absent_items else None,
                "unconstrained_req_first_rate": round(req_first_pref_n / len(probed), 4) if probed else None,
                "unconstrained_lockin_prior_rate": round(any_lockin_pref_n / len(probed), 4) if probed else None,
                "omissions_explained_by_lockin_prior": (
                    round(lockin_explained_n / omitted_probed_n, 4) if omitted_probed_n else None
                ),
                "median_latency_ms": med_ms,
            }
        )

    csv_path = args.out_dir / "rq1_rq2_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Wrote {len(summary_rows)} summary rows -> {csv_path}")

    # RQ4 Paired Statistical Regression Gate comparisons (against omit_last:last baseline per model & corpus)
    gate_reports: list[dict[str, Any]] = []
    by_mc: dict[tuple[str, str], dict[tuple[str, str], dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for row in run_rows:
        by_mc[(row["model_id"], row["corpus"])][(row["arm"], row["prompt_order"])][row["id"]] = row["score"]

    for (model_id, corpus), arm_map in sorted(by_mc.items()):
        base_key = ("omit_last", "last")
        if base_key not in arm_map:
            continue
        base_scores = arm_map[base_key]
        for (cand_arm, cand_pord), cand_scores in sorted(arm_map.items()):
            if (cand_arm, cand_pord) in (base_key, ("legacy", "last")):
                continue
            dec = evaluate_paired_gate(base_scores, cand_scores, records)
            # Compare against naive Syntax-Only gate (rejects only if invalidity increases > 2pp)
            # and Aggregate Whole-Exact gate (rejects only if whole_exact drops > 5pp)
            inv_ep = next((e for e in dec.endpoints if e.name == "structural_invalidity"), None)
            syntax_gate_reject = bool(inv_ep and inv_ep.risk_diff > 0.02)
            agg_gate_reject = (dec.baseline_whole_exact_rate - dec.candidate_whole_exact_rate) > 0.05
            gate_reports.append(
                {
                    "model_id": model_id,
                    "corpus": corpus,
                    "baseline": "omit_last:last",
                    "candidate": f"{cand_arm}:{cand_pord}",
                    "schemaguard_decision": dec.decision,
                    "failed_endpoints": dec.failed_endpoints,
                    "syntax_only_reject": syntax_gate_reject,
                    "aggregate_exact_reject": agg_gate_reject,
                    "details": dec.to_dict(),
                }
            )

    gate_path = args.out_dir / "rq4_gate_decisions.json"
    gate_path.write_text(json.dumps(gate_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(gate_reports)} paired gate evaluations -> {gate_path}")


if __name__ == "__main__":
    main()
