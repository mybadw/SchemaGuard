"""Audit real JSON-Schema-to-Grammar compilers with SchemaGuard Static Hazard Analyzer.

Demonstrates RQ4a (zero-inference static hazard detection) across:
  1. Official llama.cpp JSON-Schema-to-GBNF reference compiler (pinned upstream converter)
  2. node-llama-cpp GbnfJsonObjectSchema subset behavior (forced-key coercion bug)
  3. SchemaGuard controlled GBNF variants (omit_last, omit_first, omit_free, nullable_last, nullable_first)
  4. Nested object & multi-field additive schema evolutions
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemaguard.grammar import build_gbnf, build_json_schema
from schemaguard.hazard_analyzer import analyze_schema_evolution


def load_llamacpp_converter(prior_root: Path):
    ref_path = prior_root / "data" / "llama_cpp_schema_reference.py"
    if not ref_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("llama_cpp_schema_reference", ref_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    prior_root = Path(r"./prior_archive")
    llama_mod = load_llamacpp_converter(prior_root)

    # Representative records for each evolution regime
    rec_flat = {
        "core": [{"name": "company", "description": "merchant"}, {"name": "date", "description": "date"}],
        "extensions": [{"name": "total", "description": "total"}],
        "nested_wrapper": None,
    }
    rec_multi = {
        "core": [{"name": "city", "description": "city"}],
        "extensions": [{"name": "date", "description": "date"}, {"name": "restaurant_name", "description": "name"}],
        "nested_wrapper": None,
    }
    rec_nested = {
        "core": [{"name": "company", "description": "merchant"}, {"name": "date", "description": "date"}],
        "extensions": [{"name": "total", "description": "total"}],
        "nested_wrapper": {"name": "payment", "description": "payment", "child_field": "total"},
    }

    v1_flat = build_json_schema(rec_flat, "legacy")
    v1_multi = build_json_schema(rec_multi, "legacy")
    v1_nested = build_json_schema(rec_nested, "legacy")

    audit_rows: list[dict[str, Any]] = []

    cases = [
        ("flat_single", rec_flat, v1_flat, "omit_last", ["company", "date", "total"]),
        ("flat_single", rec_flat, v1_flat, "omit_first", ["company", "date", "total"]),
        ("flat_single", rec_flat, v1_flat, "omit_first", ["total", "company", "date"]),
        ("flat_single", rec_flat, v1_flat, "omit_free", ["company", "date", "total"]),
        ("flat_single", rec_flat, v1_flat, "nullable_first", ["company", "date", "total"]),
        ("flat_single", rec_flat, v1_flat, "nullable_last", ["company", "date", "total"]),
        ("flat_multi", rec_multi, v1_multi, "omit_first", ["city", "date", "restaurant_name"]),
        ("flat_multi", rec_multi, v1_multi, "omit_last", ["city", "date", "restaurant_name"]),
        ("nested_object", rec_nested, v1_nested, "omit_first", ["company", "date", "payment"]),
        ("nested_object", rec_nested, v1_nested, "omit_last", ["company", "date", "payment"]),
    ]

    for regime, rec, v1, arm, p_order in cases:
        v2 = build_json_schema(rec, arm)
        gbnf = build_gbnf(rec, arm)
        rep = analyze_schema_evolution(
            v1_schema=v1,
            v2_schema=v2,
            gbnf_text=gbnf,
            prompt_field_order=p_order,
            compiler_name=f"schemaguard_{arm}",
        )
        audit_rows.append(
            {
                "regime": regime,
                "compiler": f"schemaguard_{arm}",
                "prompt_order": p_order,
                "max_severity": rep.max_severity,
                "hazard_codes": [h.code for h in rep.hazards],
                "details": [h.summary for h in rep.hazards],
            }
        )

    # Audit official llama.cpp JSON-Schema-to-GBNF reference compiler!
    if llama_mod is not None:
        for regime, rec, v1, arm, p_order in [
            ("flat_single", rec_flat, v1_flat, "omit_first", ["company", "date", "total"]),
            ("flat_single", rec_flat, v1_flat, "omit_last", ["company", "date", "total"]),
            ("flat_multi", rec_multi, v1_multi, "omit_first", ["city", "date", "restaurant_name"]),
            ("nested_object", rec_nested, v1_nested, "omit_first", ["company", "date", "payment"]),
        ]:
            v2 = build_json_schema(rec, arm)
            conv = llama_mod.SchemaConverter(prop_order={}, allow_fetch=False, dotall=False, raw_pattern=False)
            conv.visit(v2, "")
            gbnf_ref = conv.format_grammar()
            rep = analyze_schema_evolution(
                v1_schema=v1,
                v2_schema=v2,
                gbnf_text=gbnf_ref,
                prompt_field_order=p_order,
                compiler_name=f"llama.cpp_ref({arm})",
            )
            audit_rows.append(
                {
                    "regime": regime,
                    "compiler": f"llama.cpp_ref({arm})",
                    "prompt_order": p_order,
                    "max_severity": rep.max_severity,
                    "hazard_codes": [h.code for h in rep.hazards],
                    "details": [h.summary for h in rep.hazards],
                    "parsed_key_orders": rep.grammar_key_orders,
                }
            )

    # Audit simulated node-llama-cpp GbnfJsonObjectSchema bug (treats optional key as required)
    v2_opt = build_json_schema(rec_flat, "omit_last")
    forced_gbnf = build_gbnf(rec_flat, "legacy").replace(
        '"\\"date\\"" ws ":" ws string',
        '"\\"date\\"" ws ":" ws string ws "," ws "\\"total\\"" ws ":" ws string',
    )
    rep_bug = analyze_schema_evolution(
        v1_schema=v1_flat,
        v2_schema=v2_opt,
        gbnf_text=forced_gbnf,
        prompt_field_order=["company", "date", "total"],
        compiler_name="node-llama-cpp_GbnfJsonObjectSchema",
    )
    audit_rows.append(
        {
            "regime": "flat_single",
            "compiler": "node-llama-cpp_GbnfJsonObjectSchema",
            "prompt_order": ["company", "date", "total"],
            "max_severity": rep_bug.max_severity,
            "hazard_codes": [h.code for h in rep_bug.hazards],
            "details": [h.summary for h in rep_bug.hazards],
        }
    )

    out_path = ROOT / "data" / "compiler_hazard_audit.json"
    out_path.write_text(json.dumps(audit_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in audit_rows:
        print(f"[{row['max_severity']:8s}] {row['regime']:13s} | {row['compiler']:36s} | {row['hazard_codes']}")


if __name__ == "__main__":
    main()
