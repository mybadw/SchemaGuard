"""Comprehensive unit tests for SchemaGuard core modules."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemaguard.grammar import build_conformance_fixtures, build_gbnf, build_json_schema, build_prompt_messages
from schemaguard.hazard_analyzer import analyze_schema_evolution
from schemaguard.metrics import score_response
from schemaguard.regression_gate import evaluate_paired_gate, exact_mcnemar_one_sided_worse, holm_bonferroni


SAMPLE_FLAT = {
    "id": "sroie-flat-test1",
    "corpus": "sroie_flat",
    "regime": "flat_single",
    "group": "acme",
    "document": "doc1",
    "text": "ACME MART\nDATE: 01/02/2025\nTOTAL: 19.50",
    "core": [
        {"name": "company", "description": "merchant name", "gold": "ACME MART", "evidence": "present"},
        {"name": "date", "description": "purchase date", "gold": "01/02/2025", "evidence": "present"},
    ],
    "extensions": [
        {"name": "total", "description": "total payable", "gold": "19.50", "evidence": "present"},
    ],
    "nested_wrapper": None,
}

SAMPLE_NESTED = {
    **SAMPLE_FLAT,
    "id": "sroie-nested-test1",
    "corpus": "sroie_nested",
    "regime": "nested_object",
    "nested_wrapper": {"name": "payment", "description": "payment summary", "child_field": "total"},
}

SAMPLE_ABSENT = {
    "id": "sgd-absent-test1",
    "corpus": "sgd_mixed",
    "regime": "flat_single",
    "group": "Hotels_4",
    "document": "d2",
    "text": "Find me a hotel in Seattle.",
    "core": [{"name": "location", "description": "city", "gold": "Seattle", "evidence": "present"}],
    "extensions": [{"name": "check_in_date", "description": "check in", "gold": None, "evidence": "absent"}],
    "nested_wrapper": None,
}


class TestSchemaGuard(unittest.TestCase):
    def test_grammar_and_prompts_all_arms(self) -> None:
        arms = ["legacy", "omit_last", "omit_first", "omit_free", "nullable_last", "nullable_first"]
        for rec in (SAMPLE_FLAT, SAMPLE_NESTED):
            for arm in arms:
                schema = build_json_schema(rec, arm)
                gbnf = build_gbnf(rec, arm)
                msgs = build_prompt_messages(rec, arm, "last")
                fixtures = build_conformance_fixtures(rec, arm)
                self.assertIn("root ::=", gbnf)
                self.assertEqual(schema["type"], "object")
                self.assertEqual(len(msgs), 2)
                self.assertGreaterEqual(len(fixtures), 2)

    def test_static_hazard_analyzer_detects_lockin_and_coercion(self) -> None:
        v1 = build_json_schema(SAMPLE_FLAT, "legacy")
        v2_first = build_json_schema(SAMPLE_FLAT, "omit_first")
        gbnf_first = build_gbnf(SAMPLE_FLAT, "omit_first")
        rep_mismatch = analyze_schema_evolution(
            v1, v2_first, gbnf_text=gbnf_first, prompt_field_order=["company", "date", "total"]
        )
        self.assertTrue(rep_mismatch.projection_compatible)
        self.assertEqual(rep_mismatch.max_severity, "HIGH")
        self.assertIn("PREFIX_BRANCH_LOCKIN_OPT_REQ", [h.code for h in rep_mismatch.hazards])

        # Order-free should have zero lock-in hazards
        gbnf_free = build_gbnf(SAMPLE_FLAT, "omit_free")
        rep_free = analyze_schema_evolution(
            v1, build_json_schema(SAMPLE_FLAT, "omit_free"), gbnf_text=gbnf_free, prompt_field_order=["company", "date", "total"]
        )
        self.assertEqual(rep_free.max_severity, "NONE")

        # Coercion bug
        v2_last = build_json_schema(SAMPLE_FLAT, "omit_last")
        buggy_gbnf = build_gbnf(SAMPLE_FLAT, "legacy").replace(
            '"\\"date\\"" ws ":" ws string',
            '"\\"date\\"" ws ":" ws string ws "," ws "\\"total\\"" ws ":" ws string',
        )
        rep_bug = analyze_schema_evolution(v1, v2_last, gbnf_text=buggy_gbnf, compiler_name="buggy_compiler")
        self.assertEqual(rep_bug.max_severity, "CRITICAL")
        self.assertIn("OPTIONAL_COERCED_TO_REQUIRED", [h.code for h in rep_bug.hazards])

    def test_4d_metrics_flat_nested_nullable_and_absent(self) -> None:
        # Valid omission on flat omit_first
        s_omit = score_response(SAMPLE_FLAT, "omit_first", '{"company":"ACME MART","date":"01/02/2025"}')
        self.assertTrue(s_omit["valid"])
        self.assertTrue(s_omit["legacy_exact"])
        self.assertTrue(s_omit["any_grounded_omission"])
        self.assertFalse(s_omit["whole_record_exact"])

        # Valid null omission on nullable_first
        s_null = score_response(SAMPLE_FLAT, "nullable_first", '{"total":null,"company":"ACME MART","date":"01/02/2025"}')
        self.assertTrue(s_null["valid"])
        self.assertTrue(s_null["any_grounded_omission"])

        # Exact nested object
        s_nest = score_response(
            SAMPLE_NESTED, "omit_last", '{"company":"ACME MART","date":"01/02/2025","payment":{"total":"19.50"}}'
        )
        self.assertTrue(s_nest["valid"])
        self.assertTrue(s_nest["whole_record_exact"])

        # Unsupported insertion on absent record
        s_hallu = score_response(SAMPLE_ABSENT, "nullable_last", '{"location":"Seattle","check_in_date":"tomorrow"}')
        self.assertTrue(s_hallu["valid"])
        self.assertTrue(s_hallu["any_unsupported_insertion"])
        self.assertFalse(s_hallu["whole_record_exact"])

        # Correct absence on absent record with null
        s_abs_ok = score_response(SAMPLE_ABSENT, "nullable_last", '{"location":"Seattle","check_in_date":null}')
        self.assertTrue(s_abs_ok["valid"])
        self.assertFalse(s_abs_ok["any_unsupported_insertion"])
        self.assertTrue(s_abs_ok["whole_record_exact"])

    def test_statistical_regression_gate_catches_silent_tradeoff(self) -> None:
        # Construct 40 paired records (20 present + 20 absent):
        # Baseline (omit_last): 0/20 grounded omissions, 10/20 unsupported insertions
        # Candidate (omit_first): 18/20 grounded omissions, 0/20 unsupported insertions
        # Notice aggregate accuracy IMPROVES slightly or looks misleading, yet SchemaGuard REJECTS!
        recs = {}
        base = {}
        cand = {}
        for i in range(20):
            rid = f"p-{i}"
            recs[rid] = {**SAMPLE_FLAT, "id": rid}
            base[rid] = score_response(recs[rid], "omit_last", '{"company":"ACME MART","date":"01/02/2025","total":"19.50"}')
            cand_raw = (
                '{"company":"ACME MART","date":"01/02/2025"}'
                if i < 18
                else '{"total":"19.50","company":"ACME MART","date":"01/02/2025"}'
            )
            cand[rid] = score_response(recs[rid], "omit_first", cand_raw)

        for i in range(20):
            rid = f"a-{i}"
            recs[rid] = {**SAMPLE_ABSENT, "id": rid}
            base_raw = '{"location":"Seattle","check_in_date":"Friday"}' if i < 10 else '{"location":"Seattle"}'
            base[rid] = score_response(recs[rid], "omit_last", base_raw)
            cand[rid] = score_response(recs[rid], "omit_first", '{"location":"Seattle"}')

        dec = evaluate_paired_gate(base, cand, recs, alpha=0.05)
        self.assertEqual(dec.decision, "REJECT")
        self.assertIn("grounded_omission", dec.failed_endpoints)
        self.assertNotIn("unsupported_insertion", dec.failed_endpoints)
        self.assertLess(exact_mcnemar_one_sided_worse(18, 0), 1e-4)
        self.assertEqual(len(holm_bonferroni([0.001, 0.2, 0.5])), 3)


if __name__ == "__main__":
    unittest.main()
