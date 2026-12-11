# SchemaGuard Replication Package (JSS 2026)

Artifact for: *SchemaGuard: Detecting and Mitigating Silent Semantic Regressions under Backward-Compatible JSON Schema Evolution in Constrained LLM Decoding*.

## Contents
- `schemaguard/` — Core Python library (`grammar.py`, `hazard_analyzer.py`, `metrics.py`, `regression_gate.py`, `benchmarks.py`).
- `tests/test_schemaguard.py` — Automated unit tests.
- `data/` — Sealed 498-instance main benchmark (`jss_main_498.jsonl`), SHA-256 `manifest.json`, and `compiler_hazard_audit.json`.
- `runs_jss498/` — All 17,430 sealed model outputs with native first-key logit probes (`*.jsonl`) and SHA-256 seals (`*.seal.json`).
- `results_jss498/` — Reproducible RQ1–RQ4 tables (`rq1_rq2_summary.csv`, `rq4_gate_decisions.json`, `jss_tables.md`, `jss_stats.json`).
- `figures_jss498/` — Publication-grade 300-DPI PDF & PNG Figures 1–5.
- `scripts/` — Inference (`run_vulkan.mjs`, `run_inference.py`), evaluation, table generation, and plotting scripts.

## Offline Verification (No GPU Required)
```bash
pip install -r requirements.txt
python tests/test_schemaguard.py -v
python scripts/evaluate_results.py --data-dir data --runs-dir runs_jss498 --out-dir results_rechecked
python scripts/generate_jss_tables.py --results-dir results_rechecked --data-dir data
python scripts/plot_jss_figures.py --summary-csv results_rechecked/rq1_rq2_summary.csv --out-dir figures_rechecked
```
