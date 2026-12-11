"""Algorithm 2: SchemaGuard Paired Multi-Dimensional Statistical Regression Gate.

Compares a candidate configuration (e.g., v2 schema/grammar/prompt/encoding) against
a baseline (e.g., v1 legacy or prior v2 serialization) on paired requests using four
orthogonal regression endpoints:
  1. Structural Invalidity (invalid rate increase)
  2. Grounded Omission (on evidence-present subset)
  3. Unsupported Insertion (on evidence-absent subset)
  4. Legacy Projection Drift (paired v1-correct -> v2-wrong vs v1-wrong -> v2-correct)

Uses exact binomial McNemar testing, Holm-Bonferroni family-wise error rate control,
and Newcombe/Wilson paired risk-difference confidence intervals (pure stdlib math,
zero external numerical dependencies).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial tail sum (b = baseline-only, c = cand-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled and capped at 1.0
    # Compute in log-space for numerical safety when n is large
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_term)
    return min(1.0, 2.0 * tail)


def exact_mcnemar_one_sided_worse(worsened: int, improved: int) -> float:
    """Exact one-sided McNemar p-value testing H1: P(worsened) > P(improved)."""
    n = worsened + improved
    if n == 0 or worsened == 0:
        return 1.0
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(worsened, n + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_term)
    return min(1.0, tail)


def paired_risk_diff_ci(n: int, worsened: int, improved: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Paired proportion difference delta = (worsened - improved) / n with Wald/Bonett-Price CI."""
    if n == 0:
        return 0.0, 0.0, 0.0
    delta = (worsened - improved) / n
    # Bonett-Price / Agresti-Min (+2) smoothed paired variance for well-behaved CIs at small/extreme counts
    n_adj = n + 2.0
    p10 = (worsened + 0.5) / n_adj
    p01 = (improved + 0.5) / n_adj
    se = math.sqrt(max(0.0, (p10 + p01 - (p10 - p01) ** 2) / n_adj))
    lo = max(-1.0, (p10 - p01) - z * se)
    hi = min(1.0, (p10 - p01) + z * se)
    return delta, lo, hi


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down FWER control."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


@dataclass
class EndpointResult:
    name: str
    n_paired: int
    baseline_rate: float
    candidate_rate: float
    worsened_count: int
    improved_count: int
    risk_diff: float  # positive means candidate is WORSE than baseline
    ci_low: float
    ci_high: float
    p_value_one_sided: float
    p_value_holm: float
    budget: float
    exceeds_budget: bool
    statistically_significant: bool
    gate_failed: bool


@dataclass
class GateDecision:
    decision: str  # "PASS", "REJECT", "WARN"
    failed_endpoints: list[str]
    warned_endpoints: list[str]
    alpha: float
    endpoints: list[EndpointResult]
    baseline_whole_exact_rate: float
    candidate_whole_exact_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "failed_endpoints": self.failed_endpoints,
            "warned_endpoints": self.warned_endpoints,
            "alpha": self.alpha,
            "baseline_whole_exact_rate": self.baseline_whole_exact_rate,
            "candidate_whole_exact_rate": self.candidate_whole_exact_rate,
            "endpoints": [asdict(e) for e in self.endpoints],
        }


def evaluate_paired_gate(
    baseline_scores: dict[str, dict[str, Any]],
    candidate_scores: dict[str, dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]],
    budgets: dict[str, float] | None = None,
    alpha: float = 0.05,
    require_significance: bool = True,
) -> GateDecision:
    """Run Algorithm 2: Paired Multi-Dimensional Statistical Regression Gate.

    Default per-dimension maximum tolerable deterioration budgets (delta = cand - base):
      - structural_invalidity: 0.02  (2 pp)
      - grounded_omission:     0.05  (5 pp)
      - unsupported_insertion: 0.05  (5 pp)
      - legacy_drift:          0.03  (3 pp)

    An endpoint FAILS the gate if:
      - risk_diff > budget AND (not require_significance or p_value_holm < alpha)
    An endpoint WARNS if:
      - risk_diff > budget but sample size is too small to establish Holm significance.
    """
    if budgets is None:
        budgets = {
            "structural_invalidity": 0.02,
            "grounded_omission": 0.05,
            "unsupported_insertion": 0.05,
            "legacy_drift": 0.03,
        }

    common_ids = sorted(set(baseline_scores.keys()) & set(candidate_scores.keys()) & set(records_by_id.keys()))
    if not common_ids:
        raise ValueError("No paired record IDs shared between baseline and candidate.")

    present_ids = [
        rid for rid in common_ids if any(e["evidence"] == "present" for e in records_by_id[rid]["extensions"])
    ]
    absent_ids = [
        rid for rid in common_ids if any(e["evidence"] == "absent" for e in records_by_id[rid]["extensions"])
    ]

    specs = [
        (
            "structural_invalidity",
            common_ids,
            lambda s: not s["valid"],
        ),
        (
            "grounded_omission",
            present_ids,
            lambda s: bool(s["any_grounded_omission"]),
        ),
        (
            "unsupported_insertion",
            absent_ids,
            lambda s: bool(s["any_unsupported_insertion"]),
        ),
        (
            "legacy_drift",
            common_ids,
            lambda s: not s["legacy_exact"],
        ),
    ]

    raw_endpoints: list[dict[str, Any]] = []
    p_vals: list[float] = []

    for name, ids, is_err in specs:
        n = len(ids)
        if n == 0:
            continue
        base_errs = sum(1 for rid in ids if is_err(baseline_scores[rid]))
        cand_errs = sum(1 for rid in ids if is_err(candidate_scores[rid]))
        worsened = sum(1 for rid in ids if (not is_err(baseline_scores[rid])) and is_err(candidate_scores[rid]))
        improved = sum(1 for rid in ids if is_err(baseline_scores[rid]) and (not is_err(candidate_scores[rid])))
        delta, lo, hi = paired_risk_diff_ci(n, worsened, improved)
        p1 = exact_mcnemar_one_sided_worse(worsened, improved)
        raw_endpoints.append(
            {
                "name": name,
                "n_paired": n,
                "baseline_rate": base_errs / n,
                "candidate_rate": cand_errs / n,
                "worsened_count": worsened,
                "improved_count": improved,
                "risk_diff": delta,
                "ci_low": lo,
                "ci_high": hi,
                "p_value_one_sided": p1,
                "budget": budgets.get(name, 0.05),
            }
        )
        p_vals.append(p1)

    p_holm_list = holm_bonferroni(p_vals)
    endpoints: list[EndpointResult] = []
    failed: list[str] = []
    warned: list[str] = []

    for ep, ph in zip(raw_endpoints, p_holm_list):
        exceeds = ep["risk_diff"] > ep["budget"]
        sig = ph < alpha
        gate_fail = exceeds and (sig or not require_significance)
        if gate_fail:
            failed.append(ep["name"])
        elif exceeds and not sig:
            warned.append(ep["name"])
        endpoints.append(
            EndpointResult(
                name=ep["name"],
                n_paired=ep["n_paired"],
                baseline_rate=ep["baseline_rate"],
                candidate_rate=ep["candidate_rate"],
                worsened_count=ep["worsened_count"],
                improved_count=ep["improved_count"],
                risk_diff=ep["risk_diff"],
                ci_low=ep["ci_low"],
                ci_high=ep["ci_high"],
                p_value_one_sided=ep["p_value_one_sided"],
                p_value_holm=ph,
                budget=ep["budget"],
                exceeds_budget=exceeds,
                statistically_significant=sig,
                gate_failed=gate_fail,
            )
        )

    base_whole = sum(1 for rid in common_ids if baseline_scores[rid]["whole_record_exact"]) / len(common_ids)
    cand_whole = sum(1 for rid in common_ids if candidate_scores[rid]["whole_record_exact"]) / len(common_ids)

    decision = "REJECT" if failed else ("WARN" if warned else "PASS")
    return GateDecision(
        decision=decision,
        failed_endpoints=failed,
        warned_endpoints=warned,
        alpha=alpha,
        endpoints=endpoints,
        baseline_whole_exact_rate=base_whole,
        candidate_whole_exact_rate=cand_whole,
    )
