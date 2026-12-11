"""Generate publication-grade 300-DPI PDF & PNG figures for the SchemaGuard JSS paper.

Figures generated:
  1. fig1_lockin_mechanism.pdf/.png  — Schematic of Deterministic Prefix-Branch Lock-in FSM
  2. fig2_encoding_tradeoff.pdf/.png — RQ1: Symmetric Trade-off (Grounded Omission vs Unsupported Insertion across arms)
  3. fig3_logit_probe.pdf/.png       — RQ2: Logit-Level Prefix-Branch Lock-in Attribution (P_unconstrained(req_first) vs Omission Rate)
  4. fig4_scaling_regimes.pdf/.png   — RQ3: Scaling Trajectory (1.7B -> 4B -> 8B across Flat, Nested, Multi-Field, Mixed)
  5. fig5_gate_comparison.pdf/.png   — RQ4: SchemaGuard vs Syntax-Only vs Aggregate Gates (Recall & Specificity)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "omit_last": "#1b6ca8",
    "omit_first": "#c84b31",
    "omit_free": "#2d6a4f",
    "nullable_last": "#7b2cbf",
    "nullable_first": "#e07a5f",
    "legacy": "#6c757d",
}


def plot_fig1_mechanism(fig_dir: Path) -> None:
    """Clean vector schematic of Deterministic Prefix-Branch Lock-in in Fixed-Order GBNF."""
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f8f9fa", ec="#343a40", lw=1.4, fontsize=8.4, tc="#212529", bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc, weight="bold" if bold else "normal",
            linespacing=1.35,
        )

    ax.text(6.3, 4.35, "Deterministic Prefix-Branch Lock-in under Fixed-Order Optional-Key Grammar",
            ha="center", va="center", fontsize=11.5, weight="bold", color="#1d3557")

    # Start state
    box(0.15, 1.55, 2.35, 1.35,
        'Prompt & Document\nFields: company, date,\n  total (optional)\nOutput starts: "{"',
        fc="#e9ecef", ec="#495057")

    # Branch decision
    box(3.0, 1.62, 2.4, 1.2,
        'FSM Choice at "{"\nLegal next keys:\n"total"  OR  "company"',
        fc="#fff3cd", ec="#d97706", bold=True)

    # Top path: total first
    box(6.7, 2.8, 2.65, 1.1,
        'Branch 1 (Include)\n"total" -> "company"\n-> "date" -> "}"',
        fc="#d8f3dc", ec="#2d6a4f")
    box(9.85, 2.8, 2.55, 1.1,
        'Exact Extraction\nValid JSON = YES\nTotal Present = YES',
        fc="#b7e4c7", ec="#1b4332", bold=True)

    # Bottom path: company first -> LOCK-IN!
    box(6.7, 0.45, 2.65, 1.15,
        'Branch 2 (Omit-Locked)\n"company" -> "date" -> "}"\n"total" MASKED OUT (-inf)',
        fc="#fde2e4", ec="#c1121f")
    box(9.85, 0.45, 2.55, 1.15,
        'Silent Grounded Omission\nValid JSON = YES (100%)\nSyntax Gate = PASS (!)',
        fc="#f8d7da", ec="#9b2226", bold=True)

    # Arrows
    ax.annotate("", xy=(2.92, 2.22), xytext=(2.58, 2.22), arrowprops=dict(arrowstyle="->", lw=1.6, color="#343a40"))
    ax.annotate("", xy=(6.62, 3.35), xytext=(5.48, 2.48),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#2d6a4f", linestyle="--"))
    ax.text(5.45, 3.45, 'P("total") << 0.01', fontsize=8.0, color="#2d6a4f", weight="bold", ha="center")

    ax.annotate("", xy=(6.62, 1.02), xytext=(5.48, 1.96),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#c1121f"))
    ax.text(5.45, 0.88, 'P("company") ~ 0.99\n(unconstrained prior)', fontsize=8.0, color="#c1121f", weight="bold", ha="center")

    ax.annotate("", xy=(9.77, 3.35), xytext=(9.43, 3.35), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2d6a4f"))
    ax.annotate("", xy=(9.77, 1.02), xytext=(9.43, 1.02), arrowprops=dict(arrowstyle="->", lw=2.0, color="#c1121f"))

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_lockin_mechanism.{ext}")
    plt.close(fig)


def plot_fig2_encoding_tradeoff(rows: list[dict[str, Any]], fig_dir: Path) -> None:
    """RQ1: Grounded Omission (present) vs Unsupported Insertion (absent) across encodings."""
    # Filter prompt_order == 'last' across arms
    arms = ["omit_last", "omit_first", "omit_free", "nullable_last", "nullable_first"]
    arm_labels = ["Omit\nLast", "Omit\nFirst", "Omit\nFree", "Nullable\nLast", "Nullable\nFirst"]
    models = sorted({r["model_id"] for r in rows})
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    x = np.arange(len(arms))
    width = 0.78 / max(len(models), 1)
    palette = ["#1b6ca8", "#c84b31", "#2d6a4f", "#7b2cbf", "#e07a5f", "#457b9d"]

    # Panel A: Grounded Omission Rate on sroie_flat (or average across present corpora)
    for mi, m in enumerate(models):
        vals_omit = []
        vals_ins = []
        for a in arms:
            sub_p = [
                float(r["grounded_omission_rate"]) * 100
                for r in rows
                if r["model_id"] == m and r["arm"] == a and r["prompt_order"] == "last"
                and r["grounded_omission_rate"] not in ("", None)
            ]
            sub_a = [
                float(r["unsupported_insertion_rate"]) * 100
                for r in rows
                if r["model_id"] == m and r["arm"] == a and r["prompt_order"] == "last"
                and r["unsupported_insertion_rate"] not in ("", None)
            ]
            vals_omit.append(np.mean(sub_p) if sub_p else 0.0)
            vals_ins.append(np.mean(sub_a) if sub_a else 0.0)
        offset = (mi - (len(models) - 1) / 2) * width
        axes[0].bar(x + offset, vals_omit, width=width * 0.92, label=m, color=palette[mi % len(palette)])
        axes[1].bar(x + offset, vals_ins, width=width * 0.92, label=m, color=palette[mi % len(palette)])

    axes[0].set_title("(a) Grounded Omission Rate (Evidence Present)")
    axes[1].set_title("(b) Unsupported Insertion Rate (Evidence Absent)")
    axes[0].set_ylabel("Error Rate (%)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_encoding_tradeoff.{ext}")
    plt.close(fig)


def plot_fig3_logit_probe(rows: list[dict[str, Any]], fig_dir: Path) -> None:
    """RQ2: Unconstrained lock-in key prior vs Grounded Omission Rate under omit_first."""
    col_x = "unconstrained_lockin_prior_rate" if (rows and "unconstrained_lockin_prior_rate" in rows[0]) else "unconstrained_req_first_rate"
    pts = [
        r for r in rows
        if r["arm"] == "omit_first"
        and r.get(col_x) not in ("", None)
        and r["grounded_omission_rate"] not in ("", None)
    ]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    models = sorted({r["model_id"] for r in pts})
    palette = ["#1b6ca8", "#c84b31", "#2d6a4f", "#7b2cbf", "#e07a5f"]
    markers = ["o", "s", "^", "D", "P"]

    all_x, all_y = [], []
    for mi, m in enumerate(models):
        sub = [r for r in pts if r["model_id"] == m]
        xs = [float(r[col_x]) * 100 for r in sub]
        ys = [float(r["grounded_omission_rate"]) * 100 for r in sub]
        all_x.extend(xs)
        all_y.extend(ys)
        ax.scatter(xs, ys, s=68, alpha=0.88, color=palette[mi % len(palette)],
                   marker=markers[mi % len(markers)], label=m, edgecolors="white", linewidth=0.6)

    if len(all_x) >= 3:
        r_val = float(np.corrcoef(all_x, all_y)[0, 1])
        ax.text(4, 93, f"Pearson r = {r_val:.3f} (n = {len(all_x)} cells)", fontsize=9.0,
                weight="bold", color="#1d3557",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#adb5bd"))

    ax.plot([0, 100], [0, 100], linestyle="--", color="#6c757d", linewidth=1.1, label="y = x (exact lock-in)")
    ax.set_xlim(-3, 105)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Unconstrained Prior Selecting a Locking Key First (%)")
    ax.set_ylabel("Observed Grounded Omission Rate under omit_first (%)")
    ax.set_title("RQ2: Causal Link Between Unconstrained Key Prior and Grammar Lock-in")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_logit_probe.{ext}")
    plt.close(fig)


def plot_fig4_scaling_regimes(rows: list[dict[str, Any]], fig_dir: Path) -> None:
    """RQ3: Grounded Omission under omit_first (prompt_last) across models and evolution regimes."""
    corpora = ["sroie_flat", "sroie_nested", "sgd_mixed", "sgd_multi", "public_notices"]
    present_corpora = [c for c in corpora if any(r["corpus"] == c for r in rows)]
    label_map = {
        "sroie_flat": "SROIE Flat\n(1 opt)",
        "sroie_nested": "SROIE Nested\n(object)",
        "sgd_mixed": "SGD Mixed\n(1 opt)",
        "sgd_multi": "SGD Multi\n(2 opt)",
        "public_notices": "Public Notices\n(legal)",
    }
    models = sorted({r["model_id"] for r in rows})
    if not models or not present_corpora:
        return

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(present_corpora))
    width = 0.78 / max(len(models), 1)
    palette = ["#1b6ca8", "#c84b31", "#2d6a4f", "#7b2cbf", "#e07a5f"]

    for mi, m in enumerate(models):
        ys = []
        for c in present_corpora:
            match = [
                float(r["grounded_omission_rate"]) * 100
                for r in rows
                if r["model_id"] == m and r["corpus"] == c and r["arm"] == "omit_first" and r["prompt_order"] == "last"
                and r["grounded_omission_rate"] not in ("", None)
            ]
            ys.append(match[0] if match else 0.0)
        offset = (mi - (len(models) - 1) / 2) * width
        ax.bar(x + offset, ys, width=width * 0.9, label=m, color=palette[mi % len(palette)])

    ax.set_xticks(x)
    ax.set_xticklabels([label_map[c] for c in present_corpora])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Grounded Omission Rate under omit_first (%)")
    ax.set_title("RQ3: Prefix-Branch Lock-in Persists Across Model Scales and Schema Regimes", pad=28)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=8.2, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_scaling_regimes.{ext}")
    plt.close(fig)


def plot_fig5_gate_and_nullable(rows: list[dict[str, Any]], gate_json: Path, fig_dir: Path) -> None:
    """RQ4 + Mechanism 2: (a) Gate Recall & Specificity comparison; (b) Flat vs Nested Nullable Escape Trap."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel A: Gate Benchmark (from rq4_gate_decisions.json)
    if gate_json.exists():
        gates = json.loads(gate_json.read_text(encoding="utf-8"))
        harmful = [g for g in gates if g["candidate"].startswith("omit_first:") and any(e["risk_diff"] > e["budget"] for e in g["details"]["endpoints"])]
        safe = [g for g in gates if g["candidate"].startswith("omit_free:") and not any(e["risk_diff"] > e["budget"] for e in g["details"]["endpoints"])]
        nh, ns = max(len(harmful), 1), max(len(safe), 1)
        recalls = [
            sum(g["syntax_only_reject"] for g in harmful) / nh * 100,
            sum(g["aggregate_exact_reject"] for g in harmful) / nh * 100,
            sum(g["schemaguard_decision"] == "REJECT" for g in harmful) / nh * 100,
        ]
        specs = [
            sum(not g["syntax_only_reject"] for g in safe) / ns * 100,
            sum(not g["aggregate_exact_reject"] for g in safe) / ns * 100,
            sum(g["schemaguard_decision"] == "PASS" for g in safe) / ns * 100,
        ]
        labels = ["Syntax-Only\nGate", "Aggregate\nExact Gate", "SchemaGuard\n(4D McNemar)"]
        x = np.arange(len(labels))
        w = 0.34
        b1 = axes[0].bar(x - w / 2, recalls, width=w, color="#c84b31", label=f"Harmful Recall (n={len(harmful)})")
        b2 = axes[0].bar(x + w / 2, specs, width=w, color="#1b6ca8", label=f"Safe Specificity (n={len(safe)})")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, weight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylim(0, 114)
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_title("(a) RQ4: Regression Gate Detection Performance", pad=24)
        axes[0].grid(axis="y", linestyle=":", alpha=0.5)
        axes[0].legend(frameon=False, fontsize=8.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    # Panel B: Nullable Type-Prior Escape Trap (Flat string|null vs Nested object|null on SROIE)
    models = sorted({r["model_id"] for r in rows})
    short_names = [m.replace("-Q8", "").replace("-Q4", "") for m in models]
    flat_vals, nested_vals = [], []
    for m in models:
        f_m = [float(r["grounded_omission_rate"]) * 100 for r in rows if r["model_id"] == m and r["corpus"] == "sroie_flat" and r["arm"] == "nullable_last" and r["prompt_order"] == "last"]
        n_m = [float(r["grounded_omission_rate"]) * 100 for r in rows if r["model_id"] == m and r["corpus"] == "sroie_nested" and r["arm"] == "nullable_last" and r["prompt_order"] == "last"]
        flat_vals.append(f_m[0] if f_m else 0.0)
        nested_vals.append(n_m[0] if n_m else 0.0)
    x2 = np.arange(len(models))
    w2 = 0.36
    b3 = axes[1].bar(x2 - w2 / 2, flat_vals, width=w2, color="#7b2cbf", label="Flat: total (string | null)")
    b4 = axes[1].bar(x2 + w2 / 2, nested_vals, width=w2, color="#2d6a4f", label="Nested: payment ({total} | null)")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, weight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(short_names, rotation=15, ha="right")
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Grounded Omission Rate (%)")
    axes[1].set_title("(b) Nullable Type-Prior Escape Trap on Receipts", pad=24)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_gate_and_nullable.{ext}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SchemaGuard JSS figures.")
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_mechanism(args.out_dir)

    if args.summary_csv.exists():
        with args.summary_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        plot_fig2_encoding_tradeoff(rows, args.out_dir)
        plot_fig3_logit_probe(rows, args.out_dir)
        plot_fig4_scaling_regimes(rows, args.out_dir)
        plot_fig5_gate_and_nullable(rows, args.summary_csv.parent / "rq4_gate_decisions.json", args.out_dir)
        print(f"Generated 5 figures in {args.out_dir} from {len(rows)} summary rows.")
    else:
        print(f"Generated Fig 1 schematic; summary CSV not yet present at {args.summary_csv}")


if __name__ == "__main__":
    main()
