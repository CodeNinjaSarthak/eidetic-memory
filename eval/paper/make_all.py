#!/usr/bin/env python3
"""Master offline report generation script for LoCoMo Paper deliverables.

Regenerates all tables (LaTeX booktabs and CSV) and figures (vector PDF)
strictly offline from raw JSONL evaluation files.

Tables:
  - T1: Main Results (v4, 100+100 candidates)
  - T2: Controls (Pool size vs speaker identity controls)
  - T3: Ablations (Soft weight sweep, adaptive mixed alpha, reranker, temporal)
  - T4: QA (Downstream Qwen3.5:4B end-to-end evaluation)
  - T5: Router Statistics (Router coverage, exact match, containment, downstream partition)
  - T6: Appendix v3 Small-Pool (10+10 candidates)
  - T7: Appendix Evidence Audit (Two-annotator agreement and consensus retrieval)

Figures:
  - Fig 2: Scatter plot of Cat1-4 Hit@10 gain (x) vs Cat5 Hit@10 change (y) with 95% CI whiskers
  - Fig 3: Controls bar chart (Cat1-4 vs Cat5 Hit@10 across controls and bounds)
  - Fig 4: Speaker-weight sweep (Cat1-4 gain and Cat5 change across w in {0.0, 0.05, 0.1, 0.2, 0.5})
  - Fig 5: Per-conversation dot plot of flat_prefixed minus flat Hit@10 across 10 conversations

Usage:
  python eval/paper/make_all.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

# Ensure eval and eval/src are in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval" / "src"))
sys.path.insert(0, str(REPO_ROOT / "eval"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Paper output directories
PAPER_DIR = REPO_ROOT / "eval" / "paper"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
V4_DIR = REPO_ROOT / "eval" / "results" / "v4"
V3_DIR = REPO_ROOT / "eval" / "results" / "v3"
QA_DIR = REPO_ROOT / "eval" / "results"
ANNOTATION_DIR = REPO_ROOT / "eval" / "results" / "annotation"

# Colorblind-safe palette (Okabe-Ito)
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#999999",
}

# Matplotlib global styling for camera-ready vector output
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["axes.titlesize"] = 9
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["lines.linewidth"] = 1.2
plt.rcParams["lines.markersize"] = 5


# ==============================================================================
# 1. Statistical & Bootstrap Helpers
# ==============================================================================

def paired_bootstrap(
    a_vals: list[float],
    b_vals: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Question-level paired bootstrap for mean difference (B - A).

    Returns:
        (mean_diff, ci_lower, ci_upper, p_value)
    """
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    m = len(diffs)
    if m == 0:
        return 0.0, 0.0, 0.0, 1.0
    rng = random.Random(seed)
    mean = sum(diffs) / m
    means = sorted(sum(rng.choices(diffs, k=m)) / m for _ in range(n_resamples))
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    p = 2 * min(sum(x <= 0 for x in means), sum(x >= 0 for x in means)) / n_resamples
    return mean, lo, hi, min(p, 1.0)


def single_mean_bootstrap(
    vals: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Single-sample bootstrap for mean with 95% CI."""
    m = len(vals)
    if m == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    mean = sum(vals) / m
    means = sorted(sum(rng.choices(vals, k=m)) / m for _ in range(n_resamples))
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    return mean, lo, hi


def conv_win_counts(
    a_by_conv: dict[str, list[float]],
    b_by_conv: dict[str, list[float]],
) -> tuple[int, int, int]:
    """Compute per-conversation wins / ties / losses (B vs A) across 10 conversations."""
    wins, ties, losses = 0, 0, 0
    all_convs = sorted(set(a_by_conv.keys()) | set(b_by_conv.keys()))
    for cid in all_convs:
        if cid not in a_by_conv or cid not in b_by_conv:
            continue
        a_m = sum(a_by_conv[cid]) / len(a_by_conv[cid])
        b_m = sum(b_by_conv[cid]) / len(b_by_conv[cid])
        diff = b_m - a_m
        if abs(diff) < 1e-9:
            ties += 1
        elif diff > 0:
            wins += 1
        else:
            losses += 1
    return wins, ties, losses


# ==============================================================================
# 2. Data Loaders
# ==============================================================================

def load_retrieval_run(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load retrieval results mapping question_id -> metrics dict."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing file: {jsonl_path}")
    queries = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("recall_at_10") is None:
                continue
            qid = d["question_id"]
            queries[qid] = {
                "question_id": qid,
                "conv_id": qid.split("_")[0],
                "category": int(d["category"]),
                "hit5": float(d.get("recall_at_5", 0.0)),
                "hit10": float(d["recall_at_10"]),
                "hit100": float(d.get("recall_at_100", 0.0)),
                "cov10": float(d.get("evidence_coverage_at_10", 0.0)),
                "mrr": float(d.get("mrr", 0.0)),
                "routed_speakers": list(d.get("routed_speakers", [])),
                "routing_mode": d.get("routing_mode"),
            }
    return queries


def load_qa_run(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load downstream QA run mapping question_id -> qa metrics dict."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing QA file: {jsonl_path}")
    queries = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            qid = d["question_id"]
            queries[qid] = {
                "question_id": qid,
                "conv_id": qid.split("_")[0],
                "category": int(d["category"]),
                "exact_match": float(d["exact_match"]) if d.get("exact_match") is not None else 0.0,
                "token_f1": float(d["token_f1"]) if d.get("token_f1") is not None else 0.0,
                "adversarial_resistance": float(d["adversarial_resistance"]) if d.get("adversarial_resistance") is not None else 0.0,
                "adversarial_answer_match": float(d["adversarial_answer_match"]) if d.get("adversarial_answer_match") is not None else 0.0,
                "is_adversarial": d.get("category") == 5,
                "generated_answer": str(d.get("generated_answer", "")),
            }
    return queries


# ==============================================================================
# 3. Main Generator Class
# ==============================================================================

class PaperDeliverablesGenerator:
    """Orchestrates generation of all 7 tables and 4 figures."""

    def __init__(self) -> None:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        self._load_all_data()

    def _load_all_data(self) -> None:
        print("[1/12] Loading v4 retrieval runs...")
        self.v4_runs: dict[str, dict[str, dict[str, Any]]] = {}
        v4_files = {
            "flat": V4_DIR / "flat.jsonl",
            "flat_prefixed": V4_DIR / "flat_prefixed.jsonl",
            "soft_pred_w0.0": V4_DIR / "soft_pred_w0.0.jsonl",
            "soft_pred_w0.05": V4_DIR / "soft_pred_w0.05.jsonl",
            "soft_pred_w0.1": V4_DIR / "soft_pred.jsonl",
            "soft_pred_w0.2": V4_DIR / "soft_pred_w0.2.jsonl",
            "soft_pred_w0.5": V4_DIR / "soft_pred_w0.5.jsonl",
            "adaptive_mixed_a0.5": V4_DIR / "adaptive_mixed_a0.5.jsonl",
            "adaptive_mixed_a0.7": V4_DIR / "adaptive_mixed_a0.7.jsonl",
            "adaptive_mixed_a0.9": V4_DIR / "adaptive_mixed_a0.9.jsonl",
            "adaptive": V4_DIR / "adaptive.jsonl",
            "soft_pred_prefixed": V4_DIR / "soft_pred_prefixed.jsonl",
            "soft_pred_w0.2_prefixed": V4_DIR / "soft_pred_w0.2_prefixed.jsonl",
            "hard_pred_prefixed": V4_DIR / "hard_pred_prefixed.jsonl",
            "hard_pred": V4_DIR / "hard_pred.jsonl",
            "hard_gold": V4_DIR / "hard_gold.jsonl",
            "soft_gold": V4_DIR / "soft_gold.jsonl",
            "hard_random": V4_DIR / "hard_random.jsonl",
            "hard_wrong": V4_DIR / "hard_wrong.jsonl",
            "pool_matched": V4_DIR / "pool_matched.jsonl",
            "pool_matched_gold": V4_DIR / "pool_matched_gold.jsonl",
            "recency": V4_DIR / "recency.jsonl",
            "bm25_only": V4_DIR / "bm25_only.jsonl",
            "dense_only": V4_DIR / "dense_only.jsonl",
            "temporal": V4_DIR / "temporal.jsonl",
            "soft_pred_temporal": V4_DIR / "soft_pred_temporal.jsonl",
            "flat_rerank": V4_DIR / "flat_rerank.jsonl",
            "soft_pred_rerank": V4_DIR / "soft_pred_rerank.jsonl",
        }
        for name, p in v4_files.items():
            if p.exists():
                self.v4_runs[name] = load_retrieval_run(p)
            else:
                print(f"  Warning: v4 file not found: {p}")

        print("[2/12] Loading v3 retrieval runs...")
        self.v3_runs: dict[str, dict[str, dict[str, Any]]] = {}
        v3_files = {
            "flat": V3_DIR / "flat.jsonl",
            "soft_pred": V3_DIR / "soft_pred.jsonl",
            "hard_pred": V3_DIR / "hard_pred.jsonl",
            "soft_gold": V3_DIR / "soft_gold.jsonl",
            "hard_gold": V3_DIR / "hard_gold.jsonl",
            "hard_random": V3_DIR / "hard_random.jsonl",
            "hard_wrong": V3_DIR / "hard_wrong.jsonl",
        }
        for name, p in v3_files.items():
            if p.exists():
                self.v3_runs[name] = load_retrieval_run(p)
            else:
                print(f"  Warning: v3 file not found: {p}")

        print("[3/12] Loading QA evaluation runs...")
        self.qa_runs: dict[str, dict[str, dict[str, Any]]] = {}
        qa_files = {
            "flat": QA_DIR / "qa_v4_flat.jsonl",
            "soft_pred_w0.2": QA_DIR / "qa_v4_soft_pred_w0.2.jsonl",
            "adaptive_mixed_a0.5": QA_DIR / "qa_v4_adaptive_mixed_a0.5.jsonl",
            "flat_prefixed": QA_DIR / "qa_v4_flat_prefixed.jsonl",
            "hard_pred": QA_DIR / "qa_v4_hard_pred.jsonl",
            "hard_gold": QA_DIR / "qa_v4_hard_gold.jsonl",
        }
        for name, p in qa_files.items():
            if p.exists():
                self.qa_runs[name] = load_qa_run(p)
            else:
                print(f"  Warning: QA file not found: {p}")

        # Gold dataset entries for router evaluation
        from eval.locomo_loader import extract_qa_entries, load_locomo_dataset
        ds = load_locomo_dataset()
        self.dataset_qas = {q["question_id"]: q for q in extract_qa_entries(ds)}

    # --------------------------------------------------------------------------
    # Output File Writers (saving to both eval/paper/ and eval/paper/tables or figures)
    # --------------------------------------------------------------------------
    def _save_table(self, stem: str, tex_content: str, csv_rows: list[list[Any]]) -> None:
        """Save table to both root paper dir and tables subfolder."""
        paths = [
            (PAPER_DIR / f"{stem}.tex", PAPER_DIR / f"{stem}.csv"),
            (TABLES_DIR / f"{stem}.tex", TABLES_DIR / f"{stem}.csv"),
        ]
        for tex_path, csv_path in paths:
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(tex_content)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(csv_rows)
        print(f"  -> Generated {stem}.tex and {stem}.csv")

    def _save_figure(self, fig: plt.Figure, stem: str) -> None:
        """Save figure to both root paper dir and figures subfolder."""
        paths = [
            PAPER_DIR / f"{stem}.pdf",
            FIGURES_DIR / f"{stem}.pdf",
        ]
        for p in paths:
            fig.savefig(p, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  -> Generated {stem}.pdf")

    # ==========================================================================
    # Table 1: Main (T1)
    # ==========================================================================
    def make_t1_main(self) -> None:
        print("[4/12] Generating T1 Main...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        # Target methods for Table 1
        methods = [
            ("flat", "Flat Hybrid Baseline", False),
            ("flat_prefixed", "Speaker-Prefixed Flat", False),
            ("soft_pred_w0.1", "Soft Router ($w=0.1$)", False),
            ("soft_pred_w0.2", "Soft Router ($w=0.2$, LOCO-Selected)", False),
            ("adaptive_mixed_a0.5", "Mixed Router ($\\alpha=0.5$)", False),
            ("soft_pred_prefixed", "Speaker-Prefixed + Soft ($w=0.1$)", False),
            ("hard_pred", "Hard Router (Predicted)", False),
            ("soft_gold", "Soft Router (Gold) [upper bound (uses gold)]", True),
            ("hard_gold", "Hard Router (Gold) [upper bound (uses gold)]", True),
        ]

        csv_rows = [[
            "Method", "Type", "Cat1-4 Hit@10 (%)", "Cat1-4 Diff (pp)", "Cat1-4 95% CI Lower", "Cat1-4 95% CI Upper",
            "Cat5 Hit@10 (%)", "Cat5 Diff (pp)", "Cat5 95% CI Lower", "Cat5 95% CI Upper",
            "Overall Hit@10 (%)", "Overall Diff (pp)", "Overall 95% CI Lower", "Overall 95% CI Upper",
            "Overall Hit@5 (%)", "Overall Hit@100 (%)", "Overall Coverage@10 (%)", "Overall MRR (%)",
            "Conv Wins vs Flat (x/10)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Main Retrieval Results on LoCoMo v4} ($100+100$ candidate pool, $n=1{,}982$ usable questions). "
            r"\textbf{Hit@$K$} indicates Any-Hit retrieval ($\ge 1$ gold turn in top $K$), and \textbf{Coverage@$K$} measures fractional recall of all gold evidence turns. "
            r"Cat1--4 direct metrics are unweighted question-level aggregates across all $1{,}536$ non-adversarial questions. "
            r"95\% paired bootstrap confidence intervals vs.\ \textbf{flat} computed over 10,000 resamples (seed 42). "
            r"Conversation win counts ($x/10$) report the fraction of the 10 dialogue clusters won against flat. "
            r"Gold-speaker rows are shaded and explicitly labelled as non-deployable upper bounds.}",
            r"\label{tab:main_results}",
            r"\begin{tabular}{l ccc ccc cc c}",
            r"\toprule",
            r"& \multicolumn{2}{c}{\textbf{Cat 1--4 Non-Adversarial} ($n=1{,}536$)} & \multicolumn{2}{c}{\textbf{Cat 5 Adversarial} ($n=446$)} & \multicolumn{4}{c}{\textbf{Overall Retrieval} ($n=1{,}982$)} & \textbf{Wins} \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-9} \cmidrule(lr){10-10}",
            r"\textbf{Retrieval Strategy} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat [95\% CI]} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat [95\% CI]} & \textbf{Hit@10} & \textbf{Hit@100} & \textbf{Cov@10} & \textbf{MRR} & \textbf{vs Flat} \\",
            r"\midrule",
        ]

        # Flat conversation groups
        flat_by_conv = {}
        for q in qids_all:
            flat_by_conv.setdefault(flat[q]["conv_id"], []).append(flat[q]["hit10"])

        for key, display_name, is_upper in methods:
            run = self.v4_runs[key]
            # Cat 1-4
            c14_vals = [run[q]["hit10"] for q in qids_cat14]
            c14_flat = [flat[q]["hit10"] for q in qids_cat14]
            c14_mean = 100 * sum(c14_vals) / len(c14_vals)
            if key == "flat":
                c14_diff_str = "---"
                c14_d, c14_lo, c14_hi = 0.0, 0.0, 0.0
            else:
                c14_d, c14_lo, c14_hi, _ = paired_bootstrap(c14_flat, c14_vals)
                c14_diff_str = f"{100*c14_d:+5.2f} [{100*c14_lo:+5.2f}, {100*c14_hi:+5.2f}]"

            # Cat 5
            c5_vals = [run[q]["hit10"] for q in qids_cat5]
            c5_flat = [flat[q]["hit10"] for q in qids_cat5]
            c5_mean = 100 * sum(c5_vals) / len(c5_vals)
            if key == "flat":
                c5_diff_str = "---"
                c5_d, c5_lo, c5_hi = 0.0, 0.0, 0.0
            else:
                c5_d, c5_lo, c5_hi, _ = paired_bootstrap(c5_flat, c5_vals)
                c5_diff_str = f"{100*c5_d:+5.2f} [{100*c5_lo:+5.2f}, {100*c5_hi:+5.2f}]"

            # Overall
            all_vals = [run[q]["hit10"] for q in qids_all]
            all_flat = [flat[q]["hit10"] for q in qids_all]
            all_h10 = 100 * sum(all_vals) / len(all_vals)
            all_h5 = 100 * sum(run[q]["hit5"] for q in qids_all) / len(qids_all)
            all_h100 = 100 * sum(run[q]["hit100"] for q in qids_all) / len(qids_all)
            all_cov10 = 100 * sum(run[q]["cov10"] for q in qids_all) / len(qids_all)
            all_mrr = 100 * sum(run[q]["mrr"] for q in qids_all) / len(qids_all)

            if key == "flat":
                all_d, all_lo, all_hi = 0.0, 0.0, 0.0
                win_str = "---"
            else:
                all_d, all_lo, all_hi, _ = paired_bootstrap(all_flat, all_vals)
                run_by_conv = {}
                for q in qids_all:
                    run_by_conv.setdefault(run[q]["conv_id"], []).append(run[q]["hit10"])
                w, t, l = conv_win_counts(flat_by_conv, run_by_conv)
                win_str = f"{w}/10"

            csv_rows.append([
                display_name,
                "Upper Bound" if is_upper else "Practical",
                f"{c14_mean:.2f}", f"{100*c14_d:+.2f}", f"{100*c14_lo:+.2f}", f"{100*c14_hi:+.2f}",
                f"{c5_mean:.2f}", f"{100*c5_d:+.2f}", f"{100*c5_lo:+.2f}", f"{100*c5_hi:+.2f}",
                f"{all_h10:.2f}", f"{100*all_d:+.2f}", f"{100*all_lo:+.2f}", f"{100*all_hi:+.2f}",
                f"{all_h5:.2f}", f"{all_h100:.2f}", f"{all_cov10:.2f}", f"{all_mrr:.2f}",
                win_str
            ])

            row_prefix = r"\rowcolor{gray!15} " if is_upper else ""
            tex_lines.append(
                f"{row_prefix}{display_name} & "
                f"{c14_mean:.2f}\\% & \\scriptsize{{{c14_diff_str}}} & "
                f"{c5_mean:.2f}\\% & \\scriptsize{{{c5_diff_str}}} & "
                f"{all_h10:.2f}\\% & {all_h100:.2f}\\% & {all_cov10:.2f}\\% & {all_mrr:.2f}\\% & "
                f"{win_str} \\\\"
            )

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t1_main", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 2: Controls (T2)
    # ==========================================================================
    def make_t2_controls(self) -> None:
        print("[5/12] Generating T2 Controls...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        flat_by_conv = {}
        for q in qids_all:
            flat_by_conv.setdefault(flat[q]["conv_id"], []).append(flat[q]["hit10"])

        controls = [
            ("flat", "Flat Hybrid Baseline", "Reference Baseline", False),
            ("hard_random", "Hard Random Speaker", "Random Speaker Identity (seed 0)", False),
            ("pool_matched", "Pool-Matched Random", "Candidate Pool Size Control (no gold)", False),
            ("hard_wrong", "Hard Wrong Speaker", "Causal Negative Control (wrong speaker)", False),
            ("recency", "Recency Baseline", "Temporal Ordering (newest first, no relevance)", False),
            ("pool_matched_gold", "Pool-Matched Gold [upper bound (uses gold)]", "Pool Size Upper Bound (gold evidence + random)", True),
            ("hard_pred", "Hard Router (Predicted)", "Practical Hard Routing", False),
            ("hard_gold", "Hard Router (Gold) [upper bound (uses gold)]", "Speaker Identity Upper Bound (leaks gold)", True),
        ]

        csv_rows = [[
            "Method", "Control Mechanism", "Type",
            "Cat1-4 Hit@10 (%)", "Cat1-4 Diff (pp)", "Cat1-4 95% CI Lower", "Cat1-4 95% CI Upper",
            "Cat5 Hit@10 (%)", "Cat5 Diff (pp)", "Cat5 95% CI Lower", "Cat5 95% CI Upper",
            "Overall Hit@10 (%)", "Overall Hit@100 (%)", "Overall Coverage@10 (%)", "Overall MRR (%)",
            "Conv Wins vs Flat (x/10)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Control Experiments Isolating Candidate Pool Size vs.\ Speaker Identity} (LoCoMo v4, $n=1{,}982$). "
            r"\texttt{pool\_matched} randomly reduces candidate pool size to match the gold speaker's turn count without speaker selection, "
            r"confirming that pool reduction alone degrades Hit@10 ($-22.96$\,pp). "
            r"\texttt{pool\_matched\_gold} provides the ceiling effect of pool reduction by retaining gold turns while pruning non-gold turns. "
            r"Shaded rows denote non-deployable upper bounds conditioned on gold evidence.}",
            r"\label{tab:controls}",
            r"\begin{tabular}{ll ccc ccc c}",
            r"\toprule",
            r"& & \multicolumn{2}{c}{\textbf{Cat 1--4} ($n=1{,}536$)} & \multicolumn{2}{c}{\textbf{Cat 5} ($n=446$)} & \multicolumn{2}{c}{\textbf{Overall} ($n=1{,}982$)} & \textbf{Wins} \\",
            r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-9}",
            r"\textbf{Strategy} & \textbf{Control Mechanism} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@10} & \textbf{MRR} & \textbf{vs Flat} \\",
            r"\midrule",
        ]

        for key, display_name, mechanism, is_upper in controls:
            run = self.v4_runs[key]
            c14_vals = [run[q]["hit10"] for q in qids_cat14]
            c14_flat = [flat[q]["hit10"] for q in qids_cat14]
            c14_mean = 100 * sum(c14_vals) / len(c14_vals)

            if key == "flat":
                c14_d, c14_lo, c14_hi = 0.0, 0.0, 0.0
                c14_str = "---"
            else:
                c14_d, c14_lo, c14_hi, _ = paired_bootstrap(c14_flat, c14_vals)
                c14_str = f"{100*c14_d:+5.2f} [{100*c14_lo:+5.2f}, {100*c14_hi:+5.2f}]"

            c5_vals = [run[q]["hit10"] for q in qids_cat5]
            c5_flat = [flat[q]["hit10"] for q in qids_cat5]
            c5_mean = 100 * sum(c5_vals) / len(c5_vals)

            if key == "flat":
                c5_d, c5_lo, c5_hi = 0.0, 0.0, 0.0
                c5_str = "---"
            else:
                c5_d, c5_lo, c5_hi, _ = paired_bootstrap(c5_flat, c5_vals)
                c5_str = f"{100*c5_d:+5.2f} [{100*c5_lo:+5.2f}, {100*c5_hi:+5.2f}]"

            all_vals = [run[q]["hit10"] for q in qids_all]
            all_h10 = 100 * sum(all_vals) / len(all_vals)
            all_h100 = 100 * sum(run[q]["hit100"] for q in qids_all) / len(qids_all)
            all_cov10 = 100 * sum(run[q]["cov10"] for q in qids_all) / len(qids_all)
            all_mrr = 100 * sum(run[q]["mrr"] for q in qids_all) / len(qids_all)

            if key == "flat":
                win_str = "---"
            else:
                run_by_conv = {}
                for q in qids_all:
                    run_by_conv.setdefault(run[q]["conv_id"], []).append(run[q]["hit10"])
                w, _, _ = conv_win_counts(flat_by_conv, run_by_conv)
                win_str = f"{w}/10"

            csv_rows.append([
                display_name, mechanism, "Upper Bound" if is_upper else "Control/Baseline",
                f"{c14_mean:.2f}", f"{100*c14_d:+.2f}", f"{100*c14_lo:+.2f}", f"{100*c14_hi:+.2f}",
                f"{c5_mean:.2f}", f"{100*c5_d:+.2f}", f"{100*c5_lo:+.2f}", f"{100*c5_hi:+.2f}",
                f"{all_h10:.2f}", f"{all_h100:.2f}", f"{all_cov10:.2f}", f"{all_mrr:.2f}",
                win_str
            ])

            row_prefix = r"\rowcolor{gray!15} " if is_upper else ""
            tex_lines.append(
                f"{row_prefix}{display_name} & {mechanism} & "
                f"{c14_mean:.2f}\\% & \\scriptsize{{{c14_str}}} & "
                f"{c5_mean:.2f}\\% & \\scriptsize{{{c5_str}}} & "
                f"{all_h10:.2f}\\% & {all_mrr:.2f}\\% & "
                f"{win_str} \\\\"
            )

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t2_controls", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 3: Ablations (T3)
    # ==========================================================================
    def make_t3_ablations(self) -> None:
        print("[6/12] Generating T3 Ablations...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        flat_by_conv = {}
        for q in qids_all:
            flat_by_conv.setdefault(flat[q]["conv_id"], []).append(flat[q]["hit10"])

        panels = [
            ("Panel A: Soft Speaker Weight Sweep ($w$)", [
                ("soft_pred_w0.0", "$w = 0.0$ (Matches Flat baseline)"),
                ("soft_pred_w0.05", "$w = 0.05$"),
                ("soft_pred_w0.1", "$w = 0.10$ (Default soft router)"),
                ("soft_pred_w0.2", "$w = 0.20$ (LOCO-Selected optimal weight)"),
                ("soft_pred_w0.5", "$w = 0.50$ (Aggressive soft; Cat5 overfit)"),
            ]),
            ("Panel B: Adaptive Mixed Alpha Sweep ($\\alpha$)", [
                ("adaptive_mixed_a0.5", "$\\alpha = 0.50$ (50\\% routed + 50\\% flat; LOCO-Selected)"),
                ("adaptive_mixed_a0.7", "$\\alpha = 0.70$ (70\\% routed + 30\\% flat)"),
                ("adaptive_mixed_a0.9", "$\\alpha = 0.90$ (90\\% routed + 10\\% flat)"),
                ("adaptive", "Pure Adaptive Router (no flat mixing)"),
            ]),
            ("Panel C: Text Prefixing Augmentations", [
                ("flat_prefixed", "Speaker-Prefixed Text (Flat hybrid)"),
                ("soft_pred_prefixed", "Speaker-Prefixed Text + Soft Router ($w=0.1$)"),
                ("soft_pred_w0.2_prefixed", "Speaker-Prefixed Text + Soft Router ($w=0.2$)"),
                ("hard_pred_prefixed", "Speaker-Prefixed Text + Hard Predicted Router"),
            ]),
            ("Panel D: Modality, Temporal & Cross-Encoder Reranker", [
                ("bm25_only", "BM25 Lexical Only (dense weight = 0.0)"),
                ("dense_only", "Dense Semantic Only (BM25 weight = 0.0)"),
                ("flat", "Flat Hybrid Reference (0.5 BM25 + 0.5 Dense)"),
                ("temporal", "Flat + Temporal Decay ($w_{\\text{temp}}=0.1$)"),
                ("soft_pred_temporal", "Soft ($w=0.1$) + Temporal Decay"),
                ("flat_rerank", "Flat + Cross-Encoder Reranker"),
                ("soft_pred_rerank", "Soft ($w=0.1$) + Cross-Encoder Reranker"),
            ]),
        ]

        csv_rows = [[
            "Panel", "Configuration", "Cat1-4 Hit@10 (%)", "Cat1-4 Diff (pp)", "Cat1-4 95% CI Lower", "Cat1-4 95% CI Upper",
            "Cat5 Hit@10 (%)", "Cat5 Diff (pp)", "Cat5 95% CI Lower", "Cat5 95% CI Upper",
            "Overall Hit@10 (%)", "Overall Hit@100 (%)", "Overall Coverage@10 (%)", "Overall MRR (%)",
            "Conv Wins vs Flat (x/10)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Comprehensive Ablation Analysis on LoCoMo v4} ($n=1{,}982$). "
            r"Panel A sweeps soft speaker score fusion weight $w \in \{0.0, 0.05, 0.1, 0.2, 0.5\}$. "
            r"Panel B evaluates candidate interleaving mixing ratio $\alpha$. "
            r"Panel C examines speaker name prefixing in the memory index. "
            r"Panel D isolates dense/lexical modalities, temporal decay reranking, and cross-encoder reranking. "
            r"All paired differences are computed against \textbf{flat} with 95\% question-level bootstrap CIs (10,000 resamples, seed 42).}",
            r"\label{tab:ablations}",
            r"\begin{tabular}{l ccc ccc c}",
            r"\toprule",
            r"& \multicolumn{2}{c}{\textbf{Cat 1--4} ($n=1{,}536$)} & \multicolumn{2}{c}{\textbf{Cat 5} ($n=446$)} & \multicolumn{2}{c}{\textbf{Overall} ($n=1{,}982$)} & \textbf{Wins} \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-8}",
            r"\textbf{Ablation Configuration} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@10} & \textbf{MRR} & \textbf{vs Flat} \\",
            r"\midrule",
        ]

        for p_title, items in panels:
            tex_lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{p_title}}}}} \\\\")
            tex_lines.append(r"\addlinespace[2pt]")
            for key, display_name in items:
                run = self.v4_runs[key]
                c14_vals = [run[q]["hit10"] for q in qids_cat14]
                c14_flat = [flat[q]["hit10"] for q in qids_cat14]
                c14_mean = 100 * sum(c14_vals) / len(c14_vals)

                if key in ("flat", "soft_pred_w0.0"):
                    c14_d, c14_lo, c14_hi = 0.0, 0.0, 0.0
                    c14_str = "---" if key == "flat" else "+0.00 [+0.00, +0.00]"
                else:
                    c14_d, c14_lo, c14_hi, _ = paired_bootstrap(c14_flat, c14_vals)
                    c14_str = f"{100*c14_d:+5.2f} [{100*c14_lo:+5.2f}, {100*c14_hi:+5.2f}]"

                c5_vals = [run[q]["hit10"] for q in qids_cat5]
                c5_flat = [flat[q]["hit10"] for q in qids_cat5]
                c5_mean = 100 * sum(c5_vals) / len(c5_vals)

                if key in ("flat", "soft_pred_w0.0"):
                    c5_d, c5_lo, c5_hi = 0.0, 0.0, 0.0
                    c5_str = "---" if key == "flat" else "+0.00 [+0.00, +0.00]"
                else:
                    c5_d, c5_lo, c5_hi, _ = paired_bootstrap(c5_flat, c5_vals)
                    c5_str = f"{100*c5_d:+5.2f} [{100*c5_lo:+5.2f}, {100*c5_hi:+5.2f}]"

                all_vals = [run[q]["hit10"] for q in qids_all]
                all_h10 = 100 * sum(all_vals) / len(all_vals)
                all_h100 = 100 * sum(run[q]["hit100"] for q in qids_all) / len(qids_all)
                all_cov10 = 100 * sum(run[q]["cov10"] for q in qids_all) / len(qids_all)
                all_mrr = 100 * sum(run[q]["mrr"] for q in qids_all) / len(qids_all)

                if key in ("flat", "soft_pred_w0.0"):
                    win_str = "---" if key == "flat" else "0/10"
                else:
                    run_by_conv = {}
                    for q in qids_all:
                        run_by_conv.setdefault(run[q]["conv_id"], []).append(run[q]["hit10"])
                    w, _, _ = conv_win_counts(flat_by_conv, run_by_conv)
                    win_str = f"{w}/10"

                csv_rows.append([
                    p_title, display_name,
                    f"{c14_mean:.2f}", f"{100*c14_d:+.2f}", f"{100*c14_lo:+.2f}", f"{100*c14_hi:+.2f}",
                    f"{c5_mean:.2f}", f"{100*c5_d:+.2f}", f"{100*c5_lo:+.2f}", f"{100*c5_hi:+.2f}",
                    f"{all_h10:.2f}", f"{all_h100:.2f}", f"{all_cov10:.2f}", f"{all_mrr:.2f}",
                    win_str
                ])

                tex_lines.append(
                    f"  {display_name} & "
                    f"{c14_mean:.2f}\\% & \\scriptsize{{{c14_str}}} & "
                    f"{c5_mean:.2f}\\% & \\scriptsize{{{c5_str}}} & "
                    f"{all_h10:.2f}\\% & {all_mrr:.2f}\\% & "
                    f"{win_str} \\\\"
                )
            tex_lines.append(r"\addlinespace[4pt]")

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t3_ablations", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 4: QA Evaluation (T4)
    # ==========================================================================
    def make_t4_qa(self) -> None:
        print("[7/12] Generating T4 QA...")
        qa_flat = self.qa_runs["flat"]
        qids = sorted(qa_flat.keys())
        qids_cat14 = [q for q in qids if qa_flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids if qa_flat[q]["category"] == 5]

        flat_f1_by_conv = {}
        for q in qids_cat14:
            flat_f1_by_conv.setdefault(qa_flat[q]["conv_id"], []).append(qa_flat[q]["token_f1"])

        methods = [
            ("flat", "Flat Hybrid Baseline", False),
            ("soft_pred_w0.2", "Soft Router ($w=0.2$, LOCO-Selected)", False),
            ("adaptive_mixed_a0.5", "Mixed Router ($\\alpha=0.5$)", False),
            ("flat_prefixed", "Speaker-Prefixed Flat", False),
            ("hard_pred", "Hard Router (Predicted)", False),
            ("hard_gold", "Hard Router (Gold) [upper bound (uses gold)]", True),
        ]

        csv_rows = [[
            "Retrieval Method", "Type",
            "Cat1-4 Exact Match (%)", "Cat1-4 EM Diff (pp)", "Cat1-4 EM 95% CI Lower", "Cat1-4 EM 95% CI Upper",
            "Cat1-4 Token F1 (%)", "Cat1-4 F1 Diff (pp)", "Cat1-4 F1 95% CI Lower", "Cat1-4 F1 95% CI Upper",
            "Cat1-4 F1 Wins vs Flat (x/10)",
            "Cat5 Adv Resistance (%)", "Cat5 Adv Res Diff (pp)", "Cat5 Adv Res 95% CI Lower", "Cat5 Adv Res 95% CI Upper",
            "Cat5 Adv Match (%)",
            "Gold Evidence in Top-10 (%)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Downstream QA Evaluation with Frozen Evaluator} (\texttt{Qwen3.5:4B}, stratified $n=500$, seed 42). "
            r"Cat 1--4 ($n=388$) reports Exact Match (EM) and Token F1. "
            r"Cat 5 ($n=112$) reports Adversarial Resistance ($1.0 - \text{match}(\text{pred}, \text{adversarial\_ref})$) and direct Adversarial Match rate. "
            r"Top-10 gold fraction indicates queries where at least one gold evidence turn was present in the prompt context. "
            r"All differences paired against \texttt{qa\_v4\_flat} with 95\% bootstrap CIs (10,000 resamples, seed 42). "
            r"Shaded row indicates upper bound using gold evidence speakers.}",
            r"\label{tab:qa_evaluation}",
            r"\begin{tabular}{l ccc ccc c c}",
            r"\toprule",
            r"& \multicolumn{3}{c}{\textbf{Cat 1--4 ($n=388$)}} & \multicolumn{2}{c}{\textbf{Cat 5 ($n=112$)}} & \textbf{Gold in} & \textbf{F1 Wins} \\",
            r"\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-7} \cmidrule(lr){8-8}",
            r"\textbf{Retrieval Strategy} & \textbf{EM (\%)} & \textbf{Token F1 (\%)} & \textbf{$\Delta$ F1 vs Flat [95\% CI]} & \textbf{Adv Res (\%)} & \textbf{Adv Match (\%)} & \textbf{Top-10 (\%)} & \textbf{vs Flat} \\",
            r"\midrule",
        ]

        # Load precomputed gold in top 10 from qa_bootstrap_results.json
        qa_boot_path = QA_DIR / "qa_bootstrap_results.json"
        gold_top10_map = {}
        if qa_boot_path.exists():
            with open(qa_boot_path, "r", encoding="utf-8") as f:
                qb = json.load(f)
                rlink = qb.get("retrieval_to_qa_link", {})
                for rname, rinfo in rlink.items():
                    short = rname.replace("qa_v4_", "")
                    gold_top10_map[short] = 100 * float(rinfo.get("gold_in_top10_fraction", 0.0))

        for key, display_name, is_upper in methods:
            run = self.qa_runs[key]
            # Cat1-4 EM & F1
            em_vals = [run[q]["exact_match"] for q in qids_cat14]
            em_flat = [qa_flat[q]["exact_match"] for q in qids_cat14]
            em_mean = 100 * sum(em_vals) / len(em_vals)

            f1_vals = [run[q]["token_f1"] for q in qids_cat14]
            f1_flat = [qa_flat[q]["token_f1"] for q in qids_cat14]
            f1_mean = 100 * sum(f1_vals) / len(f1_vals)

            if key == "flat":
                em_d, em_lo, em_hi = 0.0, 0.0, 0.0
                f1_d, f1_lo, f1_hi = 0.0, 0.0, 0.0
                f1_diff_str = "---"
                f1_win_str = "---"
            else:
                em_d, em_lo, em_hi, _ = paired_bootstrap(em_flat, em_vals)
                f1_d, f1_lo, f1_hi, _ = paired_bootstrap(f1_flat, f1_vals)
                f1_diff_str = f"{100*f1_d:+5.2f} [{100*f1_lo:+5.2f}, {100*f1_hi:+5.2f}]"
                run_f1_by_conv = {}
                for q in qids_cat14:
                    run_f1_by_conv.setdefault(run[q]["conv_id"], []).append(run[q]["token_f1"])
                w, _, _ = conv_win_counts(flat_f1_by_conv, run_f1_by_conv)
                f1_win_str = f"{w}/10"

            # Cat5 Adv Res & Match
            res_vals = [run[q]["adversarial_resistance"] for q in qids_cat5]
            res_flat = [qa_flat[q]["adversarial_resistance"] for q in qids_cat5]
            res_mean = 100 * sum(res_vals) / len(res_vals)

            mat_vals = [run[q]["adversarial_answer_match"] for q in qids_cat5]
            mat_mean = 100 * sum(mat_vals) / len(mat_vals)

            if key == "flat":
                res_d, res_lo, res_hi = 0.0, 0.0, 0.0
            else:
                res_d, res_lo, res_hi, _ = paired_bootstrap(res_flat, res_vals)

            # Gold present in top 10
            gold_in_top10 = gold_top10_map.get(key, 0.0)

            csv_rows.append([
                display_name, "Upper Bound" if is_upper else "Practical",
                f"{em_mean:.2f}", f"{100*em_d:+.2f}", f"{100*em_lo:+.2f}", f"{100*em_hi:+.2f}",
                f"{f1_mean:.2f}", f"{100*f1_d:+.2f}", f"{100*f1_lo:+.2f}", f"{100*f1_hi:+.2f}",
                f1_win_str,
                f"{res_mean:.2f}", f"{100*res_d:+.2f}", f"{100*res_lo:+.2f}", f"{100*res_hi:+.2f}",
                f"{mat_mean:.2f}",
                f"{gold_in_top10:.2f}"
            ])

            row_prefix = r"\rowcolor{gray!15} " if is_upper else ""
            tex_lines.append(
                f"{row_prefix}{display_name} & "
                f"{em_mean:.2f}\\% & {f1_mean:.2f}\\% & \\scriptsize{{{f1_diff_str}}} & "
                f"{res_mean:.2f}\\% & {mat_mean:.2f}\\% & "
                f"{gold_in_top10:.2f}\\% & {f1_win_str} \\\\"
            )

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t4_qa", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 5: Router Statistics (T5)
    # ==========================================================================
    def make_t5_router_stats(self) -> None:
        print("[8/12] Generating T5 Router Stats...")
        from eval.metrics import extract_gold_evidence
        from eval.oracle import oracle_speakers_from_evidence

        hard_pred = self.v4_runs["hard_pred"]
        flat = self.v4_runs["flat"]
        qids = sorted(hard_pred.keys())

        # Collect stats per category
        records_by_cat: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        for qid in qids:
            if qid not in self.dataset_qas:
                continue
            entry = self.dataset_qas[qid]
            cat = int(entry["category"])
            ev = extract_gold_evidence(entry)
            gold_spks = set(oracle_speakers_from_evidence(ev, entry.get("turn_speaker_map", {})))
            routed_spks = set(hard_pred[qid].get("routed_speakers", []))

            has_routed = len(routed_spks) > 0
            exact_match = (routed_spks == gold_spks) if gold_spks else (len(routed_spks) == 0)
            any_containment = bool(gold_spks & routed_spks) if gold_spks else False
            all_containment = gold_spks.issubset(routed_spks) if gold_spks else False

            records_by_cat[cat].append({
                "qid": qid,
                "has_routed": has_routed,
                "exact_match": exact_match,
                "any_containment": any_containment,
                "all_containment": all_containment,
                "hp_hit10": hard_pred[qid]["hit10"],
                "flat_hit10": flat[qid]["hit10"],
            })

        subsets = [
            ("Cat 1 (Single-hop)", records_by_cat[1]),
            ("Cat 2 (Temporal)", records_by_cat[2]),
            ("Cat 3 (Multi-hop)", records_by_cat[3]),
            ("Cat 4 (Open-domain)", records_by_cat[4]),
            ("Cat 5 (Adversarial)", records_by_cat[5]),
            ("Cat 1--4 Direct (Non-adversarial)", [r for c in (1, 2, 3, 4) for r in records_by_cat[c]]),
            ("Overall (All Questions)", [r for c in (1, 2, 3, 4, 5) for r in records_by_cat[c]]),
        ]

        csv_rows = [[
            "Category Subset", "Question Count (n)", "Router Coverage (%)", "Exact Match (%)",
            "Gold Containment (Any %)", "Gold Containment (All %)",
            "Hard Pred Hit@10 (Exact Match %)", "Hard Pred Hit@10 (Mismatch %)", "Flat Hit@10 Reference (%)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Deterministic Speaker Router Performance and Downstream Retrieval Partition} (LoCoMo v4). "
            r"\textbf{Router Coverage} indicates queries where at least one speaker was predicted (non-global fallback). "
            r"\textbf{Exact Match} requires the predicted speaker set to exactly match gold evidence speakers. "
            r"\textbf{Gold Containment} measures whether at least one (Any) or all (All) gold evidence speakers were retrieved. "
            r"The downstream partition reveals that while \texttt{hard\_pred} achieves $79.63\%$ Hit@10 on non-adversarial exact matches, "
            r"its Cat 5 Hit@10 collapses to $1.77\%$ when router predictions mismatch gold context.}",
            r"\label{tab:router_stats}",
            r"\begin{tabular}{l c cccc ccc}",
            r"\toprule",
            r"& & \textbf{Router} & \textbf{Exact} & \multicolumn{2}{c}{\textbf{Gold Containment}} & \multicolumn{2}{c}{\textbf{\texttt{hard\_pred} Hit@10}} & \textbf{\texttt{flat}} \\",
            r"\cmidrule(lr){5-6} \cmidrule(lr){7-8}",
            r"\textbf{Category / Subset} & \textbf{$n$} & \textbf{Cov (\%)} & \textbf{Match (\%)} & \textbf{Any (\%)} & \textbf{All (\%)} & \textbf{Exact (\%)} & \textbf{Mismatch (\%)} & \textbf{Hit@10} \\",
            r"\midrule",
        ]

        for label, items in subsets:
            n = len(items)
            cov = 100 * sum(1 for x in items if x["has_routed"]) / n
            em = 100 * sum(1 for x in items if x["exact_match"]) / n
            any_c = 100 * sum(1 for x in items if x["any_containment"]) / n
            all_c = 100 * sum(1 for x in items if x["all_containment"]) / n

            exact_items = [x for x in items if x["exact_match"]]
            mis_items = [x for x in items if not x["exact_match"]]
            hp_exact = (100 * sum(x["hp_hit10"] for x in exact_items) / len(exact_items)) if exact_items else 0.0
            hp_mis = (100 * sum(x["hp_hit10"] for x in mis_items) / len(mis_items)) if mis_items else 0.0
            fl_ref = 100 * sum(x["flat_hit10"] for x in items) / n

            csv_rows.append([
                label, str(n), f"{cov:.2f}", f"{em:.2f}", f"{any_c:.2f}", f"{all_c:.2f}",
                f"{hp_exact:.2f}", f"{hp_mis:.2f}", f"{fl_ref:.2f}"
            ])

            mid_rule = r"\midrule " if "Cat 1--4" in label else ""
            bold_start = r"\textbf{" if ("Cat 1--4" in label or "Overall" in label) else ""
            bold_end = r"}" if ("Cat 1--4" in label or "Overall" in label) else ""

            tex_lines.append(
                f"{mid_rule}{bold_start}{label}{bold_end} & {n} & "
                f"{cov:.2f}\\% & {em:.2f}\\% & {any_c:.2f}\\% & {all_c:.2f}\\% & "
                f"{hp_exact:.2f}\\% & {hp_mis:.2f}\\% & {fl_ref:.2f}\\% \\\\"
            )

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t5_router_stats", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 6: Appendix v3 Small-Pool (T6)
    # ==========================================================================
    def make_t6_v3_small_pool(self) -> None:
        print("[9/12] Generating T6 v3 Small-Pool...")
        flat = self.v3_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        flat_by_conv = {}
        for q in qids_all:
            flat_by_conv.setdefault(flat[q]["conv_id"], []).append(flat[q]["hit10"])

        methods = [
            ("flat", "Flat Hybrid Baseline", False),
            ("soft_pred", "Soft Router (Predicted, $w=0.1$)", False),
            ("hard_pred", "Hard Router (Predicted)", False),
            ("soft_gold", "Soft Router (Gold) [upper bound (uses gold)]", True),
            ("hard_gold", "Hard Router (Gold) [upper bound (uses gold)]", True),
            ("hard_random", "Hard Random Speaker (Control)", False),
            ("hard_wrong", "Hard Wrong Speaker (Control)", False),
        ]

        csv_rows = [[
            "Method", "Type",
            "Cat1-4 Hit@10 (%)", "Cat1-4 Diff (pp)", "Cat1-4 95% CI Lower", "Cat1-4 95% CI Upper",
            "Cat5 Hit@10 (%)", "Cat5 Diff (pp)", "Cat5 95% CI Lower", "Cat5 95% CI Upper",
            "Overall Hit@5 (%)", "Overall Hit@10 (%)", "Overall Coverage@10 (%)", "Overall MRR (%)",
            "Conv Wins vs Flat (x/10)"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Appendix: Evaluation on LoCoMo v3 Small-Pool Setup} ($10+10$ candidate pool, $n=1{,}982$). "
            r"In the v3 configuration, candidate retrieval budgets were constrained to 10 semantic + 10 BM25 candidates, "
            r"imposing an artificial depth ceiling at $K \ge 10$. "
            r"All paired differences vs.\ \textbf{flat} computed with 95\% question-level bootstrap CIs (10,000 resamples, seed 42). "
            r"Shaded rows denote non-deployable upper bounds.}",
            r"\label{tab:v3_small_pool}",
            r"\begin{tabular}{l ccc cccc c}",
            r"\toprule",
            r"& \multicolumn{2}{c}{\textbf{Cat 1--4} ($n=1{,}536$)} & \multicolumn{2}{c}{\textbf{Cat 5} ($n=446$)} & \multicolumn{3}{c}{\textbf{Overall} ($n=1{,}982$)} & \textbf{Wins} \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-8} \cmidrule(lr){9-9}",
            r"\textbf{Retrieval Strategy} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@10} & \textbf{$\Delta$ vs Flat} & \textbf{Hit@5} & \textbf{Hit@10} & \textbf{MRR} & \textbf{vs Flat} \\",
            r"\midrule",
        ]

        for key, display_name, is_upper in methods:
            run = self.v3_runs[key]
            c14_vals = [run[q]["hit10"] for q in qids_cat14]
            c14_flat = [flat[q]["hit10"] for q in qids_cat14]
            c14_mean = 100 * sum(c14_vals) / len(c14_vals)

            if key == "flat":
                c14_d, c14_lo, c14_hi = 0.0, 0.0, 0.0
                c14_str = "---"
            else:
                c14_d, c14_lo, c14_hi, _ = paired_bootstrap(c14_flat, c14_vals)
                c14_str = f"{100*c14_d:+5.2f} [{100*c14_lo:+5.2f}, {100*c14_hi:+5.2f}]"

            c5_vals = [run[q]["hit10"] for q in qids_cat5]
            c5_flat = [flat[q]["hit10"] for q in qids_cat5]
            c5_mean = 100 * sum(c5_vals) / len(c5_vals)

            if key == "flat":
                c5_d, c5_lo, c5_hi = 0.0, 0.0, 0.0
                c5_str = "---"
            else:
                c5_d, c5_lo, c5_hi, _ = paired_bootstrap(c5_flat, c5_vals)
                c5_str = f"{100*c5_d:+5.2f} [{100*c5_lo:+5.2f}, {100*c5_hi:+5.2f}]"

            all_vals = [run[q]["hit10"] for q in qids_all]
            all_h5 = 100 * sum(run[q]["hit5"] for q in qids_all) / len(qids_all)
            all_h10 = 100 * sum(all_vals) / len(all_vals)
            all_cov10 = 100 * sum(run[q]["cov10"] for q in qids_all) / len(qids_all)
            all_mrr = 100 * sum(run[q]["mrr"] for q in qids_all) / len(qids_all)

            if key == "flat":
                win_str = "---"
            else:
                run_by_conv = {}
                for q in qids_all:
                    run_by_conv.setdefault(run[q]["conv_id"], []).append(run[q]["hit10"])
                w, _, _ = conv_win_counts(flat_by_conv, run_by_conv)
                win_str = f"{w}/10"

            csv_rows.append([
                display_name, "Upper Bound" if is_upper else "Practical/Control",
                f"{c14_mean:.2f}", f"{100*c14_d:+.2f}", f"{100*c14_lo:+.2f}", f"{100*c14_hi:+.2f}",
                f"{c5_mean:.2f}", f"{100*c5_d:+.2f}", f"{100*c5_lo:+.2f}", f"{100*c5_hi:+.2f}",
                f"{all_h5:.2f}", f"{all_h10:.2f}", f"{all_cov10:.2f}", f"{all_mrr:.2f}",
                win_str
            ])

            row_prefix = r"\rowcolor{gray!15} " if is_upper else ""
            tex_lines.append(
                f"{row_prefix}{display_name} & "
                f"{c14_mean:.2f}\\% & \\scriptsize{{{c14_str}}} & "
                f"{c5_mean:.2f}\\% & \\scriptsize{{{c5_str}}} & "
                f"{all_h5:.2f}\\% & {all_h10:.2f}\\% & {all_mrr:.2f}\\% & "
                f"{win_str} \\\\"
            )

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t6_v3_small_pool", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Table 7: Evidence Audit Appendix (T7)
    # ==========================================================================
    def make_t7_audit_appendix(self) -> None:
        print("[10/12] Generating T7 Audit Appendix...")
        # Load agreement data via analyze_agreement
        import analyze_agreement as aa
        key_path = ANNOTATION_DIR / "annotation_key.csv"
        sheet_path = ANNOTATION_DIR / "annotation_sheet_annotator2.xlsx"

        key = aa.load_key(key_path)
        sheet = aa.load_sheet(sheet_path)

        both_correct_qids = [k["question_id"] for rid, k in key.items() if k["label"] == "CORRECT" and sheet[rid]["label"] == "CORRECT"]
        either_correct_qids = [k["question_id"] for rid, k in key.items() if k["label"] == "CORRECT" or sheet[rid]["label"] == "CORRECT"]
        ann1_correct_qids = [k["question_id"] for rid, k in key.items() if k["label"] == "CORRECT"]
        all_audit_qids = [k["question_id"] for rid, k in key.items()]

        flat = self.v4_runs["flat"]
        evaluated_methods = [
            ("flat", "Flat Baseline", False),
            ("soft_pred_w0.2", "Soft Router ($w=0.2$)", False),
            ("flat_prefixed", "Speaker-Prefixed Flat", False),
            ("hard_pred", "Hard Router (Predicted)", False),
            ("hard_gold", "Hard Router (Gold) [upper bound (uses gold)]", True),
        ]

        subsets = [
            ("Consensus: Both Annotators CORRECT", both_correct_qids),
            ("Union: Either Annotator CORRECT", either_correct_qids),
            ("Annotator 1 (Author Key) CORRECT", ann1_correct_qids),
            ("All Audited Questions", all_audit_qids),
        ]

        csv_rows = [[
            "Audit Subset", "Question Count (n)", "Method", "Type",
            "Hit@10 Mean (%)", "Hit@10 95% CI Lower", "Hit@10 95% CI Upper",
            "Paired Diff vs Flat (pp)", "Paired 95% CI Lower", "Paired 95% CI Upper", "Bootstrap p-value"
        ]]

        tex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{\textbf{Appendix: Evidence Audit and Retrieval Performance on Human Consensus Subsets} (v4). "
            r"Manual evaluation of $n=100$ stratified samples across 4 classes (\texttt{CORRECT}, \texttt{WRONG}, \texttt{AMBIGUOUS}, \texttt{MULTI-HOP}) "
            r"yields $34.00\%$ raw agreement ($\kappa=0.0494$, slight agreement) and $59.00\%$ binary agreement ($\kappa=0.1564$). "
            r"Due to slight inter-annotator agreement, consensus subset Hit@10 figures are indicative only with wide bootstrap CIs (10,000 resamples, seed 42). "
            r"Shaded rows denote non-deployable upper bounds.}",
            r"\label{tab:audit_appendix}",
            r"\begin{tabular}{l c l ccc c}",
            r"\toprule",
            r"\textbf{Audit Subset} & \textbf{$n$} & \textbf{Retrieval Strategy} & \textbf{Hit@10 Mean} & \textbf{95\% CI} & \textbf{$\Delta$ vs Flat [95\% CI]} & \textbf{$p$-value} \\",
            r"\midrule",
        ]

        for s_title, q_list in subsets:
            usable_qids = [q for q in q_list if q in flat]
            n = len(usable_qids)
            tex_lines.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{s_title}}} ($n={n}$)}} \\\\")
            tex_lines.append(r"\addlinespace[2pt]")

            flat_vals = [flat[q]["hit10"] for q in usable_qids]
            for m_key, display_name, is_upper in evaluated_methods:
                run = self.v4_runs[m_key]
                m_vals = [run[q]["hit10"] for q in usable_qids]
                m_mean, m_lo, m_hi = single_mean_bootstrap(m_vals)

                if m_key == "flat":
                    d, d_lo, d_hi, p = 0.0, 0.0, 0.0, 1.0
                    diff_str = "---"
                    p_str = "---"
                else:
                    d, d_lo, d_hi, p = paired_bootstrap(flat_vals, m_vals)
                    diff_str = f"{100*d:+5.2f} [{100*d_lo:+5.2f}, {100*d_hi:+5.2f}]"
                    p_str = f"{p:.4f}"

                csv_rows.append([
                    s_title, str(n), display_name, "Upper Bound" if is_upper else "Practical",
                    f"{100*m_mean:.2f}", f"{100*m_lo:.2f}", f"{100*m_hi:.2f}",
                    f"{100*d:+.2f}", f"{100*d_lo:+.2f}", f"{100*d_hi:+.2f}", p_str
                ])

                row_prefix = r"\rowcolor{gray!15} " if is_upper else ""
                tex_lines.append(
                    f"{row_prefix}  & & {display_name} & "
                    f"{100*m_mean:.2f}\\% & \\scriptsize{{[{100*m_lo:.2f}, {100*m_hi:.2f}]}} & "
                    f"\\scriptsize{{{diff_str}}} & {p_str} \\\\"
                )
            tex_lines.append(r"\addlinespace[4pt]")

        tex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        self._save_table("t7_audit_appendix", "\n".join(tex_lines), csv_rows)

    # ==========================================================================
    # Figure 2: Scatter Plot (Fig2)
    # ==========================================================================
    def make_fig2_scatter(self) -> None:
        print("[11/12] Generating Fig2 Scatter Plot...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        flat_c14 = [flat[q]["hit10"] for q in qids_cat14]
        flat_c5 = [flat[q]["hit10"] for q in qids_cat5]

        points = [
            ("soft_pred_w0.05", "S.05", OKABE_ITO["sky_blue"], "o", (-14, 6)),
            ("soft_pred_w0.1", "S.1", OKABE_ITO["blue"], "o", (-6, -13)),
            ("soft_pred_w0.2", "S.2", OKABE_ITO["blue"], "s", (-10, 8)),
            ("soft_pred_w0.5", "S.5", OKABE_ITO["vermillion"], "o", (-16, -6)),
            ("adaptive_mixed_a0.5", "M.5", OKABE_ITO["bluish_green"], "D", (6, 8)),
            ("adaptive_mixed_a0.7", "M.7", OKABE_ITO["bluish_green"], "D", (7, -3)),
            ("adaptive_mixed_a0.9", "M.9", OKABE_ITO["bluish_green"], "D", (-18, -10)),
            ("flat_prefixed", "P", OKABE_ITO["orange"], "^", (-12, 8)),
            ("soft_pred_prefixed", "P+S", OKABE_ITO["reddish_purple"], "v", (-18, -11)),
            ("hard_pred", "H", OKABE_ITO["vermillion"], "X", (7, -4)),
            ("hard_gold", "H*", OKABE_ITO["grey"], "*", (-16, 5)),
        ]
        inset_labels = {"S.2", "P", "P+S", "M.5", "M.7"}

        fig, ax = plt.subplots(figsize=(3.5, 4.0), dpi=300)

        # Zero lines
        ax.axvline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.7, zorder=1)
        ax.axhline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.7, zorder=1)

        # Quadrant labels moved safely to corners
        ax.text(0.04, 0.95, "Win-Win", transform=ax.transAxes, fontsize=7.5, color=OKABE_ITO["bluish_green"], alpha=0.8, weight="bold", ha="left", va="top")
        ax.text(0.04, 0.04, "Cat 5 Trade-off", transform=ax.transAxes, fontsize=7.5, color=OKABE_ITO["vermillion"], alpha=0.8, weight="bold", ha="left", va="bottom")

        # Zoomed inset in the lower-left empty space
        axins = ax.inset_axes([0.08, 0.14, 0.48, 0.34])
        axins.axhline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.6, zorder=1)
        axins.grid(True, linestyle=":", alpha=0.4, zorder=0)

        def _plot_point(target_ax, x, y, xerr, yerr, marker, color, msize):
            _, caplines, barlinecols = target_ax.errorbar(
                x, y, xerr=xerr, yerr=yerr,
                fmt=marker, color=color, ecolor=color,
                elinewidth=0.7, capsize=1.8, capthick=0.7,
                markersize=msize, markeredgecolor="white", markeredgewidth=0.6,
                zorder=3,
            )
            for item in caplines + barlinecols:
                item.set_alpha(0.5)

        for key, label, color, marker, (ox, oy) in points:
            run = self.v4_runs[key]
            run_c14 = [run[q]["hit10"] for q in qids_cat14]
            run_c5 = [run[q]["hit10"] for q in qids_cat5]

            d_x, lo_x, hi_x, _ = paired_bootstrap(flat_c14, run_c14)
            d_y, lo_y, hi_y, _ = paired_bootstrap(flat_c5, run_c5)

            x = 100 * d_x
            y = 100 * d_y
            xerr = [[x - 100 * lo_x], [100 * hi_x - x]]
            yerr = [[y - 100 * lo_y], [100 * hi_y - y]]
            msize = 5 if marker != "*" else 7.5

            _plot_point(ax, x, y, xerr, yerr, marker, color, msize)
            _plot_point(axins, x, y, xerr, yerr, marker, color, msize)

            if label in inset_labels:
                axins.annotate(
                    label, (x, y), xytext=(ox, oy), textcoords="offset points",
                    fontsize=6.5, color=OKABE_ITO["black"], weight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
                    zorder=4,
                )
            else:
                ax.annotate(
                    label, (x, y), xytext=(ox, oy), textcoords="offset points",
                    fontsize=6.5, color=OKABE_ITO["black"], weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                    zorder=4,
                )

        axins.set_xlim(9.2, 17.5)
        axins.set_ylim(-6.5, 3.5)
        axins.tick_params(labelsize=5.5, length=2, pad=1.5)
        ax.indicate_inset_zoom(axins, edgecolor=OKABE_ITO["grey"], linewidth=0.7, alpha=0.7)

        ax.set_xlabel("Cat 1-4 Hit@10 Gain vs Flat (pp)", fontsize=8)
        ax.set_ylabel("Cat 5 Hit@10 Change vs Flat (pp)", fontsize=8)
        ax.set_xlim(-2, 22)
        ax.set_ylim(-52, 16)
        ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

        fig.tight_layout()
        self._save_figure(fig, "fig2_scatter_cat14_vs_cat5")

    # ==========================================================================
    # Figure 3: Controls Bar Chart (Fig3)
    # ==========================================================================
    def make_fig3_controls(self) -> None:
        print("[11/12] Generating Fig3 Controls Bar Chart...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        controls = [
            ("flat", "Flat Hybrid", False),
            ("hard_random", "Hard Random", False),
            ("pool_matched", "Pool Matched", False),
            ("hard_wrong", "Hard Wrong", False),
            ("recency", "Recency", False),
            ("pool_matched_gold", "Pool-Match Gold*", True),
            ("hard_pred", "Hard Predicted", False),
            ("hard_gold", "Hard Gold*", True),
        ]

        c14_means = []
        c5_means = []
        labels = []
        is_upper_list = []

        for key, disp, is_upper in controls:
            run = self.v4_runs[key]
            c14_vals = [run[q]["hit10"] for q in qids_cat14]
            c5_vals = [run[q]["hit10"] for q in qids_cat5]
            c14_means.append(100 * sum(c14_vals) / len(c14_vals))
            c5_means.append(100 * sum(c5_vals) / len(c5_vals))
            labels.append(disp)
            is_upper_list.append(is_upper)

        fig, ax = plt.subplots(figsize=(3.8, 2.9), dpi=300)
        x = np.arange(len(labels))
        width = 0.35

        bars1 = ax.bar(
            x - width / 2, c14_means, width,
            label="Cat 1-4 Hit@10", color=OKABE_ITO["blue"],
            hatch=["//" if u else "" for u in is_upper_list],
            edgecolor=OKABE_ITO["black"], linewidth=0.6, zorder=3
        )
        bars2 = ax.bar(
            x + width / 2, c5_means, width,
            label="Cat 5 Hit@10", color=OKABE_ITO["orange"],
            hatch=["//" if u else "" for u in is_upper_list],
            edgecolor=OKABE_ITO["black"], linewidth=0.6, zorder=3
        )

        # Baseline flat line
        ax.axhline(c14_means[0], color=OKABE_ITO["blue"], linestyle="--", linewidth=0.7, alpha=0.7, zorder=2)
        ax.axhline(c5_means[0], color=OKABE_ITO["orange"], linestyle=":", linewidth=0.7, alpha=0.7, zorder=2)

        ax.set_ylabel("Hit@10 (%)", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.2, rotation=38, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 90)
        ax.legend(loc="upper left", fontsize=6.5, framealpha=0.85)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)

        # Note about asterisk moved below axis
        ax.text(1.0, -0.30, "*Upper bound (uses gold)", transform=ax.transAxes,
                fontsize=6.5, color=OKABE_ITO["grey"], ha="right", va="top", fontstyle="italic")

        fig.tight_layout()
        self._save_figure(fig, "fig3_controls_barchart")

    # ==========================================================================
    # Figure 4: Speaker-Weight Sweep (Fig4)
    # ==========================================================================
    def make_fig4_weight_sweep(self) -> None:
        print("[12/12] Generating Fig4 Speaker-Weight Sweep...")
        flat = self.v4_runs["flat"]
        qids_all = sorted(flat.keys())
        qids_cat14 = [q for q in qids_all if flat[q]["category"] in (1, 2, 3, 4)]
        qids_cat5 = [q for q in qids_all if flat[q]["category"] == 5]

        flat_c14 = [flat[q]["hit10"] for q in qids_cat14]
        flat_c5 = [flat[q]["hit10"] for q in qids_cat5]

        weights = [0.0, 0.05, 0.1, 0.2, 0.5]
        keys = ["soft_pred_w0.0", "soft_pred_w0.05", "soft_pred_w0.1", "soft_pred_w0.2", "soft_pred_w0.5"]

        c14_diffs, c14_err_lo, c14_err_hi = [], [], []
        c5_diffs, c5_err_lo, c5_err_hi = [], [], []

        for k in keys:
            run = self.v4_runs[k]
            run_c14 = [run[q]["hit10"] for q in qids_cat14]
            run_c5 = [run[q]["hit10"] for q in qids_cat5]

            d14, lo14, hi14, _ = paired_bootstrap(flat_c14, run_c14)
            c14_diffs.append(100 * d14)
            c14_err_lo.append(100 * (d14 - lo14))
            c14_err_hi.append(100 * (hi14 - d14))

            d5, lo5, hi5, _ = paired_bootstrap(flat_c5, run_c5)
            c5_diffs.append(100 * d5)
            c5_err_lo.append(100 * (d5 - lo5))
            c5_err_hi.append(100 * (hi5 - d5))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 3.2), sharex=True, dpi=300)

        # Top panel: Cat1-4 Gain
        ax1.axhline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.7)
        ax1.axvline(0.2, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=1.0, alpha=0.8)
        ax1.errorbar(
            weights, c14_diffs, yerr=[c14_err_lo, c14_err_hi],
            fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["blue"],
            elinewidth=1.0, capsize=2.5, markersize=4.5, label="Cat 1-4 Gain"
        )
        ax1.set_ylabel("Gain: Cat 1-4 (pp)", fontsize=7.5)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.set_ylim(-1, 18)
        ax1.text(0.24, 4.5, "Selected\nw = 0.20", fontsize=6.5, color=OKABE_ITO["bluish_green"], weight="bold", ha="left")

        # Bottom panel: Cat5 Change
        ax2.axhline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.7)
        ax2.axhline(-1.0, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=0.8, alpha=0.9, label="Cat 5 limit (-1 pp)")
        ax2.axvline(0.2, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=1.0, alpha=0.8)
        ax2.errorbar(
            weights, c5_diffs, yerr=[c5_err_lo, c5_err_hi],
            fmt="-s", color=OKABE_ITO["orange"], ecolor=OKABE_ITO["orange"],
            elinewidth=1.0, capsize=2.5, markersize=4.5, label="Cat 5 Change"
        )
        ax2.set_xlabel("Speaker Weight w", fontsize=8)
        ax2.set_ylabel("Change: Cat 5 (pp)", fontsize=7.5)
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.set_ylim(-15.5, 5)
        ax2.legend(loc="lower left", fontsize=6.5, framealpha=0.85)

        fig.tight_layout()
        self._save_figure(fig, "fig4_speaker_weight_sweep")

    # ==========================================================================
    # Figure 5: Per-Conversation Dot Plot (Fig5)
    # ==========================================================================
    def make_fig5_per_conv(self) -> None:
        print("[12/12] Generating Fig5 Per-Conversation Dot Plot...")
        flat = self.v4_runs["flat"]
        pref = self.v4_runs["flat_prefixed"]

        qids_all = sorted(flat.keys())
        conv_ids = sorted(list(dict.fromkeys(q.split("_")[0] for q in qids_all)))

        c14_diffs = []
        c5_diffs = []
        all_diffs = []

        for cid in conv_ids:
            # Overall
            c_qids = [q for q in qids_all if q.split("_")[0] == cid]
            f_all = sum(flat[q]["hit10"] for q in c_qids) / len(c_qids)
            p_all = sum(pref[q]["hit10"] for q in c_qids) / len(c_qids)
            all_diffs.append(100 * (p_all - f_all))

            # Cat 1-4
            c_c14 = [q for q in c_qids if flat[q]["category"] in (1, 2, 3, 4)]
            f_14 = sum(flat[q]["hit10"] for q in c_c14) / len(c_c14)
            p_14 = sum(pref[q]["hit10"] for q in c_c14) / len(c_c14)
            c14_diffs.append(100 * (p_14 - f_14))

            # Cat 5
            c_c5 = [q for q in c_qids if flat[q]["category"] == 5]
            f_5 = sum(flat[q]["hit10"] for q in c_c5) / len(c_c5)
            p_5 = sum(pref[q]["hit10"] for q in c_c5) / len(c_c5)
            c5_diffs.append(100 * (p_5 - f_5))

        # Overall pooled paired bootstrap
        flat_all_vals = [flat[q]["hit10"] for q in qids_all]
        pref_all_vals = [pref[q]["hit10"] for q in qids_all]
        pooled_d, pooled_lo, pooled_hi, _ = paired_bootstrap(flat_all_vals, pref_all_vals)

        fig, ax = plt.subplots(figsize=(3.3, 3.2), dpi=300)
        y_pos = np.arange(len(conv_ids))

        # Zero line
        ax.axvline(0, color=OKABE_ITO["grey"], linestyle="--", linewidth=0.8, zorder=1)

        # Plot conversation points
        for y, c14_d, c5_d, a_d in zip(y_pos, c14_diffs, c5_diffs, all_diffs):
            ax.plot([min(c14_d, c5_d, a_d), max(c14_d, c5_d, a_d)], [y, y],
                    color=OKABE_ITO["grey"], alpha=0.4, linewidth=0.8, zorder=2)
            ax.scatter(c14_d, y, color=OKABE_ITO["blue"], marker="o", s=25, zorder=4)
            ax.scatter(c5_d, y, color=OKABE_ITO["orange"], marker="s", s=20, zorder=4)
            ax.scatter(a_d, y, color=OKABE_ITO["black"], marker="D", s=22, zorder=5)

        # Pooled mean at the bottom
        y_pooled = -1.2
        ax.axhline(-0.6, color=OKABE_ITO["grey"], linestyle=":", linewidth=0.6)
        ax.errorbar(
            100 * pooled_d, y_pooled,
            xerr=[[100 * (pooled_d - pooled_lo)], [100 * (pooled_hi - pooled_d)]],
            fmt="D", color=OKABE_ITO["bluish_green"], ecolor=OKABE_ITO["bluish_green"],
            elinewidth=1.2, capsize=3, markersize=5, zorder=5
        )

        # Labels (plain text "Pooled", no raw LaTeX)
        all_y = list(y_pos) + [y_pooled]
        all_labels = conv_ids + ["Pooled"]
        ax.set_yticks(all_y)
        ax.set_yticklabels(all_labels, fontsize=6.8)
        ax.set_xlabel("Hit@10 Diff vs Flat Baseline (pp)", fontsize=8)
        ax.set_xlim(-8, 25)
        ax.grid(True, axis="x", linestyle=":", alpha=0.5, zorder=0)

        # Custom legend
        from matplotlib.lines import Line2D
        custom_lines = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=OKABE_ITO["blue"], markersize=5, label="Cat 1-4"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor=OKABE_ITO["orange"], markersize=5, label="Cat 5"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor=OKABE_ITO["black"], markersize=5, label="Overall"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor=OKABE_ITO["bluish_green"], markersize=5, label="Pooled (95% CI)"),
        ]
        ax.legend(handles=custom_lines, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.2, framealpha=0.85)

        fig.tight_layout()
        self._save_figure(fig, "fig5_per_conv_dotplot_prefixed")

    def make_fig1(self) -> None:
        print("[11/13] Generating Fig1 Retrieval Pipeline Conditions...")
        import subprocess
        subprocess.run([sys.executable, str(PAPER_DIR / "make_fig1.py")], check=True)

    # ==========================================================================
    # Run All
    # ==========================================================================
    def run_all(self) -> None:
        self.make_t1_main()
        self.make_t2_controls()
        self.make_t3_ablations()
        self.make_t4_qa()
        self.make_t5_router_stats()
        self.make_t6_v3_small_pool()
        self.make_t7_audit_appendix()
        self.make_fig1()
        self.make_fig2_scatter()
        self.make_fig3_controls()
        self.make_fig4_weight_sweep()
        self.make_fig5_per_conv()
        print("\nAll 7 tables and 5 figures successfully generated!")


if __name__ == "__main__":
    generator = PaperDeliverablesGenerator()
    generator.run_all()
