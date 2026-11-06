#!/usr/bin/env python3
"""Offline paired bootstrap and statistical analysis for QA evaluations (v4).

Compares QA runs:
  - flat_prefixed vs flat
  - soft_pred_w0.2 vs flat
  - hard_pred vs flat
  - hard_gold vs flat
  - adaptive_mixed_a0.5 vs flat
  - flat_prefixed vs soft_pred_w0.2
  - hard_pred vs flat_prefixed

Metrics:
  - Cat1-4: exact_match and token_f1 (overall and per category 1-4)
  - Cat5: adversarial_resistance and adversarial_answer_match
  - Question-level paired bootstrap (10,000 resamples, seed 42, 95% percentile CIs)
  - Conversation-cluster bootstrap (cluster = question_id prefix before '_', 10,000 resamples, seed 42, 95% percentile CIs)
  - Per-conversation sign test (wins / ties / losses, mean diff, exact two-sided binomial p)
  - Retrieval-to-QA link: fraction of Cat1-4 with gold in final top-10, and mean token F1 split by gold-in-top-10 vs not
  - Cat5 'I don't know' answer fractions
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import random
import sqlite3
import sys
from typing import Any

from scipy.stats import binomtest


def load_qa_run(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load QA evaluation JSONL file keyed by question_id."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"QA JSONL file not found: {jsonl_path}")
    data = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            data[entry["question_id"]] = entry
    return data


def load_memory_turn_mapping(sqlite_paths: list[Path]) -> dict[str, set[str]]:
    """Extract memory UUID -> set of source turn IDs mapping from sqlite collections."""
    id_to_turns: dict[str, set[str]] = {}
    for p in sqlite_paths:
        if not p.exists():
            continue
        conn = sqlite3.connect(p)
        cur = conn.cursor()
        cur.execute("SELECT point FROM points")
        for (pt_bytes,) in cur:
            pt = pickle.loads(pt_bytes)
            payload = getattr(pt, "payload", {}) or {}
            mem_id = payload.get("id") or getattr(pt, "id", None)
            turns = list(payload.get("source_message_ids") or [])
            dia_id = payload.get("dia_id")
            if dia_id and dia_id not in turns:
                turns.append(dia_id)
            if mem_id:
                if str(mem_id) not in id_to_turns:
                    id_to_turns[str(mem_id)] = set(turns)
                else:
                    id_to_turns[str(mem_id)].update(turns)
        conn.close()
    return id_to_turns


def bootstrap_ci(
    diffs: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Question-level paired bootstrap for mean difference."""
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


def cluster_bootstrap_ci(
    cluster_diffs: dict[str, list[float]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Conversation-cluster paired bootstrap for pooled mean difference."""
    clusters = list(cluster_diffs.keys())
    k = len(clusters)
    if k == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)

    all_diffs = [d for diff_list in cluster_diffs.values() for d in diff_list]
    mean = sum(all_diffs) / len(all_diffs)

    means = []
    for _ in range(n_resamples):
        sampled_clusters = rng.choices(clusters, k=k)
        sampled_diffs = []
        for c in sampled_clusters:
            sampled_diffs.extend(cluster_diffs[c])
        means.append(sum(sampled_diffs) / len(sampled_diffs))

    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    return mean, lo, hi


def conversation_sign_test(
    cluster_diffs: dict[str, list[float]],
) -> tuple[int, int, int, float, float, dict[str, float]]:
    """Per-conversation sign test on cluster mean differences."""
    conv_means = {}
    wins, ties, losses = 0, 0, 0
    for c, diffs in sorted(cluster_diffs.items()):
        cm = sum(diffs) / len(diffs) if diffs else 0.0
        conv_means[c] = cm
        if cm > 1e-9:
            wins += 1
        elif cm < -1e-9:
            losses += 1
        else:
            ties += 1

    n_eff = wins + losses
    p_val = float(binomtest(wins, n_eff, 0.5, alternative="two-sided").pvalue) if n_eff > 0 else 1.0
    mean_conv_diff = sum(conv_means.values()) / len(conv_means) if conv_means else 0.0
    return wins, ties, losses, mean_conv_diff, p_val, conv_means


def run_full_analysis(
    results_dir: Path,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    run_names = [
        "qa_v4_flat",
        "qa_v4_flat_prefixed",
        "qa_v4_soft_pred_w0.2",
        "qa_v4_hard_pred",
        "qa_v4_hard_gold",
        "qa_v4_adaptive_mixed_a0.5",
    ]
    runs = {}
    for r in run_names:
        p = results_dir / f"{r}.jsonl"
        runs[r] = load_qa_run(p)

    qids = sorted(runs["qa_v4_flat"].keys())
    print("=" * 90)
    print("QA STATISTICAL EVALUATION & PAIRED BOOTSTRAP ANALYSIS (v4)")
    print("=" * 90)
    print(f"Total questions in sample: {len(qids)}")

    # Sampled category counts
    cat_counts = defaultdict(int)
    for q in qids:
        cat_counts[runs["qa_v4_flat"][q]["category"]] += 1
    print("\nSampled Category Counts (n=500):")
    for cat in sorted(cat_counts):
        print(f"  Category {cat}: n = {cat_counts[cat]}")
    n_cat1_4 = sum(cat_counts[c] for c in [1, 2, 3, 4])
    print(f"  Cat 1-4 Total : n = {n_cat1_4}")

    # Cluster question counts
    cluster_counts = defaultdict(lambda: defaultdict(int))
    for q in qids:
        c = q.split("_")[0]
        cat = runs["qa_v4_flat"][q]["category"]
        cluster_counts[c]["total"] += 1
        if cat == 5:
            cluster_counts[c]["cat5"] += 1
        else:
            cluster_counts[c]["cat1_4"] += 1

    print("\nPer-Conversation Question Distribution (10 clusters):")
    print(f"  {'Conversation':14s} | {'Cat 1-4':8s} | {'Cat 5':8s} | {'Total':8s} | Notes")
    print("  " + "-" * 55)
    for c in sorted(cluster_counts):
        n14 = cluster_counts[c]["cat1_4"]
        n5 = cluster_counts[c]["cat5"]
        ntot = cluster_counts[c]["total"]
        notes = " < 5 Cat1-4 questions!" if n14 < 5 else " OK (>= 5)"
        print(f"  {c:14s} | {n14:8d} | {n5:8d} | {ntot:8d} |{notes}")

    structured_results: dict[str, Any] = {
        "sampled_category_counts": dict(cat_counts),
        "cluster_question_counts": {c: dict(cluster_counts[c]) for c in cluster_counts},
        "retrieval_to_qa_link": {},
        "cat5_abstention_analysis": {},
        "comparisons": {},
    }

    # Memory ID to turn mapping for retrieval-to-QA link
    sqlite_paths = [
        Path("./local_qdrant_db/collection/locomo_eval/storage.sqlite"),
        Path("./local_qdrant_db/collection/locomo_eval_prefixed/storage.sqlite"),
    ]
    id_to_turns = load_memory_turn_mapping(sqlite_paths)
    print(f"\nLoaded {len(id_to_turns)} points from storage.sqlite for turn mapping.")

    # 2. Retrieval-to-QA Link
    print("\n" + "=" * 90)
    print("RETRIEVAL-TO-QA LINK (Cat 1-4 questions, n=388)")
    print("=" * 90)
    print(
        f"{'Run':28s} | {'Gold in Top-10':16s} | {'Mean F1 (Gold in Top-10)':26s} | {'Mean F1 (Gold NOT in Top-10)':28s}"
    )
    print("-" * 105)
    for r in run_names:
        gold_in_top10 = 0
        f1_with_gold = []
        f1_without_gold = []
        for q in qids:
            d = runs[r][q]
            if d["category"] == 5:
                continue
            gold_turns = set(d.get("gold_evidence_ids", []))
            final_mems = d.get("final_retrieved_memory_ids", [])[:10]
            retrieved_turns = set()
            for mid in final_mems:
                retrieved_turns.update(id_to_turns.get(str(mid), []))
            has_gold = bool(gold_turns & retrieved_turns)
            if has_gold:
                gold_in_top10 += 1
                f1_with_gold.append(d["token_f1"])
            else:
                f1_without_gold.append(d["token_f1"])

        frac_gold = gold_in_top10 / n_cat1_4
        m_f1_with = sum(f1_with_gold) / len(f1_with_gold) if f1_with_gold else 0.0
        m_f1_without = sum(f1_without_gold) / len(f1_without_gold) if f1_without_gold else 0.0
        structured_results["retrieval_to_qa_link"][r] = {
            "gold_in_top10_count": gold_in_top10,
            "gold_in_top10_total": n_cat1_4,
            "gold_in_top10_fraction": frac_gold,
            "mean_f1_with_gold": m_f1_with,
            "count_with_gold": len(f1_with_gold),
            "mean_f1_without_gold": m_f1_without,
            "count_without_gold": len(f1_without_gold),
        }
        print(
            f"{r:28s} | {gold_in_top10:3d}/{n_cat1_4} ({100*frac_gold:5.2f}%) | "
            f"{m_f1_with:6.4f} (n={len(f1_with_gold):3d})           | "
            f"{m_f1_without:6.4f} (n={len(f1_without_gold):3d})"
        )

    # 3. Category 5 Abstention Analysis
    print("\n" + "=" * 90)
    print("CATEGORY 5: ADVERSARIAL RESISTANCE & ABSTENTION ANALYSIS (n=112)")
    print("=" * 90)
    print(
        f"{'Run':28s} | {'Adv Resistance':14s} | {'Adv Match':10s} | {'\"I don\'t know\" Count':22s}"
    )
    print("-" * 80)
    for r in run_names:
        adv_res_list = []
        adv_mat_list = []
        idk_count = 0
        for q in qids:
            d = runs[r][q]
            if d["category"] != 5:
                continue
            adv_res_list.append(d["adversarial_resistance"])
            adv_mat_list.append(d["adversarial_answer_match"])
            gen = str(d["generated_answer"]).strip().rstrip(".")
            if gen.lower() in ["i don't know", "i do not know"]:
                idk_count += 1
        n5 = len(adv_res_list)
        m_res = sum(adv_res_list) / n5
        m_mat = sum(adv_mat_list) / n5
        structured_results["cat5_abstention_analysis"][r] = {
            "adversarial_resistance": m_res,
            "adversarial_answer_match": m_mat,
            "idk_count": idk_count,
            "idk_fraction": idk_count / n5,
            "n5": n5,
        }
        print(
            f"{r:28s} | {m_res:6.4f} ({sum(adv_res_list):.0f}/{n5})   | {m_mat:6.4f}     | "
            f"{idk_count:3d}/{n5} ({100*idk_count/n5:5.2f}%)"
        )
    print("  Note: Adversarial resistance counts 'I don't know' and non-matching hallucinations as resistance.")
    print("  High resistance in routing methods (like hard_pred at 0.9821) can reflect retrieving off-speaker context,")
    print("  inducing abstention rather than actively detecting deception.")

    # 4. Paired Comparisons
    comparisons = [
        ("qa_v4_flat_prefixed", "qa_v4_flat"),
        ("qa_v4_soft_pred_w0.2", "qa_v4_flat"),
        ("qa_v4_hard_pred", "qa_v4_flat"),
        ("qa_v4_hard_gold", "qa_v4_flat"),
        ("qa_v4_adaptive_mixed_a0.5", "qa_v4_flat"),
        ("qa_v4_flat_prefixed", "qa_v4_soft_pred_w0.2"),
        ("qa_v4_hard_pred", "qa_v4_flat_prefixed"),
    ]

    print("\n" + "=" * 90)
    print("PAIRED BOOTSTRAP AND SIGN TEST RESULTS (B - A)")
    print("=" * 90)

    for b_run, a_run in comparisons:
        comp_key = f"{b_run}_vs_{a_run}"
        structured_results["comparisons"][comp_key] = {}
        print(f"\n" + "#" * 80)
        print(f"COMPARISON: {b_run} (B) vs {a_run} (A)")
        print("#" * 80)

        # Cat 1-4 Metrics
        for metric, metric_name in [("token_f1", "Token F1"), ("exact_match", "Exact Match")]:
            diffs_cat14 = []
            cluster_diffs_cat14 = defaultdict(list)
            a_vals_cat14 = []
            b_vals_cat14 = []

            for q in qids:
                if runs[a_run][q]["category"] == 5:
                    continue
                a_v = runs[a_run][q][metric]
                b_v = runs[b_run][q][metric]
                d = b_v - a_v
                diffs_cat14.append(d)
                c = q.split("_")[0]
                cluster_diffs_cat14[c].append(d)
                a_vals_cat14.append(a_v)
                b_vals_cat14.append(b_v)

            mean_a = sum(a_vals_cat14) / len(a_vals_cat14)
            mean_b = sum(b_vals_cat14) / len(b_vals_cat14)
            q_mean, q_lo, q_hi, q_p = bootstrap_ci(diffs_cat14, n_resamples=n_resamples, seed=seed)
            c_mean, c_lo, c_hi = cluster_bootstrap_ci(cluster_diffs_cat14, n_resamples=n_resamples, seed=seed)
            w, t, l, mean_cd, s_p, conv_diffs = conversation_sign_test(cluster_diffs_cat14)

            metric_res = {
                "metric_name": metric_name,
                "n": len(diffs_cat14),
                "baseline_mean": mean_a,
                "challenger_mean": mean_b,
                "diff_mean": q_mean,
                "q_ci_95": [q_lo, q_hi],
                "q_p_value": q_p,
                "cluster_ci_95": [c_lo, c_hi],
                "sign_test": {
                    "wins": w,
                    "ties": t,
                    "losses": l,
                    "p_value": s_p,
                    "mean_conv_diff": mean_cd,
                    "conv_diffs": conv_diffs,
                },
                "per_category": {},
            }

            print(f"\n--- {metric_name} (Cat 1-4, n={len(diffs_cat14)}) ---")
            print(f"  Baseline (A) Mean     : {mean_a:.4f} ({mean_a*100:5.2f}%)")
            print(f"  Challenger (B) Mean   : {mean_b:.4f} ({mean_b*100:5.2f}%)")
            print(f"  Paired Difference     : {q_mean:+.4f} ({q_mean*100:+.2f} pp)")
            print(f"  Question-level 95% CI : [{q_lo:+.4f}, {q_hi:+.4f}] ([{q_lo*100:+.2f} pp, {q_hi*100:+.2f} pp]), p={q_p:.4f}")
            print(f"  Cluster-level 95% CI  : [{c_lo:+.4f}, {c_hi:+.4f}] ([{c_lo*100:+.2f} pp, {c_hi*100:+.2f} pp])")
            print(f"  Conversation Sign Test: Wins={w}, Ties={t}, Losses={l} (p={s_p:.4f}), Mean Conv Diff={mean_cd:+.4f}")

            # Per-category breakdown for Cat 1-4
            print(f"  Per-Category Breakdown:")
            for cat_id, cat_lbl in [(1, "Cat 1 (Single)"), (2, "Cat 2 (Temporal)"), (3, "Cat 3 (Multi)"), (4, "Cat 4 (Open)")]:
                cat_diffs = [
                    runs[b_run][q][metric] - runs[a_run][q][metric]
                    for q in qids
                    if runs[a_run][q]["category"] == cat_id
                ]
                cat_c_diffs = defaultdict(list)
                for q in qids:
                    if runs[a_run][q]["category"] == cat_id:
                        cat_c_diffs[q.split("_")[0]].append(runs[b_run][q][metric] - runs[a_run][q][metric])
                cat_qm, cat_qlo, cat_qhi, cat_qp = bootstrap_ci(cat_diffs, n_resamples=n_resamples, seed=seed)
                cat_cm, cat_clo, cat_chi = cluster_bootstrap_ci(cat_c_diffs, n_resamples=n_resamples, seed=seed)
                metric_res["per_category"][f"cat_{cat_id}"] = {
                    "label": cat_lbl,
                    "n": len(cat_diffs),
                    "diff_mean": cat_qm,
                    "q_ci_95": [cat_qlo, cat_qhi],
                    "cluster_ci_95": [cat_clo, cat_chi],
                }
                print(
                    f"    {cat_lbl:16s} (n={len(cat_diffs):3d}): diff={cat_qm*100:+6.2f} pp | "
                    f"Q-CI [{cat_qlo*100:+6.2f}, {cat_qhi*100:+6.2f}] | C-CI [{cat_clo*100:+6.2f}, {cat_chi*100:+6.2f}]"
                )

            structured_results["comparisons"][comp_key][metric] = metric_res

        # Cat 5 Metrics
        for metric, metric_name in [
            ("adversarial_resistance", "Adversarial Resistance"),
            ("adversarial_answer_match", "Adversarial Answer Match"),
        ]:
            diffs_cat5 = []
            cluster_diffs_cat5 = defaultdict(list)
            a_vals_cat5 = []
            b_vals_cat5 = []
            for q in qids:
                if runs[a_run][q]["category"] != 5:
                    continue
                a_v = runs[a_run][q][metric]
                b_v = runs[b_run][q][metric]
                d = b_v - a_v
                diffs_cat5.append(d)
                c = q.split("_")[0]
                cluster_diffs_cat5[c].append(d)
                a_vals_cat5.append(a_v)
                b_vals_cat5.append(b_v)

            mean_a = sum(a_vals_cat5) / len(a_vals_cat5)
            mean_b = sum(b_vals_cat5) / len(b_vals_cat5)
            q_mean, q_lo, q_hi, q_p = bootstrap_ci(diffs_cat5, n_resamples=n_resamples, seed=seed)
            c_mean, c_lo, c_hi = cluster_bootstrap_ci(cluster_diffs_cat5, n_resamples=n_resamples, seed=seed)

            metric_res = {
                "metric_name": metric_name,
                "n": len(diffs_cat5),
                "baseline_mean": mean_a,
                "challenger_mean": mean_b,
                "diff_mean": q_mean,
                "q_ci_95": [q_lo, q_hi],
                "q_p_value": q_p,
                "cluster_ci_95": [c_lo, c_hi],
            }

            print(f"\n--- {metric_name} (Cat 5, n={len(diffs_cat5)}) ---")
            print(f"  Baseline (A) Mean     : {mean_a:.4f} ({mean_a*100:5.2f}%)")
            print(f"  Challenger (B) Mean   : {mean_b:.4f} ({mean_b*100:5.2f}%)")
            print(f"  Paired Difference     : {q_mean:+.4f} ({q_mean*100:+.2f} pp)")
            print(f"  Question-level 95% CI : [{q_lo:+.4f}, {q_hi:+.4f}] ([{q_lo*100:+.2f} pp, {q_hi*100:+.2f} pp]), p={q_p:.4f}")
            print(f"  Cluster-level 95% CI  : [{c_lo:+.4f}, {c_hi:+.4f}] ([{c_lo*100:+.2f} pp, {c_hi*100:+.2f} pp])")

            structured_results["comparisons"][comp_key][metric] = metric_res

    # Save structured results
    out_json = results_dir / "qa_bootstrap_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(structured_results, f, indent=2)
    print(f"\nSaved structured results to {out_json}")

    return structured_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("eval/results"),
        help="Directory containing QA jsonl results (default: eval/results).",
    )
    parser.add_argument("--n-resamples", type=int, default=10000, help="Bootstrap resamples (default: 10000).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random bootstrap (default: 42).")
    args = parser.parse_args()

    run_full_analysis(args.results_dir, n_resamples=args.n_resamples, seed=args.seed)


if __name__ == "__main__":
    main()
