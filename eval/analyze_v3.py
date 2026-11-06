"""Comprehensive offline analysis of v3 evaluation results.

Generates outputs for Parts A1 - A7 into eval/results/v3_analysis/.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np

# Add repository search paths
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "eval" / "src"))
sys.path.insert(0, str(_repo_root / "backend" / "services" / "retrieval" / "src"))
sys.path.insert(0, str(_repo_root / "eval"))

from analyze_manual_evidence_review import parse_markdown_classifications
from eval.locomo_loader import extract_qa_entries, load_locomo_dataset
from eval.metrics import extract_gold_evidence
from eval.oracle import oracle_speakers_from_evidence, resolve_speakers


def load_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            out[data["question_id"]] = data
    return out


def boot_single(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(rng.choices(values, k=m)) / m for _ in range(n_boot))
    mean = sum(values) / m
    return mean, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def boot_paired(a_vals: list[float], b_vals: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(a_vals, b_vals, strict=False)]
    m = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=m)) / m for _ in range(n_boot))
    mean = sum(diffs) / m
    p = 2 * min(sum(x <= 0 for x in means), sum(x >= 0 for x in means)) / n_boot
    return mean, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1], min(p, 1.0)


def main() -> None:
    out_dir = Path("eval/results/v3_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading LoCoMo dataset...")
    dataset = load_locomo_dataset()
    qa_entries = extract_qa_entries(dataset)
    qa_map = {q["question_id"]: q for q in qa_entries}

    # Build turn text and speaker map
    turn_text_map: dict[str, tuple[str, str]] = {}
    for s in dataset:
        for k, v in s["conversation"].items():
            if k.startswith("session_") and isinstance(v, list):
                for t in v:
                    turn_text_map[t["dia_id"]] = (t.get("speaker", ""), t.get("text", ""))

    runs = ["flat", "hard_gold", "hard_pred", "soft_pred", "soft_gold", "hard_wrong", "hard_random"]
    data_maps = {r: load_jsonl(f"eval/results/v3/{r}.jsonl") for r in runs}

    usable_qa = [q for q in qa_entries if extract_gold_evidence(q)]
    usable_qids = sorted(q["question_id"] for q in usable_qa)
    print(f"Total QA entries: {len(qa_entries)}, Usable gold QA entries: {len(usable_qids)}")

    # -------------------------------------------------------------
    # A1. Routing analysis of hard_pred
    # -------------------------------------------------------------
    print("\n--- Running A1: Routing Analysis of hard_pred ---")
    cat1_4_qids = [q["question_id"] for q in usable_qa if q["category"] in (1, 2, 3, 4)]
    cat5_qids = [q["question_id"] for q in usable_qa if q["category"] == 5]

    def analyze_routing(qids: list[str]) -> dict[str, Any]:
        total = len(qids)
        covered = 0
        exact_match = 0
        contained = 0
        for qid in qids:
            q = qa_map[qid]
            ev = extract_gold_evidence(q)
            gold_spks = set(oracle_speakers_from_evidence(ev, q["turn_speaker_map"]))
            pred_spks = set(resolve_speakers("predicted", q["question"], qid, [], q["turn_speaker_map"]))
            if pred_spks:
                covered += 1
            if pred_spks == gold_spks:
                exact_match += 1
            if gold_spks and gold_spks.issubset(pred_spks):
                contained += 1
        return {
            "n": total,
            "covered": covered,
            "coverage_pct": 100 * covered / total if total else 0.0,
            "exact_match": exact_match,
            "exact_match_pct": 100 * exact_match / total if total else 0.0,
            "contained": contained,
            "contained_pct": 100 * contained / total if total else 0.0,
        }

    a1_overall = analyze_routing(usable_qids)
    a1_cat1_4 = analyze_routing(cat1_4_qids)
    a1_cat5 = analyze_routing(cat5_qids)

    a1_by_cat = {}
    for c in [1, 2, 3, 4, 5]:
        cqids = [q["question_id"] for q in usable_qa if q["category"] == c]
        a1_by_cat[f"cat{c}"] = analyze_routing(cqids)

    # Cat5 failure mechanism
    cat5_mismatches = []
    for qid in cat5_qids:
        q = qa_map[qid]
        ev = extract_gold_evidence(q)
        gold_spks = oracle_speakers_from_evidence(ev, q["turn_speaker_map"])
        pred_spks = resolve_speakers("predicted", q["question"], qid, [], q["turn_speaker_map"])
        if pred_spks and (set(pred_spks) != set(gold_spks)) and not set(gold_spks).issubset(set(pred_spks)):
            ev_texts = [
                f"[{eid} ({turn_text_map.get(eid, ('', ''))[0]})] {turn_text_map.get(eid, ('', ''))[1]}"
                for eid in ev
            ]
            cat5_mismatches.append(
                {
                    "question_id": qid,
                    "question": q["question"],
                    "named_speaker": pred_spks,
                    "gold_speaker": gold_spks,
                    "evidence_text": " ".join(ev_texts),
                }
            )

    # Recall@10 of hard_pred split by routed-correct vs routed-wrong vs fallback-to-flat
    hp_correct_r10: list[float] = []
    hp_wrong_r10: list[float] = []
    hp_fallback_r10: list[float] = []
    for qid in usable_qids:
        q = qa_map[qid]
        ev = extract_gold_evidence(q)
        gold_spks = set(oracle_speakers_from_evidence(ev, q["turn_speaker_map"]))
        pred_spks = set(resolve_speakers("predicted", q["question"], qid, [], q["turn_speaker_map"]))
        r10 = float(data_maps["hard_pred"][qid]["recall_at_10"])
        if not pred_spks:
            hp_fallback_r10.append(r10)
        elif pred_spks == gold_spks:
            hp_correct_r10.append(r10)
        else:
            hp_wrong_r10.append(r10)

    a1_splits = {
        "routed_correct": {
            "n": len(hp_correct_r10),
            "r10": 100 * sum(hp_correct_r10) / len(hp_correct_r10) if hp_correct_r10 else 0.0,
            "r10_ci": [100 * x for x in boot_single(hp_correct_r10)[1:]] if hp_correct_r10 else [0, 0],
        },
        "routed_wrong": {
            "n": len(hp_wrong_r10),
            "r10": 100 * sum(hp_wrong_r10) / len(hp_wrong_r10) if hp_wrong_r10 else 0.0,
            "r10_ci": [100 * x for x in boot_single(hp_wrong_r10)[1:]] if hp_wrong_r10 else [0, 0],
        },
        "fallback_flat": {
            "n": len(hp_fallback_r10),
            "r10": 100 * sum(hp_fallback_r10) / len(hp_fallback_r10) if hp_fallback_r10 else 0.0,
            "r10_ci": [100 * x for x in boot_single(hp_fallback_r10)[1:]] if hp_fallback_r10 else [0, 0],
        },
    }

    a1_results = {
        "overall": a1_overall,
        "cat1_4": a1_cat1_4,
        "cat5": a1_cat5,
        "by_cat": a1_by_cat,
        "cat5_mismatches_count": len(cat5_mismatches),
        "cat5_mismatches_pct_of_cat5": 100 * len(cat5_mismatches) / len(cat5_qids),
        "cat5_examples": cat5_mismatches[:5],
        "splits": a1_splits,
    }

    # -------------------------------------------------------------
    # A2. Cat1-4 aggregate numbers computed directly from JSONL
    # -------------------------------------------------------------
    print("--- Running A2: Cat1-4 Aggregate Numbers ---")
    a2_results: dict[str, Any] = {"n": len(cat1_4_qids), "runs": {}}
    metrics = ["recall_at_5", "recall_at_10", "evidence_coverage_at_10", "mrr"]

    for r in ["flat", "soft_pred", "hard_pred", "hard_gold", "soft_gold"]:
        a2_results["runs"][r] = {}
        for m in metrics:
            vals = [float(data_maps[r][qid][m]) for qid in cat1_4_qids]
            mean, lo, hi = boot_single(vals)
            a2_results["runs"][r][m] = {
                "mean": 100 * mean,
                "ci_95": [100 * lo, 100 * hi],
            }

    # Fraction of gold gain recovered on Cat1-4
    n_cat1_4 = len(cat1_4_qids)
    flat_r10 = [float(data_maps["flat"][q]["recall_at_10"]) for q in cat1_4_qids]
    hg_r10 = [float(data_maps["hard_gold"][q]["recall_at_10"]) for q in cat1_4_qids]
    hp_r10 = [float(data_maps["hard_pred"][q]["recall_at_10"]) for q in cat1_4_qids]
    sp_r10 = [float(data_maps["soft_pred"][q]["recall_at_10"]) for q in cat1_4_qids]

    gold_gain = sum(h - f for h, f in zip(hg_r10, flat_r10, strict=False)) / n_cat1_4
    hp_gain = sum(p - f for p, f in zip(hp_r10, flat_r10, strict=False)) / n_cat1_4
    sp_gain = sum(s - f for s, f in zip(sp_r10, flat_r10, strict=False)) / n_cat1_4

    ratio_hp = hp_gain / gold_gain if gold_gain else 0.0
    ratio_sp = sp_gain / gold_gain if gold_gain else 0.0

    rng = random.Random(42)
    n_boot = 10000
    boot_ratios_hp = []
    boot_ratios_sp = []
    indices = list(range(n_cat1_4))
    for _ in range(n_boot):
        b_idx = rng.choices(indices, k=n_cat1_4)
        b_gold = sum(hg_r10[i] - flat_r10[i] for i in b_idx) / n_cat1_4
        b_hp = sum(hp_r10[i] - flat_r10[i] for i in b_idx) / n_cat1_4
        b_sp = sum(sp_r10[i] - flat_r10[i] for i in b_idx) / n_cat1_4
        if b_gold != 0:
            boot_ratios_hp.append(b_hp / b_gold)
            boot_ratios_sp.append(b_sp / b_gold)
    boot_ratios_hp.sort()
    boot_ratios_sp.sort()

    a2_results["gold_gain_recovered"] = {
        "hard_pred": {
            "mean": 100 * ratio_hp,
            "ci_95": [100 * boot_ratios_hp[int(0.025 * n_boot)], 100 * boot_ratios_hp[int(0.975 * n_boot) - 1]],
        },
        "soft_pred": {
            "mean": 100 * ratio_sp,
            "ci_95": [100 * boot_ratios_sp[int(0.025 * n_boot)], 100 * boot_ratios_sp[int(0.975 * n_boot) - 1]],
        },
    }

    # -------------------------------------------------------------
    # A3. Cross-speaker subset
    # -------------------------------------------------------------
    print("--- Running A3: Cross-Speaker Subset ---")
    cross_qids = []
    for qid in usable_qids:
        q = qa_map[qid]
        ev = extract_gold_evidence(q)
        spks = set(q["turn_speaker_map"].get(eid) for eid in ev if q["turn_speaker_map"].get(eid))
        if len(spks) > 1:
            cross_qids.append(qid)

    a3_results: dict[str, Any] = {"n": len(cross_qids), "comparisons": {}}
    for r in ["soft_pred", "hard_pred", "hard_gold"]:
        a3_results["comparisons"][r] = {}
        for m in ["recall_at_10", "evidence_coverage_at_10", "mrr"]:
            a = [float(data_maps["flat"][q][m]) for q in cross_qids]
            b = [float(data_maps[r][q][m]) for q in cross_qids]
            mean_a = sum(a) / len(a)
            mean_b = sum(b) / len(b)
            diff, lo, hi, p = boot_paired(a, b)
            a3_results["comparisons"][r][m] = {
                "flat": 100 * mean_a,
                "target": 100 * mean_b,
                "diff": 100 * diff,
                "ci_95": [100 * lo, 100 * hi],
                "p_val": p,
            }

    # -------------------------------------------------------------
    # A4. Control decomposition for hard_random
    # -------------------------------------------------------------
    print("--- Running A4: Control Decomposition for hard_random ---")
    equals_qids = []
    overlaps_qids = []
    disjoint_qids = []

    for qid in usable_qids:
        q = qa_map[qid]
        ev = extract_gold_evidence(q)
        gold_spks = set(oracle_speakers_from_evidence(ev, q["turn_speaker_map"]))
        rand_spks = set(resolve_speakers("random", q["question"], qid, list(gold_spks), q["turn_speaker_map"], seed=0))
        if rand_spks == gold_spks:
            equals_qids.append(qid)
        if rand_spks & gold_spks:
            overlaps_qids.append(qid)
        else:
            disjoint_qids.append(qid)

    n_rand = len(usable_qids)
    r10_rand_all = sum(float(data_maps["hard_random"][q]["recall_at_10"]) for q in usable_qids) / n_rand
    r10_rand_eq = sum(float(data_maps["hard_random"][q]["recall_at_10"]) for q in equals_qids) / len(equals_qids)
    r10_rand_ov = sum(float(data_maps["hard_random"][q]["recall_at_10"]) for q in overlaps_qids) / len(overlaps_qids)
    r10_rand_dis = sum(float(data_maps["hard_random"][q]["recall_at_10"]) for q in disjoint_qids) / len(disjoint_qids)

    r10_hg = sum(float(data_maps["hard_gold"][q]["recall_at_10"]) for q in usable_qids) / n_rand
    r10_hw = sum(float(data_maps["hard_wrong"][q]["recall_at_10"]) for q in usable_qids) / n_rand

    p_eq = len(equals_qids) / n_rand
    predicted_mixture = p_eq * r10_hg + (1 - p_eq) * r10_hw

    a4_results = {
        "n": n_rand,
        "equals_count": len(equals_qids),
        "equals_pct": 100 * len(equals_qids) / n_rand,
        "overlaps_count": len(overlaps_qids),
        "overlaps_pct": 100 * len(overlaps_qids) / n_rand,
        "disjoint_count": len(disjoint_qids),
        "disjoint_pct": 100 * len(disjoint_qids) / n_rand,
        "r10_overall": 100 * r10_rand_all,
        "r10_equals": 100 * r10_rand_eq,
        "r10_overlaps": 100 * r10_rand_ov,
        "r10_disjoint": 100 * r10_rand_dis,
        "hard_gold_r10": 100 * r10_hg,
        "hard_wrong_r10": 100 * r10_hw,
        "predicted_mixture": 100 * predicted_mixture,
    }

    # -------------------------------------------------------------
    # A5. Pool-size control, offline estimate
    # -------------------------------------------------------------
    print("--- Running A5: Pool-Size Control ---")
    pool_ratios = []
    gold_turn_counts = []
    total_turn_counts = []
    for qid in usable_qids:
        q = qa_map[qid]
        ev = extract_gold_evidence(q)
        gold_spks = set(oracle_speakers_from_evidence(ev, q["turn_speaker_map"]))
        turn_map = q["turn_speaker_map"]
        tot = len(turn_map)
        g_turns = sum(1 for spk in turn_map.values() if spk in gold_spks)
        pool_ratios.append(g_turns / tot)
        gold_turn_counts.append(g_turns)
        total_turn_counts.append(tot)

    pr_arr = np.array(pool_ratios)
    a5_results = {
        "n": len(pool_ratios),
        "mean_ratio": float(np.mean(pr_arr)),
        "std_ratio": float(np.std(pr_arr)),
        "median_ratio": float(np.median(pr_arr)),
        "min_ratio": float(np.min(pr_arr)),
        "p25_ratio": float(np.percentile(pr_arr, 25)),
        "p75_ratio": float(np.percentile(pr_arr, 75)),
        "max_ratio": float(np.max(pr_arr)),
        "mean_total_turns": float(np.mean(total_turn_counts)),
        "mean_gold_turns": float(np.mean(gold_turn_counts)),
        "hard_wrong_r10": 100 * r10_hw,
    }

    # -------------------------------------------------------------
    # A6. Evidence-audit subset analysis
    # -------------------------------------------------------------
    print("--- Running A6: Evidence-Audit Subset Analysis ---")
    manual_cases = parse_markdown_classifications("eval/results/locomo_evidence_manual_review.md")
    label_counts: dict[str, int] = {}
    for c in manual_cases:
        l = c["manual_label"]
        label_counts[l] = label_counts.get(l, 0) + 1

    correct_review_qids = [
        c["question_id"]
        for c in manual_cases
        if c["manual_label"] == "Correct gold evidence"
        and data_maps["flat"].get(c["question_id"], {}).get("recall_at_10") is not None
    ]
    usable_review_qids = [
        c["question_id"]
        for c in manual_cases
        if data_maps["flat"].get(c["question_id"], {}).get("recall_at_10") is not None
    ]

    a6_correct: dict[str, Any] = {}
    for r in ["flat", "soft_pred", "hard_pred", "hard_gold"]:
        vals = [float(data_maps[r][q]["recall_at_10"]) for q in correct_review_qids]
        mean, lo, hi = boot_single(vals)
        a6_correct[r] = {"mean": 100 * mean, "ci_95": [100 * lo, 100 * hi]}

    a6_full_usable: dict[str, Any] = {}
    for r in ["flat", "soft_pred", "hard_pred", "hard_gold"]:
        vals = [float(data_maps[r][q]["recall_at_10"]) for q in usable_review_qids]
        mean, lo, hi = boot_single(vals)
        a6_full_usable[r] = {"mean": 100 * mean, "ci_95": [100 * lo, 100 * hi]}

    a6_results = {
        "total_cases": len(manual_cases),
        "label_counts": label_counts,
        "correct_subset_n": len(correct_review_qids),
        "usable_review_n": len(usable_review_qids),
        "correct_subset_r10": a6_correct,
        "full_usable_review_r10": a6_full_usable,
        "annotator_agreement": "NOT AVAILABLE (single annotator review)",
    }

    # -------------------------------------------------------------
    # A7. Flat 59.08 vs Reviewer 74.0 Analysis
    # -------------------------------------------------------------
    print("--- Running A7: Flat 59.08 vs Reviewer 74.0 Analysis ---")
    flat_data = [data_maps["flat"][qid] for qid in usable_qids]
    cat1_4_flat = [d for d in flat_data if d["category"] in (1, 2, 3, 4)]
    cat124_flat = [d for d in flat_data if d["category"] in (1, 2, 4)]

    # Alternative definitions
    def calc_stats(entries: list[dict[str, Any]]) -> dict[str, float]:
        m = len(entries)
        return {
            "n": m,
            "recall_hit_at_5": 100 * sum(d["recall_at_5"] for d in entries) / m,
            "recall_hit_at_10": 100 * sum(d["recall_at_10"] for d in entries) / m,
            "recall_hit_at_20": 100 * sum(d["recall_at_20"] for d in entries) / m,
            "recall_hit_at_50": 100 * sum(d["recall_at_50"] for d in entries) / m,
            "recall_hit_at_100": 100 * sum(d["recall_at_100"] for d in entries) / m,
            "evidence_coverage_at_10": 100 * sum(d["evidence_coverage_at_10"] for d in entries) / m,
            "mrr": 100 * sum(d["mrr"] for d in entries) / m,
        }

    a7_variants = {
        "overall_usable_gold": calc_stats(flat_data),
        "cat1_4_only": calc_stats(cat1_4_flat),
        "cat1_2_4_excluding_multihop_and_adversarial": calc_stats(cat124_flat),
        "manual_review_correct_subset_n40": a6_correct["flat"],
    }

    # Single-evidence queries vs multi-evidence queries in Flat
    single_ev = [d for d in flat_data if len(d["gold_evidence_ids"]) == 1]
    multi_ev = [d for d in flat_data if len(d["gold_evidence_ids"]) > 1]
    a7_variants["single_evidence_queries"] = calc_stats(single_ev)
    a7_variants["multi_evidence_queries"] = calc_stats(multi_ev)

    a7_results = {
        "flat_reported_v3": 59.08,
        "reviewer_target": 74.0,
        "variants": a7_variants,
    }

    # Save all results to JSON
    analysis_output = {
        "A1": a1_results,
        "A2": a2_results,
        "A3": a3_results,
        "A4": a4_results,
        "A5": a5_results,
        "A6": a6_results,
        "A7": a7_results,
    }
    with open(out_dir / "analysis_results.json", "w", encoding="utf-8") as f:
        json.dump(analysis_output, f, indent=2)

    print("\nSaved full analysis JSON to eval/results/v3_analysis/analysis_results.json")


if __name__ == "__main__":
    main()
