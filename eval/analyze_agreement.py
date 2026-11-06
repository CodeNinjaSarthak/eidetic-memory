#!/usr/bin/env python3
"""Inter-annotator agreement analysis and evaluation on consensus subsets.

Analyzes agreement between first-annotator key and second annotator's completed sheet (XLSX/CSV):
  - 4-class raw agreement and Cohen's kappa (CORRECT, WRONG, AMBIGUOUS, MULTI-HOP)
  - Collapsed binary agreement and Cohen's kappa (CORRECT vs NOT_CORRECT)
  - 4x4 Confusion Matrix
  - Full list of disagreeing rows
  - Optional: recompute Hit@10 on (a) both CORRECT and (b) either CORRECT subsets with 95% CIs.

Usage:
  python eval/analyze_agreement.py completed_sheet.xlsx --key eval/results/annotation/annotation_key.csv
  python eval/analyze_agreement.py completed_sheet.xlsx --recompute-hit10
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix

VALID_CLASSES = ["CORRECT", "WRONG", "AMBIGUOUS", "MULTI-HOP"]
COLLAPSED_CLASSES = ["CORRECT", "NOT_CORRECT"]


def load_key(key_path: Path) -> dict[int, dict[str, str]]:
    """Load first annotator key mapping row_id -> {question_id, label}."""
    if not key_path.exists():
        raise FileNotFoundError(f"Key file not found: {key_path}")

    key_data = {}
    with open(key_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            r_id = int(row["row_id"])
            lbl = row["first_annotator_label"].strip().upper()
            if lbl not in VALID_CLASSES:
                raise ValueError(f"Invalid label '{lbl}' in key for row_id {r_id}")
            key_data[r_id] = {
                "row_id": r_id,
                "question_id": row["question_id"].strip(),
                "label": lbl,
            }
    return key_data


def load_sheet(sheet_path: Path) -> dict[int, dict[str, Any]]:
    """Load completed annotation sheet (XLSX or CSV). Refuses if labels missing or invalid."""
    if not sheet_path.exists():
        raise FileNotFoundError(f"Annotation sheet not found: {sheet_path}")

    sheet_data = {}
    if sheet_path.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(sheet_path, data_only=True)
        ws = wb["Label"] if "Label" in wb.sheetnames else wb.active

        headers = {}
        for col_idx in range(1, ws.max_column + 1):
            h_val = ws.cell(row=1, column=col_idx).value
            if h_val:
                headers[str(h_val).strip().lower()] = col_idx

        if "row_id" not in headers or "label" not in headers:
            raise ValueError(
                f"Required headers 'row_id' and 'label' not found in sheet: {list(headers.keys())}"
            )

        row_col = headers["row_id"]
        lbl_col = headers["label"]
        q_col = headers.get("question")
        note_col = headers.get("note")

        for r_idx in range(2, ws.max_row + 1):
            r_id_val = ws.cell(row=r_idx, column=row_col).value
            if r_id_val is None:
                continue
            try:
                r_id = int(r_id_val)
            except ValueError:
                continue

            lbl_val = ws.cell(row=r_idx, column=lbl_col).value
            if lbl_val is None or not str(lbl_val).strip():
                raise ValueError(
                    f"Missing label at row_id {r_id} (sheet row {r_idx}). Refusing to run."
                )

            lbl = str(lbl_val).strip().upper()
            if lbl not in VALID_CLASSES:
                raise ValueError(
                    f"Invalid label '{lbl_val}' at row_id {r_id} (sheet row {r_idx}). "
                    f"Must be one of: {VALID_CLASSES}"
                )

            question = str(ws.cell(row=r_idx, column=q_col).value or "") if q_col else ""
            note = str(ws.cell(row=r_idx, column=note_col).value or "") if note_col else ""

            sheet_data[r_id] = {
                "row_id": r_id,
                "label": lbl,
                "question": question,
                "note": note,
            }

    elif sheet_path.suffix.lower() == ".csv":
        with open(sheet_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers_lower = {k.strip().lower(): k for k in (reader.fieldnames or [])}
            if "row_id" not in headers_lower or "label" not in headers_lower:
                raise ValueError(
                    f"Required headers 'row_id' and 'label' not found in CSV: {reader.fieldnames}"
                )
            k_row = headers_lower["row_id"]
            k_lbl = headers_lower["label"]
            k_q = headers_lower.get("question")
            k_note = headers_lower.get("note")

            for r_idx, row in enumerate(reader, start=2):
                r_id_val = row.get(k_row)
                if not r_id_val:
                    continue
                r_id = int(r_id_val)
                lbl_val = row.get(k_lbl)
                if lbl_val is None or not str(lbl_val).strip():
                    raise ValueError(
                        f"Missing label at row_id {r_id} (CSV line {r_idx}). Refusing to run."
                    )
                lbl = str(lbl_val).strip().upper()
                if lbl not in VALID_CLASSES:
                    raise ValueError(
                        f"Invalid label '{lbl_val}' at row_id {r_id} (CSV line {r_idx}). "
                        f"Must be one of: {VALID_CLASSES}"
                    )
                sheet_data[r_id] = {
                    "row_id": r_id,
                    "label": lbl,
                    "question": row.get(k_q, ""),
                    "note": row.get(k_note, ""),
                }
    else:
        raise ValueError(f"Unsupported file format: {sheet_path}. Expected .xlsx or .csv.")

    return sheet_data


def bootstrap_hit10(values: list[float], n_resamples: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Compute mean and 95% bootstrap confidence interval."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    m = len(values)
    mean = sum(values) / m
    resamples = sorted(sum(rng.choices(values, k=m)) / m for _ in range(n_resamples))
    lo = resamples[int(0.025 * n_resamples)]
    hi = resamples[int(0.975 * n_resamples) - 1]
    return mean, lo, hi


def bootstrap_diff(
    diffs: list[float], n_resamples: int = 10000, seed: int = 42
) -> tuple[float, float, float, float]:
    """Compute mean and 95% bootstrap confidence interval for paired differences."""
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0
    rng = random.Random(seed)
    m = len(diffs)
    mean = sum(diffs) / m
    resamples = sorted(sum(rng.choices(diffs, k=m)) / m for _ in range(n_resamples))
    lo = resamples[int(0.025 * n_resamples)]
    hi = resamples[int(0.975 * n_resamples) - 1]
    p = 2 * min(sum(x <= 0 for x in resamples), sum(x >= 0 for x in resamples)) / n_resamples
    return mean, lo, hi, min(p, 1.0)


def run_retrieval_recomputation(
    key_data: dict[int, dict[str, str]],
    sheet_data: dict[int, dict[str, Any]],
    v4_dir: Path,
    n_resamples: int = 10000,
    seed: int = 42,
) -> None:
    """Recompute Hit@10 for flat, soft_pred_w0.2, flat_prefixed, hard_pred, hard_gold on agreement subsets."""
    print("\n" + "=" * 90)
    print("RETRIEVAL EVALUATION ON ANNOTATOR CONSENSUS SUBSETS (v4, Hit@10)")
    print("=" * 90)

    # Identify subsets
    row_ids = sorted(key_data.keys())
    both_correct_qids = [
        key_data[r]["question_id"]
        for r in row_ids
        if key_data[r]["label"] == "CORRECT" and sheet_data[r]["label"] == "CORRECT"
    ]
    either_correct_qids = [
        key_data[r]["question_id"]
        for r in row_ids
        if key_data[r]["label"] == "CORRECT" or sheet_data[r]["label"] == "CORRECT"
    ]

    target_runs = [
        ("flat", v4_dir / "flat.jsonl"),
        ("soft_pred_w0.2", v4_dir / "soft_pred_w0.2.jsonl"),
        ("flat_prefixed", v4_dir / "flat_prefixed.jsonl"),
        ("hard_pred", v4_dir / "hard_pred.jsonl"),
        ("hard_gold", v4_dir / "hard_gold.jsonl"),
    ]

    # Load retrieval results
    run_q_results: dict[str, dict[str, float]] = {}
    for r_name, r_path in target_runs:
        if not r_path.exists():
            print(f"Warning: {r_path} not found. Skipping retrieval recomputation for {r_name}.")
            continue
        scores = {}
        with open(r_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("recall_at_10") is not None:
                    scores[d["question_id"]] = float(d["recall_at_10"])
        run_q_results[r_name] = scores

    subsets_to_eval = [
        (f"(a) Both Annotators Label CORRECT (n={len(both_correct_qids)})", both_correct_qids),
        (f"(b) Either Annotator Says CORRECT (n={len(either_correct_qids)})", either_correct_qids),
    ]

    for subset_title, q_list in subsets_to_eval:
        print(f"\nSubset: {subset_title}")
        print(f"{'Method':22s} | {'Hit@10 Mean':12s} | {'95% Bootstrap CI':24s}")
        print("-" * 64)
        for r_name, _ in target_runs:
            if r_name not in run_q_results:
                print(f"{r_name:22s} | NOT RUN")
                continue
            scores = run_q_results[r_name]
            vals = [scores[qid] for qid in q_list if qid in scores]
            mean, lo, hi = bootstrap_hit10(vals, n_resamples=n_resamples, seed=seed)
            print(f"{r_name:22s} | {100*mean:6.2f}%     | [{100*lo:6.2f}%, {100*hi:6.2f}%]")

        print(f"\n  Paired Differences vs flat ({subset_title}):")
        print(f"  {'Method':20s} | {'Mean Diff':12s} | {'95% Bootstrap CI':24s} | p-value")
        print("  " + "-" * 70)
        flat_scores = run_q_results.get("flat", {})
        for r_name, _ in target_runs:
            if r_name == "flat":
                continue
            if r_name not in run_q_results:
                print(f"  {r_name:20s} | NOT RUN")
                continue
            scores = run_q_results[r_name]
            diffs = [scores[qid] - flat_scores[qid] for qid in q_list if qid in scores and qid in flat_scores]
            d_mean, d_lo, d_hi, d_p = bootstrap_diff(diffs, n_resamples=n_resamples, seed=seed)
            print(f"  {r_name:20s} | {100*d_mean:+6.2f} pp   | [{100*d_lo:+6.2f} pp, {100*d_hi:+6.2f} pp] | p={d_p:.4f}")
        print("  Note: With sample size this small, bootstrap confidence intervals are wide.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path, help="Path to completed annotation sheet (xlsx or csv).")
    parser.add_argument(
        "--key",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "annotation" / "annotation_key.csv",
        help="Path to annotation_key.csv (default: eval/results/annotation/annotation_key.csv).",
    )
    parser.add_argument(
        "--recompute-hit10",
        "--eval-retrieval",
        dest="recompute_hit10",
        action="store_true",
        help="Recompute Hit@10 for key methods on (a) both CORRECT and (b) either CORRECT subsets.",
    )
    parser.add_argument(
        "--v4-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "v4",
        help="Path to v4 results directory containing JSONL files (default: eval/results/v4).",
    )
    parser.add_argument("--n-resamples", type=int, default=10000, help="Number of bootstrap resamples (default: 10000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap (default: 42).")
    args = parser.parse_args()

    key_data = load_key(args.key)
    sheet_data = load_sheet(args.sheet)

    missing_in_sheet = set(key_data.keys()) - set(sheet_data.keys())
    if missing_in_sheet:
        raise ValueError(f"Sheet is missing {len(missing_in_sheet)} row_ids from key: {sorted(missing_in_sheet)}")

    row_ids = sorted(key_data.keys())
    y_first = [key_data[r]["label"] for r in row_ids]
    y_second = [sheet_data[r]["label"] for r in row_ids]

    n_total = len(row_ids)
    n_agree_4 = sum(1 for y1, y2 in zip(y_first, y_second) if y1 == y2)
    raw_agree_4 = n_agree_4 / n_total
    kappa_4 = cohen_kappa_score(y_first, y_second, labels=VALID_CLASSES)

    # Collapsed binary: Correct vs not-Correct
    y_first_bin = ["CORRECT" if y == "CORRECT" else "NOT_CORRECT" for y in y_first]
    y_second_bin = ["CORRECT" if y == "CORRECT" else "NOT_CORRECT" for y in y_second]
    n_agree_bin = sum(1 for b1, b2 in zip(y_first_bin, y_second_bin) if b1 == b2)
    raw_agree_bin = n_agree_bin / n_total
    kappa_bin = cohen_kappa_score(y_first_bin, y_second_bin, labels=COLLAPSED_CLASSES)

    print("=" * 80)
    print("INTER-ANNOTATOR AGREEMENT REPORT")
    print(f"Total Rows Evaluated: {n_total}")
    print("=" * 80)

    print("\n1. OVERALL AGREEMENT METRICS:")
    print(f"  4-Class Raw Agreement : {raw_agree_4*100:6.2f}% ({n_agree_4}/{n_total} rows)")
    print(f"  4-Class Cohen's Kappa : {kappa_4:6.4f}")
    print(f"  Binary Raw Agreement  : {raw_agree_bin*100:6.2f}% ({n_agree_bin}/{n_total} rows) [Correct vs Not-Correct]")
    print(f"  Binary Cohen's Kappa  : {kappa_bin:6.4f}")

    # Per-label counts
    from collections import Counter
    c1 = Counter(y_first)
    c2 = Counter(y_second)
    print("\n1b. PER-LABEL MARGINAL COUNTS:")
    print(f"  {'Label':14s} | {'Annotator 1 (Key)':18s} | {'Annotator 2 (Sheet)':19s}")
    print("  " + "-" * 57)
    for lbl in VALID_CLASSES:
        print(f"  {lbl:14s} | {c1[lbl]:18d} | {c2[lbl]:19d}")
    print("  " + "-" * 57)
    print(f"  {'Total':14s} | {n_total:18d} | {n_total:19d}")

    # 4x4 Confusion Matrix
    cm_4 = confusion_matrix(y_first, y_second, labels=VALID_CLASSES)
    print("\n2. 4x4 CONFUSION MATRIX (Rows: First Annotator / Key; Columns: Second Annotator / Sheet):")
    header_col = f"{'Annotator 1 \\ 2':16s}" + "".join(f"{cls:>13s}" for cls in VALID_CLASSES) + f"{'Total':>10s}"
    print("-" * len(header_col))
    print(header_col)
    print("-" * len(header_col))
    for idx, r_cls in enumerate(VALID_CLASSES):
        row_vals = "".join(f"{cm_4[idx, c_idx]:13d}" for c_idx in range(len(VALID_CLASSES)))
        r_sum = sum(cm_4[idx, :])
        print(f"{r_cls:16s}{row_vals}{r_sum:10d}")
    print("-" * len(header_col))
    col_sums = "".join(f"{sum(cm_4[:, c_idx]):13d}" for c_idx in range(len(VALID_CLASSES)))
    print(f"{'Total':16s}{col_sums}{n_total:10d}")

    # Disagreeing rows
    disagree_rows = [
        (r, key_data[r]["question_id"], key_data[r]["label"], sheet_data[r]["label"], sheet_data[r].get("question", ""), sheet_data[r].get("note", ""))
        for r in row_ids
        if key_data[r]["label"] != sheet_data[r]["label"]
    ]

    print(f"\n3. DISAGREEING ROWS ({len(disagree_rows)} total):")
    if not disagree_rows:
        print("  None (100% agreement).")
    else:
        print(f"  {'row_id':6s} | {'question_id':14s} | {'Key Label':11s} | {'Sheet Label':11s} | {'Note / Comment'}")
        print("  " + "-" * 75)
        for r_id, q_id, k_lbl, s_lbl, _, note in disagree_rows:
            note_str = f" [Note: {note}]" if note else ""
            print(f"  {r_id:6d} | {q_id:14s} | {k_lbl:11s} | {s_lbl:11s} |{note_str}")

    if args.recompute_hit10:
        run_retrieval_recomputation(
            key_data=key_data,
            sheet_data=sheet_data,
            v4_dir=args.v4_dir,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
