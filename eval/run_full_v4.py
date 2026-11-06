#!/usr/bin/env python3
"""Run LoCoMo v4 evaluation (100+100 candidates) selectively and compute bootstrap stats.

Examples:
  uv run python eval/run_full_v4.py --list
  uv run python eval/run_full_v4.py                          # run only runs not yet completed
  uv run python eval/run_full_v4.py --groups controls baselines
  uv run python eval/run_full_v4.py --only hard_random soft_gold
  uv run python eval/run_full_v4.py --only soft_pred_w0.2 --force
  uv run python eval/run_full_v4.py --dry-run --groups rerank_temporal
  uv run python eval/run_full_v4.py --bootstrap-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure local Qdrant is selected
os.environ["QDRANT_MODE"] = "local"
os.environ["QDRANT_LOCAL_PATH"] = "./local_qdrant_db"

repo_root = Path(__file__).resolve().parent.parent
out_dir = repo_root / "eval" / "results" / "v4"
out_dir.mkdir(parents=True, exist_ok=True)

log_path = out_dir / "pipeline_execution.log"

# Same budget for EVERY run. Do not vary per run.
common_args = [
    "--top-k", "10",
    "--evaluation-k", "100",
    "--semantic-k", "100",
    "--bm25-k", "100",
    "--candidate-k", "100",
    "--concurrency", "4",
    "--no-progress",
    "--output-dir", str(out_dir),
]

PREFIXED_COLLECTION = "locomo_eval_prefixed"  # must be ingested first ("Speaker: text")
SOFT = ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.1"]

# (name, group, extra_args, extra_env)
runs: list[tuple[str, str, list[str], dict[str, str]]] = [
    # core (already run once)
    ("flat", "core", ["--mode", "flat"], {}),
    ("hard_gold", "core", ["--mode", "hard", "--speaker-source", "gold"], {}),
    ("hard_pred", "core", ["--mode", "hard", "--speaker-source", "predicted"], {}),
    ("soft_pred", "core", SOFT, {}),
    ("hard_wrong", "core", ["--mode", "hard", "--speaker-source", "wrong"], {}),
    ("adaptive", "core", ["--mode", "adaptive"], {}),
    # mixed (already run once)
    ("adaptive_mixed_a0.5", "mixed", ["--mode", "adaptive_mixed", "--speaker-source", "predicted", "--mixed-alpha", "0.5"], {}),
    ("adaptive_mixed_a0.7", "mixed", ["--mode", "adaptive_mixed", "--speaker-source", "predicted", "--mixed-alpha", "0.7"], {}),
    ("adaptive_mixed_a0.9", "mixed", ["--mode", "adaptive_mixed", "--speaker-source", "predicted", "--mixed-alpha", "0.9"], {}),
    # speaker weight ablation (already run once)
    ("soft_pred_w0.0", "ablation", ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.0"], {}),
    ("soft_pred_w0.05", "ablation", ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.05"], {}),
    ("soft_pred_w0.2", "ablation", ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.2"], {}),
    ("soft_pred_w0.5", "ablation", ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.5"], {}),
    # controls (new at 100+100)
    ("hard_random", "controls", ["--mode", "hard", "--speaker-source", "random", "--speaker-seed", "0"], {}),
    ("pool_matched", "controls", ["--mode", "hard", "--speaker-source", "pool_matched", "--speaker-seed", "0"], {}),
    ("soft_gold", "controls", ["--mode", "soft", "--speaker-source", "gold", "--speaker-weight", "0.1"], {}),
    # controls2 (new: pool_matched_gold & recency baseline)
    ("pool_matched_gold", "controls2", ["--mode", "hard", "--speaker-source", "pool_matched_gold", "--speaker-seed", "0"], {}),
    ("recency", "controls2", ["--mode", "recency"], {}),
    # baselines (new)
    ("bm25_only", "baselines", ["--mode", "flat", "--semantic-weight", "0", "--bm25-weight", "1"], {}),
    ("dense_only", "baselines", ["--mode", "flat", "--semantic-weight", "1", "--bm25-weight", "0"], {}),
    # speaker-prefixed index (new; requires the prefixed ingestion first)
    ("flat_prefixed", "prefixed", ["--mode", "flat"], {"QDRANT_COLLECTION_NAME": PREFIXED_COLLECTION}),
    ("soft_pred_prefixed", "prefixed", SOFT, {"QDRANT_COLLECTION_NAME": PREFIXED_COLLECTION}),
    ("soft_pred_w0.2_prefixed", "prefixed", ["--mode", "soft", "--speaker-source", "predicted", "--speaker-weight", "0.2"], {"QDRANT_COLLECTION_NAME": PREFIXED_COLLECTION}),
    ("hard_pred_prefixed", "prefixed", ["--mode", "hard", "--speaker-source", "predicted"], {"QDRANT_COLLECTION_NAME": PREFIXED_COLLECTION}),
    # reranker / temporal (new)
    ("flat_rerank", "rerank_temporal", ["--mode", "flat", "--reranker", "on"], {}),
    ("soft_pred_rerank", "rerank_temporal", [*SOFT, "--reranker", "on"], {}),
    ("temporal", "rerank_temporal", ["--mode", "flat", "--temporal-weight", "0.1"], {}),
    ("soft_pred_temporal", "rerank_temporal", [*SOFT, "--temporal-weight", "0.1"], {}),
]
RUN_NAMES = [r[0] for r in runs]


def log(msg: str) -> None:
    t_str = time.strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{t_str}] {msg}"
    print(formatted, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")


def is_run_completed(run_name: str) -> bool:
    summary_file = out_dir / f"{run_name}_summary.json"
    jsonl_file = out_dir / f"{run_name}.jsonl"
    if summary_file.exists() and jsonl_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("total_queries", 0) >= 1980:
                return True
        except Exception:
            return False
    return False


def run_experiment(run_name: str, extra_args: list[str], extra_env: dict[str, str], dry: bool) -> bool:
    cmd = [
        sys.executable, "-m", "eval.run_experiment",
        "--run-name", run_name,
        *extra_args,
        *common_args,
    ]
    env_str = " ".join(f"{k}={v}" for k, v in extra_env.items())
    log(f"Starting run: {run_name} {env_str} args: {' '.join(extra_args)}")
    if dry:
        return True
    start = time.monotonic()
    env = {**os.environ, **extra_env}
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    if res.returncode != 0:
        log(f"ERROR in run {run_name} (code {res.returncode}):\n{res.stderr[-2000:]}")
        return False
    log(f"Completed {run_name} in {elapsed:.1f}s.")
    return True


def run_bootstrap() -> None:
    flat_jsonl = out_dir / "flat.jsonl"
    if not flat_jsonl.exists():
        log("Cannot run bootstrap: flat.jsonl not found.")
        return

    bootstrap_script = repo_root / "eval" / "paired_bootstrap_retrieval.py"
    bootstrap_out = out_dir / "bootstrap_results.txt"

    with open(bootstrap_out, "w", encoding="utf-8") as bf:
        for run_name in RUN_NAMES:
            target_jsonl = out_dir / f"{run_name}.jsonl"
            if run_name == "flat" or not target_jsonl.exists():
                continue
            for metric in ["recall_at_10", "recall_at_100", "mrr"]:
                header = f"\n{'='*70}\nBOOTSTRAP: {run_name} vs flat on {metric}\n{'='*70}\n"
                bf.write(header)
                cmd = [
                    sys.executable, str(bootstrap_script),
                    str(flat_jsonl), str(target_jsonl),
                    "--metric", metric,
                    "--n", "10000",
                    "--seed", "42",
                ]
                res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True)
                bf.write(res.stdout + (res.stderr if res.returncode else "") + "\n")

    log(f"All bootstrap results saved to {bootstrap_out}")


def select(args: argparse.Namespace) -> list[tuple[str, str, list[str], dict[str, str]]]:
    groups = sorted({r[1] for r in runs})
    if args.only:
        bad = [n for n in args.only if n not in RUN_NAMES]
        if bad:
            sys.exit(f"Unknown run(s): {bad}. Use --list.")
        sel = [r for r in runs if r[0] in args.only]
    elif args.groups:
        bad = [g for g in args.groups if g not in groups]
        if bad:
            sys.exit(f"Unknown group(s): {bad}. Groups: {groups}")
        sel = [r for r in runs if r[1] in args.groups]
    else:
        sel = list(runs)
    if args.skip:
        sel = [r for r in sel if r[0] not in args.skip]
    if not args.force:
        sel = [r for r in sel if not is_run_completed(r[0])]
    return sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list runs with done/pending status")
    ap.add_argument("--only", nargs="+", help="run only these named runs")
    ap.add_argument("--groups", nargs="+", help="run only these groups")
    ap.add_argument("--skip", nargs="+", help="skip these runs")
    ap.add_argument("--force", action="store_true", help="rerun even if completed")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, execute nothing")
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--bootstrap-only", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name, group, _, _ in runs:
            print(f"{'done   ' if is_run_completed(name) else 'pending'}  {group:16s} {name}")
        return
    if args.bootstrap_only:
        run_bootstrap()
        return

    sel = select(args)
    log(f"Starting LoCoMo v4 pipeline ({len(sel)} run(s) selected): {[r[0] for r in sel]}")
    failed = []
    for idx, (name, _, extra_args, extra_env) in enumerate(sel, 1):
        log(f"Progress: [{idx}/{len(sel)}] {name}")
        if not run_experiment(name, extra_args, extra_env, args.dry_run):
            failed.append(name)  # keep going; report at the end
    if not args.no_bootstrap and not args.dry_run:
        log("Running paired bootstrap statistical tests against flat...")
        run_bootstrap()
    if failed:
        log(f"Failed runs: {failed}")
        sys.exit(1)
    log("Pipeline complete!")


if __name__ == "__main__":
    main()