"""Paired bootstrap CIs for retrieval runs (per-query JSONL from eval.run_experiment).

Usage:
  python eval/paired_bootstrap_retrieval.py eval/results/flat.jsonl eval/results/soft_pred.jsonl [--metric recall_at_10] [--n 10000]
Compares B - A (positive = B better), overall and per category.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(path: str, metric: str) -> dict[str, tuple[int, float]]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get(metric) is not None:
                out[d["question_id"]] = (int(d["category"]), float(d[metric]))
    return out


def boot(diffs: list[float], n: int, rng: random.Random):
    m = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=m)) / m for _ in range(n))
    mean = sum(diffs) / m
    p = 2 * min(sum(x <= 0 for x in means), sum(x >= 0 for x in means)) / n
    return mean, means[int(0.025 * n)], means[int(0.975 * n) - 1], min(p, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="recall_at_10")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    a, b = load(args.a, args.metric), load(args.b, args.metric)
    ids = sorted(set(a) & set(b))
    print(f"{args.metric}: B({args.b}) - A({args.a}); paired n={len(ids)}")
    rng = random.Random(args.seed)
    groups = {"ALL": ids}
    for i in ids:
        groups.setdefault(f"cat{a[i][0]}", []).append(i)
    for name, g in sorted(groups.items()):
        d = [b[i][1] - a[i][1] for i in g]
        mean, lo, hi, p = boot(d, args.n, rng)
        sig = "*" if lo > 0 or hi < 0 else ""
        print(f"{name:6s} n={len(g):5d}  A={100*sum(a[i][1] for i in g)/len(g):6.2f}  B={100*sum(b[i][1] for i in g)/len(g):6.2f}  diff={100*mean:+6.2f} pp  95%CI[{100*lo:+.2f}, {100*hi:+.2f}] p={p:.4f} {sig}")


if __name__ == "__main__":
    main()
