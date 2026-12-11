<h1 align="center">Where Does Speaker Information Help Conversational Memory Retrieval?<br>A Controlled Study on LoCoMo</h1>

<p align="center">
  <a href="https://github.com/CodeNinjaSarthak/eidetic-memory">Sarthak Chauhan</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13%2B-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/license-Apache%202.0-green?style=flat-square" />
  <img src="https://github.com/CodeNinjaSarthak/eidetic-memory/actions/workflows/ci.yml/badge.svg" />
</p>

Official code and reproducibility repository for **"Where Does Speaker Information Help Conversational Memory Retrieval? A Controlled Study on LoCoMo"**.

<p align="center">
  <img src="eval/paper/fig1_preview.png" width="88%" alt="Where speaker information enters the retrieval pipeline" />
</p>

---

## Key Findings

We evaluate speaker conditioning on **LoCoMo** (10 conversations, 5,882 turns, $n=1{,}982$ questions: Cat 1–4 $n=1{,}536$, Cat 5 adversarial $n=446$) under a fixed retrieval pipeline (`BAAI/bge-base-en-v1.5` dense + BM25 hybrid, 100+100 candidates, top-$K=10$, evaluation depth 100):

1. **Gold speaker knowledge is a large but partly structural upper bound.** Knowing the gold speaker raises All Hit@10 by **+16.90 pp** (60.09% → 76.99%), but a pool-shrinkage control that keeps the gold evidence (`Pool-matched gold`) reproduces up to **51.3%** of that gain overall (**44.6%** on Cat 1–4).
2. **Making the speaker visible in the text is the most robust practical signal.** Prefixing each turn as `"Name: text"` (`Prefixed flat`) recovers **66.8%** of the gold gap on Cat 1–4 (**+12.57** of +18.82 pp) with no router and no tuned weight, and beats the flat baseline in **10/10** conversations.
3. **Scoring and routing add little on top, and hard routing is brittle.** Hard routing from the query reaches 75.33% on Cat 1–4, but drops Cat 5 Hit@10 by **−45.07 pp** (64.80% → 19.73%) because ~75% of adversarial questions name a speaker who is not the evidence speaker.
4. **Two common add-ons did not help.** An off-the-shelf cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) lowers All Hit@10 by **−5.80 pp** (60.09% → 54.29%), and session-level temporal weighting adds **+0.81 pp**.

---

## Installation

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/CodeNinjaSarthak/eidetic-memory.git
cd eidetic-memory
uv sync --all-packages
```

---

## Reproducing Paper Tables & Figures

All 7 LaTeX/CSV tables (`t1`–`t7`) and 5 vector PDF figures (`fig1`–`fig5`) can be regenerated from the evaluation outputs:

```bash
uv run python eval/paper/make_all.py
```

See [eval/paper/README.md](eval/paper/README.md) for the full inventory of generated deliverables and source result files.

---

## Main Results (LoCoMo, Hit@10 %)

| Method | Cat 1–4 | $\Delta$ vs Flat | Cat 5 | $\Delta$ vs Flat | All Hit@10 | MRR | Conv. wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat hybrid | 58.72 | -- | 64.80 | -- | 60.09 | 37.90 | -- |
| BM25 only | 54.23 | −4.49 | 61.66 | −3.14 | 55.90 | 35.80 | 2/10 |
| Dense only | 45.12 | −13.61 | 52.47 | −12.33 | 46.77 | 25.96 | 0/10 |
| Recency | 1.69 | −57.03 | 1.79 | −63.00 | 1.72 | 0.96 | 0/10 |
| Reranker, flat | 51.69 | −7.03 | 63.23 | −1.57 | 54.29 | 38.06 | 1/10 |
| **Prefixed flat** | **71.29** | **+12.57** | **65.92** | **+1.12** | **70.08** | **45.28** | **10/10** |
| Soft scoring ($w=0.1$) | 64.84 | +6.12 | 65.70 | +0.90 | 65.04 | 41.61 | 10/10 |
| Soft scoring ($w=0.2$) | 68.68 | +9.96 | 65.70 | +0.90 | 68.01 | 44.59 | 10/10 |
| Mixed routing ($\alpha=0.5$) | 72.27 | +13.54 | 65.70 | +0.90 | 70.79 | 45.51 | 10/10 |
| Prefixed + soft ($w=0.1$) | 72.92 | +14.19 | 62.33 | −2.47 | 70.53 | 45.45 | 10/10 |
| Hard routing (predicted) | 75.33 | +16.60 | 19.73 | −45.07 | 62.82 | 43.80 | 8/10 |
| *Soft scoring, gold (upper bound)* | *65.17* | *+6.45* | *69.28* | *+4.48* | *66.09* | *42.69* | *10/10* |
| *Hard filter, gold (upper bound)* | *77.54* | *+18.82* | *75.11* | *+10.31* | *76.99* | *54.85* | *10/10* |

---

## Repository Structure

```
eidetic-memory/
├── eval/
│   ├── paper/             # Camera-ready table/figure generator (make_all.py, make_fig1.py)
│   └── ...                # LoCoMo evaluation scripts
├── backend/               # Core retrieval and memory services
├── frontend/              # Web UI
├── tools/                 # Release utilities
├── pyproject.toml         # Python dependencies
└── uv.lock                # Locked environment
```

---

## Citing

If you find this code or analysis useful, please cite:

```bibtex
@misc{chauhan2026speaker,
  title={Where Does Speaker Information Help Conversational Memory Retrieval? A Controlled Study on LoCoMo},
  author={Chauhan, Sarthak},
  year={2026},
  url={https://github.com/CodeNinjaSarthak/eidetic-memory}
}
```

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).
