---
title: Eidetic Memory Demo
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: true
app_port: 7860
---

# 🧠 Eidetic Memory

**Long-term memory for AI agents — extracts, evolves, and retrieves facts across conversations.**

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13%2B-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/license-Apache%202.0-green?style=flat-square" />
  <img src="https://github.com/CodeNinjaSarthak/eidetic-memory/actions/workflows/ci.yml/badge.svg" />
  <img src="https://img.shields.io/badge/LLM-Claude%20%7C%20Gemini%20%7C%20Azure%20%7C%20Groq-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/vector%20store-Qdrant-red?style=flat-square" />
  <img src="https://img.shields.io/badge/LoCoMo_QA-66.6%25-brightgreen?style=flat-square" />
</p>

---

## ✨ Why Eidetic Memory

- 🧠 **Remembers what matters** — extracts atomic facts from every conversation turn, not raw chat logs
- ⚡ **Evolves over time** — ADD, UPDATE, DELETE, NOOP decisions keep memory fresh and conflict-free
- 🎯 **Retrieves the right context** — semantic search + neural reranking surfaces the most recent, relevant facts at query time
- 🗣️ **Multi-party ready** — per-speaker memory isolation prevents cross-speaker contamination in group conversations
- 🔌 **Any LLM, any time** — swap Claude, Gemini, Azure OpenAI, or Groq with a single env var
- 📊 **Benchmark-validated** — 66.6% QA accuracy on LoCoMo, +50.2 pp on temporal questions over RAG, at just 1.02 LLM calls per query

---

## How It Works

Every conversation turn passes through a four-stage pipeline:

```mermaid
flowchart TD
    A[User Message] --> CTX["Context Assembly\ncurrent speaker · rolling summary (every 15 turns) · recent msgs (last 10)"]
    CTX --> B[ExtractionPipeline]
    B -->|candidate facts + speaker attribution| C[EvolutionEngine]
    C -->|ADD / UPDATE / DELETE / NOOP| D[QdrantMemoryStore]
    D -->|stored embeddings + payloads| E[(Qdrant Vector DB)]

    F[Query] --> G[MemoryRetriever]
    G -->|embed query| H["Vector Search\ntop-k × 3 candidates\n(per-speaker namespace)"]
    H --> E
    E -->|candidates| I[Local Cross-Encoder\ncross-encoder/ms-marco-MiniLM-L-6-v2]
    I -->|top-k reranked facts| J[Answer Generation LLM]
    J --> K[Response]
    J -->|"don't know + non-OD (1.7%)"| L[Two-pass Rephrase]
    L --> G

    style I fill:#8e44ad,color:#fff
    style E fill:#e74c3c,color:#fff
    style J fill:#3498db,color:#fff
    style CTX fill:#e67e22,color:#fff
```

---

## 📊 Evaluation

Evaluated on the [LoCoMo benchmark](https://github.com/snap-research/locomo) across 10 conversations
(n=1540 QA pairs) with per-speaker memory isolation.

### Component accuracy

| Metric | Score | Details |
|--------|-------|---------|
| Fact extraction recall | **95.0%** | n=100, QA pairs with evidence |
| Fact extraction precision | **83.0%** | Wilson 95% CI [74.5, 89.1] |
| Speaker attribution accuracy | **97.0%** | Wilson 95% CI [91.5, 99.0] |
| Conflict resolution accuracy | **100%** | 26 test cases (ADD/UPDATE/DELETE/NOOP) |

### Retrieval quality

25.5% of incorrect answers had the correct fact present in Qdrant but it did not
reach the top-30 reranked context window — the primary remaining retrieval bottleneck,
addressable with sparse vector (BM25) retrieval on re-ingestion.

### End-to-end QA accuracy

| Category | Accuracy |
|----------|----------|
| Temporal | **75.1%** |
| Open-domain | 70.5% |
| Single-hop | 50.4% |
| Multi-hop | 51.0% |
| **Overall** | **66.6%** |

Bootstrap 95% CIs: Overall [64.4%, 68.8%], Temporal [69.9%, 80.1%]  
Average LLM calls per query: **1.02** (two-pass fires on 1.7% of non-open-domain queries)

### SOTA Comparison (LoCoMo, LLM-as-judge)

| System | Overall | Temporal | Notes |
|--------|---------|----------|-------|
| RAG baseline (ours) | 44.4% | 24.9% | Direct retrieval over raw turns |
| Pipeline v2 (ours) | 46.6% | 57.3% | Per-speaker isolation + round-robin, no reranker |
| Eidetic Memory v1 (ours) | 56.3% | 64.2% | + local cross-encoder |
| **Eidetic Memory v2 (ours)** | **66.6%** | **75.1%** | + extraction context + prompt opt; 1.02 LLM calls/query |
| Mem0 (controlled, same judge/answerer/embedder) | 75.3% | 69.2% | No speaker isolation; equal LLM cost (1.0 calls/query) |
| Memobase | 75.78% | 85.05% | — |
| Hindsight (OSS-20B) | 83.18% | 76.32% | — |
| Hindsight (OSS-120B) | 85.67% | 79.44% | — |

Eidetic Memory v2 is the only system in this comparison with per-speaker namespace
isolation and a neural reranking step. Its temporal score (75.1%) is within noise of
Hindsight-20B (76.3%) at a fraction of the model scale.

### Progress

| Run | Score | Details |
|-----|-------|---------|
| Baseline | 14.8% | Gemini, conv-30 only, top-k=10 |
| + Per-speaker isolation | 31.8% | Multi-namespace retrieval |
| + Fixed merge | 52.4% | Round-robin interleaving |
| + Named entities + two-pass | 53.2% | n=233 |
| + Isolation + RR, no rerank | 25.8% | n=233 — reranker is load-bearing |
| + Isolation + RR + local cross-encoder | 55.8% | n=233 |
| + Isolation + score-based + local cross-encoder | 55.8% | n=233 — merge strategy irrelevant |
| + NER + two-pass + local cross-encoder | 56.6% | n=233 |
| + Local cross-encoder (full run, v1) | 56.3% | Full n=1540, all 10 convs |
| + Extraction context (rolling summary + speaker attribution) | 64.6% | Full n=1540 (+8.3 pp) |
| **+ Generation prompt optimization (v2, canonical)** | **66.6%** | Full n=1540 (+2.0 pp) |

### Retrieval Architecture

```mermaid
flowchart LR
    Q[Question] --> VA["Vector Search\nSpeaker A namespace"]
    Q --> VB["Vector Search\nSpeaker B namespace"]
    VA -->|top-k×3 facts| RR["Round-Robin Merge\nzip_longest interleave"]
    VB -->|top-k×3 facts| RR
    RR -->|180 candidates| JR["Local Cross-Encoder\n(ms-marco-MiniLM-L-6-v2)"]
    JR -->|top-30 reranked| LLM["Answer Generation\n1 LLM call"]
    LLM --> ANS[Answer]
    style JR fill:#8e44ad,color:#fff
    style LLM fill:#3498db,color:#fff
```

---

## 🚀 Reproduce Results

```bash
# 1. Clone and install
git clone https://github.com/CodeNinjaSarthak/eidetic-memory.git
cd eidetic-memory
uv sync --all-packages

# 2. Configure — copy and fill in your API keys
cp .env.development.example .env.development

# 3. Run the benchmark (requires ingested memories)
# The cross-encoder model (~66MB) downloads to ~/.cache/huggingface/ on first run.
# Quick smoke test first (2 conversations, ~2 min) to confirm the pipeline runs:
uv run python eval/eval_qa_accuracy.py \
  --conv-ids conv-26 conv-30 \
  --local-rerank \
  --output eval/results/smoke_test.json \
  --concurrency 1

# Full benchmark (all 10 LoCoMo conversations, ~60 min):
uv run python eval/eval_qa_accuracy.py \
  --conv-ids conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 \
             conv-47 conv-48 conv-49 conv-50 \
  --local-rerank \
  --output eval/results/my_results.json \
  --concurrency 1

# Note: --local-rerank requires `sentence-transformers`, which installs automatically
# on Linux via the platform-gated dependency in services/retrieval. On macOS/Windows
# it may need manual install (`uv pip install sentence-transformers`). To simply try
# the system, use the hosted demo linked at the top of this README.
```

See [eval/README.md](eval/README.md) for ingestion instructions and full evaluation documentation.

---

## Project Structure

```
eidetic-memory/
├── backend/
│   ├── apps/api/          # FastAPI routes
│   ├── services/          # llm · memory · retrieval · storage
│   └── packages/config/   # Shared settings
├── frontend/              # Next.js chat UI
└── eval/                  # LoCoMo evaluation harness
```

**Dependency graph** (no circular deps):

```
config → storage → llm → retrieval → memory → api
```

---

## Development

```bash
make check   # lint + 152 tests
make run     # start API with hot reload
```

---

## License

[Apache License 2.0](LICENSE)


---

## 📄 Reproducing Paper Tables & Figures

All camera-ready tables (`t1`–`t7`) and figures (`fig1`–`fig5`) can be regenerated from the evaluation outputs using:

```bash
uv run python eval/paper/make_all.py
```

See [eval/paper/README.md](eval/paper/README.md) for the full list of generated deliverables and source files.
