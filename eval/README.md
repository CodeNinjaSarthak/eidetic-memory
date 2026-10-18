# Evaluation Harness & LoCoMo Benchmark

This directory contains evaluation scripts, benchmark datasets, and analysis utilities for the LoCoMo evaluation framework.

---

## 🗄️ Qdrant Storage Backend (Local vs. Cloud)

Eidetic Memory supports both **Local Persistent Qdrant** (without Docker or external servers) and **Qdrant Cloud**.

### 1. Local Persistent Qdrant

Local mode stores the vector database directly on disk in a local persistent directory (`QdrantClient(path="./local_qdrant_db")`).

- **Database Path**: `./local_qdrant_db` (configurable via `QDRANT_LOCAL_PATH`)
- **Collection Name**: `locomo_eval` (or configurable via `QDRANT_COLLECTION_NAME`)

#### Enable Local Qdrant
Set in `.env.development`:
```env
QDRANT_MODE=local
QDRANT_LOCAL_PATH=./local_qdrant_db
```
*(When `QDRANT_MODE=local`, `QDRANT_URL` and `QDRANT_API_KEY` are not required.)*

#### Ingest LoCoMo Dataset into Local Qdrant
Populate the local database from the LoCoMo dataset using existing direct ingestion logic:
```bash
QDRANT_MODE=local uv run python eval/ingest_locomo.py
```

#### Run Retrieval Evaluation on Local Qdrant
```bash
QDRANT_MODE=local uv run python eval/eval_retrieval.py
```

---

### 2. Qdrant Cloud

Cloud mode connects to a hosted Qdrant cluster.

#### Switch Back to Qdrant Cloud
Set in `.env.development` (or pass as env vars):
```env
QDRANT_MODE=cloud
QDRANT_URL=https://<your-cluster-id>.cloud.qdrant.io
QDRANT_API_KEY=<your-api-key>
```
