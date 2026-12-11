#!/usr/bin/env bash
# tools/make_release.sh
# Build an anonymized, minimal supplementary release of this repository for double-blind review.
# Strictly reads from the repository working tree and writes only to /tmp/release, /tmp/release_test,
# and /tmp/supplementary_anonymous.zip.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="/tmp/release"
TEST_DIR="/tmp/release_test"
ZIP_OUTPUT="/tmp/supplementary_anonymous.zip"

echo "================================================================================"
echo "BUILDING ANONYMIZED SUPPLEMENTARY RELEASE"
echo "Repo Root:   ${REPO_ROOT}"
echo "Release Dir: ${RELEASE_DIR}"
echo "Test Dir:    ${TEST_DIR}"
echo "Zip Output:  ${ZIP_OUTPUT}"
echo "================================================================================"

# Step 0: Ensure prerequisites
command -v uv >/dev/null 2>&1 || { echo >&2 "Error: uv is required but not installed."; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo >&2 "Error: python3 is required."; exit 1; }

# Step 1: Clean build directories
echo "[1/6] Preparing clean staging directories..."
rm -rf "${RELEASE_DIR}" "${TEST_DIR}" "${ZIP_OUTPUT}"
mkdir -p "${RELEASE_DIR}"

# Step 2: Build release staging tree via Python builder
echo "[2/6] Copying allowlisted files, scrubbing metadata, and deduplicating paper..."
uv run python - << 'PYEOF'
import os
import shutil
import re
from pathlib import Path
import openpyxl

REPO_ROOT = Path("/Users/sarthak_chauhan/Desktop/eidetic-memory/eidetic-memory")
RELEASE_DIR = Path("/tmp/release")

# 1. Root files
(RELEASE_DIR / ".python-version").write_text("3.13\n")

# LICENSE: scrub copyright holder
lic = (REPO_ROOT / "LICENSE").read_text()
lic = re.sub(r"Copyright\s+2026\s+.*", "Copyright 2026 Anonymous authors", lic)
lic = lic.replace("Sarthak", "Anonymous authors").replace("Chauhan", "")
(RELEASE_DIR / "LICENSE").write_text(lic)

# pyproject.toml: remove memory and api workspace members, set neutral name
pyproj = (REPO_ROOT / "pyproject.toml").read_text()
pyproj = pyproj.replace('    "backend/apps/api",\n', '')
pyproj = pyproj.replace('    "backend/services/memory",\n', '')
pyproj = pyproj.replace('    "backend/services/memory/src",\n', '')
pyproj = pyproj.replace(', "memory"', '')
pyproj = pyproj.replace('name = "eidetic-memory"', 'name = "speaker-memory-study"')
(RELEASE_DIR / "pyproject.toml").write_text(pyproj)

# New README.md (anonymized, concise, < 80 lines)
readme_content = """# Speaker Information in Conversational-Memory Retrieval

Code, evaluation scripts, and complete evaluation logs for a controlled study of speaker information in conversational-memory retrieval on the LoCoMo benchmark.

## Quick Reproduction (Offline Tables & Figures, < 1 min)

Prerequisite: Python 3.13+ and [uv](https://astral.sh/uv). All 28 retrieval runs, 6 QA runs, and annotations are included.

```bash
uv sync --all-packages
uv run python eval/paper/make_all.py
```
This regenerates all paper deliverables: Tables T1–T7 (in `eval/paper/tables/`) and Figures 1–5 (in `eval/paper/figures/`).

## Full Reproduction Pipeline (From Scratch)

Requires ~1 GB disk for vector indices and network access on first run to download models (`BAAI/bge-base-en-v1.5` embeddings and `BAAI/bge-reranker-large`).

1. **Ingestion into Local Qdrant** (~5 min total):
   ```bash
   export QDRANT_MODE=local QDRANT_LOCAL_PATH=./local_qdrant_db
   uv run python eval/ingest_locomo.py --collection locomo_eval
   uv run python eval/ingest_locomo.py --collection locomo_eval_prefixed --prefix-speaker
   ```
2. **Retrieval Experiments (v4 sweep, 28 configs, 100+100 candidates)** (~2.9 hours total):
   ```bash
   uv run python eval/run_full_v4.py
   ```
3. **Retrieval Bootstrap Statistics** (~2 min):
   ```bash
   uv run python eval/run_full_v4.py --bootstrap-only
   uv run python eval/analyze_heldout.py
   ```
4. **Downstream QA Experiments (Qwen3.5:4B via Ollama)** (~3.7 hours total):
   ```bash
   ollama pull qwen3.5:4b
   bash eval/run_qa_overnight.sh
   uv run python eval/analyze_qa_bootstrap.py
   ```
5. **Annotation Agreement & Consensus Evaluation** (~5 sec):
   ```bash
   uv run python eval/analyze_agreement.py eval/results/annotation/annotation_sheet_annotator2.xlsx \\
       --key eval/results/annotation/annotation_key.csv --recompute-hit10
   ```

## Paper Deliverables Mapping

| Item | Description | Script | Primary Inputs |
| :--- | :--- | :--- | :--- |
| **T1** | Main Retrieval Results | `eval/paper/make_all.py` | `eval/results/v4/{flat,soft_pred_w0.2,flat_prefixed,hard_pred,hard_gold}.jsonl` |
| **T2** | Control Conditions | `eval/paper/make_all.py` | `eval/results/v4/{pool_matched,pool_matched_gold,hard_random,hard_wrong}.jsonl` |
| **T3** | Ablations & Routing Sweeps | `eval/paper/make_all.py` | `eval/results/v4/{soft_pred_w*,adaptive_mixed_*,recency,bm25_only,dense_only,*rerank,*temporal}.jsonl` |
| **T4** | Downstream QA Results | `eval/paper/make_all.py` | `eval/results/qa_v4_*.jsonl`, `eval/results/qa_bootstrap_results.json` |
| **T5** | Router Diagnostic Statistics | `eval/paper/make_all.py` | `eval/data/locomo10.json`, `eval/results/v4/soft_pred_w0.2.jsonl` |
| **T6** | Appendix: v3 Small-Pool Runs | `eval/paper/make_all.py` | `eval/results/v3/{flat,soft_pred,hard_pred,soft_gold,hard_gold,hard_random,hard_wrong}.jsonl` |
| **T7** | Appendix: Evidence Audit | `eval/paper/make_all.py` | `eval/results/annotation/{annotation_key.csv,annotation_sheet_annotator2.xlsx}`, `eval/results/v4/flat.jsonl` |
| **Fig 1** | Pipeline & Routing Architecture | `eval/paper/make_fig1.py` | (Vector schematic diagram) |
| **Fig 2** | Gain vs Loss Scatter Plot | `eval/paper/make_all.py` | `eval/results/v4/*.jsonl` |
| **Fig 3** | Controls Comparison Bar Chart | `eval/paper/make_all.py` | `eval/results/v4/{pool_matched,hard_random,hard_wrong,...}.jsonl` |
| **Fig 4** | Soft Speaker Weight Sweep | `eval/paper/make_all.py` | `eval/results/v4/soft_pred_w*.jsonl` |
| **Fig 5** | Per-Conversation Dot Plot | `eval/paper/make_all.py` | `eval/results/v4/{flat,flat_prefixed}.jsonl` |

## Directory Layout

```text
├── backend/            # Modular backend services (config, storage, retrieval, llm)
├── eval/
│   ├── data/           # LoCoMo-10 benchmark turn data and license
│   ├── paper/          # Paper generation scripts (make_all.py, make_fig1.py), tables/, figures/
│   ├── results/        # Complete evaluation run logs (v4/, v3/, qa_v4_*, annotation/)
│   ├── src/eval/       # Core evaluation engine, metrics, routers, and loaders
│   └── tests/          # Pytest unit tests for evaluation logic
├── pyproject.toml      # Project configuration and uv workspace definition
└── LICENSE             # Open source license (Apache-2.0)
```

## Licenses & Limitations

- **Dataset**: `eval/data/locomo10.json` is from the LoCoMo dataset (Maharana et al., ACL 2024), licensed under **CC BY-NC 4.0** (see `eval/data/DATA_LICENSE.md`).
- **Code**: Licensed under Apache-2.0 (see `LICENSE`).
- **Limitations**: Retrieval evaluation uses any-hit Hit@K based on annotated evidence turn IDs. Downstream QA is evaluated with a single fixed model (`qwen3.5:4b`). Evaluated conditions are restricted to the benchmark's conversational scope.
"""
(RELEASE_DIR / "README.md").write_text(readme_content.strip() + "\n")

# 2. Backend services (config, storage, retrieval, llm)
for svc in ["packages/config", "services/storage", "services/retrieval", "services/llm"]:
    src_dir = REPO_ROOT / "backend" / svc
    dst_dir = RELEASE_DIR / "backend" / svc
    dst_dir.mkdir(parents=True)
    
    # pyproject.toml
    svc_pyproj = (src_dir / "pyproject.toml").read_text()
    svc_pyproj = re.sub(r'authors\s*=\s*\[\s*\{[^}]*\}\s*\]', 'authors = [{ name = "Anonymous" }]', svc_pyproj)
    (dst_dir / "pyproject.toml").write_text(svc_pyproj)
    
    if (src_dir / "README.md").exists():
        (dst_dir / "README.md").write_text((src_dir / "README.md").read_text())
        
    shutil.copytree(src_dir / "src", dst_dir / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(src_dir / "tests", dst_dir / "tests", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

# Neutralize settings and mock secrets in backend
cfg_file = RELEASE_DIR / "backend/packages/config/src/config/settings.py"
cfg_text = cfg_file.read_text()
cfg_text = cfg_text.replace('qdrant_collection_name: str = "eidetic_memories"', 'qdrant_collection_name: str = "conversational_memories"')
cfg_text = cfg_text.replace('demo_password: SecretStr | None = None', 'demo_token: SecretStr | None = None')
cfg_text = cfg_text.replace('llm_provider: Literal["claude", "gemini", "azure", "groq", "openai", "ollama"] = "azure"',
                            'llm_provider: Literal["claude", "gemini", "azure", "groq", "openai", "ollama"] = "ollama"')
cfg_file.write_text(cfg_text)

cfg_test = RELEASE_DIR / "backend/packages/config/tests/test_settings.py"
cfg_test_text = cfg_test.read_text()
cfg_test_text = cfg_test_text.replace('"eidetic_memories"', '"conversational_memories"')
cfg_test_text = cfg_test_text.replace('"sk-ant-test-key"', '"test-ant-key"')
cfg_test_text = cfg_test_text.replace('"sk-openai-test-key"', '"test-openai-key"')
cfg_test_text = cfg_test_text.replace('assert settings.demo_password is None', 'assert settings.demo_token is None')
cfg_test.write_text(cfg_test_text)

storage_file = RELEASE_DIR / "backend/services/storage/src/storage/qdrant.py"
storage_text = storage_file.read_text().replace('eidetic_memories', 'conversational_memories')
storage_file.write_text(storage_text)

llm_test = RELEASE_DIR / "backend/services/llm/tests/test_local_embedding.py"
llm_test_text = llm_test.read_text()
llm_test_text = llm_test_text.replace('eidetic_memories', 'conversational_memories')
llm_test_text = llm_test_text.replace('"sk-test-key"', '"test-key"').replace('"sk-test"', '"mock-openai-key"')
llm_test.write_text(llm_test_text)

llm_emb = RELEASE_DIR / "backend/services/llm/tests/test_embeddings.py"
llm_emb.write_text(llm_emb.read_text().replace('"sk-test"', '"mock-test"'))

llm_gen = RELEASE_DIR / "backend/services/llm/tests/test_generation.py"
llm_gen.write_text(llm_gen.read_text().replace('"sk-ant-test"', '"mock-ant-test"'))

store_test = RELEASE_DIR / "backend/services/storage/tests/test_store.py"
store_test_text = store_test.read_text().replace('"sk-ant-test"', '"mock-ant-test"').replace('"sk-openai-test"', '"mock-openai-test"')
store_test.write_text(store_test_text)

qdrant_test = RELEASE_DIR / "backend/services/storage/tests/test_local_qdrant.py"
qdrant_test_text = qdrant_test.read_text()
qdrant_test_text = qdrant_test_text.replace('https://xyz.aws.cloud.qdrant.io', 'https://xyz.example.com')
qdrant_test_text = qdrant_test_text.replace('"sk-test-key"', '"mock-test-key"').replace('"sk-ant-key"', '"mock-ant-key"').replace('"sk-openai-key"', '"mock-openai-key"')
qdrant_test.write_text(qdrant_test_text)

# 3. eval/pyproject.toml and eval/src/eval
(RELEASE_DIR / "eval").mkdir(parents=True, exist_ok=True)
eval_pyproj = """[project]
name = "eval"
version = "0.1.0"
description = "Evaluation package for LoCoMo benchmark"
authors = [
    { name = "Anonymous" }
]
requires-python = ">=3.13"
dependencies = [
    "azure-identity>=1.25.3",
]

[build-system]
requires = ["uv_build>=0.10.10,<0.11.0"]
build-backend = "uv_build"
"""
(RELEASE_DIR / "eval/pyproject.toml").write_text(eval_pyproj)

dst_eval_src = RELEASE_DIR / "eval/src/eval"
dst_eval_src.mkdir(parents=True)
for f in (REPO_ROOT / "eval/src/eval").glob("*.py"):
    if f.name != "test_debug.py":
        (dst_eval_src / f.name).write_text(f.read_text())

# 4. eval reproduction scripts
eval_scripts = [
    "ingest_locomo.py", "run_full_v4.py", "run_qa_overnight.sh", "run_qa_experiment.py",
    "paired_bootstrap_retrieval.py", "analyze_heldout.py", "analyze_qa_bootstrap.py",
    "analyze_agreement.py", "audit_locomo_evidence.py"
]
for s in eval_scripts:
    src_f = REPO_ROOT / "eval" / s
    dst_f = RELEASE_DIR / "eval" / s
    text = src_f.read_text()
    if s == "analyze_agreement.py":
        # Fix f-string backslash for portable python 3.9-3.13 parsing and syntax warning
        text = text.replace("header_col = f\"{'Annotator 1 \\\\ 2':16s}\" + \"\".join(f\"{cls:>13s}\" for cls in VALID_CLASSES) + f\"{'Total':>10s}\"",
                            "header_title = r\"Annotator 1 \\ 2\"\n    header_col = f\"{header_title:16s}\" + \"\".join(f\"{cls:>13s}\" for cls in VALID_CLASSES) + f\"{'Total':>10s}\"")
    dst_f.write_text(text)
    if s.endswith(".sh"):
        dst_f.chmod(0o755)

# 5. eval/tests (only tests for target code in release)
dst_eval_tests = RELEASE_DIR / "eval/tests"
dst_eval_tests.mkdir(parents=True)
included_eval_tests = [
    "test_evaluation_layer.py", "test_qa_evaluation.py", "test_v4_methods.py",
    "test_audit_locomo_evidence.py", "test_analyze_agreement.py"
]
for t in included_eval_tests:
    text = (REPO_ROOT / "eval/tests" / t).read_text()
    if t == "test_analyze_agreement.py":
        # Guard test_annotation_package_zip_integrity if send_to_labmate.zip is omitted
        text = text.replace('assert zip_path.exists(), "send_to_labmate.zip must exist"',
                            'if not zip_path.exists():\n        pytest.skip("send_to_labmate.zip not included in supplementary release")')
    (dst_eval_tests / t).write_text(text)

# 6. eval/data
(RELEASE_DIR / "eval/data").mkdir(parents=True)
shutil.copy2(REPO_ROOT / "eval/data/locomo10.json", RELEASE_DIR / "eval/data/locomo10.json")

data_lic = """# Data License & Attribution

The conversational evaluation dataset `eval/data/locomo10.json` included in this repository is derived from the **LoCoMo** benchmark:

- **Reference**: Adyasha Maharana et al. "Evaluating Very Long-Term Conversational Memory of Large Language Models." In *Findings of the Association for Computational Linguistics: ACL 2024*, pages 13930–13953.
- **Source**: [https://github.com/snap-research/locomo](https://github.com/snap-research/locomo)
- **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).
  [https://creativecommons.org/licenses/by-nc/4.0/](https://creativecommons.org/licenses/by-nc/4.0/)

### Terms of Use

This dataset is distributed strictly for non-commercial academic research and reproducibility verification of double-blind peer review. Any commercial use is prohibited under the upstream CC BY-NC 4.0 license.
"""
(RELEASE_DIR / "eval/data/DATA_LICENSE.md").write_text(data_lic.strip() + "\n")

# 7. eval/paper (deduplicated: outputs ONLY to tables/ and figures/)
(RELEASE_DIR / "eval/paper/tables").mkdir(parents=True)
(RELEASE_DIR / "eval/paper/figures").mkdir(parents=True)

for f in (REPO_ROOT / "eval/paper/tables").glob("*"):
    shutil.copy2(f, RELEASE_DIR / "eval/paper/tables" / f.name)

for f in (REPO_ROOT / "eval/paper/figures").glob("*.pdf"):
    shutil.copy2(f, RELEASE_DIR / "eval/paper/figures" / f.name)

make_all_text = (REPO_ROOT / "eval/paper/make_all.py").read_text()
old_table_code = """        paths = [
            (PAPER_DIR / f"{stem}.tex", PAPER_DIR / f"{stem}.csv"),
            (TABLES_DIR / f"{stem}.tex", TABLES_DIR / f"{stem}.csv"),
        ]"""
new_table_code = """        paths = [
            (TABLES_DIR / f"{stem}.tex", TABLES_DIR / f"{stem}.csv"),
        ]"""
make_all_text = make_all_text.replace(old_table_code, new_table_code)

old_fig_code = """        paths = [
            PAPER_DIR / f"{stem}.pdf",
            FIGURES_DIR / f"{stem}.pdf",
        ]"""
new_fig_code = """        paths = [
            FIGURES_DIR / f"{stem}.pdf",
        ]"""
make_all_text = make_all_text.replace(old_fig_code, new_fig_code)
(RELEASE_DIR / "eval/paper/make_all.py").write_text(make_all_text)

make_fig1_text = (REPO_ROOT / "eval/paper/make_fig1.py").read_text()
old_fig1 = """# Save to figures/ subfolder and mirror in eval/paper/
fig.savefig(FIGURES_DIR / "fig1_conditions.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(SCRIPT_DIR / "fig1_conditions.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(SCRIPT_DIR / "fig1_preview.png", dpi=170, bbox_inches="tight", pad_inches=0.02)
print("Saved fig1_conditions.pdf and fig1_preview.png")"""

new_fig1 = """# Save to figures/ subfolder
fig.savefig(FIGURES_DIR / "fig1_conditions.pdf", bbox_inches="tight", pad_inches=0.02)
print("Saved fig1_conditions.pdf")"""
make_fig1_text = make_fig1_text.replace(old_fig1, new_fig1)
(RELEASE_DIR / "eval/paper/make_fig1.py").write_text(make_fig1_text)

# 8. eval/results: v4, v3, qa_v4_*, annotation
(RELEASE_DIR / "eval/results/v4").mkdir(parents=True)
for f in (REPO_ROOT / "eval/results/v4").glob("*.jsonl"):
    shutil.copy2(f, RELEASE_DIR / "eval/results/v4" / f.name)
for f in (REPO_ROOT / "eval/results/v4").glob("*_summary.json"):
    shutil.copy2(f, RELEASE_DIR / "eval/results/v4" / f.name)

# Scrub local path in bootstrap_results.txt
boot_text = (REPO_ROOT / "eval/results/v4/bootstrap_results.txt").read_text()
boot_text = boot_text.replace("/Users/sarthak_chauhan/Desktop/eidetic-memory/eidetic-memory/eval/results/v4/", "eval/results/v4/")
(RELEASE_DIR / "eval/results/v4/bootstrap_results.txt").write_text(boot_text)

(RELEASE_DIR / "eval/results/v3").mkdir(parents=True)
for f in (REPO_ROOT / "eval/results/v3").glob("*.jsonl"):
    shutil.copy2(f, RELEASE_DIR / "eval/results/v3" / f.name)
for f in (REPO_ROOT / "eval/results/v3").glob("*_summary.json"):
    shutil.copy2(f, RELEASE_DIR / "eval/results/v3" / f.name)

(RELEASE_DIR / "eval/results").mkdir(parents=True, exist_ok=True)
for f in (REPO_ROOT / "eval/results").glob("qa_v4_*.jsonl"):
    shutil.copy2(f, RELEASE_DIR / "eval/results" / f.name)
for f in (REPO_ROOT / "eval/results").glob("qa_v4_*_summary.json"):
    shutil.copy2(f, RELEASE_DIR / "eval/results" / f.name)
shutil.copy2(REPO_ROOT / "eval/results/qa_bootstrap_results.json", RELEASE_DIR / "eval/results/qa_bootstrap_results.json")

(RELEASE_DIR / "eval/results/annotation").mkdir(parents=True)
shutil.copy2(REPO_ROOT / "eval/results/annotation/annotation_key.csv", RELEASE_DIR / "eval/results/annotation/annotation_key.csv")
shutil.copy2(REPO_ROOT / "eval/results/annotation/annotation_instructions.md", RELEASE_DIR / "eval/results/annotation/annotation_instructions.md")

# Clean rewritten copy of annotation_sheet_annotator2.xlsx (values-only, no author/company metadata)
orig_xlsx = REPO_ROOT / "eval/results/annotation/annotation_sheet_annotator2.xlsx"
wb_orig = openpyxl.load_workbook(orig_xlsx, data_only=True)
wb_clean = openpyxl.Workbook()
wb_clean.remove(wb_clean.active)
for name in wb_orig.sheetnames:
    ws_o = wb_orig[name]
    ws_c = wb_clean.create_sheet(title=name)
    for r in range(1, ws_o.max_row + 1):
        for c in range(1, ws_o.max_column + 1):
            val = ws_o.cell(r, c).value
            if val is not None:
                ws_c.cell(r, c, val)

wb_clean.properties.creator = "Anonymous"
wb_clean.properties.lastModifiedBy = "Anonymous"
wb_clean.properties.title = "Annotation Sheet Annotator 2"
wb_clean.properties.company = ""
wb_clean.save(RELEASE_DIR / "eval/results/annotation/annotation_sheet_annotator2.xlsx")

print("Files staged in /tmp/release successfully.")
PYEOF

# Step 3: Regenerate clean uv.lock in /tmp/release
echo "[3/6] Generating clean uv.lock for release workspace..."
(cd "${RELEASE_DIR}" && uv lock)

# Step 4: Run Anonymization and Hygiene Scan on /tmp/release
echo "[4/6] Running deep anonymization scan on staging files and metadata..."
uv run python - << 'PYEOF'
import os
import sys

search_terms = {
    'author_names': ['sarthak', 'codeninja', 'chauhan', 'bennett', 'kaliyar'],
    'personal_urls': ['orcid', 'gmail', 'vercel', 'testpass'],
    'secrets': ['password', 'reviewer', 'aiza', 'gsk_', 'sk-', 'eyjh'],
    'host_paths': ['/users/', '/home/', '.cloud.qdrant'],
    'project_name': ['eidetic'],
}

all_terms = [t for group in search_terms.values() for t in group]
forbidden_hits = []

for root, dirs, files in os.walk('/tmp/release'):
    for f in files:
        if f.endswith('.pyc') or f == '.DS_Store':
            continue
        p = os.path.join(root, f)
        rel = os.path.relpath(p, '/tmp/release')
        
        # We allow benign benchmark turns inside eval/data/locomo10.json (e.g. conversational words, public photo urls)
        if rel == 'eval/data/locomo10.json':
            continue
            
        try:
            with open(p, 'rb') as fp:
                data = fp.read()
            lower = data.lower()
            for t in all_terms:
                bt = t.encode('utf-8')
                if bt in lower:
                    cnt = lower.count(bt)
                    forbidden_hits.append((rel, t, cnt))
        except Exception as e:
            print(f"Error reading {rel}: {e}")

if forbidden_hits:
    print(f"\nFATAL: Found {len(forbidden_hits)} forbidden matches in release files:")
    for rel, term, cnt in forbidden_hits:
        print(f"  {rel}: term '{term}' ({cnt} occurrence(s))")
    sys.exit(1)

print("Anonymization Scan PASSED: 0 forbidden hits across all code, tests, docs, results, and metadata.")
PYEOF

# Step 5: Build-and-test in fresh /tmp/release_test
echo "[5/6] Verifying release build and reproducing deliverables in fresh /tmp/release_test..."
cp -R "${RELEASE_DIR}" "${TEST_DIR}"

(
    cd "${TEST_DIR}"
    echo "  -> Running uv sync --all-packages..."
    uv sync --all-packages >/dev/null

    echo "  -> Running full pytest suite..."
    uv run pytest backend eval/tests -q

    echo "  -> Running eval/paper/make_all.py..."
    uv run python eval/paper/make_all.py >/dev/null

    echo "  -> Verifying paper tables CSV identity against working repo..."
    python3 -c '
import glob, hashlib, os, sys
repo_dir = "/Users/sarthak_chauhan/Desktop/eidetic-memory/eidetic-memory/eval/paper/tables"
test_dir = "/tmp/release_test/eval/paper/tables"
for f in sorted(glob.glob(f"{repo_dir}/*.csv")):
    fname = os.path.basename(f)
    test_f = os.path.join(test_dir, fname)
    h_repo = hashlib.sha256(open(f, "rb").read()).hexdigest()
    h_test = hashlib.sha256(open(test_f, "rb").read()).hexdigest()
    if h_repo != h_test:
        print(f"Mismatch in {fname}!")
        sys.exit(1)
print("All 7 paper table CSVs match working repo exactly (byte-identical SHA-256).")
'

    echo "  -> Checking run_full_v4.py --list (all 28 runs marked 'done')..."
    DONE_COUNT=$(uv run python eval/run_full_v4.py --list | grep -c "^done" || true)
    if [ "${DONE_COUNT}" -ne 28 ]; then
        echo "Error: Expected 28 runs marked done, found ${DONE_COUNT}!"
        exit 1
    fi

    echo "  -> Checking run_full_v4.py --dry-run..."
    uv run python eval/run_full_v4.py --dry-run --groups core >/dev/null

    echo "  -> Checking run_qa_overnight.sh shell syntax..."
    bash -n eval/run_qa_overnight.sh

    echo "  -> Verifying inter-annotator agreement metrics..."
    AGREE_OUT=$(uv run python eval/analyze_agreement.py eval/results/annotation/annotation_sheet_annotator2.xlsx \
        --key eval/results/annotation/annotation_key.csv --recompute-hit10)
    echo "${AGREE_OUT}" | grep -q "0.0494" || { echo "Agreement kappa mismatch"; exit 1; }
    echo "${AGREE_OUT}" | grep -q "0.1564" || { echo "Binary kappa mismatch"; exit 1; }
    echo "Agreement numbers match paper deliverables."
)

# Step 6: Package into deterministic zip
echo "[6/6] Packaging /tmp/release into deterministic zip ${ZIP_OUTPUT}..."
python3 - << 'PYEOF'
import os
import zipfile

source_dir = "/tmp/release"
output_zip = "/tmp/supplementary_anonymous.zip"
norm_dt = (2026, 1, 1, 0, 0, 0)
count = 0

with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for root, dirs, files in os.walk(source_dir):
        dirs.sort()
        files.sort()
        for f in files:
            if f.startswith(".env") or f.endswith(".pyc") or f == ".DS_Store" or f.endswith("~"):
                continue
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, source_dir)
            is_exec = os.access(full_path, os.X_OK) and (f.endswith(".sh") or f.endswith(".py"))
            mode = 0o755 if is_exec else 0o644
            
            zinfo = zipfile.ZipInfo(filename=rel_path, date_time=norm_dt)
            zinfo.external_attr = (mode & 0xFFFF) << 16
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            
            with open(full_path, "rb") as fp:
                zf.writestr(zinfo, fp.read())
            count += 1

sz = os.path.getsize(output_zip)
print(f"Created {output_zip}: {count} files, {sz / (1024*1024):.2f} MB ({sz:,} bytes).")
PYEOF

echo "================================================================================"
echo "SUCCESS: Supplementary release build & verification complete!"
echo "Package available at: ${ZIP_OUTPUT}"
echo "================================================================================"
