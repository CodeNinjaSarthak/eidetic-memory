# Paper Deliverables: Tables, Figures, and Master Generator

This directory (`eval/paper/`) contains all camera-ready tables (LaTeX `booktabs` and CSV) and publication figures (vector PDF) for the paper, generated strictly offline from existing raw evaluation outputs.

---

## 1. Quick Reproduction

To regenerate all 7 tables and 4 figures in a single pass:
```bash
python eval/paper/make_all.py
```
*Runtime: ~35–45 seconds (includes 10,000 paired bootstrap resamples at seed 42 for all comparisons).*

---

## 2. Directory Structure & Generated Files

```text
eval/paper/
├── make_fig1.py                         # Figure 1 generation script (retrieval pipeline conditions)
├── make_all.py                          # Master standalone offline generator script
├── README.md                            # Documentation and data source mapping (this file)
│
├── t1_main.tex / .csv                   # Table 1: Primary Retrieval Results (v4, 100+100 pool)
├── t2_controls.tex / .csv               # Table 2: Pool Size vs. Speaker Identity Controls
├── t3_ablations.tex / .csv              # Table 3: Sweeps, Interleaving, Prefixing, and Ablations
├── t4_qa.tex / .csv                     # Table 4: End-to-End QA Evaluation (Qwen3.5:4B)
├── t5_router_stats.tex / .csv           # Table 5: Speaker Router Accuracy & Downstream Partition
├── t6_v3_small_pool.tex / .csv          # Table 6: Appendix v3 Small-Pool Results (10+10 pool)
├── t7_audit_appendix.tex / .csv         # Table 7: Appendix Human Evidence Audit & Consensus Retrieval
│
├── fig1_conditions.pdf / .png           # Figure 1: Where speaker information enters retrieval pipeline
├── fig2_scatter_cat14_vs_cat5.pdf       # Figure 2: Cat 1-4 Gain vs Cat 5 Change (Vector PDF)
├── fig3_controls_barchart.pdf           # Figure 3: Controls Bar Chart (Vector PDF)
├── fig4_speaker_weight_sweep.pdf        # Figure 4: Soft Weight Sweep Two-Panel Plot (Vector PDF)
├── fig5_per_conv_dotplot_prefixed.pdf   # Figure 5: Per-Conversation Win Dot Plot (Vector PDF)
│
├── tables/                              # Mirrored copy of all .tex and .csv tables
└── figures/                             # Mirrored copy of all .pdf figures
```

---

## 3. Data Source Mapping for Every Deliverable

| Deliverable | Description | Primary Source Files |
| :--- | :--- | :--- |
| **Table 1 (`t1_main`)** | Main v4 results ($100+100$ pool, $n=1{,}982$) comparing `flat`, `flat_prefixed`, `soft_pred` ($w=0.1, 0.2$), `adaptive_mixed_a0.5`, `soft_pred_prefixed`, `hard_pred`, `soft_gold`, `hard_gold`. | `eval/results/v4/flat.jsonl`<br>`eval/results/v4/flat_prefixed.jsonl`<br>`eval/results/v4/soft_pred.jsonl`<br>`eval/results/v4/soft_pred_w0.2.jsonl`<br>`eval/results/v4/adaptive_mixed_a0.5.jsonl`<br>`eval/results/v4/soft_pred_prefixed.jsonl`<br>`eval/results/v4/hard_pred.jsonl`<br>`eval/results/v4/soft_gold.jsonl`<br>`eval/results/v4/hard_gold.jsonl` |
| **Table 2 (`t2_controls`)** | Control runs isolating candidate pool size vs speaker identity: `hard_random`, `pool_matched`, `hard_wrong`, `recency`, `pool_matched_gold`, `hard_pred`, `hard_gold`. | `eval/results/v4/flat.jsonl`<br>`eval/results/v4/hard_random.jsonl`<br>`eval/results/v4/pool_matched.jsonl`<br>`eval/results/v4/hard_wrong.jsonl`<br>`eval/results/v4/recency.jsonl`<br>`eval/results/v4/pool_matched_gold.jsonl`<br>`eval/results/v4/hard_pred.jsonl`<br>`eval/results/v4/hard_gold.jsonl` |
| **Table 3 (`t3_ablations`)** | Soft speaker weight sweep ($w \in \{0.0, 0.05, 0.1, 0.2, 0.5\}$), adaptive mixed ratio ($\alpha \in \{0.5, 0.7, 0.9\}$), text prefixing, lexical/dense modalities, temporal decay, cross-encoder reranking. | `eval/results/v4/soft_pred_w*.jsonl`<br>`eval/results/v4/adaptive_mixed_a*.jsonl`<br>`eval/results/v4/adaptive.jsonl`<br>`eval/results/v4/flat_prefixed.jsonl`<br>`eval/results/v4/soft_pred_prefixed.jsonl`<br>`eval/results/v4/bm25_only.jsonl`<br>`eval/results/v4/dense_only.jsonl`<br>`eval/results/v4/temporal.jsonl`<br>`eval/results/v4/soft_pred_temporal.jsonl`<br>`eval/results/v4/flat_rerank.jsonl`<br>`eval/results/v4/soft_pred_rerank.jsonl` |
| **Table 4 (`t4_qa`)** | Downstream end-to-end question answering evaluation using frozen evaluator `Qwen3.5:4B` across stratified $n=500$ sample. | `eval/results/qa_v4_flat.jsonl`<br>`eval/results/qa_v4_soft_pred_w0.2.jsonl`<br>`eval/results/qa_v4_adaptive_mixed_a0.5.jsonl`<br>`eval/results/qa_v4_flat_prefixed.jsonl`<br>`eval/results/qa_v4_hard_pred.jsonl`<br>`eval/results/qa_v4_hard_gold.jsonl`<br>`eval/results/qa_bootstrap_results.json` |
| **Table 5 (`t5_router_stats`)** | Speaker router prediction accuracy, exact match, gold containment (Any/All), and downstream Hit@10 partition across all categories. | `eval/results/v4/hard_pred.jsonl`<br>`eval/results/v4/flat.jsonl`<br>`eval/src/eval/locomo_loader.py`<br>`eval/src/eval/oracle.py` |
| **Table 6 (`t6_v3_small_pool`)** | Appendix results on v3 setup ($10+10$ constrained candidate pool, depth ceiling $K \ge 10$). | `eval/results/v3/flat.jsonl`<br>`eval/results/v3/soft_pred.jsonl`<br>`eval/results/v3/hard_pred.jsonl`<br>`eval/results/v3/soft_gold.jsonl`<br>`eval/results/v3/hard_gold.jsonl`<br>`eval/results/v3/hard_random.jsonl`<br>`eval/results/v3/hard_wrong.jsonl` |
| **Table 7 (`t7_audit_appendix`)** | Human evidence audit on $n=100$ stratified sample: 2-annotator agreement metrics ($\kappa$) and retrieval Hit@10 on consensus subsets ($n=21$ both, $n=62$ either, $n=40$ author, $n=99$ full). | `eval/results/annotation/annotation_key.csv`<br>`eval/results/annotation/annotation_sheet_annotator2.xlsx`<br>`eval/analyze_agreement.py`<br>`eval/results/v4/flat.jsonl`<br>`eval/results/v4/soft_pred_w0.2.jsonl`<br>`eval/results/v4/flat_prefixed.jsonl`<br>`eval/results/v4/hard_pred.jsonl`<br>`eval/results/v4/hard_gold.jsonl` |
| **Figure 1 (`fig1_conditions`)** | Architectural schematic showing where speaker conditioning enters the retrieval pipeline (A: indexed text prefixing, B: soft score fusion, C: hard candidate pool filtering, D: mixed interleaving, E: gold override upper bound). | `eval/paper/make_fig1.py` |
| **Figure 2 (`fig2_scatter_cat14_vs_cat5`)** | Scatter plot of Cat 1--4 Hit@10 gain ($x$) vs. Cat 5 Hit@10 change ($y$) with 95% paired bootstrap CI whiskers, zero lines, and labeled quadrants. | `eval/results/v4/*.jsonl` |
| **Figure 3 (`fig3_controls_barchart`)** | Grouped bar chart comparing Cat 1--4 Hit@10 vs. Cat 5 Hit@10 across candidate pool size and speaker identity controls. | `eval/results/v4/flat.jsonl`<br>`eval/results/v4/hard_random.jsonl`<br>`eval/results/v4/pool_matched.jsonl`<br>`eval/results/v4/hard_wrong.jsonl`<br>`eval/results/v4/recency.jsonl`<br>`eval/results/v4/pool_matched_gold.jsonl`<br>`eval/results/v4/hard_pred.jsonl`<br>`eval/results/v4/hard_gold.jsonl` |
| **Figure 4 (`fig4_speaker_weight_sweep`)** | Two-panel vertically stacked sweep of speaker weight $w \in \{0.0, 0.05, 0.1, 0.2, 0.5\}$ showing Cat 1--4 gain and Cat 5 drop with LOCO boundary ($-1$\,pp). | `eval/results/v4/soft_pred_w0.0.jsonl`<br>`eval/results/v4/soft_pred_w0.05.jsonl`<br>`eval/results/v4/soft_pred.jsonl`<br>`eval/results/v4/soft_pred_w0.2.jsonl`<br>`eval/results/v4/soft_pred_w0.5.jsonl` |
| **Figure 5 (`fig5_per_conv_dotplot_prefixed`)** | Per-conversation horizontal dot plot of $\Delta$ Hit@10 (`flat_prefixed` minus `flat`) across all 10 dialogue clusters, showing consistent 10/10 wins. | `eval/results/v4/flat.jsonl`<br>`eval/results/v4/flat_prefixed.jsonl` |

---

## 4. Metric Definitions and Conventions

1. **Hit@$K$** (Logged as `recall_at_K` in raw JSONLs):
   - Indicates Any-Hit binary retrieval success: equals $1.0$ if at least one ground-truth evidence turn appears within the top $K$ retrieved memories, $0.0$ otherwise.
   - **Strict Terminology**: Per instructions, this metric is strictly named **Hit@$K$** (e.g., Hit@5, Hit@10, Hit@100) and **never** "recall".
2. **Coverage@$K$** (Logged as `evidence_coverage_at_K` in raw JSONLs):
   - Measures fractional recall: the fraction of all ground-truth evidence turns for the question retrieved in the top $K$.
   - **Strict Terminology**: Named **Coverage@$K$** (e.g., Cov@10).
3. **Cat 1--4 Direct Metrics**:
   - Arithmetic unweighted mean computed directly across all $1{,}536$ non-adversarial questions from per-question logs. It is **not** a weighted average of rounded category percentages.
4. **Cat 5 Separate Reporting**:
   - Category 5 consists of $446$ adversarial/unanswerable questions and is reported separately in all tables to prevent masking adversarial failure modes.
5. **95% Paired Bootstrap Confidence Intervals**:
   - Computed for differences $\Delta = \text{Method} - \text{flat}$ over $10{,}000$ paired resamples with fixed random seed $42$. Formatted as `diff [ci_lower, ci_upper]`.
6. **Per-Conversation Win Counts ($x/10$)**:
   - Reports the number of dialogue clusters ($n=10$) where the evaluated method's mean performance exceeds the flat baseline mean ($\Delta > 10^{-9}$).
7. **Upper Bound Shading**:
   - In LaTeX tables, every row conditioned on ground-truth evidence or gold speakers is styled with `\rowcolor{gray!15}` and labelled `"upper bound (uses gold)"`.

---

## 5. Uncomputed Combinations Marked NOT RUN

In strict accordance with experimental boundaries and offline execution protocol, the following combinations were **NOT RUN**:

1. **Downstream QA on Non-Core Retrieval Methods (`NOT RUN`)**:
   - The frozen LLM evaluator (`Qwen3.5:4B`) was run on the 6 primary representative configurations (`flat`, `flat_prefixed`, `soft_pred_w0.2`, `adaptive_mixed_a0.5`, `hard_pred`, `hard_gold`).
   - Downstream QA was **NOT RUN** for `bm25_only`, `dense_only`, `recency`, `hard_random`, `hard_wrong`, `pool_matched`, `pool_matched_gold`, `soft_pred_w0.05`, `soft_pred_w0.5`, `adaptive_mixed_a0.7`, `adaptive_mixed_a0.9`, `temporal`, `flat_rerank`, or `soft_pred_rerank`.
2. **Human Evidence Audit on Remaining Questions (`NOT RUN`)**:
   - The manual double-annotator evidence audit was conducted on a stratified sample of $n=100$ questions. Questions 101 through 1,986 are unannotated / **NOT RUN** for manual audit.
3. **Post-Hoc Adjudication of Annotator Disagreements (`NOT RUN`)**:
   - To preserve blind evaluation validity, annotators did not interact or adjudicate their 66 disagreeing labels; consensus subsets reflect raw ratings without post-hoc arbitration.
4. **Full Pipeline Ingestion of New Parameter Sweeps (`NOT RUN`)**:
   - All analyses operate strictly offline on the 28 pre-existing v4 JSONL runs and 7 v3 JSONL runs. No live Qdrant re-indexing was performed.
