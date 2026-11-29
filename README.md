# Kredivo Topic-Based Summarization

Streamlit application for Indonesian customer-review analysis using BERTopic, c-TF-IDF, and multi-document extractive summarization.

## Main capabilities

- Upload the main dataset as CSV or XLSX and map the review-text and review-ID columns.
- Run data-quality audit, normalized duplicate detection, and source-ID preservation.
- Cluster informative reviews with BERTopic.
- Extract topic keywords with c-TF-IDF.
- Align candidate sentences to their assigned topic before summarization.
- Compare TF-IDF Ranking, TextRank, TextRank + MMR, and Semantic TextRank + MMR.
- Compare five sentence-embedding architectures for BERTopic.
- Keep one selected embedding model and one selected summarizer in the production pipeline.
- Trace each extracted summary sentence to its original review IDs.
- Evaluate topics and summaries with task-appropriate metrics.
- Record detected pipeline gaps and add manual pipeline findings in the dashboard.
- Export NLP results, model evaluation, and pipeline audits as multi-sheet XLSX workbooks; download the active source dataset in its original CSV/XLSX format.

## Recommended environment

- Python 3.11 or 3.12
- Windows 10/11, Linux, or macOS
- 8 GB RAM minimum; 16 GB RAM recommended for embedding benchmarks
- GPU is optional. CPU execution is supported but slower.

## Installation

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

On Windows, double-click `run_windows.bat` to create the virtual environment, install dependencies, and open the dashboard. The launcher does not start a long benchmark automatically, so you can upload and select your own dataset first. Use `run_pipeline_windows.bat` only when you want to run the pipeline from the terminal. `run_dashboard_windows.bat` starts the dashboard when the virtual environment is already installed.

## Workflow

1. Open **Dataset Manager**.
2. Upload a CSV or XLSX file and map the review-text column, optional review-ID column, and available metadata columns.
3. Review the initial row count, empty reviews, normalized duplicates, unique documents, and generic-praise profile. The original dataset file is not overwritten.
4. Run **Jalankan Pipeline NLP** from the sidebar. For a new or changed dataset, the pipeline automatically benchmarks the five embedding candidates. Use the sidebar checkbox only when you intentionally want to force a new embedding benchmark.
5. The first pipeline run creates `topic_annotation_template.csv`. If validated Accuracy/Macro-F1 is required, annotate `manual_issue_category`, set `reviewed=true` on every completed row, and upload the completed CSV/XLSX file through Dataset Manager. Rows without `reviewed=true` are not accepted as gold labels. Run the pipeline again to calculate manual-label metrics and select the embedding architecture with supervised evidence.
6. The pipeline compares the four extractive summarizers on the same validation documents and selects one method using candidate coverage, keyword coverage, diversity, topic alignment, runtime, and exact source evidence. This is a quality proxy, not Accuracy. It reports holdout test results without using test to select the winner.
7. Review **Perbandingan & Evaluasi Model** for embedding and summarizer comparisons, then inspect topics, keywords, summaries, source review IDs, outliers, and **Pipeline Audit & Gap Analysis**.
8. Fill `reference_summaries_template.csv` with independent human-written reference summaries to calculate ROUGE and BERTScore. Complete `human_evaluation_template.csv` for faithfulness, relevance, coherence, non-redundancy, and topic alignment.
9. Open **Dataset Manager** to download the active dataset or export NLP results, model evaluation, and pipeline audit workbooks in XLSX format. Individual pipeline artifacts remain available as CSV files in `outputs/`.

The first embedding benchmark can take a long time on CPU. It fits up to 6,000 training documents per candidate and evaluates up to 1,500 validation and 1,500 test documents per candidate. The selected architecture is then refitted on all informative unique documents for production.

## Evaluation policy

### Topic modeling and embedding architectures

- Accuracy, Precision, Recall, Macro-F1, and Weighted-F1 are calculated from a frozen-embedding + Linear SVM classification experiment when reviewed `manual_issue_category` labels exist.
- Weak-label Accuracy/Macro-F1 from CSV `issue_category` are displayed separately after excluding `general_satisfaction`; these scores are exploratory only and do not choose the winning model.
- ARI, NMI, and V-measure compare BERTopic clusters with manually reviewed labels.
- C_V, C_NPMI, topic diversity, document coverage, outlier rate, silhouette, and processing time describe unsupervised topic quality.
- Existing `issue_category`, `sentiment`, and `severity_level` values are treated as weak labels until they pass manual audit.

### Summarization methods

- ROUGE-1, ROUGE-2, ROUGE-L, and BERTScore F1 compare predictions with human-written reference summaries.
- Candidate coverage, keyword coverage, topic alignment, redundancy, compression ratio, and runtime are reported as supporting metrics.
- Faithfulness and topic consistency require human review and source verification.
- Classification Accuracy is not used as a summarization metric.

## Dataset-specific safeguards

- Reviews are deduplicated by normalized text for model fitting, while original review IDs, exact text variants, and duplicate counts remain available for traceability.
- Duplicate groups do not cross train, validation, and test splits.
- If usable dates exist, the evaluation split is chronological: 70% train, 15% validation, and 15% test.
- The final production BERTopic model is refit on all informative unique documents after model selection.
- BERTopic outliers (`topic_id = -1`) remain visible and are not forced into a topic.
- Generic praise is counted in overview statistics but excluded from topic discovery and summary candidates.

## Important output files

| File | Purpose |
|---|---|
| `data_quality_report.json/.md` | Dataset profile and quality checks |
| `unique_documents.csv` | Deduplicated documents with source mapping |
| `embedding_model_comparison_validation.csv` | Embedding benchmark on validation |
| `embedding_model_comparison_test.csv` | Embedding benchmark on holdout test |
| `embedding_model_selection.json` | Selected embedding model, validation-only selection status, and scoring weights |
| `embedding_model_failures.csv` | Candidate embedding models that could not be loaded or evaluated |
| `evaluation_document_topic_assignments.csv` | Holdout assignments for evaluation |
| `document_topic_assignments.csv` | Production assignments after full-corpus refit |
| `topics.csv` | Production topic summary |
| `topic_keywords_ctfidf.csv` | c-TF-IDF keywords |
| `validation_model_comparison.csv` | Summarizer selection on validation |
| `test_model_comparison.csv` | Summarizer report on holdout test |
| `model_selection.json` | One selected production summarizer |
| `summary_sources.csv` | Extracted sentences and original review IDs |
| `summaries.csv` | Production topic summaries |
| `evaluation_comparison.csv` | ROUGE, BERTScore, and supporting evaluation metrics |
| `human_evaluation_template.csv` | Human summary quality scoring sheet |
| `pipeline_gap_report.csv` | Automatically detected pipeline gaps |
| `pipeline_gap_notes.csv` | Additional user-recorded pipeline findings |
| `run_status.json` | Latest run metadata |

## Notes

- The first embedding benchmark without manual labels produces a **provisional unsupervised selection**, not a validated accuracy winner. Weak-label Accuracy is shown separately and is not used as ground truth.
- ROUGE and BERTScore remain unavailable until human reference summaries are filled in.
- The XLSX exports are convenience workbooks; CSV artifacts in `outputs/` remain the reproducible machine-readable source files.
- The full BERTopic model benchmark is computationally intensive. The default benchmark fits up to 6,000 training documents per candidate and evaluates up to 1,500 validation and 1,500 test documents. The production model then uses the full informative unique corpus.
