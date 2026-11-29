# Revision Report

## Implemented changes

- Added CSV/XLSX dataset ingestion and review-text/ID column mapping.
- Added Dataset Manager page for CSV/XLSX upload, column mapping, dataset activation, and manual topic-annotation import/export. Two-annotator disagreements require adjudication; Cohen's kappa is reported when paired labels are present.
- Improved normalized duplicate aggregation while retaining exact raw text variants and source review IDs.
- Improved sentence segmentation for punctuation without whitespace and protected dates, decimals, URLs, and common Indonesian abbreviations.
- Changed evaluation split to group-aware chronological train/validation/test when usable dates exist.
- Added five embedding architecture candidates and an automatic validation-only BERTopic embedding benchmark. Candidate load/evaluation failures are recorded without aborting the other candidates.
- Added exploratory weak-label Accuracy/Macro-F1 from the CSV issue_category field, kept separate from validated manual-label metrics.
- Added a frozen-embedding + Linear SVM evaluation path for Accuracy, Precision, Recall, Macro-F1, and Weighted-F1 when manual topic labels are supplied.
- Added ARI, NMI, V-measure, C_V, C_NPMI, topic diversity, outlier rate, coverage, and silhouette reporting for topic-model comparison.
- Added sentence-level topic alignment before summary candidate selection.
- Added Semantic TextRank + MMR as a fourth extractive summarization candidate.
- Changed TF-IDF ranking to length-normalized scoring.
- Added a fixed word budget to make summarizer comparisons more comparable.
- Added optional multilingual BERTScore F1 to reference-based summarization evaluation.
- Kept one selected embedding architecture and one selected summarizer in production.
- Separated holdout evaluation model artifacts from the full-corpus production BERTopic refit.
- Added Pipeline Audit & Gap Analysis page, automatic artifact/quality checks, and a manual “Tambah Temuan Gap” form.
- Added CSV/XLSX exports for active dataset, topic summaries and keywords, embedding benchmark, and pipeline-gap reports.
- Fixed BERTopic 0.17.4 SentenceTransformer backend unwrapping before direct embedding calls.
- Fixed E5 inference preprocessing so new reviews receive the same `query:` prefix used during training.
- Fixed summarizer quality-proxy runtime scoring so the runtime weight is present, bounded, and clearly separated from classification Accuracy.
- Required an explicit `reviewed` flag before manual topic labels can enter the gold-label benchmark; unreviewed or unflagged rows are rejected.
- Added multi-sheet XLSX exports for NLP results, model evaluation, and pipeline audit, plus a download button for the active dataset.
- Fixed sentence segmentation for repeated punctuation and URLs with terminal punctuation.
- Included shared semantic preprocessing in summarizer runtime comparisons for fairer timing.
- Preserved severity filtering behind the existing label-audit gate.

## Dataset audit performed during revision

- 50,148 raw CSV rows.
- 50,067 valid reviews after the existing normalization/validation rules.
- 26,700 unique normalized review documents.
- 23,367 duplicate extra rows after normalized grouping.
- 26,630 informative unique documents after generic-praise exclusion.
- 15,236 raw review occurrences belong to generic-praise groups. These remain in overview statistics and are excluded from topic discovery.
- Evidence-span literal substring match is approximately 69.4%. This is a preliminary check, not semantic evidence validation.

## Validation performed in the revision environment

- Python compilation: passed for the revised application, project modules, scripts, and tests.
- Unit tests: 46 passed, 1 skipped. The skipped test requires a trained BERTopic artifact that is not present in this container.
- CSV/XLSX ingestion, generated IDs, duplicate grouping, sentence splitting, summarizer logic, XLSX export, manual-label review gating, and mocked pipeline smoke tests were exercised.
- The offline category-proxy summarizer experiment ran on 910 documents across 7 issue categories. TextRank + MMR ranked first on the validation quality proxy (0.3842) and holdout report (0.3950). This is an exploratory proxy experiment, not a final BERTopic benchmark, not a gold-summary ROUGE score, and not a production winner.

## Not executed in the revision environment

The full BERTopic/embedding benchmark and Streamlit runtime were not executed because `bertopic`, `sentence-transformers`, and `streamlit` were not installed in the revision container. Install the updated `requirements.txt` and run the benchmark and pipeline on the target machine before treating any embedding architecture or summarizer as the empirical winner.
