# Validation Status

Revision checks performed in the available container:

- `python -m compileall -q app.py src scripts tests`: passed.
- `python -m pytest -q -rs`: 46 passed, 1 skipped. The skipped test requires a trained `outputs/bertopic_model` artifact.
- Actual uploaded CSV profiling and normalized duplicate aggregation: completed (50,148 raw rows; 50,067 valid; 26,700 normalized unique documents).
- CSV and XLSX loader tests: passed.
- XLSX multi-sheet export helper: passed, including sheet-name sanitization and duplicate-name handling.
- Sentence segmentation tests for punctuation without whitespace, repeated punctuation, URLs, dates, decimals, and abbreviations: passed.
- Manual annotation merge by stable doc_id, reviewed flag, and adjudication of annotator disagreement: passed. Missing `reviewed` flags are rejected.
- Embedding benchmark test confirms failed candidates are recorded and do not abort successful candidates: passed.
- BERTopic SentenceTransformer backend unwrapping and E5 query-prefix behavior: passed.
- Semantic TextRank + MMR unit test with a deterministic fake embedding model: passed.
- Pipeline smoke test with mocked BERTopic fit functions: passed.
- Offline category-proxy benchmark: completed on 910 unique documents across 7 categories; TextRank + MMR ranked first on the proxy score. This is exploratory only and not a final production-model selection.

Not run in this container:

- Full BERTopic embedding benchmark.
- Full-corpus production BERTopic refit.
- Streamlit browser interaction test.
- ROUGE/BERTScore with completed human reference summaries.
- Accuracy/Macro-F1 with manually annotated topic labels.

These require the revised requirements to be installed and the human annotation/reference files to be completed. Streamlit, BERTopic, Sentence Transformers, HDBSCAN, and UMAP were not installed in this container, so the browser dashboard and full model training were not claimed as verified.
