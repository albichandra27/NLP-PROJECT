# Revised AI Engineering Pipeline

## 1. Problem definition

The system analyzes short, noisy, informal Indonesian customer reviews. It discovers topics and creates multi-document extractive summaries for each topic. The output must preserve source traceability and must not introduce content that is absent from the original reviews.

## 2. End-to-end pipeline

1. **Dataset ingestion**: CSV/XLSX upload, column mapping, schema validation, and stable review IDs.
2. **Data quality audit**: empty values, invalid rows, duplicate IDs, exact duplicates, normalized duplicates, label conflicts, evidence-span checks, and date coverage.
3. **Duplicate-aware representation**: one normalized document per text group for model fitting; preserve exact source variants, original review IDs, duplicate count, and source occurrence count.
4. **Preprocessing**: retain raw review text, normalize a separate NLP view, preserve negation and issue terms, and split sentences even when punctuation is not followed by whitespace. Protect common abbreviations, dates, decimal numbers, and URLs.
5. **Embedding architecture benchmark**: compare the five candidate sentence encoders on the same group-aware chronological split.
6. **Topic modeling**: fit BERTopic on the train partition, assign validation/test documents with the fitted model, and report topic metrics.
7. **Keyword extraction**: c-TF-IDF keywords with source-topic consistency checks.
8. **Sentence-level topic alignment**: compare each candidate sentence with the semantic centroid of its assigned topic. Low-alignment sentences are excluded or ranked lower so a multi-issue review does not contaminate another topic summary.
9. **Multi-document extractive summarization**: compare length-normalized TF-IDF, TextRank, TextRank + MMR, and Semantic TextRank + MMR under the same word and sentence budget.
10. **Source traceability**: retain the exact sentence, source review IDs, and exact raw text variant.
11. **Summarizer selection**: choose one method using validation only. The test partition is report-only.
12. **Human-reference evaluation**: ROUGE and BERTScore use human-written reference summaries. Faithfulness, relevance, coherence, non-redundancy, and topic alignment use human review.
13. **Production refit**: after architecture and summarizer selection, refit the selected BERTopic architecture on all informative unique documents. Generate production topic summaries with one selected summarizer.
14. **Dashboard and pipeline audit**: show topics, keywords, summaries, counts, sources, model comparisons, evaluation, outliers, and detected pipeline gaps.

## 3. Embedding candidates

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (existing baseline)
- `LazarusNLP/all-indo-e5-small-v4`
- `LazarusNLP/all-nusabert-base-v4`
- `intfloat/multilingual-e5-base`
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`

The multilingual E5 family uses the `query: ` prefix for this symmetric semantic-similarity workflow. The implementation applies the prefix to embedding inputs while keeping the raw normalized review text separate for c-TF-IDF.

## 4. Accuracy and model selection

There is no single standard classification Accuracy for extractive summarization. The architecture comparison therefore separates tasks:

- **Linear-probe classification**: frozen sentence embeddings + Linear SVM, evaluated with Accuracy, Macro Precision, Macro Recall, Macro-F1, and Weighted-F1. This requires manually reviewed `manual_issue_category` labels.
- **Weak-label diagnostic**: the uploaded `issue_category` field is evaluated separately after excluding `general_satisfaction`. Its Accuracy/Macro-F1 are exploratory only and are never used to claim validated accuracy or choose the winner.
- **Topic clustering**: ARI, NMI, and V-measure compare cluster assignments with manually reviewed topic labels. C_V, C_NPMI, topic diversity, coverage, outlier rate, and silhouette provide unsupervised quality signals.
- **Summarization**: ROUGE-1/2/L and BERTScore F1 use human-written reference summaries. Coverage, redundancy, topic alignment, faithfulness, source traceability, compression ratio, and runtime are supporting measures.

Without manual labels, embedding selection is explicitly marked provisional and uses unsupervised topic-quality proxies. Weak-label Accuracy from the CSV is displayed separately for diagnosis, but it is not treated as validated Accuracy and does not affect model selection.

When reviewed manual labels are available, the validation selection score uses: ARI 21%, NMI 16%, Macro-F1 20%, Accuracy 10%, C_V 10%, C_NPMI 5%, topic diversity 5%, document coverage 3%, silhouette 5%, and runtime 5%. Missing metrics are excluded and the remaining weights are renormalized.

## 5. Data split and production model

The system groups normalized duplicate text before splitting. When date coverage is sufficient, it uses the earliest 70% of unique documents for train, the next 15% for validation, and the latest 15% for test. This prevents identical normalized text from crossing partitions and tests performance on newer review content.

The evaluation model is fitted only on train. Validation selects the architecture and summarizer. Test reports final holdout performance. The selected architecture is then refitted on all informative unique documents for production. Production topic IDs can differ from evaluation topic IDs; both artifacts are saved separately.

## 6. Known limitations and required human work

- Existing `issue_category`, `sentiment`, and `severity_level` are weak labels until manually audited.
- A balanced manual topic-label sample is required before Accuracy, Macro-F1, ARI, and NMI can be interpreted as supervised evaluation.
- Human-written reference summaries are required before ROUGE and BERTScore can be reported.
- Extractive summaries are source-grounded, but sentence-level context can still be misleading. Human faithfulness review remains necessary.
- The embedding benchmark is compute-intensive. It uses a bounded training sample for candidate comparison, then refits the winner on the complete informative unique corpus.

## 7. Runtime and backend correctness safeguards

- BERTopic 0.17.4 wraps a supplied SentenceTransformer in a backend object after fitting. The implementation unwraps the underlying SentenceTransformer before direct `.encode()` calls for sentence alignment and summarization.
- Inference explicitly creates embeddings with the same model-specific preprocessing used during training. For `intfloat/multilingual-e5-*`, it applies the `query:` prefix to new review text before calling `BERTopic.transform(..., embeddings=...)`.
- Runtime comparison includes shared candidate extraction and semantic topic-alignment work so lexical summarizers are not given an artificially low processing time.
- URL terminal punctuation and repeated punctuation are handled during sentence segmentation; dates, decimal numbers, and common Indonesian abbreviations remain protected.

## Summarizer validation selection weights

The four extractive methods are compared on the same validation documents and word budget. The validation quality proxy uses candidate coverage 28%, keyword coverage 19%, diversity 19%, topic alignment 29%, and runtime 5%. A method is eligible only when every selected sentence has exact source evidence. This proxy is not Accuracy and does not replace human-reference ROUGE/BERTScore or human faithfulness evaluation. Holdout test results are report-only.
