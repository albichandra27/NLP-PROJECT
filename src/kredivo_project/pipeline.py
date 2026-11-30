from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .config import OUTPUT_DIR, load_config, resolve_path
from .data import load_reviews, make_unique_documents, build_quality_report, apply_manual_annotations
from .topics import fit_and_assign_topics, fit_full_corpus_topics, unwrap_sentence_transformer
from .benchmark import run_benchmark
from .summarization import summarize_topic, build_summary_texts
from .audit import create_audit_sample, evaluate_label_audit
from .evaluation import create_reference_templates, create_topic_quality_template, run_evaluation
from .embedding_benchmark import dataset_fingerprint, run_embedding_benchmark, create_topic_annotation_template
from .pipeline_audit import build_pipeline_gap_report

LOGGER = logging.getLogger(__name__)


def _hash_text(value: str) -> str:
    import hashlib
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16]


def _quality_markdown(q: dict) -> str:
    profile = q.get("text_profile", {})
    lines = [
        "# Data Quality Report",
        "",
        f"- Raw rows: {q.get('raw_csv_rows', q.get('raw_review_count', 0)):,}",
        f"- Valid reviews: {q.get('raw_review_count', 0):,}",
        f"- Dropped invalid rows: {q.get('dropped_invalid_rows', 0):,}",
        f"- Unique normalized reviews: {q.get('unique_normalized_reviews', 0):,}",
        f"- Duplicate extra rows: {q.get('duplicate_extra_rows', 0):,} ({q.get('duplicate_extra_share', 0):.1%})",
        f"- Generic praise reviews retained for overview: {q.get('generic_praise_review_count', 0):,}",
        f"- Informative unique documents: {q.get('informative_unique_docs', 0):,}",
        f"- Median token length: {profile.get('median_tokens', 0)}",
        f"- Date range: {q.get('date_min', 'unknown')} to {q.get('date_max', 'unknown')}",
        "",
        "## Label distributions",
    ]
    for col in ["sentiment", "issue_category", "severity_level", "score"]:
        dist = q.get(f"{col}_distribution")
        if dist:
            lines.append(f"- **{col}:** " + ", ".join(f"{k}: {v:,}" for k, v in dist.items()))
            conflict = q.get(f"{col}_conflicting_duplicate_groups", 0)
            if conflict:
                lines.append(f"  - Conflicting duplicate groups: {conflict:,}")
    if q.get("evidence_span_literal_match_rate") is not None:
        lines += [
            "",
            f"- Evidence span literal match rate: {q['evidence_span_literal_match_rate']:.1%}",
            "- Note: literal matching is a preliminary check, not semantic label validation.",
        ]
    return "\n".join(lines) + "\n"


def run_pipeline(config_path: Path | None = None, dataset_override: Path | None = None, force_embedding_benchmark: bool = False) -> dict:
    cfg = load_config(config_path)
    out = OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(dataset_override) if dataset_override is not None else resolve_path(cfg["dataset_path"])
    LOGGER.info("Membaca dataset: %s", dataset_path)
    reviews = load_reviews(
        dataset_path,
        text_column=str(cfg.get("text_column", "content")),
        id_column=cfg.get("id_column", "reviewId"),
        column_mapping=cfg.get("column_mapping", {}),
    )

    annotation_path_value = cfg.get("manual_annotation_path")
    annotation_path = resolve_path(annotation_path_value) if annotation_path_value else None
    reviews, annotation_info = apply_manual_annotations(reviews, annotation_path)
    (out / "manual_annotation_status.json").write_text(
        json.dumps(annotation_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    docs = make_unique_documents(reviews)

    # Make a human-label template available before the architecture benchmark.
    create_topic_annotation_template(
        reviews, out / "topic_annotation_template.csv",
        sample_size=int(cfg.get("topic_annotation_sample_size", 600)),
        random_state=int(cfg.get("random_state", 42)),
        annotation_path=annotation_path,
    )

    # Benchmark candidate embeddings automatically for a new/changed dataset.
    # The validation partition selects the architecture; test is report-only.
    embedding_selection_path = out / "embedding_model_selection.json"
    embedding_selection = {}
    embedding_selection_status = "benchmark_required"
    current_fingerprint = dataset_fingerprint(docs, cfg)
    if embedding_selection_path.exists() and not force_embedding_benchmark:
        try:
            embedding_selection = json.loads(embedding_selection_path.read_text(encoding="utf-8"))
            if (
                embedding_selection.get("selected_embedding_model")
                and embedding_selection.get("dataset_fingerprint") == current_fingerprint
            ):
                embedding_selection_status = str(embedding_selection.get("status", "benchmark_selection"))
            else:
                embedding_selection = {}
        except Exception as exc:
            embedding_selection_status = "selection_file_unreadable"
            LOGGER.warning("Hasil benchmark embedding tidak dapat dibaca: %s", exc)
            embedding_selection = {}

    if force_embedding_benchmark or not embedding_selection.get("selected_embedding_model"):
        LOGGER.info("Menjalankan benchmark embedding untuk %s kandidat.", len(cfg.get("embedding_candidates", [])))
        try:
            embedding_selection = run_embedding_benchmark(docs, cfg, out)
            embedding_selection_status = str(embedding_selection.get("status", "benchmark_completed"))
            (out / "embedding_model_selection.json").write_text(
                json.dumps(embedding_selection, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            embedding_selection_status = "benchmark_failed_fallback"
            embedding_selection = {
                "selected_embedding_model": None,
                "dataset_fingerprint": current_fingerprint,
                "status": embedding_selection_status,
                "error": f"{type(exc).__name__}: {exc}",
            }
            (out / "embedding_model_selection.json").write_text(
                json.dumps(embedding_selection, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            LOGGER.exception("Benchmark embedding gagal; gunakan baseline konfigurasi.")

    if embedding_selection.get("selected_embedding_model"):
        cfg["embedding_model"] = str(embedding_selection["selected_embedding_model"])
        LOGGER.info("Menggunakan embedding hasil benchmark: %s", cfg["embedding_model"])
    else:
        LOGGER.warning("Tidak ada embedding pemenang yang valid. Menggunakan baseline konfigurasi: %s", cfg.get("embedding_model"))

    quality = build_quality_report(reviews, docs)
    (out / "data_quality_report.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "data_quality_report.md").write_text(_quality_markdown(quality), encoding="utf-8")
    docs.to_csv(out / "unique_documents.csv", index=False, encoding="utf-8-sig")

    audit_path = out / "label_audit_sample.csv"
    create_audit_sample(reviews, audit_path, sample_size=int(cfg.get("label_audit_sample_size", 200)), random_state=int(cfg["random_state"]))
    audit_status = evaluate_label_audit(
        audit_path,
        min_agreement=float(cfg.get("label_audit_min_agreement", 0.80)),
        min_class_agreement=float(cfg.get("label_audit_min_class_agreement", 0.70)),
        min_class_support=int(cfg.get("label_audit_min_class_support", 10)),
    )
    (out / "label_audit_status.json").write_text(json.dumps(audit_status, indent=2, ensure_ascii=False), encoding="utf-8")

    # Stage 1: evaluation model trained only on the oldest train partition.
    # It is never used as the final production artifact.
    evaluation_cfg = dict(cfg)
    evaluation_cfg["save_topic_model"] = False
    evaluation_assignments, evaluation_model, evaluation_topics, evaluation_keywords = fit_and_assign_topics(docs, evaluation_cfg, out)
    evaluation_assignments.to_csv(out / "evaluation_document_topic_assignments.csv", index=False, encoding="utf-8-sig")
    evaluation_topics.to_csv(out / "evaluation_topics.csv", index=False, encoding="utf-8-sig")
    evaluation_keywords.to_csv(out / "evaluation_topic_keywords_ctfidf.csv", index=False, encoding="utf-8-sig")
    create_topic_quality_template(evaluation_assignments, evaluation_topics, out, cfg)
    create_reference_templates(evaluation_assignments, evaluation_topics, out, cfg)

    # Stage 2: choose one summarizer on validation. Test is report-only.
    evaluation_embedding_model = unwrap_sentence_transformer(getattr(evaluation_model, "embedding_model", None))
    selection = run_benchmark(evaluation_assignments, evaluation_keywords, out, cfg, embedding_model=evaluation_embedding_model)
    selected_model = selection.get("selected_model")
    if not selected_model:
        selected_model = str(cfg.get("fallback_summary_model", "TF-IDF Sentence Ranking"))
        selection["selected_model"] = selected_model
        selection["status"] = "fallback_baseline_due_to_insufficient_validation_evidence"
        (out / "model_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_status = run_evaluation(
        evaluation_assignments, evaluation_topics, evaluation_keywords, out, cfg,
        embedding_model=evaluation_embedding_model,
    )

    # Stage 3: refit the selected embedding architecture on all informative unique
    # documents. This is the model and topic assignment used by the dashboard.
    production_assignments, production_model, production_topics, production_keywords = fit_full_corpus_topics(docs, cfg, out)
    production_assignments.to_csv(out / "document_topic_assignments.csv", index=False, encoding="utf-8-sig")
    production_topics.to_csv(out / "topics.csv", index=False, encoding="utf-8-sig")
    production_keywords.to_csv(out / "topic_keywords_ctfidf.csv", index=False, encoding="utf-8-sig")

    production_embedding_model = unwrap_sentence_transformer(getattr(production_model, "embedding_model", None))
    summary_source_parts = []
    summary_metrics = []
    for topic_id, topic_docs in production_assignments[production_assignments["topic_id"] >= 0].groupby("topic_id", sort=True):
        keyword_row = production_keywords[production_keywords["topic_id"] == topic_id]
        kw = [value.strip() for value in str(keyword_row.iloc[0]["keywords"]).split("|") if value.strip()] if not keyword_row.empty else []
        sources, metrics = summarize_topic(
            topic_docs,
            n_sentences=int(cfg.get("summary_sentences", 5)),
            mmr_lambda=float(cfg.get("mmr_lambda", 0.72)),
            keywords=kw,
            topic_id=int(topic_id),
            textrank_neighbors=int(cfg.get("textrank_neighbors", 15)),
            model_names=[str(selected_model)],
            embedding_model=production_embedding_model,
            embedding_model_name=str(cfg.get("embedding_model", "")),
            max_summary_words=int(cfg.get("summary_word_budget", 90)),
            topic_alignment_min_similarity=float(cfg.get("topic_alignment_min_similarity", 0.20)),
        )
        if not sources.empty:
            summary_source_parts.append(sources)
        for method, metric in metrics.items():
            summary_metrics.append({"topic_id": int(topic_id), "model": method, **metric})

    summary_sources = pd.concat(summary_source_parts, ignore_index=True) if summary_source_parts else pd.DataFrame()
    summaries = build_summary_texts(summary_sources)
    if not summaries.empty:
        topic_meta_cols = [c for c in ["topic_id", "topic_label", "topic_kind", "total_source_reviews"] if c in production_topics.columns]
        summaries = summaries.merge(production_topics[topic_meta_cols], on="topic_id", how="left")
        summaries = summaries.merge(production_keywords[["topic_id", "keywords"]], on="topic_id", how="left")
        summaries["is_production_model"] = summaries["model"].eq(str(selected_model))
    summary_sources.to_csv(out / "summary_sources.csv", index=False, encoding="utf-8-sig")
    summaries.to_csv(out / "summaries.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_metrics).to_csv(out / "production_summary_metrics.csv", index=False, encoding="utf-8-sig")

    reviews_out = reviews.copy()
    reviews_out["doc_id"] = reviews_out["normalized_text"].map(_hash_text)
    doc_map = production_assignments[["doc_id", "topic_id", "topic_split", "keywords"]].drop_duplicates("doc_id").rename(columns={"keywords": "topic_keywords"})
    reviews_out = reviews_out.merge(doc_map, on="doc_id", how="left")
    keep = [c for c in [
        "reviewId", "content", "score", "at", "appVersion", "reviewCreatedVersion",
        "thumbsUpCount", "replyContent", "repliedAt", "sentiment", "issue_category",
        "severity_level", "evidence_span", "confidence_score", "doc_id", "topic_id",
        "topic_split", "topic_keywords",
    ] if c in reviews_out]
    reviews_out[keep].to_csv(out / "reviews_assigned.csv", index=False, encoding="utf-8-sig")

    gap_report = build_pipeline_gap_report(quality, out, cfg)
    run_status = {
        "status": "completed",
        "pipeline_status": "completed",
        "dataset_path": str(dataset_path.resolve()),
        "dataset_file_type": dataset_path.suffix.casefold().lstrip("."),
        "raw_review_count": int(len(reviews)),
        "unique_document_count": int(len(docs)),
        "informative_unique_documents": int((~docs["is_generic_praise"].astype(bool)).sum()),
        "topic_count": int((production_topics["topic_id"] >= 0).sum()),
        "topics_created": int((production_topics["topic_id"] >= 0).sum()),
        "outlier_count": int((production_assignments["topic_id"] == -1).sum()),
        "outlier_documents": int((production_assignments["topic_id"] == -1).sum()),
        "generic_excluded_count": int((production_assignments["topic_id"] == -2).sum()),
        "selected_model": str(selected_model),
        "embedding_model": str(cfg.get("embedding_model", "")),
        "embedding_selection_status": embedding_selection_status,
        "selection_status": selection.get("status"),
        "evaluation": eval_status,
        "label_audit": audit_status,
        "manual_annotation": annotation_info,
        "embedding_selection": embedding_selection,
        "pipeline_gap_findings": int(len(gap_report)),
        "evaluation_split_strategy": str(evaluation_assignments.get("split_strategy", pd.Series(["unknown"])).iloc[0]) if not evaluation_assignments.empty else "unknown",
        "train_documents": int((evaluation_assignments["topic_split"] == "train").sum()) if not evaluation_assignments.empty else 0,
        "validation_documents": int((evaluation_assignments["topic_split"] == "validation").sum()) if not evaluation_assignments.empty else 0,
        "test_documents": int((evaluation_assignments["topic_split"] == "test").sum()) if not evaluation_assignments.empty else 0,
        "production_refit": "all_informative_unique_documents",
        "production_summary_topics": int(summaries.topic_id.nunique()) if not summaries.empty else 0,
    }
    (out / "run_status.json").write_text(json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Pipeline selesai. Ringkasan produksi memakai %s dan embedding %s", selected_model, cfg.get("embedding_model"))
    return run_status
