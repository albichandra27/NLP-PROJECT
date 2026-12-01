# ==============================================================================
# Orkestrator pipeline produksi utama (end-to-end):
# 1) Muat data & anotasi -> 2) Deduplikasi & audit kualitas data ->
# 3) Resolusi 1 model embedding & 1 model summarizer terpilih (benchmark hanya
#    berjalan bila run_benchmarks=True) -> 4) BERTopic split evaluasi & refit
#    korpus penuh -> 5) Ringkasan ekstraktif final + laporan audit gap.
# ==============================================================================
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
    # Hash SHA-1 deterministik 16 karakter untuk menghubungkan ulasan ke doc_id unik
    import hashlib
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16]


def _quality_markdown(q: dict) -> str:
    # Susun ringkasan laporan kualitas korpus dalam format Markdown yang mudah dibaca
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


def _resolve_embedding_model(
    docs: pd.DataFrame,
    cfg: dict,
    out: Path,
    run_benchmarks: bool,
) -> tuple[dict, str]:
    """Resolve the active embedding model without silent fallback on benchmark runs."""
    embedding_selection_path = out / "embedding_model_selection.json"
    current_fingerprint = dataset_fingerprint(docs, cfg)

    if run_benchmarks:
        LOGGER.info("Menjalankan benchmark embedding eksternal untuk %s kandidat.", len(cfg.get("embedding_candidates", [])))
        embedding_selection = run_embedding_benchmark(docs, cfg, out)
        selected = str(embedding_selection.get("selected_embedding_model") or "").strip()
        if not selected:
            raise RuntimeError("Benchmark embedding gagal menghasilkan model pemenang yang valid.")
        embedding_selection["dataset_fingerprint"] = current_fingerprint
        status = str(embedding_selection.get("status", "benchmark_completed"))
        embedding_selection_path.write_text(
            json.dumps(embedding_selection, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        cfg["embedding_model"] = selected
        return embedding_selection, status

    selected_embedding = str(cfg.get("embedding_model") or "").strip()
    if not selected_embedding:
        raise ValueError("embedding_model pada konfigurasi belum ditentukan.")

    if embedding_selection_path.exists():
        try:
            existing = json.loads(embedding_selection_path.read_text(encoding="utf-8"))
            if (
                existing.get("selected_embedding_model") == selected_embedding
                and existing.get("dataset_fingerprint") == current_fingerprint
            ):
                return existing, str(existing.get("status", "selected_from_config"))
        except Exception as exc:
            LOGGER.warning("Metadata seleksi embedding sebelumnya tidak terbaca: %s", exc)

    embedding_selection = {
        "selected_embedding_model": selected_embedding,
        "dataset_fingerprint": current_fingerprint,
        "status": "selected_from_config",
        "selection_basis": "Fixed winning embedding from external benchmark (not re-run in production pipeline).",
    }
    embedding_selection_path.write_text(
        json.dumps(embedding_selection, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return embedding_selection, "selected_from_config"


def _resolve_summary_model(
    evaluation_assignments: pd.DataFrame,
    evaluation_keywords: pd.DataFrame,
    out: Path,
    cfg: dict,
    evaluation_embedding_model,
    run_benchmarks: bool,
) -> tuple[str, dict]:
    """Resolve the single production summarizer without falling back to a weaker baseline."""
    selection_path = out / "model_selection.json"
    if run_benchmarks:
        selection = run_benchmark(
            evaluation_assignments,
            evaluation_keywords,
            out,
            cfg,
            embedding_model=evaluation_embedding_model,
        )
        selected_model = str(selection.get("selected_model") or "").strip()
        if not selected_model:
            raise RuntimeError(
                "Benchmark validation tidak menghasilkan metode summarization pemenang yang memenuhi exact_evidence_rate = 100%."
            )
        return selected_model, selection

    configured_model = str(cfg.get("selected_summary_model") or "TextRank + MMR").strip()
    if not configured_model:
        raise ValueError("selected_summary_model pada konfigurasi belum ditentukan.")

    if selection_path.exists():
        try:
            existing = json.loads(selection_path.read_text(encoding="utf-8"))
            if existing.get("selected_model") == configured_model and not str(existing.get("status", "")).startswith("fallback"):
                return configured_model, existing
        except Exception as exc:
            LOGGER.warning("Metadata seleksi summarizer sebelumnya tidak terbaca: %s", exc)

    selection = {
        "selected_model": configured_model,
        "status": "selected_from_config",
        "selection_basis": (
            "Fixed winning production summarizer selected from external validation & ROUGE experiments "
            "(not re-benchmarked in production pipeline)."
        ),
        "test_used_for_selection": False,
    }
    selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    return configured_model, selection


def run_pipeline(
    config_path: Path | None = None,
    dataset_override: Path | None = None,
    run_benchmarks: bool = False,
) -> dict:
    """Execute the production NLP pipeline using one winning embedding & summarizer.

    Multi-model benchmarks are separated cleanly outside the main system and only run
    when ``run_benchmarks=True`` (e.g., via ``scripts/run_benchmarks.py``).
    """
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

    # Make a human-label template available for external evaluation workflows.
    create_topic_annotation_template(
        reviews, out / "topic_annotation_template.csv",
        sample_size=int(cfg.get("topic_annotation_sample_size", 600)),
        random_state=int(cfg.get("random_state", 42)),
        annotation_path=annotation_path,
    )

    embedding_selection, embedding_selection_status = _resolve_embedding_model(docs, cfg, out, run_benchmarks=run_benchmarks)
    LOGGER.info("Menggunakan embedding produksi terpilih: %s", cfg["embedding_model"])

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

    # Stage 1: evaluation partition model trained on train split for chronological split metrics & offline eval artifacts.
    evaluation_cfg = dict(cfg)
    evaluation_cfg["save_topic_model"] = False
    evaluation_assignments, evaluation_model, evaluation_topics, evaluation_keywords = fit_and_assign_topics(docs, evaluation_cfg, out)
    evaluation_assignments.to_csv(out / "evaluation_document_topic_assignments.csv", index=False, encoding="utf-8-sig")
    evaluation_topics.to_csv(out / "evaluation_topics.csv", index=False, encoding="utf-8-sig")
    evaluation_keywords.to_csv(out / "evaluation_topic_keywords_ctfidf.csv", index=False, encoding="utf-8-sig")
    create_topic_quality_template(evaluation_assignments, evaluation_topics, out, cfg)
    create_reference_templates(evaluation_assignments, evaluation_topics, out, cfg)

    # Stage 2: resolve single production summarizer (benchmark runs only when run_benchmarks=True).
    evaluation_embedding_model = unwrap_sentence_transformer(getattr(evaluation_model, "embedding_model", None))
    selected_model, selection = _resolve_summary_model(
        evaluation_assignments, evaluation_keywords, out, cfg,
        evaluation_embedding_model=evaluation_embedding_model,
        run_benchmarks=run_benchmarks,
    )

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

    # Jalankan 1 model summarizer final terpilih (TextRank + MMR) untuk setiap topik BERTopic produksi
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

    # Tautkan kembali setiap reviewId asli ke topik produksi agar pelacakan balik (drill-down) tetap utuh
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

    # Jalankan audit gap pipeline otomatis dan simpan metadata status run ke run_status.json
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
