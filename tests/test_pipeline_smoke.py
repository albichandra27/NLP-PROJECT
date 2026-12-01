import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kredivo_project import pipeline


def test_pipeline_writes_expected_artifacts_with_deterministic_topic_stub(tmp_path, monkeypatch):
    rows = []
    for i in range(60):
        if i < 30:
            content = f"Pembayaran tagihan aplikasi berhasil diproses dengan cepat nomor {i}."
            category = "payment_reconciliation"
            severity = "high"
        else:
            content = f"Persetujuan limit kredit aplikasi perlu ditingkatkan nomor {i}."
            category = "limit_approval"
            severity = "medium"
        rows.append({
            "reviewId": f"review-{i}", "content": content,
            "score": 3, "at": "2026-01-01", "issue_category": category,
            "severity_level": severity, "sentiment": "neutral", "evidence_span": "aplikasi",
        })
    for i in range(4):
        rows.append({
            "reviewId": f"praise-{i}", "content": "bagus", "score": 5,
            "at": "2026-01-01", "issue_category": "general_satisfaction",
            "severity_level": "none", "sentiment": "positive", "evidence_span": "bagus",
        })
    input_path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    output_dir = tmp_path / "outputs"

    cfg = {
        "dataset_path": str(input_path), "text_column": "content", "id_column": "reviewId",
        "test_size": 0.1, "validation_size": 0.1, "random_state": 42, "max_fit_docs": 50,
        "transform_batch_size": 32, "embedding_model": "unused-in-test", "device": "cpu",
        "min_topic_size": 5, "umap_n_neighbors": 5, "umap_n_components": 2,
        "n_keywords": 5, "summary_sentences": 2, "mmr_lambda": 0.72,
        "textrank_neighbors": 5, "reference_topics": 2,
        "reference_examples_per_topic": 5, "audit_sample_size": 12,
        "audit_min_agreement": 0.8, "stopword_removal": True, "save_topic_model": False,
    }
    monkeypatch.setattr(pipeline, "load_config", lambda path=None: cfg)
    monkeypatch.setattr(pipeline, "resolve_path", lambda value: input_path)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", output_dir)

    def fake_fit_and_assign_topics(docs, config, out):
        assigned = docs.copy()
        assigned["topic_id"] = -2
        assigned["topic_split"] = "excluded_generic"
        assigned["keywords"] = ""
        for idx in assigned.index[~assigned["is_generic_praise"].astype(bool)]:
            row = assigned.loc[idx]
            tid = 0 if "pembayaran" in row["normalized_text"] else 1
            assigned.loc[idx, "topic_id"] = tid
            assigned.loc[idx, "topic_split"] = "test" if idx % 5 == 0 else ("validation" if idx % 5 == 1 else "train")
            assigned.loc[idx, "keywords"] = "pembayaran | aplikasi" if tid == 0 else "limit | kredit"
        topic_rows = []
        keyword_rows = []
        for tid, group in assigned[assigned["topic_id"] >= 0].groupby("topic_id"):
            topic_rows.append({
                "topic_id": int(tid), "unique_documents": int(group["doc_id"].nunique()),
                "total_source_reviews": int(group["duplicate_count"].sum()),
                "test_documents": int((group["topic_split"] == "test").sum()),
                "validation_documents": int((group["topic_split"] == "validation").sum()),
                "train_documents": int((group["topic_split"] == "train").sum()),
                "topic_label": "pembayaran | aplikasi" if int(tid) == 0 else "limit | kredit",
                "keywords": "pembayaran | aplikasi" if int(tid) == 0 else "limit | kredit",
            })
            keyword_rows.append({"topic_id": int(tid), "keywords": "pembayaran | aplikasi" if int(tid) == 0 else "limit | kredit"})
        return assigned, object(), pd.DataFrame(topic_rows), pd.DataFrame(keyword_rows)

    def fake_fit_full_corpus_topics(docs, config, out):
        assigned, model, topics, keywords = fake_fit_and_assign_topics(docs, config, out)
        assigned["topic_split"] = assigned["topic_split"].replace({"train": "production", "validation": "production", "test": "production"})
        topics["production_documents"] = topics["unique_documents"]
        return assigned, model, topics, keywords

    monkeypatch.setattr(pipeline, "fit_and_assign_topics", fake_fit_and_assign_topics)
    monkeypatch.setattr(pipeline, "fit_full_corpus_topics", fake_fit_full_corpus_topics)
    monkeypatch.setattr(pipeline, "run_embedding_benchmark", lambda docs, config, out: {
        "selected_embedding_model": "fake-embedding",
        "dataset_fingerprint": pipeline.dataset_fingerprint(docs, config),
        "status": "provisional_selection_without_manual_labels",
        "candidate_count": 1, "successful_candidate_count": 1, "failed_candidate_count": 0,
    })
    status = pipeline.run_pipeline()

    assert status["pipeline_status"] == "completed"
    assert status["topics_created"] == 2
    for name in [
        "data_quality_report.json", "unique_documents.csv", "document_topic_assignments.csv",
        "topics.csv", "topic_keywords_ctfidf.csv", "reviews_assigned.csv",
        "summary_sources.csv", "summaries.csv", "reference_summaries_template.csv",
        "reference_examples.csv", "human_evaluation_template.csv", "label_audit_sample.csv",
        "label_audit_status.json", "topic_quality_review_template.csv", "topic_annotation_template.csv",
        "manual_annotation_status.json", "pipeline_gap_report.csv", "embedding_model_selection.json", "run_status.json",
    ]:
        assert (output_dir / name).is_file(), name
    refs = pd.read_csv(output_dir / "reference_summaries_template.csv", keep_default_na=False)
    assert refs["evaluation_doc_ids"].map(lambda raw: len(json.loads(raw)) > 0).all()

    summaries = pd.read_csv(output_dir / "summaries.csv", keep_default_na=False)
    assert set(summaries["model"]) == {"TextRank + MMR"}
    model_sel = json.loads((output_dir / "model_selection.json").read_text(encoding="utf-8"))
    assert model_sel["selected_model"] == "TextRank + MMR"
    assert not str(model_sel.get("status", "")).startswith("fallback")


def test_pipeline_runs_single_winner_without_benchmarks_and_fails_explicitly_without_fallback(tmp_path, monkeypatch):
    import pytest

    rows = [
        {
            "reviewId": f"r-{i}",
            "content": f"Aplikasi gagal login otp tidak masuk kasus {i}.",
            "score": 1,
            "at": "2026-01-01",
            "issue_category": "login_biometric",
            "severity_level": "high",
        }
        for i in range(12)
    ]
    input_path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    output_dir = tmp_path / "outputs"
    cfg = {
        "dataset_path": str(input_path), "text_column": "content", "id_column": "reviewId",
        "test_size": 0.15, "validation_size": 0.15, "random_state": 42, "max_fit_docs": 12,
        "transform_batch_size": 16, "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "selected_summary_model": "TextRank + MMR", "device": "cpu",
        "min_topic_size": 3, "umap_n_neighbors": 3, "umap_n_components": 2,
        "n_keywords": 3, "summary_sentences": 2, "mmr_lambda": 0.72,
        "textrank_neighbors": 3, "reference_topics": 1, "reference_examples_per_topic": 2,
        "label_audit_sample_size": 4, "save_topic_model": False,
    }
    monkeypatch.setattr(pipeline, "load_config", lambda path=None: dict(cfg))
    monkeypatch.setattr(pipeline, "resolve_path", lambda value: input_path)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", output_dir)

    def _stub_topics(docs, config, out):
        assigned = docs.copy()
        assigned["topic_id"] = 0
        assigned["topic_split"] = [
            "test" if i % 5 == 0 else ("validation" if i % 5 == 1 else "train")
            for i in range(len(assigned))
        ]
        assigned["keywords"] = "login | otp | gagal"
        topics = pd.DataFrame([{"topic_id": 0, "unique_documents": len(docs), "total_source_reviews": len(docs), "topic_label": "Login & OTP", "keywords": "login | otp | gagal"}])
        kws = pd.DataFrame([{"topic_id": 0, "keywords": "login | otp | gagal"}])
        return assigned, object(), topics, kws

    monkeypatch.setattr(pipeline, "fit_and_assign_topics", _stub_topics)
    monkeypatch.setattr(pipeline, "fit_full_corpus_topics", _stub_topics)

    def _unexpected_benchmark(*args, **kwargs):
        raise AssertionError("Benchmark multi-model tidak boleh dipanggil pada eksekusi utama.")

    monkeypatch.setattr(pipeline, "run_embedding_benchmark", _unexpected_benchmark)
    monkeypatch.setattr(pipeline, "run_benchmark", _unexpected_benchmark)

    status = pipeline.run_pipeline()
    assert status["selected_model"] == "TextRank + MMR"
    assert status["selection_status"] == "selected_from_config"

    # In explicit benchmark mode, missing winner raises loudly instead of falling back to TF-IDF.
    monkeypatch.setattr(pipeline, "run_embedding_benchmark", lambda docs, config, out: {"selected_embedding_model": "fake-emb", "status": "ok"})
    monkeypatch.setattr(pipeline, "run_benchmark", lambda *args, **kwargs: {"selected_model": None, "status": "insufficient_validation_evidence"})
    with pytest.raises(RuntimeError, match="exact_evidence_rate"):
        pipeline.run_pipeline(run_benchmarks=True)
