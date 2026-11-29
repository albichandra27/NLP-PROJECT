import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kredivo_project.data import apply_manual_annotations
from kredivo_project.preprocessing import document_key
from kredivo_project.embedding_benchmark import (
    create_topic_annotation_template,
    dataset_fingerprint,
    run_embedding_benchmark,
)
from kredivo_project.pipeline_audit import append_pipeline_gap_note, build_pipeline_gap_report
from kredivo_project import embedding_benchmark


def test_manual_annotations_merge_by_doc_id_and_require_reviewed_true(tmp_path):
    reviews = pd.DataFrame([
        {"reviewId": "r1", "content": "Pembayaran belum tercatat"},
        {"reviewId": "r2", "content": "Pembayaran belum tercatat"},
        {"reviewId": "r3", "content": "Kode OTP tidak masuk"},
        {"reviewId": "r4", "content": "Limit kredit belum berubah"},
    ])
    normalized = reviews["content"].map(document_key)
    doc_ids = normalized.map(lambda value: hashlib.sha1(value.encode("utf-8")).hexdigest()[:16])
    annotation_path = tmp_path / "annotations.csv"
    pd.DataFrame([
        {"doc_id": doc_ids.iloc[0], "manual_issue_category": "payment_reconciliation", "reviewed": True},
        {"doc_id": doc_ids.iloc[2], "manual_issue_category": "login_biometric", "annotator_1": "login_biometric", "annotator_2": "payment_reconciliation", "reviewed": True},
        {"doc_id": doc_ids.iloc[3], "manual_issue_category": "limit_approval", "reviewed": False},
    ]).to_csv(annotation_path, index=False)

    merged, meta = apply_manual_annotations(reviews, annotation_path)
    assert merged.loc[0, "manual_issue_category"] == "payment_reconciliation"
    assert merged.loc[1, "manual_issue_category"] == "payment_reconciliation"
    assert pd.isna(merged.loc[2, "manual_issue_category"])
    assert pd.isna(merged.loc[3, "manual_issue_category"])
    assert meta["matched_documents"] == 1
    assert meta["matched_review_rows"] == 2
    assert meta["unadjudicated_disagreements"] == 1


def test_topic_annotation_template_contains_stable_doc_id_and_preserves_labels(tmp_path):
    reviews = pd.DataFrame([
        {"reviewId": "r1", "content": "Limit kredit turun", "issue_category": "limit_approval"},
    ])
    path = tmp_path / "topic_annotation_template.csv"
    create_topic_annotation_template(reviews, path, sample_size=1, random_state=42)
    template = pd.read_csv(path, keep_default_na=False)
    assert "doc_id" in template.columns
    template.loc[0, "manual_issue_category"] = "limit_approval"
    template.loc[0, "reviewed"] = True
    template.to_csv(path, index=False)

    create_topic_annotation_template(reviews, path, sample_size=1, random_state=42)
    refreshed = pd.read_csv(path, keep_default_na=False)
    assert refreshed.loc[0, "manual_issue_category"] == "limit_approval"
    assert str(refreshed.loc[0, "reviewed"]).casefold() == "true"

    uploaded_annotations = tmp_path / "uploaded_annotations.csv"
    refreshed.loc[0, "manual_issue_category"] = "payment_reconciliation"
    refreshed.loc[0, "adjudicated_label"] = "payment_reconciliation"
    refreshed.to_csv(uploaded_annotations, index=False)
    create_topic_annotation_template(reviews, path, sample_size=1, random_state=42, annotation_path=uploaded_annotations)
    merged_template = pd.read_csv(path, keep_default_na=False)
    assert merged_template.loc[0, "adjudicated_label"] == "payment_reconciliation"


def test_dataset_fingerprint_changes_when_experiment_config_changes():
    docs = pd.DataFrame([
        {"doc_id": "d1", "manual_issue_category_mode": "payment_reconciliation"},
        {"doc_id": "d2", "manual_issue_category_mode": "login_biometric"},
    ])
    first = dataset_fingerprint(docs, {"embedding_candidates": ["model-a"], "random_state": 42})
    second = dataset_fingerprint(docs, {"embedding_candidates": ["model-b"], "random_state": 42})
    assert first != second


def test_embedding_benchmark_records_failed_candidate_and_selects_on_validation(tmp_path, monkeypatch):
    class FakeEmbedding:
        pass

    class FakeTopicModel:
        def __init__(self):
            self.embedding_model = FakeEmbedding()

        def fit_transform(self, texts, embeddings=None):
            return np.array([0 if "alpha" in text else 1 for text in texts]), None

        def transform(self, texts, embeddings=None):
            return np.array([0 if "alpha" in text else 1 for text in texts]), None

        def get_topics(self):
            return {0: [("alpha", 0.8), ("keluhan", 0.4)], 1: [("beta", 0.8), ("keluhan", 0.4)], -1: []}

        def get_topic(self, topic_id):
            return self.get_topics().get(topic_id, [])

    def fake_build_model(cfg):
        if cfg["embedding_model"] == "broken-model":
            raise RuntimeError("model tidak tersedia")
        return FakeTopicModel()

    def fake_encode(model, texts, model_name, batch_size):
        return np.asarray([[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts], dtype=np.float32)

    monkeypatch.setattr(embedding_benchmark, "_build_model", fake_build_model)
    monkeypatch.setattr(embedding_benchmark, "_encode_for_model", fake_encode)
    monkeypatch.setattr(embedding_benchmark, "_coherence_metrics", lambda model, texts: (0.55, 0.12, 0.8))

    docs = pd.DataFrame([
        {
            "doc_id": f"d{i}",
            "normalized_text": f"keluhan {'alpha' if i % 2 == 0 else 'beta'} transaksi nomor {i}",
            "is_generic_praise": False,
            "issue_category_mode": "general_satisfaction" if i % 10 == 0 else ("alpha_issue" if i % 2 == 0 else "beta_issue"),
            "first_seen_at": f"2026-01-{(i % 28) + 1:02d}",
        }
        for i in range(420)
    ])
    cfg = {
        "embedding_candidates": ["good-model", "broken-model"],
        "embedding_benchmark_max_fit_docs": 200,
        "embedding_benchmark_eval_docs": 100,
        "min_topic_size": 5,
        "validation_size": 0.15,
        "test_size": 0.15,
        "random_state": 42,
        "embedding_batch_size": 16,
    }

    result = run_embedding_benchmark(docs, cfg, tmp_path)
    validation = pd.read_csv(tmp_path / "embedding_model_comparison_validation.csv")
    failures = pd.read_csv(tmp_path / "embedding_model_failures.csv")
    test = pd.read_csv(tmp_path / "embedding_model_comparison_test.csv")

    assert result["selected_embedding_model"] == "good-model"
    assert result["test_used_for_selection"] is False
    assert result["manual_labels_available"] is False
    assert result["weak_labels_available"] is True
    assert result["failed_candidate_count"] == 1
    assert set(validation["status"]) == {"completed", "failed"}
    assert validation.loc[validation.embedding_model == "good-model", "weak_label_accuracy"].notna().any()
    assert validation.loc[validation.embedding_model == "good-model", "accuracy"].isna().all()
    assert failures.loc[0, "embedding_model"] == "broken-model"
    assert "c_v" in test.columns


def test_pipeline_gap_report_and_manual_finding_are_created(tmp_path):
    report = build_pipeline_gap_report({"raw_review_count": 10, "raw_csv_rows": 10, "duplicate_extra_share": 0.0}, tmp_path, {})
    assert not report.empty
    assert "Pipeline stage completeness" in set(report["stage"])
    assert "pending" in set(report["status"])

    notes_path = append_pipeline_gap_note(tmp_path, "Summarization", "Kalimat tidak sesuai topik", "Ringkasan tercampur", "Tambahkan topic alignment")
    notes = pd.read_csv(notes_path)
    assert len(notes) == 1
    assert notes.loc[0, "finding"] == "Kalimat tidak sesuai topik"
    assert notes.loc[0, "created_at_utc"]


def test_pipeline_audit_outlier_rate_excludes_generic_praise(tmp_path):
    pd.DataFrame({"topic_id": [-2, -1, 0, 1]}).to_csv(tmp_path / "document_topic_assignments.csv", index=False)
    report = build_pipeline_gap_report({"raw_review_count": 4, "raw_csv_rows": 4, "duplicate_extra_share": 0.0}, tmp_path, {})
    topic_row = report.loc[report.stage == "Topic modeling"].iloc[0]
    assert "outlier rate 33.3%" in topic_row.finding


def test_manual_annotations_without_reviewed_column_are_not_accepted(tmp_path):
    reviews = pd.DataFrame([{"reviewId": "r1", "content": "Pembayaran belum tercatat"}])
    doc_id = hashlib.sha1(document_key(reviews.loc[0, "content"]).encode("utf-8")).hexdigest()[:16]
    annotation_path = tmp_path / "annotations_missing_reviewed.csv"
    pd.DataFrame([{"doc_id": doc_id, "manual_issue_category": "payment_reconciliation"}]).to_csv(annotation_path, index=False)

    merged, meta = apply_manual_annotations(reviews, annotation_path)
    assert "manual_issue_category" not in merged.columns
    assert meta["matched_documents"] == 0
    assert "reviewed wajib" in meta["warning"]


def test_coherence_metrics_fallback_works_without_gensim(monkeypatch):
    class FakeTopicModel:
        def get_topics(self):
            return {
                0: [("login", 0.9), ("otp", 0.8), ("gagal login", 0.7)],
                1: [("limit", 0.9), ("kredit", 0.8), ("turun", 0.7)],
                -1: [],
            }

        def get_topic(self, topic_id):
            return self.get_topics().get(topic_id, [])

    monkeypatch.setitem(sys.modules, "gensim", None)
    monkeypatch.setitem(sys.modules, "gensim.corpora", None)
    monkeypatch.setitem(sys.modules, "gensim.models", None)

    texts = [
        "aplikasi gagal login terus kode otp tidak masuk",
        "gagal login saat verifikasi otp di aplikasi",
        "limit kredit tiba tiba turun padahal bayar lancar",
        "limit kredit tidak bisa dipakai untuk belanja",
    ]
    c_v, c_npmi, diversity = embedding_benchmark._coherence_metrics(FakeTopicModel(), texts)
    assert np.isfinite(c_v)
    assert np.isfinite(c_npmi)
    assert diversity == 1.0


def test_topic_annotation_template_merges_xlsx_string_reviewed(tmp_path):
    reviews = pd.DataFrame([
        {"reviewId": "r1", "content": "Limit kredit turun", "issue_category": "limit_approval"},
    ])
    path = tmp_path / "topic_annotation_template.csv"
    create_topic_annotation_template(reviews, path, sample_size=1, random_state=42)
    template = pd.read_csv(path, keep_default_na=False)
    xlsx_path = tmp_path / "annotations.xlsx"
    template.loc[0, "manual_issue_category"] = "limit_approval"
    template["reviewed"] = "true"
    template.to_excel(xlsx_path, index=False)

    create_topic_annotation_template(reviews, path, sample_size=1, random_state=42, annotation_path=xlsx_path)
    merged = pd.read_csv(path, keep_default_na=False)
    assert merged.loc[0, "manual_issue_category"] == "limit_approval"
    assert str(merged.loc[0, "reviewed"]).casefold() == "true"
