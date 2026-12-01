import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kredivo_project import evaluation as evaluation_mod  # noqa: E402
from kredivo_project.audit import AUDIT_COLUMNS, merge_and_evaluate_uploaded_audit  # noqa: E402
from kredivo_project.evaluation import (  # noqa: E402
    merge_uploaded_reference_summaries,
    reevaluate_from_saved_outputs,
)


def test_merge_uploaded_reference_summaries_and_reevaluate(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    out.mkdir()

    eval_docs = [
        {
            "doc_id": f"d{i}",
            "content": text,
            "normalized_text": text.lower(),
            "duplicate_count": 1,
            "source_review_count": 1,
            "source_review_ids": json.dumps([f"r{i}"]),
            "source_variants": json.dumps([{"content": text, "source_review_ids": [f"r{i}"], "occurrence_count": 1}]),
            "topic_id": 0,
            "topic_split": "test",
            "keywords": "login | otp | gagal",
        }
        for i, text in enumerate([
            "Aplikasi selalu gagal login setelah update terbaru.",
            "Kode OTP tidak masuk ke nomor ponsel saya saat login.",
            "Sudah mencoba login berkali kali tetapi kode OTP tetap gagal.",
            "Masalah login dan verifikasi OTP belum selesai sejak kemarin.",
        ])
    ]
    pd.DataFrame(eval_docs).to_csv(out / "evaluation_document_topic_assignments.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"topic_id": 0, "topic_label": "login | otp | gagal"}]).to_csv(out / "evaluation_topics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"topic_id": 0, "keywords": "login | otp | gagal"}]).to_csv(out / "evaluation_topic_keywords_ctfidf.csv", index=False, encoding="utf-8-sig")

    eval_ids = [d["doc_id"] for d in eval_docs]
    pd.DataFrame([{
        "topic_id": 0,
        "topic_label": "login | otp | gagal",
        "test_unique_review_count": len(eval_docs),
        "representative_review_ids": " | ".join(f"r{i}" for i in range(len(eval_docs))),
        "evaluation_doc_ids": json.dumps(eval_ids),
        "reference_summary": "",
        "annotator": "",
        "adjudicator": "",
        "annotation_notes": "",
    }]).to_csv(out / "reference_summaries_template.csv", index=False, encoding="utf-8-sig")

    (out / "data_quality_report.json").write_text(json.dumps({"raw_review_count": 4, "unique_normalized_reviews": 4}), encoding="utf-8")
    (out / "run_status.json").write_text(json.dumps({"status": "completed", "evaluation": {"status": "awaiting_reference_summaries", "evaluated_topics": 0}}), encoding="utf-8")

    # Simulate an Excel upload where topic_id becomes float (0.0) and evaluation_doc_ids was omitted.
    uploaded_df = pd.DataFrame([{
        "topic_id": 0.0,
        "reference_summary": "Pengguna mengeluhkan aplikasi gagal login karena kode OTP verifikasi tidak masuk.",
        "annotator": "tim_1a",
        "annotation_notes": "uji upload web",
    }])

    refs_path, filled_count = merge_uploaded_reference_summaries(uploaded_df, out)
    assert refs_path.exists()
    assert filled_count == 1
    merged = pd.read_csv(refs_path, keep_default_na=False)
    assert json.loads(merged.loc[0, "evaluation_doc_ids"]) == eval_ids

    monkeypatch.setattr(
        evaluation_mod,
        "_add_bertscore",
        lambda preds, cfg: (preds.assign(bertscore_f1=np.nan), "skipped_in_unit_test"),
    )
    cfg = {
        "summary_sentences": 2,
        "mmr_lambda": 0.72,
        "textrank_neighbors": 5,
        "summary_word_budget": 60,
        "topic_alignment_min_similarity": 0.0,
    }
    eval_status = reevaluate_from_saved_outputs(out, cfg)
    assert eval_status["status"] == "completed"
    assert eval_status["evaluated_topics"] == 1
    assert (out / "evaluation_comparison.csv").exists()
    assert (out / "summary_length_ablation_comparison.csv").exists()
    assert (out / "error_analysis_cases.csv").exists()

    comp = pd.read_csv(out / "evaluation_comparison.csv")
    assert not comp.empty
    assert (comp["ROUGE_1"] > 0).all()
    assert (comp["ROUGE_L"] > 0).all()

    run_status = json.loads((out / "run_status.json").read_text(encoding="utf-8"))
    assert run_status["evaluation"]["evaluated_topics"] == 1


def test_merge_and_evaluate_uploaded_audit_passes_when_thresholds_met(tmp_path):
    out = tmp_path / "outputs"
    out.mkdir()

    issues = ["limit_approval", "login_biometric"]
    sevs = ["medium", "high"]
    rows = []
    for i in range(40):
        iss = issues[i % 2]
        sev = sevs[(i // 2) % 2]
        rows.append({
            "reviewId": f"rev-{i}",
            "content": f"Ulasan uji {i}",
            "score": 1,
            "issue_category": iss,
            "severity_level": sev,
            "manual_issue_category": "",
            "manual_severity_level": "",
            "reviewed": False,
            "reviewer_notes": "",
        })
    pd.DataFrame(rows)[AUDIT_COLUMNS].to_csv(out / "label_audit_sample.csv", index=False, encoding="utf-8-sig")
    (out / "data_quality_report.json").write_text(json.dumps({"raw_review_count": 40, "unique_normalized_reviews": 40}), encoding="utf-8")
    (out / "run_status.json").write_text(json.dumps({"status": "completed", "label_audit": {"passed": False}}), encoding="utf-8")

    uploaded = pd.DataFrame([
        {
            "reviewId": r["reviewId"],
            "manual_issue_category": r["issue_category"],
            "manual_severity_level": r["severity_level"],
            "reviewed": "TRUE",
            "reviewer_notes": "ok",
        }
        for r in rows
    ])
    cfg = {
        "label_audit_min_agreement": 0.80,
        "label_audit_min_class_agreement": 0.70,
        "label_audit_min_class_support": 10,
    }
    status = merge_and_evaluate_uploaded_audit(uploaded, out, cfg)
    assert status["passed"] is True
    assert status["status"] == "passed"
    assert status["reviewed_count"] == 40
    saved_status = json.loads((out / "label_audit_status.json").read_text(encoding="utf-8"))
    assert saved_status["passed"] is True
    run_status = json.loads((out / "run_status.json").read_text(encoding="utf-8"))
    assert run_status["label_audit"]["passed"] is True


def test_analyze_new_reviews_demo_and_clear_buttons_without_widget_error():
    import pytest
    from streamlit.testing.v1 import AppTest

    if not (ROOT / "outputs" / "bertopic_model").exists():
        pytest.skip("Artifact outputs/bertopic_model belum tersedia.")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Analyze New Reviews")
    at.run()
    assert not at.exception

    at.button(key="btn_fill_demo").click()
    at.run()
    assert not at.exception
    assert "kode OTP tidak masuk" in str(at.text_area(key="manual_bulk_text").value)

    at.button(key="btn_clear_manual").click()
    at.run()
    assert not at.exception
    assert str(at.text_area(key="manual_bulk_text").value) == ""


def test_full_dataset_cache_roundtrip_and_demo_button(tmp_path):
    import hashlib
    import pytest
    from streamlit.testing.v1 import AppTest
    from kredivo_project.inference import (
        build_demo_cache_key,
        load_analysis_cache,
        save_analysis_cache,
    )

    model_dir = tmp_path / "bertopic_model"
    model_dir.mkdir()
    (model_dir / "topics.json").write_text("{}", encoding="utf-8")
    cfg = {"embedding_model": "test-emb", "selected_model": "TextRank + MMR"}
    key = build_demo_cache_key("abc123", model_dir, cfg, 0.42, 5, 0.72)

    sample_analysis = {
        "status": "completed",
        "counts": {
            "total_input": 10, "valid_reviews": 10, "invalid_reviews": 0,
            "unique_documents": 8, "duplicate_extra_rows": 2, "generic_praise_reviews": 1,
            "informative_reviews": 9, "assigned_reviews": 8, "outlier_reviews": 1,
            "detected_topics": 1,
        },
        "invalid_reviews": pd.DataFrame(columns=["reviewId", "content", "invalid_reason"]),
        "reviews_assigned": pd.DataFrame([{"reviewId": "r1", "content": "otp gagal", "topic_id": 0, "topic_label": "otp", "topic_similarity": 0.8, "topic_status": "assigned", "topic_keywords": "otp", "is_generic_praise": False}]),
        "unique_documents": pd.DataFrame([{"doc_id": "d1", "content": "otp gagal", "topic_id": 0, "duplicate_count": 1, "source_review_count": 1, "is_generic_praise": False}]),
        "topic_overview": pd.DataFrame([{"topic_id": 0, "topic_label": "otp", "keywords": "otp", "review_count": 8, "unique_documents": 8, "candidate_sentences": 2, "summarization_status": "summarized"}]),
        "summaries": pd.DataFrame([{"topic_id": 0, "model": "TextRank + MMR", "summary": "Otp gagal.", "selected_sentence_count": 1, "summary_word_count": 2}]),
        "summary_sources": pd.DataFrame([{"topic_id": 0, "model": "TextRank + MMR", "rank": 1, "sentence_id": "s1", "sentence": "Otp gagal.", "source_review_ids": "[\"r1\"]", "source_review_count": 1, "source_occurrences": 1, "method_score": 0.5}]),
        "metrics_by_topic": {0: {"TextRank + MMR": {"keyword_coverage": 0.5}}},
        "topic_summary_status": {0: {"can_summarize": True, "status": "summarized"}},
        "similarity_threshold": 0.42,
        "uses_cosine_fallback": True,
    }
    cache_out = tmp_path / "outputs"
    save_analysis_cache(sample_analysis, cache_out, key)
    loaded = load_analysis_cache(cache_out, key)
    assert loaded is not None
    assert loaded["counts"]["total_input"] == 10
    assert 0 in loaded["metrics_by_topic"]
    assert loaded["topic_summary_status"][0]["can_summarize"] is True

    # Parameter change invalidates cache.
    other_key = build_demo_cache_key("abc123", model_dir, cfg, 0.50, 5, 0.72)
    assert load_analysis_cache(cache_out, other_key) is None

    if not ((ROOT / "outputs" / "bertopic_model").exists() and (ROOT / "outputs" / "demo_full_meta.json").exists()):
        pytest.skip("Cache demo penuh 50k belum tersedia.")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Analyze New Reviews")
    at.run()
    assert not at.exception

    at.button(key="btn_analyze_demo_csv").click()
    at.run()
    assert not at.exception
    metric_vals = [m.value for m in at.metric]
    assert metric_vals[0] == "50,148"
    assert metric_vals[1] == "50,067"

    at.sidebar.radio(key="nav_page").set_value("Overview")
    at.run()
    assert not at.exception
    nav_options = list(at.sidebar.radio(key="nav_page").options)
    assert "Perbandingan & Evaluasi Model" not in nav_options
    assert any("Arsitektur Terbaik Aktif" in str(sh.value) for sh in at.subheader)
    assert any("TextRank + MMR" in str(s.value) for s in at.success)
    assert any("paraphrase-multilingual-MiniLM-L12-v2" in str(s.value) for s in at.success)

    for page_name in nav_options:
        at.sidebar.radio(key="nav_page").set_value(page_name)
        at.run()
        assert not at.exception, page_name



