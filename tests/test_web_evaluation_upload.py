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


def test_demo_100_csv_upload_and_cached_compare_flow():
    import pytest
    from streamlit.testing.v1 import AppTest
    from kredivo_project.inference import validate_and_prepare_uploaded_csv

    demo_csv = ROOT / "data" / "kredivo_reviews_demo_100.csv"
    assert demo_csv.exists()
    prepared, meta = validate_and_prepare_uploaded_csv(demo_csv)
    assert len(prepared) == 100
    assert meta["total_csv_rows"] == 100

    if not (ROOT / "outputs" / "bertopic_model").exists():
        pytest.skip("Artifact outputs/bertopic_model belum tersedia.")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Analyze New Reviews")
    at.run()
    assert not at.exception

    at.button(key="btn_analyze_demo_csv").click()
    at.run()
    assert not at.exception
    # Metric[0] is Total Input = '100', Metric[4] is Topik Terdeteksi (> 0).
    metric_vals = [m.value for m in at.metric]
    assert metric_vals[0] == "100"
    assert int(str(metric_vals[4]).replace(",", "")) >= 2

    at.sidebar.radio(key="nav_page").set_value("Perbandingan & Evaluasi Model")
    at.run()
    assert not at.exception
    # Clearing chosen_models must still keep Section 4 (ROUGE) accessible.
    at.multiselect(key="cmp_models").set_value([])
    at.run()
    assert not at.exception
    assert any("Evaluasi Ilmiah Eksperimen" in str(sh.value) for sh in at.subheader)


