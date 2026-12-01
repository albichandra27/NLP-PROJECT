# ==============================================================================
# Modul audit kesiapan & celah (gap analysis) seluruh tahapan pipeline NLP:
# memeriksa kualitas data, konflik label, reliabilitas anotator, segmentasi
# kalimat, benchmark embedding/summarizer, source traceability, & ROUGE/human eval.
# ==============================================================================
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .preprocessing import split_sentences


def _read_csv(path: Path) -> pd.DataFrame:
    # Baca CSV dengan aman (mengembalikan DataFrame kosong bila file belum ada/kosong)
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False, low_memory=False)


def _exact_source_evidence_rate(sources: pd.DataFrame, reviews: pd.DataFrame) -> float | None:
    # Verifikasi 100%: pastikan tiap kalimat ringkasan benar-benar muncul persis di setiap reviewId sumbernya
    if sources.empty or reviews.empty or "reviewId" not in reviews or "content" not in reviews:
        return None
    lookup = reviews.set_index(reviews["reviewId"].astype(str))["content"].astype(str).to_dict()
    verified = 0
    for row in sources.itertuples(index=False):
        try:
            ids = json.loads(getattr(row, "source_review_ids", "[]"))
        except Exception:
            ids = []
        sentence = str(getattr(row, "sentence", ""))
        if ids and sentence and all(sentence in lookup.get(str(review_id), "") for review_id in ids):
            verified += 1
    return float(verified / max(1, len(sources)))


def build_pipeline_gap_report(quality: dict, output_dir: Path, cfg: dict | None = None) -> pd.DataFrame:
    """Audit data and generated artifacts for gaps in the NLP/summarization pipeline."""
    # Jalankan 13+ pemeriksaan terstruktur dari hulu (data) sampai hilir (ROUGE & human eval)
    cfg = cfg or {}
    checks: list[dict] = []

    def add(stage: str, finding: str, status: str, impact: str, recommendation: str):
        checks.append({
            "stage": stage,
            "finding": finding,
            "status": status,
            "impact": impact,
            "recommendation": recommendation,
        })

    raw_rows = int(quality.get("raw_csv_rows", quality.get("raw_review_count", 0)))
    valid_rows = int(quality.get("raw_review_count", 0))
    invalid_rows = int(quality.get("dropped_invalid_rows", 0))
    add(
        "Dataset ingestion",
        f"{valid_rows:,} review valid dari {raw_rows:,} baris; {invalid_rows:,} baris tidak digunakan.",
        "warning" if raw_rows > 0 and invalid_rows / raw_rows > 0.05 else ("pass" if valid_rows > 0 else "warning"),
        "Baris kosong atau tidak valid dapat mengubah distribusi data dan hasil model.",
        "Periksa kolom teks, ID, missing values, dan aturan validasi sebelum menjalankan pipeline.",
    )

    duplicate_share = float(quality.get("duplicate_extra_share", 0.0))
    add(
        "Duplicate-aware processing",
        f"Duplikasi ternormalisasi sebesar {duplicate_share:.1%}.",
        "warning" if duplicate_share >= 0.15 else "pass",
        "Review berulang dapat mendominasi cluster dan ringkasan jika dihitung sebagai dokumen terpisah.",
        "Fit model pada dokumen unik, tetapi pertahankan frekuensi, variasi teks, dan seluruh ID sumber.",
    )

    general_share = quality.get("issue_category_general_satisfaction_share")
    if general_share is not None:
        add(
            "Weak-label distribution",
            f"{float(general_share):.1%} review berlabel general_satisfaction pada issue_category CSV.",
            "warning" if float(general_share) >= 0.70 else "pass",
            "Label yang sangat dominan dapat membuat Accuracy terlihat tinggi walaupun kelas keluhan minoritas tidak terdeteksi dengan baik.",
            "Gunakan Macro-F1 dan weak-label Accuracy hanya sebagai diagnosis. Siapkan label manual seimbang sebelum menyatakan akurasi tervalidasi.",
        )

    unique_docs_for_labels = _read_csv(output_dir / "unique_documents.csv")
    if "manual_issue_category_mode" in unique_docs_for_labels:
        manual_values = unique_docs_for_labels["manual_issue_category_mode"].astype(str).str.strip().str.casefold()
        manual_count = int((manual_values.ne("") & ~manual_values.isin({"nan", "none", "unknown", "missing"})).sum())
    else:
        manual_count = 0
    add(
        "Human annotation coverage",
        f"{manual_count:,} review memiliki manual_issue_category yang terisi.",
        "pass" if manual_count >= 50 else "pending",
        "Tanpa label manual yang cukup, Accuracy dan Macro-F1 tervalidasi belum dapat dihitung secara andal.",
        "Isi topic_annotation_template.csv secara seimbang, tandai reviewed=true, lalu jalankan ulang benchmark.",
    )

    annotation_status_path = output_dir / "manual_annotation_status.json"
    if annotation_status_path.exists():
        try:
            annotation_status = json.loads(annotation_status_path.read_text(encoding="utf-8"))
            kappa = annotation_status.get("cohen_kappa")
            disagreements = int(annotation_status.get("unadjudicated_disagreements", 0))
            if kappa is None:
                reliability_status = "pending" if int(annotation_status.get("matched_documents", 0)) else "pending"
                reliability_text = "Cohen's kappa belum dapat dihitung karena belum ada pasangan anotator yang lengkap."
            else:
                reliability_status = "pass" if float(kappa) >= 0.70 and disagreements == 0 else "warning"
                reliability_text = f"Cohen's kappa {float(kappa):.3f}; perbedaan belum diadjudikasi: {disagreements}."
            add(
                "Annotation reliability", reliability_text, reliability_status,
                "Label manual yang tidak konsisten dapat membuat accuracy dan Macro-F1 tidak stabil.",
                "Gunakan dua anotator pada sampel yang sama dan isi adjudicated_label untuk setiap perbedaan.",
            )
        except Exception:
            add("Annotation reliability", "Status reliabilitas anotasi tidak dapat dibaca.", "pending", "Kualitas ground truth belum diketahui.", "Periksa manual_annotation_status.json.")
    else:
        add("Annotation reliability", "Belum ada status reliabilitas anotasi manual.", "pending", "Kualitas ground truth belum diketahui.", "Unggah template anotasi yang telah diperiksa.")

    evidence_rate = quality.get("evidence_span_literal_match_rate")
    if evidence_rate is None:
        add("Label audit", "Kolom evidence_span tidak tersedia.", "pending", "Kualitas label dan evidence span tidak dapat diperiksa dari dataset.", "Jangan gunakan issue_category atau severity_level sebagai ground truth sebelum validasi manual.")
    else:
        add(
            "Label audit",
            f"Kecocokan substring literal evidence_span sebesar {float(evidence_rate):.1%}.",
            "warning" if float(evidence_rate) < 0.85 else "pass",
            "Label yang tidak didukung bukti dapat merusak evaluasi klasifikasi dan severity.",
            "Periksa sampel yang tidak cocok. Kecocokan substring bukan bukti validitas semantik.",
        )

    conflict_count = sum(int(quality.get(f"{col}_conflicting_duplicate_groups", 0)) for col in ["sentiment", "issue_category", "severity_level"])
    add(
        "Label audit",
        f"Ditemukan {conflict_count:,} konflik label pada kelompok teks duplikat.",
        "warning" if conflict_count else "pass",
        "Teks yang sama dapat memiliki label berbeda sehingga metrik klasifikasi menjadi tidak konsisten.",
        "Audit label secara manual dan simpan label hasil adjudikasi terpisah dari label awal.",
    )

    unique_path = output_dir / "unique_documents.csv"
    if unique_path.exists():
        try:
            docs = _read_csv(unique_path)
            text_col = "content" if "content" in docs else "normalized_text"
            sample = docs[text_col].astype(str).head(5000)
            boundary_pattern = re.compile(r"[.!?][A-Za-zÀ-ÖØ-öø-ÿ0-9]")
            no_space = sample[sample.map(lambda text: bool(boundary_pattern.search(text)))]
            unresolved = no_space[no_space.map(lambda text: len(split_sentences(text)) <= 1)]
            add(
                "Sentence segmentation",
                f"Dari {len(no_space):,} review sampel dengan tanda baca tanpa spasi, {len(unresolved):,} belum terpisah menjadi beberapa kalimat.",
                "warning" if len(unresolved) else "pass",
                "Kandidat kalimat yang salah dapat menghasilkan ringkasan terlalu panjang atau mencampur beberapa isu.",
                "Periksa contoh gagal dan pertahankan aturan khusus singkatan, tanggal, angka desimal, URL, serta tanda baca menempel.",
            )
        except Exception as exc:
            add("Sentence segmentation", f"Audit segmentasi tidak dapat dijalankan: {exc}", "pending", "Kualitas kandidat kalimat belum diverifikasi.", "Periksa unique_documents.csv dan jalankan ulang audit.")
    else:
        add("Sentence segmentation", "Artifact unique_documents.csv belum tersedia.", "pending", "Kualitas kandidat kalimat belum dapat diperiksa.", "Jalankan data ingestion dan preprocessing terlebih dahulu.")

    embedding_validation = _read_csv(output_dir / "embedding_model_comparison_validation.csv")
    embedding_test = _read_csv(output_dir / "embedding_model_comparison_test.csv")
    selection_path = output_dir / "embedding_model_selection.json"
    selection = {}
    if selection_path.exists():
        try:
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        except Exception:
            selection = {}
    if embedding_validation.empty:
        add("Embedding architecture", "Benchmark embedding belum tersedia.", "pending", "Model BERTopic mungkin masih menggunakan baseline tanpa perbandingan kandidat.", "Jalankan benchmark kandidat embedding dan pilih model berdasarkan validation split.")
    else:
        successful = int(embedding_validation.get("status", pd.Series(dtype=str)).astype(str).eq("completed").sum())
        candidate_count = int(selection.get("candidate_count", len(embedding_validation)))
        has_manual = bool(selection.get("manual_labels_available", False))
        status = "pass" if successful >= candidate_count and has_manual else ("warning" if successful < candidate_count else "pending")
        finding = f"{successful} dari {candidate_count} kandidat embedding berhasil diuji; model terpilih: {selection.get('selected_embedding_model') or 'belum ada'}."
        if not has_manual:
            finding += " Accuracy tervalidasi belum dapat dihitung karena label manual belum tersedia."
            if "weak_label_accuracy" in embedding_validation:
                weak_accuracy = pd.to_numeric(embedding_validation.get("weak_label_accuracy"), errors="coerce")
                if weak_accuracy.notna().any():
                    finding += f" Weak-label accuracy dari issue_category CSV tersedia (tertinggi {float(weak_accuracy.max()):.3f}), tetapi hanya eksploratif."
        add(
            "Embedding architecture",
            finding,
            status,
            "Tanpa benchmark yang berhasil dan label manual, klaim bahwa embedding tertentu paling akurat belum dapat dibuktikan.",
            "Periksa kandidat gagal, isi topic_annotation_template.csv dengan label manual, lalu jalankan ulang benchmark. Test tetap report-only.",
        )
    if not embedding_test.empty:
        add(
            "Embedding holdout test",
            f"Hasil holdout test tersedia untuk {int(embedding_test.get('status', pd.Series(dtype=str)).astype(str).eq('completed').sum())} kandidat.",
            "pass",
            "Test diperlukan untuk melaporkan generalisasi setelah model dipilih pada validation.",
            "Laporkan metrik test tanpa menggunakannya untuk mengganti pemenang validation.",
        )

    assignments = _read_csv(output_dir / "document_topic_assignments.csv")
    if assignments.empty:
        add("Topic modeling", "Document-topic assignments belum tersedia.", "pending", "Kesesuaian cluster dengan dokumen belum dapat diperiksa.", "Jalankan BERTopic setelah embedding benchmark selesai.")
    else:
        topic_ids = pd.to_numeric(assignments.get("topic_id", pd.Series(dtype=float)), errors="coerce")
        clusterable_ids = topic_ids[topic_ids.ne(-2)]  # -2 marks generic praise excluded before clustering.
        outlier_rate = float(clusterable_ids.eq(-1).mean()) if len(clusterable_ids) else 0.0
        topic_count = int(topic_ids[topic_ids >= 0].nunique())
        add(
            "Topic modeling",
            f"{topic_count:,} topik ditemukan; outlier rate {outlier_rate:.1%}. Outlier tetap dipertahankan sebagai -1.",
            "warning" if outlier_rate >= 0.50 or topic_count == 0 else "pass",
            "Outlier yang tinggi atau tidak adanya topik menunjukkan embedding, UMAP, HDBSCAN, atau preprocessing perlu ditinjau.",
            "Periksa sampel outlier, koherensi topik, min_topic_size, UMAP, dan kualitas embedding. Jangan paksa outlier masuk cluster.",
        )

    keyword_path = output_dir / "topic_keywords_ctfidf.csv"
    keywords = _read_csv(keyword_path)
    if keywords.empty or "keywords" not in keywords:
        add("Keyword extraction", "Artifact kata kunci c-TF-IDF belum tersedia.", "pending", "Topik tidak memiliki representasi kata kunci yang dapat diperiksa.", "Periksa BERTopic vectorizer dan jalankan ekstraksi c-TF-IDF.")
    else:
        empty_keywords = int(keywords["keywords"].astype(str).str.strip().eq("").sum())
        add(
            "Keyword extraction",
            f"{empty_keywords:,} dari {len(keywords):,} topik tidak memiliki kata kunci.",
            "warning" if empty_keywords else "pass",
            "Keyword kosong atau tidak representatif membuat interpretasi topik dan ringkasan sulit dipercaya.",
            "Tinjau tokenisasi, stopword domain, min_df, dan contoh dokumen setiap topik.",
        )

    sources = _read_csv(output_dir / "summary_sources.csv")
    reviews = _read_csv(output_dir / "reviews_assigned.csv")
    summaries = _read_csv(output_dir / "summaries.csv")
    if summaries.empty:
        add("Production summary completeness", "File summaries.csv belum tersedia.", "pending", "Hasil produksi belum dapat diperiksa.", "Jalankan metode summarization terpilih setelah topic modeling selesai.")
    else:
        failed_summaries = int(summaries.get("status", pd.Series(["completed"] * len(summaries))).astype(str).ne("completed").sum())
        empty_summaries = int(summaries.get("summary", pd.Series([""] * len(summaries))).astype(str).str.strip().eq("").sum())
        add(
            "Production summary completeness",
            f"{failed_summaries:,} ringkasan berstatus gagal; {empty_summaries:,} ringkasan kosong dari {len(summaries):,} topik.",
            "warning" if failed_summaries or empty_summaries else "pass",
            "Topik tanpa ringkasan berarti insight tidak tersampaikan pada dashboard.",
            "Periksa error per topik, ukuran kandidat, topic alignment threshold, dan sumber review.",
        )

    if sources.empty:
        add("Topic-summary alignment", "Belum ada hasil ringkasan untuk diaudit.", "pending", "Kesesuaian topik dan ringkasan belum dapat dinilai.", "Jalankan summarization setelah topic modeling dan keyword extraction.")
    else:
        if "topic_alignment_score" in sources:
            alignments = pd.to_numeric(sources["topic_alignment_score"], errors="coerce")
            mean_alignment = float(alignments.mean()) if alignments.notna().any() else float("nan")
            below = int((alignments < float(cfg.get("topic_alignment_min_similarity", 0.20))).sum())
            alignment_status = "pass" if pd.notna(mean_alignment) and below == 0 else "warning"
            add(
                "Sentence-topic alignment",
                f"Rata-rata alignment {mean_alignment:.3f}; {below:,} kalimat di bawah threshold.",
                alignment_status,
                "Kalimat dari isu lain dalam satu review dapat mencemari ringkasan topik.",
                "Periksa kalimat dengan alignment rendah dan kalibrasi threshold pada validation set.",
            )
        else:
            add("Sentence-topic alignment", "Skor topic alignment belum tersimpan.", "warning", "Kesesuaian kalimat ringkasan dengan topik belum terukur.", "Aktifkan sentence-level topic alignment dan simpan skor per kalimat.")

        traceable = sources.get("source_review_ids", pd.Series(dtype=str)).astype(str).str.strip().ne("")
        trace_rate = float(traceable.mean()) if len(traceable) else 0.0
        exact_rate = _exact_source_evidence_rate(sources, reviews)
        exact_text = "tidak dapat dihitung" if exact_rate is None else f"{exact_rate:.1%}"
        trace_status = "pass" if trace_rate >= 0.999 and exact_rate is not None and exact_rate >= 0.999 else "warning"
        add(
            "Source traceability",
            f"Kalimat dengan ID sumber: {trace_rate:.1%}; kecocokan teks persis dengan seluruh ID sumber: {exact_text}.",
            trace_status,
            "Ringkasan tanpa bukti yang cocok tidak dapat diverifikasi ke review asli.",
            "Pastikan setiap kalimat extractive disimpan bersama ID yang benar dan teksnya benar-benar muncul pada sumber tersebut.",
        )

        models = sorted(sources.get("model", pd.Series(dtype=str)).astype(str).unique().tolist())
        add(
            "Production summarizer",
            f"Metode yang dipakai pada ringkasan produksi: {', '.join(models) if models else 'tidak diketahui'}.",
            "pass" if len(models) == 1 else "warning",
            "Sistem produksi harus memakai satu metode pemenang agar hasil konsisten dan dapat direproduksi.",
            "Pilih satu metode berdasarkan validation benchmark dan simpan konfigurasi model terpilih.",
        )

    production_metrics = _read_csv(output_dir / "production_summary_metrics.csv")
    if not production_metrics.empty:
        avg_keyword_coverage = pd.to_numeric(production_metrics.get("keyword_coverage", pd.Series(dtype=float)), errors="coerce").mean()
        avg_redundancy = pd.to_numeric(production_metrics.get("redundancy", pd.Series(dtype=float)), errors="coerce").mean()
        quality_status = (
            "pending" if pd.isna(avg_keyword_coverage) or pd.isna(avg_redundancy)
            else ("warning" if avg_keyword_coverage < 0.20 or avg_redundancy > 0.60 else "pass")
        )
        add(
            "Summarization quality diagnostics",
            f"Rata-rata keyword coverage {avg_keyword_coverage:.3f}; semantic redundancy {avg_redundancy:.3f}.",
            quality_status,
            "Coverage rendah dapat menandakan ringkasan tidak menangkap keyword utama; redundancy tinggi menandakan pengulangan.",
            "Periksa contoh ringkasan dan kalibrasi word budget, topic alignment, serta MMR lambda pada validation set.",
        )

    label_audit_path = output_dir / "label_audit_status.json"
    if label_audit_path.exists():
        try:
            label_audit = json.loads(label_audit_path.read_text(encoding="utf-8"))
            audit_passed = bool(label_audit.get("passed", False))
            add(
                "Severity filter gate",
                f"Audit label status: {label_audit.get('status', 'unknown')}.",
                "pass" if audit_passed else "pending",
                "Severity yang belum tervalidasi dapat menampilkan prioritas masalah secara keliru.",
                "Aktifkan filter severity sebagai keputusan produksi hanya setelah label audit memenuhi ambang yang ditetapkan.",
            )
        except Exception:
            add("Severity filter gate", "Status audit label tidak dapat dibaca.", "pending", "Keandalan label severity belum diketahui.", "Periksa label_audit_status.json.")
    else:
        add("Severity filter gate", "Status audit label belum tersedia.", "pending", "Keandalan label severity belum diketahui.", "Jalankan audit label sebelum mengaktifkan filter severity.")

    required_outputs = [
        "data_quality_report.json", "unique_documents.csv", "manual_annotation_status.json", "embedding_model_comparison_validation.csv",
        "embedding_model_comparison_test.csv", "evaluation_document_topic_assignments.csv",
        "document_topic_assignments.csv", "topics.csv", "topic_keywords_ctfidf.csv",
        "validation_model_comparison.csv", "test_model_comparison.csv", "summary_sources.csv", "summaries.csv",
    ]
    missing_outputs = [name for name in required_outputs if not (output_dir / name).exists()]
    add(
        "Pipeline stage completeness",
        f"{len(required_outputs) - len(missing_outputs)} dari {len(required_outputs)} artifact utama tersedia." + (f" Belum tersedia: {', '.join(missing_outputs)}." if missing_outputs else ""),
        "pass" if not missing_outputs else "pending",
        "Tahapan yang tidak menghasilkan artifact membuat proses tidak dapat direproduksi dan diaudit.",
        "Periksa log pipeline dan pastikan setiap tahap menyimpan artifact yang dibutuhkan.",
    )

    summary_validation = _read_csv(output_dir / "validation_model_comparison.csv")
    expected_summarizers = 4
    if summary_validation.empty:
        add("Summarization benchmark", "Benchmark summarizer validation belum tersedia.", "pending", "Belum ada dasar untuk memilih metode ringkasan terbaik.", "Bandingkan TF-IDF, TextRank, TextRank + MMR, dan Semantic TextRank + MMR pada dokumen validation yang sama.")
    else:
        tested = int(summary_validation["model"].nunique()) if "model" in summary_validation else 0
        add(
            "Summarization benchmark",
            f"{tested} dari {expected_summarizers} metode summarization tersedia pada validation benchmark.",
            "pass" if tested == expected_summarizers else "warning",
            "Perbandingan yang tidak mencakup semua kandidat dapat menghasilkan pemilihan metode yang kurang kuat.",
            "Pastikan seluruh metode memakai dokumen, anggaran kata, dan kandidat kalimat yang sama.",
        )

    reference_path = output_dir / "reference_summaries_template.csv"
    refs_filled = 0
    if reference_path.exists():
        try:
            refs = _read_csv(reference_path)
            refs_filled = int(refs.get("reference_summary", pd.Series(dtype=str)).astype(str).str.strip().ne("").sum())
        except Exception:
            refs_filled = 0
    add(
        "Summarization evaluation",
        f"Ringkasan acuan manusia terisi: {refs_filled}.",
        "pass" if refs_filled else "pending",
        "ROUGE dan BERTScore belum dapat digunakan secara valid tanpa reference summary manusia.",
        "Isi reference_summaries_template.csv secara independen dari keluaran model pada sampel test yang sama.",
    )

    # Simpan hasil audit gap ke CSV & JSON agar dapat ditampilkan di halaman Pipeline Audit UI
    result = pd.DataFrame(checks)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "pipeline_gap_report.csv", index=False, encoding="utf-8-sig")
    (output_dir / "pipeline_gap_report.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def append_pipeline_gap_note(output_dir: Path, stage: str, finding: str, impact: str, recommendation: str) -> Path:
    # Catat temuan/tindakan tindak lanjut tim ke log pipeline_gap_notes.csv secara append-only
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "pipeline_gap_notes.csv"
    row = pd.DataFrame([{
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": str(stage).strip(),
        "finding": str(finding).strip(),
        "impact": str(impact).strip(),
        "recommendation": str(recommendation).strip(),
    }])
    if path.exists() and path.stat().st_size:
        existing = pd.read_csv(path, keep_default_na=False)
        row = pd.concat([existing, row], ignore_index=True)
    row.to_csv(path, index=False, encoding="utf-8-sig")
    return path
