# ==============================================================================
# Modul pemuatan data ulasan (CSV/XLSX), standardisasi skema kolom,
# deduplikasi berbasis kunci teks dengan pencatatan provenance lengkap,
# pembuatan laporan kualitas korpus, serta penggabungan anotasi manual.
# ==============================================================================
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .preprocessing import normalize_text, document_key, is_generic_praise, corpus_profile

# Kolom teks minimal wajib; kolom lainnya bersifat opsional untuk audit/eksplorasi
REQUIRED_COLUMNS = {"content"}
OPTIONAL_COLUMNS = {
    "score", "at", "sentiment", "issue_category", "severity_level",
    "evidence_span", "confidence_score", "appVersion", "reviewCreatedVersion",
    "replyContent", "repliedAt", "thumbsUpCount", "manual_issue_category",
    "manual_topic", "manual_sentiment", "annotator_1", "annotator_2",
    "adjudicated_label", "reviewed", "annotation_notes",
}


def _read_table(path: Path) -> pd.DataFrame:
    # Baca file Excel atau CSV dengan fallback beberapa encoding umum Windows/UTF-8
    suffix = path.suffix.casefold()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix != ".csv":
        raise ValueError("Format dataset harus CSV, XLSX, atau XLS.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Dataset CSV tidak dapat dibaca: {last_error}")


def load_reviews(
    path: Path,
    text_column: str = "content",
    id_column: str | None = "reviewId",
    column_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load CSV/XLSX, standardize source columns, and preserve useful metadata.

    `text_column` is mandatory. `id_column` may be absent; stable row-based IDs
    are generated in that case. Original raw text is retained in `content`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    df = _read_table(path)
    raw_row_count = int(len(df))
    mapping = column_mapping or {}
    text_column = mapping.get("content", text_column)
    id_column = mapping.get("reviewId", id_column)

    if text_column not in df.columns:
        raise ValueError(
            f"Kolom teks wajib '{text_column}' tidak ditemukan. Kolom tersedia: {list(df.columns)}"
        )

    # Standardisasi kolom wajib content dan reviewId (buat ID sintetis jika kosong/absen)
    standardized = pd.DataFrame(index=df.index)
    standardized["content"] = df[text_column].map(lambda value: "" if pd.isna(value) else str(value))
    if id_column and id_column in df.columns:
        ids = df[id_column].fillna("").astype(str).str.strip()
        missing_id = ids.eq("") | ids.str.casefold().isin({"nan", "none", "null"})
        if missing_id.any():
            generated = pd.Series([f"generated-{i + 1:07d}" for i in range(len(df))], index=df.index)
            ids = ids.where(~missing_id, generated)
        standardized["reviewId"] = ids
    else:
        standardized["reviewId"] = [f"generated-{i + 1:07d}" for i in range(len(df))]

    # Map optional source columns to canonical names when the user uploads a file
    # with different headers. Unmapped optional columns are ignored by the NLP core.
    for canonical in OPTIONAL_COLUMNS:
        source = mapping.get(canonical, canonical)
        if source and source in df.columns:
            standardized[canonical] = df[source]

    # Saring baris kosong, buang duplikat reviewId, lalu bentuk kunci normalisasi teks
    valid_mask = standardized["reviewId"].astype(str).str.strip().ne("") & standardized["content"].str.strip().ne("")
    standardized = standardized.loc[valid_mask].copy()
    duplicate_ids = int(standardized["reviewId"].duplicated().sum())
    standardized = standardized.drop_duplicates("reviewId", keep="first").copy()
    standardized["normalized_text"] = standardized["content"].map(document_key)
    before_normalized_filter = len(standardized)
    standardized = standardized[standardized["normalized_text"].str.len().gt(0)].copy()

    # Simpan statistik audit pembersihan awal pada metadata DataFrame (.attrs)
    standardized.attrs["raw_csv_rows"] = raw_row_count
    standardized.attrs["raw_file_name"] = path.name
    standardized.attrs["file_type"] = path.suffix.casefold().lstrip(".")
    standardized.attrs["dropped_invalid_rows"] = int(raw_row_count - len(standardized))
    standardized.attrs["dropped_empty_after_normalization"] = int(before_normalized_filter - len(standardized))
    standardized.attrs["duplicate_review_ids_removed"] = duplicate_ids
    standardized.attrs["source_text_column"] = text_column
    standardized.attrs["source_id_column"] = id_column if id_column in df.columns else "generated"
    return standardized.reset_index(drop=True)


def make_unique_documents(reviews: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate canonical review text while retaining exact source provenance.

    Aggregations are vectorized so a 50k-row corpus with ~25k unique texts does
    not require a Python-level nested loop for every document.
    """
    if reviews.empty:
        return pd.DataFrame(columns=[
            "doc_id", "normalized_text", "content", "source_review_ids",
            "source_variants", "duplicate_count", "source_review_count", "is_generic_praise",
        ])

    # Agregasikan ulasan yang memiliki normalized_text sama agar 1 teks unik = 1 dokumen BERTopic
    grouped = reviews.groupby("normalized_text", sort=False, dropna=False)
    docs = grouped.agg(
        content=("content", "first"),
        duplicate_count=("reviewId", "size"),
        source_review_count=("reviewId", "nunique"),
        source_review_ids=("reviewId", lambda values: json.dumps(values.astype(str).drop_duplicates().tolist(), ensure_ascii=False)),
    )

    # Exact raw variants remain separate so source traceability points to the
    # precise original spelling selected by extractive summarization.
    variant_groups = reviews.groupby(["normalized_text", "content"], sort=False, dropna=False)["reviewId"].agg(list).reset_index()
    variant_groups["_variant"] = [
        {
            "content": str(content),
            "source_review_ids": [str(value) for value in ids],
            "occurrence_count": int(len(ids)),
        }
        for content, ids in zip(variant_groups["content"], variant_groups["reviewId"])
    ]
    variants = variant_groups.groupby("normalized_text", sort=False)["_variant"].agg(list)
    docs["source_variants"] = variants.map(lambda value: json.dumps(value, ensure_ascii=False))

    # Catat rentang tanggal kemunculan pertama & terakhir bila kolom 'at' tersedia
    if "at" in reviews:
        date_values = pd.to_datetime(reviews["at"], errors="coerce", format="mixed")
        date_frame = pd.DataFrame({"normalized_text": reviews["normalized_text"], "_date": date_values})
        date_groups = date_frame.groupby("normalized_text", sort=False)["_date"]
        docs["first_seen_at"] = date_groups.min().map(lambda value: value.isoformat() if pd.notna(value) else "")
        docs["last_seen_at"] = date_groups.max().map(lambda value: value.isoformat() if pd.notna(value) else "")

    # Hitung modus (label terbanyak) serta deteksi konflik label pada grup teks duplikat
    optional_cols = [
        "score", "sentiment", "issue_category", "severity_level",
        "manual_issue_category", "manual_topic", "manual_sentiment",
        "appVersion", "reviewCreatedVersion",
    ]
    for col in optional_cols:
        if col not in reviews:
            continue
        counts = reviews.groupby(["normalized_text", col], sort=False, dropna=False).size().rename("_count").reset_index()
        winner_idx = counts.groupby("normalized_text", sort=False)["_count"].idxmax()
        winners = counts.loc[winner_idx].set_index("normalized_text")[col]
        docs[f"{col}_mode"] = winners.map(lambda value: "unknown" if pd.isna(value) else str(value))
        conflicts = grouped[col].nunique(dropna=False)
        docs[f"{col}_conflict_count"] = conflicts.gt(1).astype(int)

    docs = docs.reset_index()
    # Buat doc_id deterministik (SHA-1 16 hex) dari normalized_text agar konsisten lintas run
    docs["doc_id"] = docs["normalized_text"].map(lambda value: hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16])
    docs["is_generic_praise"] = docs["normalized_text"].map(lambda value: bool(is_generic_praise(str(value))))
    return docs


def build_quality_report(reviews: pd.DataFrame, docs: pd.DataFrame) -> dict:
    # Bangun laporan kualitas data terstruktur (jumlah duplikat, pujian generik, konflik label, dan tanggal)
    report: dict[str, Any] = {
        "raw_csv_rows": int(reviews.attrs.get("raw_csv_rows", len(reviews))),
        "dropped_invalid_rows": int(reviews.attrs.get("dropped_invalid_rows", 0)),
        "dropped_empty_after_normalization": int(reviews.attrs.get("dropped_empty_after_normalization", 0)),
        "raw_review_count": int(len(reviews)),
        "unique_normalized_reviews": int(len(docs)),
        "duplicate_extra_rows": int(len(reviews) - len(docs)),
        "duplicate_extra_share": float((len(reviews) - len(docs)) / max(1, len(reviews))),
        "generic_praise_unique_docs": int(docs["is_generic_praise"].sum()),
        "generic_praise_review_count": int(docs.loc[docs["is_generic_praise"], "duplicate_count"].sum()),
        "informative_unique_docs": int((~docs["is_generic_praise"]).sum()),
        "informative_review_count": int(docs.loc[~docs["is_generic_praise"], "duplicate_count"].sum()),
        "review_columns": list(reviews.columns),
        "duplicate_review_ids_removed": int(reviews.attrs.get("duplicate_review_ids_removed", 0)),
        "source_text_column": str(reviews.attrs.get("source_text_column", "content")),
        "source_id_column": str(reviews.attrs.get("source_id_column", "reviewId")),
        "file_type": str(reviews.attrs.get("file_type", "unknown")),
        "text_profile": corpus_profile(reviews["content"].astype(str).tolist()),
    }

    # Hitung distribusi nilai dan jumlah konflik label pada ulasan yang berteks sama
    for col in ["sentiment", "issue_category", "severity_level", "manual_issue_category", "manual_sentiment", "score", "appVersion", "reviewCreatedVersion"]:
        if col in reviews:
            report[f"{col}_distribution"] = {
                str(k): int(v) for k, v in reviews[col].fillna("missing").value_counts().items()
            }
            label_counts = reviews.groupby("normalized_text")[col].nunique(dropna=False)
            report[f"{col}_conflicting_duplicate_groups"] = int((label_counts > 1).sum())

    # Catat dominasi kelas general_satisfaction dan status issue_category sebagai weak label awal
    if "issue_category" in reviews:
        issue_counts = report.get("issue_category_distribution", {})
        issue_total = sum(int(value) for value in issue_counts.values())
        general_count = int(issue_counts.get("general_satisfaction", 0))
        report["issue_category_general_satisfaction_share"] = float(general_count / max(1, issue_total))
        report["issue_category_label_note"] = "issue_category merupakan label awal/weak label sampai diperiksa manual."

    if "evidence_span" in reviews:
        spans = reviews["evidence_span"].fillna("").astype(str)
        contents = reviews["content"].fillna("").astype(str)
        nonempty = spans.str.strip().ne("")
        matches = [str(span).casefold() in str(content).casefold() for span, content in zip(spans[nonempty], contents[nonempty])]
        report["evidence_span_nonempty_count"] = int(nonempty.sum())
        report["evidence_span_literal_match_count"] = int(sum(matches))
        report["evidence_span_literal_match_rate"] = float(sum(matches) / max(1, len(matches)))
        report["evidence_span_note"] = "Pencocokan substring literal hanya pemeriksaan awal, bukan validasi semantik."

    if "at" in reviews:
        dates = pd.to_datetime(reviews["at"], errors="coerce", format="mixed")
        report["date_valid_count"] = int(dates.notna().sum())
        report["date_min"] = dates.min().isoformat() if dates.notna().any() else None
        report["date_max"] = dates.max().isoformat() if dates.notna().any() else None
    return report


def apply_manual_annotations(reviews: pd.DataFrame, annotation_path: Path | None) -> tuple[pd.DataFrame, dict]:
    """Merge reviewed/adjudicated human topic labels into source reviews.

    Rows marked reviewed=false are ignored. If two annotators disagree, an
    adjudicated_label is required before the row can become a gold label.
    """
    empty_info = {
        "loaded": False, "matched_documents": 0, "matched_review_rows": 0,
        "annotation_rows": 0, "annotator_pair_count": 0,
        "raw_annotator_agreement": None, "cohen_kappa": None,
        "unadjudicated_disagreements": 0,
    }
    if annotation_path is None or not str(annotation_path).strip():
        return reviews.copy(), empty_info

    path = Path(annotation_path)
    if not path.exists():
        return reviews.copy(), {**empty_info, "warning": f"File anotasi tidak ditemukan: {path}"}

    annotations = _read_table(path).copy()
    if annotations.empty:
        return reviews.copy(), {**empty_info, "loaded": True, "warning": "File anotasi kosong."}
    if "reviewed" not in annotations:
        return reviews.copy(), {
            **empty_info, "loaded": True,
            "annotation_rows": int(len(annotations)),
            "warning": "Kolom reviewed wajib tersedia. Hanya baris reviewed=true yang dapat menjadi label evaluasi.",
        }

    if "doc_id" not in annotations and "reviewId" not in annotations:
        raise ValueError("File anotasi harus memiliki doc_id atau reviewId agar dapat ditautkan ke dataset.")
    if not any(col in annotations for col in ["adjudicated_label", "manual_issue_category", "annotator_1", "annotator_2"]):
        raise ValueError("File anotasi harus memiliki adjudicated_label atau manual_issue_category.")

    def clean_label(column: str) -> pd.Series:
        if column not in annotations:
            return pd.Series([""] * len(annotations), index=annotations.index, dtype=str)
        return annotations[column].fillna("").astype(str).str.strip()

    adjudicated = clean_label("adjudicated_label")
    manual = clean_label("manual_issue_category")
    annotator_1 = clean_label("annotator_1")
    annotator_2 = clean_label("annotator_2")
    # Hanya baris dengan status reviewed=true yang dihitung dalam reliabilitas antar-anotator
    reviewed_mask = annotations["reviewed"].astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y", "ya"})
    pair_mask = reviewed_mask & annotator_1.ne("") & annotator_2.ne("")
    pair_count = int(pair_mask.sum())
    raw_agreement = float((annotator_1[pair_mask] == annotator_2[pair_mask]).mean()) if pair_count else None
    kappa = None
    if pair_count:
        try:
            from sklearn.metrics import cohen_kappa_score
            kappa_value = cohen_kappa_score(annotator_1[pair_mask], annotator_2[pair_mask])
            kappa = float(kappa_value) if pd.notna(kappa_value) else None
        except Exception:
            kappa = None

    # Prioritas label final: adjudicated_label -> manual_issue_category -> konsensus dua anotator
    consensus = annotator_1.where(pair_mask & annotator_1.eq(annotator_2), "")
    labels = adjudicated.where(adjudicated.ne(""), manual)
    labels = labels.where(labels.ne(""), consensus)
    disagreement = pair_mask & annotator_1.ne(annotator_2)
    unadjudicated = disagreement & adjudicated.eq("")

    # Tolak baris yang masih bertentangan antar-anotator jika belum diadjudikasi
    valid = reviewed_mask & labels.ne("") & ~labels.str.casefold().isin({"nan", "none", "unknown", "unreviewed"}) & ~unadjudicated

    accepted = annotations.loc[valid].copy()
    accepted["_manual_label"] = labels.loc[valid].to_numpy()
    base_info = {
        "loaded": True,
        "matched_documents": 0,
        "matched_review_rows": 0,
        "annotation_rows": int(len(accepted)),
        "annotator_pair_count": pair_count,
        "raw_annotator_agreement": raw_agreement,
        "cohen_kappa": kappa,
        "unadjudicated_disagreements": int(unadjudicated.sum()),
        "annotation_path": str(path.resolve()),
    }
    if accepted.empty:
        return reviews.copy(), {**base_info, "warning": "Belum ada label manual valid. Tandai reviewed=true dan adjudikasi perbedaan anotator."}

    result = reviews.copy()
    if "normalized_text" not in result:
        result["normalized_text"] = result["content"].map(document_key)
    result["doc_id"] = result["normalized_text"].map(lambda value: hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16])

    mapped = pd.Series([pd.NA] * len(result), index=result.index, dtype="object")
    if "doc_id" in accepted:
        ann = accepted.dropna(subset=["doc_id"]).copy()
        ann["doc_id"] = ann["doc_id"].astype(str).str.strip()
        ann = ann[ann["doc_id"].ne("")].drop_duplicates("doc_id", keep="last")
        if not ann.empty:
            label_map = ann.set_index("doc_id")["_manual_label"]
            mapped = result["doc_id"].map(label_map)
    if "reviewId" in accepted and "reviewId" in result:
        ann_by_id = accepted.dropna(subset=["reviewId"]).copy()
        ann_by_id["reviewId"] = ann_by_id["reviewId"].astype(str).str.strip()
        ann_by_id = ann_by_id[ann_by_id["reviewId"].ne("")].drop_duplicates("reviewId", keep="last")
        if not ann_by_id.empty:
            id_map = ann_by_id.set_index("reviewId")["_manual_label"]
            fallback = result["reviewId"].astype(str).map(id_map)
            mapped = mapped.where(mapped.notna(), fallback)

    if "manual_issue_category" in result:
        existing = result["manual_issue_category"].fillna("").astype(str).str.strip()
        mapped = mapped.where(mapped.notna() & mapped.astype(str).str.strip().ne(""), existing.replace("", pd.NA))
    result["manual_issue_category"] = mapped
    matched_mask = result["manual_issue_category"].notna() & result["manual_issue_category"].astype(str).str.strip().ne("")
    matched_review_rows = int(matched_mask.sum())
    matched_documents = int(result.loc[matched_mask, "normalized_text"].nunique())
    return result.drop(columns=["doc_id"], errors="ignore"), {
        **base_info, "matched_documents": matched_documents, "matched_review_rows": matched_review_rows,
    }

