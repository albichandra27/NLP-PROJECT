# ==============================================================================
# Modul audit kualitas label manusia (fail-closed):
# Menyusun sampel seimbang per kelas, menghitung kesepakatan anotasi manual vs
# label bawaan CSV (overall & macro agreement), serta menggabungkan upload UI.
# ==============================================================================
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

# Struktur kolom wajib untuk worksheet/CSV audit label manual
AUDIT_COLUMNS = [
    "reviewId", "content", "score", "issue_category", "severity_level",
    "manual_issue_category", "manual_severity_level", "reviewed", "reviewer_notes"
]


def create_audit_sample(
    reviews: pd.DataFrame,
    path: Path,
    sample_size: int = 200,
    random_state: int = 42,
    min_per_issue_category: int = 20,
    min_per_severity: int = 10,
) -> pd.DataFrame:
    """Create a deliberately balanced audit sample.

    A proportional stratified sample of this highly imbalanced dataset can contain
    only one or two examples from rare categories. We therefore first ensure a
    minimum number from every issue category and severity class, then fill to the
    requested size from the remaining population.

    Existing work is preserved once any row has been manually reviewed. A blank
    sample from an older package version is regenerated to improve class coverage.
    """
    # Jaga progres review yang sudah pernah diisi agar tidak tertimpa saat pipeline dijalankan ulang
    if path.exists():
        existing = pd.read_csv(path, keep_default_na=False)
        reviewed = existing.get("reviewed", pd.Series(dtype=str)).astype(str).str.casefold().isin({"true", "1", "yes", "ya"})
        if reviewed.any():
            return existing

    source_cols = [c for c in ["reviewId", "content", "score", "issue_category", "severity_level"] if c in reviews]
    frame = reviews[source_cols].copy()
    if frame.empty:
        raise ValueError("Tidak ada review untuk sampel audit label.")

    rng = __import__("numpy").random.default_rng(int(random_state))
    selected: set[int] = set()

    def enforce_minimum(column: str, minimum: int) -> None:
        # Pastikan tiap kelas minoritas mendapat jatah sampel minimum terlebih dahulu
        if column not in frame:
            return
        for _, group in frame.groupby(column, dropna=False, sort=True):
            already = len(selected.intersection(set(group.index)))
            needed = max(0, min(int(minimum), len(group)) - already)
            if needed:
                available = group.loc[~group.index.isin(selected)]
                if not available.empty:
                    chosen = rng.choice(available.index.to_numpy(), size=min(needed, len(available)), replace=False)
                    selected.update(int(x) for x in chosen)

    enforce_minimum("issue_category", min_per_issue_category)
    enforce_minimum("severity_level", min_per_severity)

    # Lengkapi sisa kuota sample_size secara acak dari dokumen yang belum terpilih
    target = min(max(int(sample_size), len(selected)), len(frame))
    remaining = frame.loc[~frame.index.isin(selected)]
    needed = target - len(selected)
    if needed > 0 and not remaining.empty:
        chosen = rng.choice(remaining.index.to_numpy(), size=min(needed, len(remaining)), replace=False)
        selected.update(int(x) for x in chosen)

    sample = frame.loc[sorted(selected)].copy()
    sample = sample.sample(frac=1, random_state=int(random_state))
    sample["manual_issue_category"] = ""
    sample["manual_severity_level"] = ""
    sample["reviewed"] = False
    sample["reviewer_notes"] = ""
    sample = sample[AUDIT_COLUMNS]
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    return sample


def _class_agreement(frame: pd.DataFrame, reference_col: str, manual_col: str) -> dict:
    # Hitung ukuran sampel (n) dan tingkat kesepakatan per kelas label
    details = {}
    for label, group in frame.groupby(reference_col, dropna=False, sort=True):
        label_text = str(label)
        agreement = float((group[reference_col].astype(str).str.strip() == group[manual_col].astype(str).str.strip()).mean())
        details[label_text] = {"n": int(len(group)), "agreement": agreement}
    return details


def evaluate_label_audit(
    path: Path,
    min_agreement: float = 0.80,
    min_class_agreement: float = 0.70,
    min_class_support: int = 10,
) -> dict:
    # Mode fail-closed: default passed=False sampai semua baris diaudit & memenuhi ambang
    status = {
        "status": "not_audited",
        "passed": False,
        "sample_size": 0,
        "reviewed_count": 0,
        "agreement_issue_category": None,
        "agreement_severity_level": None,
        "macro_agreement_issue_category": None,
        "macro_agreement_severity_level": None,
        "per_class_issue_category": {},
        "per_class_severity_level": {},
        "minimum_agreement": float(min_agreement),
        "minimum_class_agreement": float(min_class_agreement),
        "minimum_class_support": int(min_class_support),
        "reason": "Sampel audit belum diisi oleh peninjau manusia."
    }
    if not path.exists():
        return status
    df = pd.read_csv(path, keep_default_na=False)
    status["sample_size"] = int(len(df))
    if df.empty or "reviewed" not in df.columns:
        status["reason"] = "File audit kosong atau kolom reviewed tidak ditemukan."
        return status
    reviewed = df["reviewed"].astype(str).str.casefold().isin({"true", "1", "yes", "ya"})
    status["reviewed_count"] = int(reviewed.sum())
    required = ["issue_category", "severity_level", "manual_issue_category", "manual_severity_level"]
    if any(c not in df.columns for c in required):
        status["reason"] = "Kolom label sistem atau label manual belum lengkap."
        return status
    # Seluruh baris audit harus bertanda reviewed=true dan label manualnya terisi penuh
    complete = (
        reviewed
        & df["manual_issue_category"].astype(str).str.strip().ne("")
        & df["manual_severity_level"].astype(str).str.strip().ne("")
    )
    if not bool(complete.all()):
        status["reason"] = "Belum semua sampel memiliki label manual dan status reviewed=true."
        return status

    checked = df.loc[complete].copy()
    checked["issue_category"] = checked["issue_category"].astype(str).str.strip()
    checked["manual_issue_category"] = checked["manual_issue_category"].astype(str).str.strip()
    checked["severity_level"] = checked["severity_level"].astype(str).str.strip()
    checked["manual_severity_level"] = checked["manual_severity_level"].astype(str).str.strip()

    # Hitung micro & macro agreement serta cek apakah ada kelas di bawah dukungan/akurasi minimum
    issue_agree = float((checked["issue_category"] == checked["manual_issue_category"]).mean())
    severity_agree = float((checked["severity_level"] == checked["manual_severity_level"]).mean())
    issue_details = _class_agreement(checked, "issue_category", "manual_issue_category")
    severity_details = _class_agreement(checked, "severity_level", "manual_severity_level")
    issue_macro = float(sum(x["agreement"] for x in issue_details.values()) / max(1, len(issue_details)))
    severity_macro = float(sum(x["agreement"] for x in severity_details.values()) / max(1, len(severity_details)))

    under_supported = [
        f"issue_category:{label}" for label, item in issue_details.items() if item["n"] < min_class_support
    ] + [
        f"severity_level:{label}" for label, item in severity_details.items() if item["n"] < min_class_support
    ]
    weak_classes = [
        f"issue_category:{label}" for label, item in issue_details.items() if item["agreement"] < min_class_agreement
    ] + [
        f"severity_level:{label}" for label, item in severity_details.items() if item["agreement"] < min_class_agreement
    ]

    passed = (
        issue_agree >= min_agreement
        and severity_agree >= min_agreement
        and issue_macro >= min_class_agreement
        and severity_macro >= min_class_agreement
        and not under_supported
        and not weak_classes
    )
    reasons = []
    if issue_agree < min_agreement:
        reasons.append("agreement issue_category di bawah ambang")
    if severity_agree < min_agreement:
        reasons.append("agreement severity_level di bawah ambang")
    if issue_macro < min_class_agreement or severity_macro < min_class_agreement:
        reasons.append("macro agreement per kelas di bawah ambang")
    if under_supported:
        reasons.append("kelas belum memiliki sampel minimum: " + ", ".join(under_supported))
    if weak_classes:
        reasons.append("kelas dengan agreement rendah: " + ", ".join(weak_classes))

    status.update({
        "agreement_issue_category": issue_agree,
        "agreement_severity_level": severity_agree,
        "macro_agreement_issue_category": issue_macro,
        "macro_agreement_severity_level": severity_macro,
        "per_class_issue_category": issue_details,
        "per_class_severity_level": severity_details,
        "passed": bool(passed),
        "status": "passed" if passed else "needs_revision",
        "reason": "Audit memenuhi ambang keseluruhan dan per kelas." if passed else "; ".join(reasons),
    })
    return status


def save_audit_status(path: Path, status: dict) -> None:
    # Simpan status audit label ke JSON agar terbaca oleh dashboard dan pipeline_audit
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_and_evaluate_uploaded_audit(uploaded_df: pd.DataFrame, output_dir: Path, cfg: dict) -> dict:
    """Merge uploaded manual label-audit decisions, evaluate thresholds, and persist statuses."""
    if uploaded_df is None or uploaded_df.empty:
        raise ValueError("File audit label kosong.")
    required_upload = {"reviewId", "manual_issue_category", "manual_severity_level", "reviewed"}
    missing = sorted(required_upload - set(uploaded_df.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file audit: {', '.join(missing)}")

    audit_path = output_dir / "label_audit_sample.csv"
    up = uploaded_df.copy()
    up["reviewId"] = up["reviewId"].astype(str).str.strip()
    up = up[up["reviewId"].ne("")].drop_duplicates("reviewId", keep="last").set_index("reviewId")
    if up.empty:
        raise ValueError("Tidak ada baris dengan reviewId valid pada file audit.")

    # Gabungkan hasil audit ke label_audit_sample.csv eksisting berdasarkan reviewId
    if audit_path.exists() and audit_path.stat().st_size > 0:
        base = pd.read_csv(audit_path, keep_default_na=False)
        base["reviewId"] = base["reviewId"].astype(str).str.strip()
        for col in ("manual_issue_category", "manual_severity_level", "reviewer_notes"):
            if col not in up.columns:
                continue
            if col not in base.columns:
                base[col] = ""
            mapping = {rid: ("" if pd.isna(val) else str(val).strip()) for rid, val in up[col].items()}
            mapped = base["reviewId"].map(mapping)
            matched = mapped.notna()
            base.loc[matched, col] = mapped.loc[matched].astype(str)
        rev_mapping = {
            rid: str(val).strip().casefold() in {"true", "1", "yes", "y", "ya"}
            for rid, val in up["reviewed"].items()
        }
        rev_mapped = base["reviewId"].map(rev_mapping)
        rev_matched = rev_mapped.notna()
        base.loc[rev_matched, "reviewed"] = rev_mapped.loc[rev_matched].astype(bool)
    else:
        missing_base = [col for col in AUDIT_COLUMNS if col not in uploaded_df.columns]
        if missing_base:
            raise FileNotFoundError(
                f"File outputs/label_audit_sample.csv belum ada dan file upload kekurangan kolom: {', '.join(missing_base)}"
            )
        base = uploaded_df[AUDIT_COLUMNS].copy()
        for col in ("reviewId", "manual_issue_category", "manual_severity_level", "reviewer_notes"):
            base[col] = base[col].fillna("").astype(str).str.strip()
        base["reviewed"] = base["reviewed"].astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y", "ya"})

    output_dir.mkdir(parents=True, exist_ok=True)
    base.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # Hitung ulang kelayakan label dan perbarui label_audit_status.json serta run_status.json
    audit_status = evaluate_label_audit(
        audit_path,
        min_agreement=float(cfg.get("label_audit_min_agreement", cfg.get("audit_min_agreement", 0.80))),
        min_class_agreement=float(cfg.get("label_audit_min_class_agreement", cfg.get("audit_min_class_agreement", 0.70))),
        min_class_support=int(cfg.get("label_audit_min_class_support", cfg.get("audit_min_class_support", 10))),
    )
    save_audit_status(output_dir / "label_audit_status.json", audit_status)

    gap_findings = None
    quality_path = output_dir / "data_quality_report.json"
    if quality_path.exists():
        from .pipeline_audit import build_pipeline_gap_report
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        gap_report = build_pipeline_gap_report(quality, output_dir, cfg)
        gap_findings = int(len(gap_report))

    run_status_path = output_dir / "run_status.json"
    if run_status_path.exists():
        run_status = json.loads(run_status_path.read_text(encoding="utf-8"))
        run_status["label_audit"] = audit_status
        if gap_findings is not None:
            run_status["pipeline_gap_findings"] = gap_findings
        run_status_path.write_text(json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8")

    return audit_status
