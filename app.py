# ==============================================================================
# Aplikasi Web Streamlit Kredivo Topic Summarizer (6 Halaman Utama):
# Overview, Dataset Manager, Topic Explorer, Analyze New Reviews,
# Review Explorer & Data Audit, serta Pipeline Audit & Gap Analysis.
# ==============================================================================
from __future__ import annotations

import hashlib
import inspect
import json
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

import kredivo_project  # noqa: F401 - ensures NUMBA_CACHE_DIR is configured early
from kredivo_project.config import DATA_DIR, OUTPUT_DIR, ROOT as PROJECT_ROOT, load_config, resolve_path, save_config
from kredivo_project.explorer import (
    filter_reviews,
    get_available_filter_options,
    get_evaluation_status_summary,
    parse_keyword_scores,
)
from kredivo_project.inference import (
    analyze_new_reviews,
    build_demo_cache_key,
    load_analysis_cache,
    load_inference_bundle,
    parse_manual_reviews,
    save_analysis_cache,
    validate_and_prepare_uploaded_csv,
    read_uploaded_table,
)
from kredivo_project.pipeline import run_pipeline
from kredivo_project.summarization import clean_display_sentence
from kredivo_project.preprocessing import document_key, is_generic_praise
from kredivo_project.topic_labeling import classify_topic_kind
from kredivo_project.pipeline_audit import append_pipeline_gap_note
from kredivo_project.exporting import build_xlsx_bytes
from kredivo_project.audit import merge_and_evaluate_uploaded_audit

# Konfigurasi dasar halaman Streamlit beserta gaya CSS kartu & tombol
st.set_page_config(
    page_title="Kredivo Topic Summarizer",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _supports_str_width(fn) -> bool:
    # Deteksi dukungan parameter width='stretch' lintas versi Streamlit lama vs baru
    param = inspect.signature(fn).parameters.get("width")
    return param is not None and isinstance(param.default, str)


_W_DATAFRAME = {"width": "stretch"} if _supports_str_width(st.dataframe) else {"use_container_width": True}
_W_PLOTLY = {"width": "stretch"} if _supports_str_width(st.plotly_chart) else {"use_container_width": True}
_W_BUTTON = {"width": "stretch"} if _supports_str_width(st.button) else {"use_container_width": True}
_W_DOWNLOAD = {"width": "stretch"} if _supports_str_width(st.download_button) else {"use_container_width": True}
_W_SUBMIT = {"width": "stretch"} if _supports_str_width(st.form_submit_button) else {"use_container_width": True}

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
    [data-testid="stMetric"] { border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; background: #fff; }
    [data-testid="stSidebar"] { border-right: 1px solid #e2e8f0; }
    h1, h2, h3 { letter-spacing: -0.025em; }
    [data-testid="stMetricValue"] { font-size: 1.7rem; color: #164e63; }
    .hero {background: linear-gradient(120deg,#0f2742,#116779);color:#fff;padding:24px 28px;border-radius:16px;margin-bottom:18px;}
    .hero h1 {color:#fff;margin:0;font-size:2rem;} .hero p {color:#e1f3f5;margin:8px 0 0;}

    .method-pill {
        display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
        background-color: #eef2ff; color: #1e3a8a; font-size: 0.82rem; font-weight: 600;
        margin-right: 0.4rem; margin-bottom: 0.3rem; border: 1px solid #c7d2fe;
    }
    .summary-card {
        padding: 0.9rem 1rem; border-radius: 0.6rem; border: 1px solid #e2e8f0;
        background-color: #f8fafc; color: #172e42; border-left: 4px solid #168a91; margin-bottom: 0.75rem; line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Utilitas Cache Pemuatan Artefak (CSV/JSON/BERTopic) & Pembantu Tampilan Umum
# ------------------------------------------------------------------------------
def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, keep_default_na=False, low_memory=False)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime: float) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_csv(name: str) -> pd.DataFrame:
    path = OUTPUT_DIR / name
    return _load_csv_cached(str(path), _file_mtime(path))


def read_json(name: str, fallback=None):
    path = OUTPUT_DIR / name
    data = _load_json_cached(str(path), _file_mtime(path))
    if not data and fallback is not None:
        return fallback
    return data


@st.cache_resource(show_spinner="Memuat model SentenceTransformer & BERTopic...")
def get_cached_inference_bundle(model_dir_str: str, embedding_model: str, device: str) -> dict:
    cfg = load_config()
    cfg["embedding_model"] = embedding_model
    cfg["device"] = device
    return load_inference_bundle(Path(model_dir_str), cfg)


def _render_source_evidence_list(
    sentences_df: pd.DataFrame,
    reviews_lookup_df: pd.DataFrame,
    severity_filter: str = "Semua severity",
    key_prefix: str = "ev",
) -> None:
    # Tampilkan setiap kalimat ringkasan terpilih lengkap dengan tautan reviewId sumber aslinya
    for row in sentences_df.itertuples(index=False):
        shown_sentence = getattr(row, "display_sentence", "") or clean_display_sentence(str(row.sentence)) or str(row.sentence)
        st.markdown(f"**{int(row.rank)}.** {shown_sentence}")
        try:
            ids = [str(x) for x in json.loads(row.source_review_ids)]
        except Exception:
            ids = []
        evidence = (
            reviews_lookup_df[reviews_lookup_df["reviewId"].astype(str).isin(ids)].copy()
            if ids and not reviews_lookup_df.empty
            else pd.DataFrame()
        )
        if severity_filter != "Semua severity" and not evidence.empty and "severity_level" in evidence:
            evidence = evidence[evidence["severity_level"].astype(str) == severity_filter]

        score_val = getattr(row, "method_score", None)
        score_text = f" · skor algoritma: `{float(score_val):.4f}`" if score_val is not None else ""
        st.caption(
            f"{int(row.source_review_count)} reviewId sumber · {len(evidence)} bukti tampil · "
            f"kemunculan identik: {int(row.source_occurrences)}{score_text}"
        )
        if not evidence.empty:
            with st.expander(f"Telusuri review sumber ({len(evidence)} bukti) — Kalimat #{int(row.rank)}", expanded=False):
                for ev in evidence.head(30).itertuples(index=False):
                    score_info = f" · rating CSV: {ev.score}" if hasattr(ev, "score") and str(ev.score) != "" else ""
                    st.markdown(f"**reviewId:** `{ev.reviewId}`{score_info}")
                    st.write(ev.content)
                    st.divider()
        elif ids:
            st.caption("Tidak ada bukti yang cocok dengan filter severity yang dipilih.")


def _ensure_topic_kind_series(df: pd.DataFrame) -> pd.Series:
    """Resolve `topic_kind` ('substantive' / 'praise_reaction' / 'outlier') cleanly."""
    if df.empty:
        return pd.Series(dtype=str)
    if "topic_kind" in df.columns:
        raw = df["topic_kind"].astype(str).str.strip()
        if raw.isin({"substantive", "praise_reaction", "outlier"}).any():
            return raw.where(raw.isin({"substantive", "praise_reaction", "outlier"}), "substantive")
    kw_col = "keywords" if "keywords" in df.columns else ("topic_keywords" if "topic_keywords" in df.columns else None)
    return pd.Series(
        [
            classify_topic_kind(str(getattr(r, kw_col, "") if kw_col else ""), int(r.topic_id))
            for r in df.itertuples(index=False)
        ],
        index=df.index,
    )


def _filter_topics_for_focus(df: pd.DataFrame, focus_substantive: bool, keep_outlier: bool = False) -> pd.DataFrame:
    """Optionally hide pure praise/reaction clusters while keeping substantive topics."""
    if df.empty or not focus_substantive:
        return df
    kinds = _ensure_topic_kind_series(df)
    tids = pd.to_numeric(df["topic_id"], errors="coerce").fillna(-1).astype(int)
    mask = (kinds == "substantive") & (tids >= 0)
    if keep_outlier:
        mask = mask | (tids == -1)
    filtered = df[mask].copy()
    return filtered if not filtered.empty else df


_TOPIC_SORT_MODES = [
    "Review Terbanyak (Nomor #1, #2, ...)",
    "ID Topik BERTopic (Berurutan 0, 1, 2, ...)",
]


def _sort_and_rank_topics(
    df: pd.DataFrame,
    sort_mode: str = _TOPIC_SORT_MODES[0],
    count_col: str = "total_source_reviews",
    prioritize_substantive: bool = False,
) -> pd.DataFrame:
    """Sort topic rows consistently and attach sequential `display_no` (1..N) for positive topics."""
    if df is None or df.empty:
        return df
    out = df.copy()
    tids = pd.to_numeric(out["topic_id"], errors="coerce").fillna(-1).astype(int)
    out["_sort_tid"] = tids
    out["_sort_neg"] = (tids < 0).astype(int)
    counts = (
        pd.to_numeric(out[count_col], errors="coerce").fillna(0)
        if count_col in out.columns
        else pd.Series(0, index=out.index)
    )
    out["_sort_count"] = counts

    by_id = str(sort_mode).startswith("ID Topik")
    if prioritize_substantive:
        out["_sort_sub"] = (_ensure_topic_kind_series(out) != "substantive").astype(int)
        sort_cols = ["_sort_neg", "_sort_sub", "_sort_tid"] if by_id else ["_sort_neg", "_sort_sub", "_sort_count", "_sort_tid"]
        ascending = [True, True, True] if by_id else [True, True, False, True]
    else:
        sort_cols = ["_sort_neg", "_sort_tid"] if by_id else ["_sort_neg", "_sort_count", "_sort_tid"]
        ascending = [True, True] if by_id else [True, False, True]

    out = out.sort_values(sort_cols, ascending=ascending, kind="mergesort").reset_index(drop=True)
    ranks: list[int | None] = []
    pos_idx = 0
    for tid in out["_sort_tid"].tolist():
        if int(tid) >= 0:
            pos_idx += 1
            ranks.append(pos_idx)
        else:
            ranks.append(None)
    out["display_no"] = ranks
    return out.drop(columns=[c for c in ("_sort_tid", "_sort_neg", "_sort_count", "_sort_sub") if c in out.columns])


def _format_topic_choice(row, count_col: str = "total_source_reviews", unit_label: str = "review") -> str:
    tid = int(row.topic_id)
    cnt = int(getattr(row, count_col, 0))
    if tid == -1:
        return f"⚠️ Outlier (ID -1) — {row.topic_label} ({cnt:,} {unit_label})"
    if tid == -2:
        return f"Pujian Generik (ID -2) — {row.topic_label} ({cnt:,} {unit_label})"
    rank_val = getattr(row, "display_no", None)
    rank_prefix = f"#{int(rank_val)} — " if rank_val is not None and not pd.isna(rank_val) else ""
    return f"{rank_prefix}{row.topic_label} (ID {tid} · {cnt:,} {unit_label})"


def _render_winner_highlight(status: dict, cfg: dict) -> str:
    """Highlight the single production embedding & summarizer backed by external benchmark evidence."""
    model_sel = read_json("model_selection.json")
    emb_sel = read_json("embedding_model_selection.json")
    winner = str(
        model_sel.get("selected_model")
        or status.get("selected_model")
        or cfg.get("selected_summary_model")
        or cfg.get("selected_model")
        or "TextRank + MMR"
    )
    embedding_winner = str(
        emb_sel.get("selected_embedding_model")
        or status.get("embedding_model")
        or cfg.get("embedding_model")
        or ""
    )

    emb_val = read_csv("embedding_model_comparison_validation.csv")
    sum_val = read_csv("validation_model_comparison.csv")
    sum_test = read_csv("test_model_comparison.csv")
    eval_summary = get_evaluation_status_summary(OUTPUT_DIR)

    st.subheader("Arsitektur Terbaik Aktif (Hasil Evaluasi Luar Sistem)")
    col_emb, col_sum = st.columns(2)

    with col_emb:
        st.success(f"**Embedding BERTopic Terpilih:** `{embedding_winner}`")
        emb_bullets = []
        if not emb_val.empty and "embedding_model" in emb_val.columns:
            row_df = emb_val[emb_val["embedding_model"].astype(str) == embedding_winner]
            if not row_df.empty:
                er = row_df.iloc[0]
                emb_bullets.append(
                    f"- **Skor Seleksi Validation (#1 dari {len(emb_val)} kandidat):** `{float(er.get('quality_score', 0)):.4f}`"
                )
                emb_bullets.append(
                    f"- **Koherensi $C_V$ & Diversity:** `C_V {float(er.get('c_v', 0)):.3f}` · `Diversity {float(er.get('topic_diversity', 0)):.3f}` · `Waktu {float(er.get('processing_seconds', 0)):.1f}s`"
                )
        emb_status_label = str(emb_sel.get("status") or status.get("embedding_selection_status") or "selected_from_config")
        if emb_status_label == "provisional_selection_without_manual_labels":
            emb_bullets.append("- **Catatan Ilmiah:** Berstatus `provisional` (menunggu label topik anotasi manusia).")
        if emb_bullets:
            st.markdown("\n".join(emb_bullets))

    with col_sum:
        st.success(f"**Extractive Summarizer Terpilih:** `{winner}`")
        sum_bullets = []
        if eval_summary.get("rouge_available") and not eval_summary["comparison_df"].empty:
            cdf = eval_summary["comparison_df"]
            crow = cdf[cdf["model"].astype(str) == winner]
            if not crow.empty:
                cr = crow.iloc[0]
                n_topics = int(pd.to_numeric(cr.get("evaluated_topics", 0), errors="coerce") or 0)
                sum_bullets.append(
                    f"- **Bukti Gold-Reference ({n_topics} topik uji):** `ROUGE-1 {float(cr.get('ROUGE_1', 0)):.4f}` · `ROUGE-2 {float(cr.get('ROUGE_2', 0)):.4f}` · `ROUGE-L {float(cr.get('ROUGE_L', 0)):.4f}` · `BERTScore F1 {float(cr.get('bertscore_f1', 0)):.4f}`"
                )
                sum_bullets.append(
                    f"- **Kualitas & Ketertelusuran:** `Keyword Cov {float(cr.get('keyword_coverage', 0)):.3f}` · `Source Traceability {float(cr.get('source_traceability_rate', 0)):.0%}`"
                )
        if not sum_val.empty and "model" in sum_val.columns:
            vrow = sum_val[sum_val["model"].astype(str) == winner]
            trow = sum_test[sum_test["model"].astype(str) == winner] if not sum_test.empty else pd.DataFrame()
            if not vrow.empty:
                val_score = float(vrow.iloc[0].get("quality_score", 0))
                if not trow.empty:
                    test_score = float(trow.iloc[0].get("quality_score", 0))
                    sum_bullets.append(f"- **Skor Proxy Validation / Holdout Test (#1 dari {len(sum_val)} metode):** `{val_score:.4f}` / `{test_score:.4f}`")
                else:
                    sum_bullets.append(f"- **Skor Proxy Validation (#1):** `{val_score:.4f}`")
        if sum_bullets:
            st.markdown("\n".join(sum_bullets))

    st.caption(
        "Komparasi multi-model dilakukan terpisah di luar aplikasi utama (`scripts/run_benchmarks.py`); "
        "sistem produksi langsung mengeksekusi arsitektur pemenang tanpa proses perbandingan ulang maupun fallback baseline."
    )
    return winner


# ------------------------------------------------------------------------------
# Halaman 1: Overview & Highlight Model Terbaik Aktif
# ------------------------------------------------------------------------------
def render_overview(
    status: dict,
    quality: dict,
    topics: pd.DataFrame,
    summaries: pd.DataFrame,
    cfg: dict,
) -> None:
    st.header("Overview")
    winner = _render_winner_highlight(status, cfg)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Review Valid", f"{quality.get('raw_review_count', 0):,}")
    m2.metric("Dokumen Unik", f"{quality.get('unique_normalized_reviews', 0):,}")
    m3.metric("Topik BERTopic", f"{status.get('topics_created', 0):,}")
    m4.metric("Outlier (-1)", f"{status.get('outlier_documents', 0):,}")
    m5.metric("Pujian Generik (-2)", f"{quality.get('generic_praise_review_count', 0):,}")

    s1, s2, s3 = st.columns(3)
    s1.metric("Train Split (Fit & Proyeksi)", f"{status.get('train_documents', 0):,}")
    s2.metric("Validation Split (Audit Topik)", f"{status.get('validation_documents', 0):,}")
    s3.metric("Test Split (Evaluasi)", f"{status.get('test_documents', 0):,}")

    st.subheader("Distribusi Topik Dominan (Dataset Utama)")
    regular_topics = topics[topics["topic_id"].astype(int) >= 0].copy()
    focus_overview = False
    sort_overview = _TOPIC_SORT_MODES[0]
    if not regular_topics.empty:
        kinds_series = _ensure_topic_kind_series(regular_topics)
        praise_count = int((kinds_series == "praise_reaction").sum())
        col_ov_focus, col_ov_sort = st.columns([1.45, 1.0])
        if praise_count > 0:
            focus_overview = col_ov_focus.checkbox(
                "Fokus Topik Isu & Fitur (sembunyikan klaster apresiasi/pujian umum)",
                value=True,
                key="overview_focus_substantive_topics",
                help="Menyembunyikan klaster reaksi pujian seperti 'bagus', 'mantap', 'jos', atau 'terima kasih' agar grafik dan ringkasan fokus ke topik produk serta keluhan.",
            )
            if focus_overview:
                regular_topics = _filter_topics_for_focus(regular_topics, focus_substantive=True)
                col_ov_focus.caption(
                    f"Menampilkan **{len(regular_topics):,} topik isu & fitur utama** ({praise_count:,} klaster apresiasi umum disembunyikan)."
                )
        sort_overview = col_ov_sort.selectbox(
            "Urutkan topik",
            _TOPIC_SORT_MODES,
            key="overview_topic_sort",
        )
        regular_topics = _sort_and_rank_topics(regular_topics, sort_overview, count_col="total_source_reviews")
        display_topics = regular_topics.head(15).copy()
        display_topics["topic_name_short"] = display_topics.apply(
            lambda r: f"#{int(r['display_no'])} {str(r['topic_label'])[:48]} (ID {int(r['topic_id'])})", axis=1
        )
        chart_ordered = display_topics.iloc[::-1].copy()
        chart_title = (
            "Top 15 Topik Terbesar (Urut #1–#15)"
            if not sort_overview.startswith("ID Topik")
            else "15 Topik Pertama (Urut ID Topik)"
        )
        fig = px.bar(
            chart_ordered,
            x="total_source_reviews",
            y="topic_name_short",
            orientation="h",
            text="total_source_reviews",
            title=chart_title,
        )
        fig.update_yaxes(categoryorder="array", categoryarray=chart_ordered["topic_name_short"].tolist())
        fig.update_layout(yaxis_title="Topik BERTopic", xaxis_title="Jumlah ulasan sumber", height=520)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, **_W_PLOTLY)

    outlier_row = topics[topics["topic_id"].astype(int) == -1]
    if not outlier_row.empty:
        out_reviews = int(outlier_row.iloc[0]["total_source_reviews"])
        out_docs = int(outlier_row.iloc[0]["unique_documents"])
        st.info(
            f"**Catatan Outlier BERTopic (`topic_id = -1`):** Terdapat **{out_docs:,} dokumen unik** "
            f"(mewakili **{out_reviews:,} ulasan**) yang tidak dipaksakan masuk ke cluster topik tertentu. "
            "Outlier tetap dilacak secara eksplisit dan tidak dimasukkan ke dalam ringkasan per topik."
        )

    st.subheader("Pratinjau Ringkasan Model Terpilih")
    st.caption(
        "Setiap kalimat ringkasan diambil langsung dari ulasan asli (extractive summarization) dan terhubung ke `reviewId` sumber."
    )
    if not summaries.empty and not topics.empty:
        summary_preview = summaries.drop(
            columns=["topic_label", "topic_kind", "total_source_reviews"], errors="ignore"
        ).merge(
            topics[[c for c in ["topic_id", "topic_label", "topic_kind", "total_source_reviews"] if c in topics.columns]],
            on="topic_id",
            how="left",
        )
        summary_preview = summary_preview[summary_preview["model"] == winner]
        if focus_overview:
            summary_preview = _filter_topics_for_focus(summary_preview, focus_substantive=True)
        summary_preview = _sort_and_rank_topics(summary_preview, sort_overview, count_col="total_source_reviews")
        summary_preview = summary_preview.rename(columns={"display_no": "no"})
        preview_cols = [c for c in ["no", "topic_label", "topic_id", "model", "summary", "total_source_reviews"] if c in summary_preview.columns]
        st.dataframe(
            summary_preview[preview_cols],
            **_W_DATAFRAME,
            hide_index=True,
        )



# ------------------------------------------------------------------------------
# Halaman 3: Topic Explorer Interaktif (Kata Kunci c-TF-IDF, Ringkasan, & Bukti)
# ------------------------------------------------------------------------------
def render_topic_explorer(
    topics: pd.DataFrame,
    keywords: pd.DataFrame,
    summaries: pd.DataFrame,
    sources: pd.DataFrame,
    reviews: pd.DataFrame,
    audit: dict,
) -> None:
    st.header("Topic Explorer Interaktif")
    st.caption("Jelajahi struktur topik BERTopic, bobot kata kunci c-TF-IDF, distribusi ulasan, ringkasan model terpilih, serta bukti sumber asli.")

    if topics.empty:
        st.warning("Data topik belum tersedia. Jalankan pipeline terlebih dahulu.")
        return

    topic_options = topics.copy()
    topic_kinds_all = _ensure_topic_kind_series(topic_options)
    praise_in_explorer = int(((topic_kinds_all == "praise_reaction") & (topic_options["topic_id"].astype(int) >= 0)).sum())
    col_ex_focus, col_ex_sort = st.columns([1.45, 1.0])
    if praise_in_explorer > 0:
        focus_explorer = col_ex_focus.checkbox(
            "Fokus Topik Isu & Fitur (sembunyikan klaster apresiasi/pujian umum)",
            value=True,
            key="explorer_focus_substantive_topics",
            help="Matikan centang jika ingin menelusuri klaster apresiasi umum seperti 'bagus', 'mantap', atau 'terima kasih'.",
        )
        if focus_explorer:
            topic_options = _filter_topics_for_focus(topic_options, focus_substantive=True, keep_outlier=True)

    sort_explorer = col_ex_sort.selectbox(
        "Urutkan daftar topik",
        _TOPIC_SORT_MODES,
        key="explorer_topic_sort",
    )
    topic_options = _sort_and_rank_topics(topic_options, sort_explorer, count_col="total_source_reviews")

    label_by_id = {
        int(r.topic_id): _format_topic_choice(r, count_col="total_source_reviews", unit_label="review")
        for r in topic_options.itertuples(index=False)
    }

    selected_id = st.selectbox(
        "Pilih Topik (termasuk Outlier -1)",
        list(label_by_id),
        format_func=lambda x: label_by_id[x],
        key="topic_explorer_select",
    )

    meta = topic_options[topic_options["topic_id"].astype(int) == int(selected_id)].iloc[0]
    if int(selected_id) >= 0:
        rank_txt = f"#{int(meta['display_no'])} — " if pd.notna(meta.get("display_no")) else ""
        st.subheader(f"{rank_txt}{meta['topic_label']} (ID Topik: {selected_id})")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Review", f"{int(meta['total_source_reviews']):,}")
    c2.metric("Dokumen Unik", f"{int(meta['unique_documents']):,}")
    c3.metric("Train Docs", f"{int(meta.get('train_documents', 0)):,}")
    c4.metric("Validation Docs", f"{int(meta.get('validation_documents', 0)):,}")
    c5.metric("Test Docs", f"{int(meta.get('test_documents', 0)):,}")

    topic_reviews = (
        reviews[reviews["topic_id"].astype(int) == int(selected_id)].copy()
        if not reviews.empty and "topic_id" in reviews
        else pd.DataFrame()
    )

    if int(selected_id) == -1:
        st.warning(
            "**Ini adalah kelompok Outlier BERTopic (`topic_id = -1`).** Dokumen di kelompok ini tidak memiliki kepadatan semantik yang cukup untuk masuk ke cluster topik stabil. "
            "Sesuai metodologi penelitian, outlier tidak digabung paksa dan tidak dibuatkan ringkasan topik."
        )
    else:
        col_kw, col_dist = st.columns([1.15, 1.0])
        with col_kw:
            st.subheader("Kata Kunci Utama c-TF-IDF")
            kw_row = keywords[keywords["topic_id"].astype(int) == int(selected_id)]
            if not kw_row.empty:
                st.write(kw_row.iloc[0]["keywords"])
                scores_df = parse_keyword_scores(str(kw_row.iloc[0].get("keyword_scores", "")))
                if not scores_df.empty:
                    fig_kw = px.bar(
                        scores_df.sort_values("ctfidf_score"),
                        x="ctfidf_score",
                        y="keyword",
                        orientation="h",
                        title=f"Skor c-TF-IDF Kata Kunci — Topik {selected_id}",
                    )
                    fig_kw.update_layout(yaxis_title="Kata Kunci", xaxis_title="Skor c-TF-IDF", height=360)
                    st.plotly_chart(fig_kw, **_W_PLOTLY)
            else:
                st.info("Kata kunci c-TF-IDF belum tersedia untuk topik ini.")

        with col_dist:
            st.subheader("Distribusi Ulasan pada Topik")
            if not topic_reviews.empty:
                if "score" in topic_reviews.columns:
                    score_counts = (
                        topic_reviews["score"].astype(str).value_counts().reset_index()
                    )
                    score_counts.columns = ["score", "jumlah"]
                    score_counts = score_counts.sort_values("score")
                    fig_score = px.bar(
                        score_counts,
                        x="score",
                        y="jumlah",
                        title="Distribusi Rating Bintang (CSV)",
                        text="jumlah",
                    )
                    fig_score.update_layout(xaxis_title="Rating (score)", yaxis_title="Jumlah Review", height=220)
                    st.plotly_chart(fig_score, **_W_PLOTLY)

                if "sentiment" in topic_reviews.columns:
                    sent_counts = topic_reviews["sentiment"].astype(str).value_counts().reset_index()
                    sent_counts.columns = ["sentiment", "jumlah"]
                    st.caption("Distribusi kolom `sentiment` dari CSV (label awal — belum tervalidasi manual):")
                    st.dataframe(sent_counts, **_W_DATAFRAME, hide_index=True)
            else:
                st.info("Detail ulasan untuk topik ini belum tersedia.")

        st.divider()
        st.subheader("Ringkasan Ekstraktif · Model Terpilih")

        severity_filter = "Semua severity"
        if bool(audit.get("passed", False)) and not reviews.empty and "severity_level" in reviews:
            values = ["Semua severity"] + sorted(
                [x for x in reviews["severity_level"].astype(str).unique() if x and x != "nan"]
            )
            severity_filter = st.selectbox(
                "Filter bukti sumber berdasarkan severity (audit lulus)",
                values,
                key="topic_explorer_severity",
            )
        else:
            st.caption("Severity filter dinonaktifkan karena label issue/severity belum lolos audit manual.")

        active = [cfg["selected_model"]]
        tabs = st.tabs(active)
        for tab, model_name in zip(tabs, active):
            with tab:
                summary_row = summaries[
                    (summaries["topic_id"].astype(int) == int(selected_id)) & (summaries["model"] == model_name)
                ]
                if not summary_row.empty:
                    st.markdown(
                        f'<div class="summary-card">{html.escape(str(summary_row.iloc[0]["summary"]))}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Ringkasan belum tersedia untuk metode ini.")

                topic_sources = sources[
                    (sources["topic_id"].astype(int) == int(selected_id)) & (sources["model"] == model_name)
                ].sort_values("rank")
                if not topic_sources.empty:
                    st.markdown("**Kalimat terpilih & penelusuran `reviewId` sumber:**")
                    _render_source_evidence_list(
                        topic_sources,
                        topic_reviews if not topic_reviews.empty else reviews,
                        severity_filter=severity_filter,
                        key_prefix=f"te_{selected_id}_{model_name}",
                    )

        if severity_filter != "Semua severity":
            st.info(
                "Filter severity hanya menyaring daftar bukti review yang ditampilkan; teks ringkasan tetap dihitung dari seluruh dokumen topik."
            )

    st.divider()
    st.subheader("Daftar & Contoh Review dalam Topik")
    if not topic_reviews.empty:
        col_search, col_limit = st.columns([2, 1])
        local_q = col_search.text_input(
            "Cari di dalam topik ini", placeholder="Ketik kata kunci atau reviewId...", key="te_local_search"
        )
        max_rows = col_limit.selectbox("Jumlah baris ditampilkan", [50, 100, 250, 500], index=1, key="te_limit")
        filtered_topic_reviews = filter_reviews(topic_reviews, search_query=local_q)
        st.caption(f"Menampilkan {min(len(filtered_topic_reviews), max_rows):,} dari {len(filtered_topic_reviews):,} review cocok.")
        show_cols = [
            c
            for c in ["reviewId", "content", "score", "topic_split", "sentiment", "issue_category", "at"]
            if c in filtered_topic_reviews.columns
        ]
        st.dataframe(
            filtered_topic_reviews[show_cols].head(int(max_rows)),
            **_W_DATAFRAME,
            hide_index=True,
        )
    else:
        st.info("Tidak ada data review pada topik ini.")


_DEMO_BULK_REVIEWS = (
    "Aplikasi sering gagal login dan kode OTP tidak masuk.\n"
    "Sudah coba login ulang tapi kode OTP tetap tidak diterima.\n"
    "Limit saya tidak bisa dipakai padahal tagihan sudah lunas.\n"
    "Limit kredivo tiba-tiba turun tanpa alasan jelas.\n"
    "Bunganya terasa ringan dan proses pencairannya cepat.\n"
    "bagus\n"
    "Resep nasi goreng pedas manis enak sekali"
)


def _fill_demo_manual_reviews() -> None:
    st.session_state["manual_bulk_text"] = _DEMO_BULK_REVIEWS


def _clear_manual_reviews() -> None:
    st.session_state["manual_bulk_text"] = ""
    st.session_state["manual_review_items"] = []


# ------------------------------------------------------------------------------
# Halaman 4: Analyze New Reviews (Inferensi Real-Time Manual / Upload CSV-XLSX)
# ------------------------------------------------------------------------------
def render_analyze_new_reviews(topics: pd.DataFrame, keywords: pd.DataFrame, cfg: dict) -> None:
    st.header("Analyze New Reviews")
    st.caption(
        "Uji pipeline NLP secara langsung pada review baru tanpa melatih ulang model penelitian: "
        "Validasi → Preprocessing → Embedding & BERTopic Inference → Keyword c-TF-IDF → Summarization (Model Terpilih) → Source Traceability."
    )

    if not cfg.get("selected_model"):
        st.info("Jalankan pipeline hingga pemilihan model validation berhasil.")
        return
    model_dir = OUTPUT_DIR / "bertopic_model"
    if not model_dir.exists():
        st.error(
            f"Artifact model BERTopic belum ditemukan di `{model_dir}`. "
            "Jalankan pipeline utama terlebih dahulu agar model dari train split tersimpan sebelum melakukan inferensi review baru."
        )
        return

    try:
        model_bundle = get_cached_inference_bundle(
            str(model_dir),
            str(cfg["embedding_model"]),
            str(cfg.get("device", "cpu")),
        )
    except Exception as exc:
        st.error(f"Gagal memuat model inference: {exc}")
        return

    st.success(
        f"Model inference siap: `{cfg['embedding_model']}` + BERTopic artifact (`outputs/bertopic_model`). "
        "Data baru diproses pada session tanpa mengubah dataset utama atau melatih ulang BERTopic."
    )

    if "manual_review_items" not in st.session_state:
        st.session_state["manual_review_items"] = []

    with st.expander("Pengaturan Inferensi & Summarization (Opsional)", expanded=False):
        c1, c2, c3 = st.columns(3)
        default_sim = float(cfg.get("inference_min_similarity", 0.42))
        sim_threshold = c1.slider(
            "Ambang similarity minimum (Outlier)",
            min_value=0.10,
            max_value=0.80,
            value=default_sim,
            step=0.02,
            help="Karena artifact safetensors melakukan proyeksi berbasis cosine similarity ke centroid topik, dokumen dengan similarity di bawah ambang ini ditandai sebagai Outlier (-1).",
        )
        new_n_sentences = c2.slider("Jumlah kalimat ringkasan", 2, 7, int(cfg.get("summary_sentences", 5)))
        new_mmr_lambda = float(cfg.get("mmr_lambda", 0.72))
        c3.caption(f"Model aktif: {cfg['selected_model']}")

    input_tab_manual, input_tab_csv = st.tabs(["A. Input Manual", "B. Upload CSV/XLSX"])
    input_df: pd.DataFrame | None = None
    input_ready_label = ""

    with input_tab_manual:
        st.markdown("Masukkan satu atau beberapa ulasan (satu baris per ulasan pada kotak teks, dan/atau tambahkan ulasan multi-kalimat satu per satu).")
        col_bulk, col_single = st.columns([1.3, 1.0])

        with col_bulk:
            if "manual_bulk_text" not in st.session_state:
                st.session_state["manual_bulk_text"] = ""
            bulk_text = st.text_area(
                "Daftar review (1 baris = 1 review)",
                height=190,
                placeholder="Contoh:\nAplikasi gagal login terus setelah update, OTP tidak masuk\nKode OTP belum masuk padahal jaringan normal\nLimit saya turun drastis padahal bayar selalu tepat waktu\nResep masakan rendang enak sekali",
                key="manual_bulk_text",
            )
            b_demo, b_clear = st.columns(2)
            b_demo.button("Isi Contoh Demo", key="btn_fill_demo", on_click=_fill_demo_manual_reviews)
            b_clear.button("Bersihkan Input", key="btn_clear_manual", on_click=_clear_manual_reviews)

        with col_single:
            single_text = st.text_area(
                "Tambah 1 review utuh (boleh multi-kalimat)",
                height=110,
                placeholder="Ketik satu review lengkap di sini lalu klik Tambahkan...",
                key="single_review_draft",
            )
            if st.button("Tambahkan ke Daftar Review", key="btn_add_single"):
                st.session_state["manual_review_items"].append(single_text)
                st.success(f"Review ditambahkan. Total dalam daftar terpisah: {len(st.session_state['manual_review_items'])}")

            if st.session_state["manual_review_items"]:
                st.caption(f"Daftar review terpisah ({len(st.session_state['manual_review_items'])} item):")
                st.dataframe(
                    pd.DataFrame(
                        [{"no": i + 1, "content": txt} for i, txt in enumerate(st.session_state["manual_review_items"])]
                    ),
                    **_W_DATAFRAME,
                    hide_index=True,
                    height=130,
                )

        if st.button("Analyze Manual Reviews", type="primary", **_W_BUTTON, key="btn_analyze_manual"):
            parsed = parse_manual_reviews(bulk_text, st.session_state["manual_review_items"])
            if parsed.empty:
                st.warning("Masukkan minimal satu ulasan terlebih dahulu sebelum menekan Analyze.")
            else:
                with st.spinner("Menjalankan preprocessing, BERTopic inference, c-TF-IDF, dan model terpilih..."):
                    result = analyze_new_reviews(
                        parsed,
                        model_bundle,
                        topics_df=topics,
                        keywords_df=keywords,
                        cfg=cfg,
                        min_similarity=sim_threshold,
                        summary_sentences=new_n_sentences,
                        mmr_lambda=new_mmr_lambda,
                    )
                st.session_state["new_review_analysis"] = result
                st.session_state["new_review_source_label"] = "Input Manual"

    with input_tab_csv:
        st.markdown(
            "Unggah file CSV atau XLSX dengan kolom teks review. "
            "Kolom **`reviewId`** opsional (dibuatkan ID sesi otomatis jika tidak ada). "
            "Kolom tambahan (`score`, `at`, `sentiment`, `issue_category`) dipertahankan jika tersedia."
        )
        demo_csv_path = resolve_path(cfg.get("dataset_path", "data/kredivo_reviews_50k.csv"))
        if not demo_csv_path.exists():
            demo_csv_path = DATA_DIR / "kredivo_reviews_50k.csv"
        if demo_csv_path.exists():
            d_run, d_dl = st.columns([1.4, 1.0])
            if d_run.button(f"Muat & Analisis Seluruh Dataset ({demo_csv_path.name})", type="primary", **_W_BUTTON, key="btn_analyze_demo_csv"):
                with st.spinner(f"Memuat & menganalisis seluruh dataset ({demo_csv_path.name}) melalui BERTopic & model terpilih..."):
                    ds_hash = hashlib.sha256(demo_csv_path.read_bytes()).hexdigest()
                    expected_key = build_demo_cache_key(
                        ds_hash, model_dir, cfg, sim_threshold, new_n_sentences, new_mmr_lambda
                    )
                    result = load_analysis_cache(OUTPUT_DIR, expected_key)
                    if result is None:
                        demo_df, _ = validate_and_prepare_uploaded_csv(demo_csv_path)
                        result = analyze_new_reviews(
                            demo_df,
                            model_bundle,
                            topics_df=topics,
                            keywords_df=keywords,
                            cfg=cfg,
                            min_similarity=sim_threshold,
                            summary_sentences=new_n_sentences,
                            mmr_lambda=new_mmr_lambda,
                        )
                        save_analysis_cache(result, OUTPUT_DIR, expected_key)
                st.session_state["new_review_analysis"] = result
                st.session_state["new_review_source_label"] = f"Seluruh Dataset ({demo_csv_path.name})"
            d_dl.download_button(
                f"Unduh Dataset Penuh ({demo_csv_path.name})",
                demo_csv_path.read_bytes(),
                file_name=demo_csv_path.name,
                mime="text/csv" if demo_csv_path.suffix.casefold() == ".csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_demo_csv_full",
                **_W_DOWNLOAD,
            )
        uploaded_file = st.file_uploader("Pilih file CSV/XLSX ulasan", type=["csv", "xlsx"], key="new_reviews_csv_uploader")
        if uploaded_file is not None:
            try:
                prepared_df, upload_meta = validate_and_prepare_uploaded_csv(uploaded_file)
                st.success(
                    f"Dataset valid: **{upload_meta['total_csv_rows']:,} baris** terbaca. "
                    + (
                        "ID sementara dibuat otomatis karena kolom `reviewId` tidak lengkap/tidak ada."
                        if upload_meta["generated_temp_ids"]
                        else "Kolom `reviewId` ditemukan dan digunakan."
                    )
                )
                if upload_meta["optional_columns_found"]:
                    st.caption(f"Kolom opsional terdeteksi: {', '.join(upload_meta['optional_columns_found'])}")
                st.dataframe(prepared_df.head(10), **_W_DATAFRAME, hide_index=True)

                if st.button("Analyze Uploaded Dataset", type="primary", **_W_BUTTON, key="btn_analyze_csv"):
                    with st.spinner("Memproses seluruh dataset melalui BERTopic & model terpilih..."):
                        up_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
                        expected_key = build_demo_cache_key(
                            up_hash, model_dir, cfg, sim_threshold, new_n_sentences, new_mmr_lambda
                        )
                        result = load_analysis_cache(OUTPUT_DIR, expected_key)
                        if result is None:
                            result = analyze_new_reviews(
                                prepared_df,
                                model_bundle,
                                topics_df=topics,
                                keywords_df=keywords,
                                cfg=cfg,
                                min_similarity=sim_threshold,
                                summary_sentences=new_n_sentences,
                                mmr_lambda=new_mmr_lambda,
                            )
                    st.session_state["new_review_analysis"] = result
                    st.session_state["new_review_source_label"] = f"Upload Dataset ({uploaded_file.name})"
            except Exception as exc:
                st.error(f"Struktur atau isi dataset tidak sesuai: {exc}")

    # Render latest session analysis result
    analysis = st.session_state.get("new_review_analysis")
    if not analysis:
        st.info("Belum ada hasil analisis ulasan baru pada sesi ini. Masukkan ulasan atau unggah CSV lalu klik tombol **Analyze**.")
        return

    st.divider()
    st.subheader(f"Hasil Analisis NLP — {st.session_state.get('new_review_source_label', 'Review Baru')}")
    counts = analysis["counts"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Input", f"{counts['total_input']:,}")
    k2.metric("Review Valid", f"{counts['valid_reviews']:,}")
    k3.metric("Tidak Valid", f"{counts['invalid_reviews']:,}")
    k4.metric("Duplikat Digabung", f"{counts['duplicate_extra_rows']:,}")
    k5.metric("Topik Terdeteksi", f"{counts['detected_topics']:,}")
    k6.metric("Outlier (-1)", f"{counts['outlier_reviews']:,}")

    if counts["generic_praise_reviews"] > 0:
        st.caption(
            f"Sebanyak **{counts['generic_praise_reviews']} review** terdeteksi sebagai pujian generik berdiri sendiri (`topic_id = -2`) dan dikecualikan dari clustering topik sesuai metodologi pipeline utama."
        )

    invalid_df = analysis.get("invalid_reviews", pd.DataFrame())
    if not invalid_df.empty:
        with st.expander(f"Review Tidak Valid / Kosong ({len(invalid_df)} baris)", expanded=False):
            st.dataframe(invalid_df, **_W_DATAFRAME, hide_index=True)

    if analysis["status"] == "no_valid_reviews":
        st.warning("Seluruh input tidak valid atau kosong setelah preprocessing, sehingga tidak dapat diproses lebih lanjut.")
        return

    overview_df = analysis["topic_overview"]
    filtered_overview_df = overview_df
    if not overview_df.empty:
        ov_pos = overview_df[overview_df["topic_id"].astype(int) >= 0]
        ov_kinds = _ensure_topic_kind_series(ov_pos) if not ov_pos.empty else pd.Series(dtype=str)
        ov_praise_count = int((ov_kinds == "praise_reaction").sum()) if not ov_kinds.empty else 0
        ov_sub_count = int((ov_kinds == "substantive").sum()) if not ov_kinds.empty else 0
        col_nw_focus, col_nw_sort = st.columns([1.45, 1.0])
        if ov_praise_count > 0 and ov_sub_count > 0:
            focus_new = col_nw_focus.checkbox(
                "Fokus Topik Isu & Fitur (sembunyikan klaster apresiasi/pujian umum)",
                value=True,
                key="new_analysis_focus_substantive_topics",
            )
            if focus_new:
                tids_ov = pd.to_numeric(overview_df["topic_id"], errors="coerce").fillna(-1).astype(int)
                kinds_ov = _ensure_topic_kind_series(overview_df)
                filtered_overview_df = overview_df[(tids_ov < 0) | (kinds_ov == "substantive")].copy()
                col_nw_focus.caption(f"Menampilkan **{ov_sub_count} topik isu & fitur utama** ({ov_praise_count} klaster apresiasi umum disembunyikan).")
        sort_new = col_nw_sort.selectbox(
            "Urutkan topik",
            _TOPIC_SORT_MODES,
            key="new_analysis_topic_sort",
        )
        filtered_overview_df = _sort_and_rank_topics(filtered_overview_df, sort_new, count_col="review_count")
        table_overview_df = filtered_overview_df.copy()
        table_overview_df["no"] = table_overview_df["display_no"].map(lambda v: "-" if pd.isna(v) else int(v))
        ov_show_cols = [c for c in ["no", "topic_label", "topic_id", "review_count", "unique_documents", "candidate_sentences", "summarization_status", "keywords"] if c in table_overview_df.columns]

        c_tbl, c_chart = st.columns([1.2, 1.0])
        with c_tbl:
            st.markdown("**Ringkasan Distribusi Topik pada Input Baru**")
            st.dataframe(table_overview_df[ov_show_cols], **_W_DATAFRAME, hide_index=True)
        with c_chart:
            chart_pos = filtered_overview_df[filtered_overview_df["topic_id"].astype(int) >= 0]
            chart_base = chart_pos if not chart_pos.empty else filtered_overview_df
            chart_df = chart_base.head(15).copy()
            chart_df["chart_label"] = chart_df.apply(
                lambda r: (
                    f"#{int(r['display_no'])} {str(r['topic_label'])[:42]} (ID {int(r['topic_id'])})"
                    if pd.notna(r.get("display_no"))
                    else f"{r['topic_label']} (ID {int(r['topic_id'])})"
                ),
                axis=1,
            )
            chart_ordered = chart_df.iloc[::-1].copy()
            chart_title = (
                f"Top {len(chart_df)} Topik Terbesar (Urut #1–#{len(chart_df)})"
                if not sort_new.startswith("ID Topik")
                else "Jumlah Review per Topik (Urut ID Topik)"
            )
            fig_new = px.bar(
                chart_ordered,
                x="review_count",
                y="chart_label",
                orientation="h",
                text="review_count",
                title=chart_title,
            )
            fig_new.update_yaxes(categoryorder="array", categoryarray=chart_ordered["chart_label"].tolist())
            fig_new.update_layout(yaxis_title="Topik", xaxis_title="Jumlah Review", height=380 if len(chart_df) > 8 else 320)
            st.plotly_chart(fig_new, **_W_PLOTLY)

    # Per-topic extractive summaries & source traceability
    st.subheader("Ringkasan Ekstraktif & Source Traceability per Topik")
    reviews_assigned = analysis["reviews_assigned"]
    summaries_df = analysis["summaries"]
    sources_df = analysis["summary_sources"]
    topic_status = analysis["topic_summary_status"]

    positive_topics = filtered_overview_df[filtered_overview_df["topic_id"] >= 0] if not filtered_overview_df.empty else pd.DataFrame()
    if positive_topics.empty:
        st.info("Tidak ada review yang masuk ke topik reguler (`topic_id >= 0`). Periksa bagian Outlier atau Pujian Generik di bawah.")
    else:
        render_topics = positive_topics
        if len(positive_topics) > 15:
            st.caption(f"Terdeteksi **{len(positive_topics)} topik**. Menampilkan 12 topik teratas sesuai urutan agar halaman tetap responsif, atau pilih topik tertentu di bawah:")
            topic_choices = {
                int(r.topic_id): _format_topic_choice(r, count_col="review_count", unit_label="review")
                for r in positive_topics.itertuples(index=False)
            }
            chosen_new_tid = st.selectbox(
                "Filter 1 topik spesifik (opsional)",
                [None] + list(topic_choices.keys()),
                format_func=lambda x: "Tampilkan 12 Topik Teratas" if x is None else topic_choices[x],
                key="new_analysis_topic_filter",
            )
            if chosen_new_tid is not None:
                render_topics = positive_topics[positive_topics["topic_id"].astype(int) == int(chosen_new_tid)]
            else:
                render_topics = positive_topics.head(12)

        for idx, trow in enumerate(render_topics.itertuples(index=False)):
            tid = int(trow.topic_id)
            tstat = topic_status.get(tid, {})
            with st.expander(
                f"{_format_topic_choice(trow, count_col='review_count', unit_label='review')} · {int(trow.unique_documents):,} dokumen unik",
                expanded=(len(render_topics) <= 8 or idx < 2),
            ):
                if trow.keywords:
                    st.markdown(f"**Kata kunci c-TF-IDF (model BERTopic):** `{trow.keywords}`")

                topic_reviews = reviews_assigned[reviews_assigned["topic_id"] == tid]
                if not tstat.get("can_summarize", False):
                    st.info(tstat.get("reason", "Jumlah dokumen belum mencukupi untuk multi-document extractive summarization."))
                    st.markdown("**Review yang terpetakan ke topik ini:**")
                    st.dataframe(
                        topic_reviews[[c for c in ["reviewId", "content", "topic_similarity"] if c in topic_reviews]].head(200),
                        **_W_DATAFRAME,
                        hide_index=True,
                    )
                else:
                    active = [cfg["selected_model"]]
                    method_tabs = st.tabs(active)
                    topic_metrics = analysis["metrics_by_topic"].get(tid, {})
                    for tab, m_name in zip(method_tabs, active):
                        with tab:
                            srow = summaries_df[(summaries_df["topic_id"] == tid) & (summaries_df["model"] == m_name)]
                            if not srow.empty:
                                st.markdown(f'<div class="summary-card">{html.escape(str(srow.iloc[0]["summary"]))}</div>', unsafe_allow_html=True)
                            met = topic_metrics.get(m_name, {})
                            if met:
                                mc1, mc2, mc3, mc4 = st.columns(4)
                                mc1.metric("Keyword Coverage", f"{met.get('keyword_coverage', 0):.2%}")
                                mc2.metric("Redundancy", f"{met.get('redundancy', 0):.3f}")
                                mc3.metric("Source Traceability", f"{met.get('source_traceability_rate', 0):.0%}")
                                mc4.metric("Waktu Proses", f"{met.get('processing_seconds', 0):.4f}s")

                            tsrc = sources_df[(sources_df["topic_id"] == tid) & (sources_df["model"] == m_name)].sort_values("rank")
                            if not tsrc.empty:
                                _render_source_evidence_list(tsrc, topic_reviews, key_prefix=f"new_{tid}_{m_name}")

    # Outliers and generic praise breakdown
    excluded_reviews = reviews_assigned[reviews_assigned["topic_id"] < 0]
    if not excluded_reviews.empty:
        with st.expander(f"Review Tidak Masuk Topik: Outlier (-1) & Pujian Generik (-2) ({len(excluded_reviews):,} review)", expanded=len(excluded_reviews) <= 200):
            st.caption(
                "Review Outlier (-1) tidak cocok dengan topik mana pun di atas ambang similarity, sedangkan Pujian Generik (-2) dikecualikan karena tidak membawa informasi topikal."
            )
            if len(excluded_reviews) > 500:
                st.caption(f"Menampilkan 500 dari {len(excluded_reviews):,} baris pertama.")
            st.dataframe(
                excluded_reviews[[c for c in ["reviewId", "content", "topic_id", "topic_label", "topic_similarity", "topic_status"] if c in excluded_reviews]].head(500),
                **_W_DATAFRAME,
                hide_index=True,
            )

    with st.expander(f"Tabel Lengkap Hasil Pemrosesan per reviewId ({len(reviews_assigned):,} review)", expanded=False):
        display_cols = [
            c
            for c in [
                "reviewId", "content", "topic_id", "topic_label", "topic_similarity",
                "topic_status", "topic_keywords", "score", "sentiment", "issue_category", "at",
            ]
            if c in reviews_assigned.columns
        ]
        if len(reviews_assigned) > 500:
            st.caption(f"Menampilkan 500 dari {len(reviews_assigned):,} baris pertama (seluruh data tetap dipakai pada perbandingan & statistik).")
        st.dataframe(reviews_assigned[display_cols].head(500), **_W_DATAFRAME, hide_index=True)


# ------------------------------------------------------------------------------
# Utilitas Ekspor Excel Multi-Sheet & Halaman 2: Dataset Manager
# ------------------------------------------------------------------------------
def _json_export_frame(name: str) -> pd.DataFrame:
    payload = read_json(name)
    if not payload:
        return pd.DataFrame()
    row = {
        key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
        for key, value in payload.items()
    }
    return pd.DataFrame([row])


def _download_xlsx(label: str, filename: str, sheets: dict[str, pd.DataFrame], key: str) -> None:
    available = {name: frame for name, frame in sheets.items() if isinstance(frame, pd.DataFrame) and not frame.empty}
    if not available:
        st.caption(f"{label}: belum ada hasil pipeline untuk diekspor.")
        return
    try:
        payload = build_xlsx_bytes(available)
        st.download_button(
            label, payload, file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            **_W_DOWNLOAD, key=key,
        )
    except Exception as exc:
        st.error(f"Workbook {filename} gagal dibuat: {exc}")


def render_dataset_manager() -> None:
    st.header("Dataset Manager")
    st.caption("Unggah dataset utama CSV/XLSX, petakan kolom, audit kualitas awal, lalu jadikan dataset aktif untuk pipeline penelitian.")

    cfg = load_config()
    current_status = read_json("run_status.json")
    cfg["embedding_model"] = current_status.get("embedding_model") or cfg.get("embedding_model")
    active_path = resolve_path(cfg.get("dataset_path", "data/kredivo_reviews_50k.csv"))
    c1, c2 = st.columns([1.5, 1.0])
    with c1:
        st.metric("Dataset aktif", active_path.name if active_path.exists() else "Belum tersedia")
        st.caption(str(active_path))
    with c2:
        st.metric("Embedding aktif", str(cfg.get("embedding_model", "Belum dipilih")))
        st.caption("Model pemenang benchmark akan menggantikan baseline setelah pipeline dijalankan.")
    if active_path.exists():
        st.download_button(
            "Unduh Dataset Aktif",
            active_path.read_bytes(),
            file_name=active_path.name,
            mime="text/csv" if active_path.suffix.casefold() == ".csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            **_W_DOWNLOAD,
            key="download_active_dataset",
        )

    uploaded = st.file_uploader("Upload dataset utama", type=["csv", "xlsx"], key="dataset_manager_upload")
    if uploaded is not None:
        try:
            raw = read_uploaded_table(uploaded)
            if raw.empty:
                st.error("Dataset tidak memiliki baris data.")
                return
            columns = [str(c) for c in raw.columns]
            preferred_text = next((c for c in ["content", "review", "review_text", "ulasan", "text", "comment"] if c in columns), columns[0])
            text_col = st.selectbox("Kolom teks review (wajib)", columns, index=columns.index(preferred_text), key=f"dataset_text_col_{uploaded.name}")
            id_options = ["(buat ID otomatis)"] + columns
            preferred_id = "reviewId" if "reviewId" in columns else ("id" if "id" in columns else "(buat ID otomatis)")
            id_col_choice = st.selectbox("Kolom ID review (opsional)", id_options, index=id_options.index(preferred_id), key=f"dataset_id_col_{uploaded.name}")

            optional_fields = [
                "score", "at", "sentiment", "issue_category", "severity_level", "appVersion",
                "reviewCreatedVersion", "replyContent", "repliedAt", "thumbsUpCount",
                "evidence_span", "confidence_score",
            ]
            optional_mapping: dict[str, str] = {}
            with st.expander("Pemetaan kolom tambahan (opsional)", expanded=False):
                st.caption("Kolom tambahan dipertahankan untuk audit dan eksplorasi. Label dari dataset tetap dianggap label awal, bukan ground truth.")
                map_cols = st.columns(2)
                for idx, canonical in enumerate(optional_fields):
                    opts = ["(tidak digunakan)"] + columns
                    default = canonical if canonical in columns else "(tidak digunakan)"
                    selected = map_cols[idx % 2].selectbox(
                        f"Kolom untuk {canonical}", opts, index=opts.index(default),
                        key=f"dataset_map_{canonical}_{uploaded.name}",
                    )
                    if selected != "(tidak digunakan)":
                        optional_mapping[canonical] = selected

            text_values = raw[text_col].map(lambda value: "" if pd.isna(value) else str(value))
            normalized = text_values.map(document_key)
            valid_mask = normalized.str.len().gt(0)
            unique_count = int(normalized[valid_mask].nunique())
            duplicate_extra = int(valid_mask.sum() - unique_count)
            generic_mask = normalized[valid_mask].map(is_generic_praise)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baris dataset", f"{len(raw):,}")
            m2.metric("Review valid", f"{int(valid_mask.sum()):,}")
            m3.metric("Dokumen unik", f"{unique_count:,}")
            m4.metric("Duplikasi ternormalisasi", f"{duplicate_extra:,}")
            st.caption(f"Pujian generik terdeteksi: {int(generic_mask.sum()):,} dokumen unik. Kategori ini tetap tercatat dalam overview, tetapi tidak dipaksa menjadi topik.")
            st.subheader("Pratinjau dataset")
            st.dataframe(raw.head(12), **_W_DATAFRAME, hide_index=True)

            if st.button("Jadikan Dataset Ini sebagai Dataset Aktif", type="primary", **_W_BUTTON, key="set_active_dataset"):
                suffix = Path(uploaded.name).suffix.casefold()
                if suffix not in {".csv", ".xlsx"}:
                    st.error("Gunakan format CSV atau XLSX.")
                elif text_col == id_col_choice:
                    st.error("Kolom teks dan kolom ID tidak boleh sama.")
                else:
                    DATA_DIR.mkdir(parents=True, exist_ok=True)
                    destination = DATA_DIR / f"active_dataset{suffix}"
                    destination.write_bytes(uploaded.getvalue())
                    mapping = {"content": text_col}
                    if id_col_choice != "(buat ID otomatis)":
                        mapping["reviewId"] = id_col_choice
                    mapping.update(optional_mapping)
                    cfg["dataset_path"] = destination.relative_to(PROJECT_ROOT).as_posix()
                    cfg["text_column"] = "content"
                    cfg["id_column"] = "reviewId" if "reviewId" in mapping else None
                    cfg["column_mapping"] = mapping
                    save_config(cfg)
                    st.success(f"Dataset aktif diperbarui: {destination.name}. Dataset asli tidak ditimpa.")
                    st.cache_data.clear()
                    st.rerun()
        except Exception as exc:
            st.error(f"Dataset tidak dapat dibaca atau dipetakan: {exc}")

    st.divider()
    st.subheader("Ekspor Hasil Penelitian")
    st.caption("Hasil utama dapat diunduh dalam CSV per artifact atau digabungkan menjadi workbook Excel.")
    export_cols = st.columns(3)
    with export_cols[0]:
        _download_xlsx(
            "Unduh Hasil NLP (.xlsx)", "kredivo_nlp_results.xlsx",
            {
                "summaries": read_csv("summaries.csv"),
                "topics": read_csv("topics.csv"),
                "keywords_ctfidf": read_csv("topic_keywords_ctfidf.csv"),
                "summary_sources": read_csv("summary_sources.csv"),
                "document_assignments": read_csv("document_topic_assignments.csv"),
                "production_metrics": read_csv("production_summary_metrics.csv"),
            },
            "download_nlp_results_xlsx",
        )
    with export_cols[1]:
        _download_xlsx(
            "Unduh Evaluasi Model (.xlsx)", "kredivo_model_evaluation.xlsx",
            {
                "embedding_validation": read_csv("embedding_model_comparison_validation.csv"),
                "embedding_test": read_csv("embedding_model_comparison_test.csv"),
                "summarizer_validation": read_csv("validation_model_comparison.csv"),
                "summarizer_test": read_csv("test_model_comparison.csv"),
                "evaluation_comparison": read_csv("evaluation_comparison.csv"),
                "evaluation_predictions": read_csv("evaluation_predictions.csv"),
                "error_analysis": read_csv("error_analysis_cases.csv"),
                "benchmark_cases": read_csv("benchmark_cases.csv"),
                "embedding_failures": read_csv("embedding_model_failures.csv"),
            },
            "download_model_evaluation_xlsx",
        )
    with export_cols[2]:
        _download_xlsx(
            "Unduh Audit Pipeline (.xlsx)", "kredivo_pipeline_audit.xlsx",
            {
                "pipeline_gap_report": read_csv("pipeline_gap_report.csv"),
                "manual_gap_notes": read_csv("pipeline_gap_notes.csv"),
                "data_quality": _json_export_frame("data_quality_report.json"),
                "label_audit_status": _json_export_frame("label_audit_status.json"),
                "manual_annotation_status": _json_export_frame("manual_annotation_status.json"),
                "label_audit_sample": read_csv("label_audit_sample.csv"),
                "topic_annotation": read_csv("topic_annotation_template.csv"),
                "topic_quality_review": read_csv("topic_quality_review_template.csv"),
            },
            "download_pipeline_audit_xlsx",
        )


# ------------------------------------------------------------------------------
# Halaman 6: Pipeline Audit & Gap Analysis (Audit Otomatis & Catatan Manual)
# ------------------------------------------------------------------------------
def render_pipeline_gap_analysis() -> None:
    st.header("Pipeline Audit & Gap Analysis")
    st.caption("Halaman ini mengidentifikasi tahapan pipeline yang belum sesuai, belum tervalidasi, atau berisiko menghasilkan topic dan summary yang tidak cocok.")
    report = read_csv("pipeline_gap_report.csv")
    notes = read_csv("pipeline_gap_notes.csv")
    if report.empty:
        st.info("Belum ada laporan audit. Jalankan pipeline NLP terlebih dahulu.")
    else:
        status_col = report.get("status", pd.Series(dtype=str)).astype(str)
        a, b, c = st.columns(3)
        a.metric("Pass", int((status_col == "pass").sum()))
        b.metric("Warning", int((status_col == "warning").sum()))
        c.metric("Pending", int((status_col == "pending").sum()))
        st.subheader("Temuan otomatis dari pipeline")
        st.dataframe(report, **_W_DATAFRAME, hide_index=True)
        st.download_button("Unduh Laporan Gap Pipeline", report.to_csv(index=False).encode("utf-8-sig"), file_name="pipeline_gap_report.csv")

    st.divider()
    st.subheader("Tambah Temuan Gap secara Manual")
    with st.form("pipeline_gap_note_form", clear_on_submit=True):
        stage = st.selectbox("Tahapan pipeline", [
            "Dataset ingestion", "Data quality audit", "Duplicate-aware processing", "Preprocessing",
            "Embedding", "Topic modeling", "Keyword extraction", "Sentence-topic alignment",
            "Summarization", "Evaluation", "Source traceability", "Dashboard / integration", "Other",
        ])
        finding = st.text_input("Kesalahan atau ketidaksesuaian yang ditemukan", placeholder="Contoh: kalimat tentang bunga masuk ke topik pembayaran")
        impact = st.text_area("Dampak terhadap hasil", placeholder="Jelaskan dampaknya terhadap topic, summary, atau evaluasi.")
        recommendation = st.text_area("Rekomendasi perbaikan", placeholder="Jelaskan tindakan teknis yang perlu dilakukan.")
        submitted = st.form_submit_button("Tambah Temuan Gap", type="primary", **_W_SUBMIT)
    if submitted:
        if not finding.strip() or not impact.strip() or not recommendation.strip():
            st.error("Isi temuan, dampak, dan rekomendasi terlebih dahulu.")
        else:
            append_pipeline_gap_note(OUTPUT_DIR, stage, finding, impact, recommendation)
            st.success("Temuan manual berhasil ditambahkan.")
            st.rerun()

    if not notes.empty:
        st.subheader("Catatan Gap Manual")
        st.dataframe(notes, **_W_DATAFRAME, hide_index=True)
        st.download_button("Unduh Catatan Gap Manual", notes.to_csv(index=False).encode("utf-8-sig"), file_name="pipeline_gap_notes.csv")


# ------------------------------------------------------------------------------
# Halaman 5: Review Explorer & Data Audit (Pencarian Ulasan & Audit Label Manual)
# ------------------------------------------------------------------------------
def _reset_review_explorer_filters() -> None:
    for key in [
        "re_search",
        "re_topics",
        "re_keyword",
        "re_scores",
        "re_sentiments",
        "re_issues",
        "re_severities",
    ]:
        if key in st.session_state:
            if key in {"re_search", "re_keyword"}:
                st.session_state[key] = ""
            else:
                st.session_state[key] = []


def render_review_explorer_and_audit(
    reviews: pd.DataFrame,
    topics: pd.DataFrame,
    quality: dict,
    audit: dict,
) -> None:
    st.header("Review Explorer & Data Audit")

    tab_search, tab_audit = st.tabs(["Pencarian & Filter Review", "Data Quality & Audit Label"])

    with tab_search:
        if reviews.empty:
            st.warning("Data review hasil pemetaan (`outputs/reviews_assigned.csv`) belum tersedia.")
        else:
            st.info(
                "**Transparansi Sumber Label:** `topic_id` dan `topic_keywords` adalah **hasil prediksi model BERTopic + c-TF-IDF**. "
                "Kolom `score`, `sentiment`, `issue_category`, dan `severity_level` adalah **atribut bawaan CSV** yang tidak dijadikan ground truth penelitian."
            )
            opts = get_available_filter_options(reviews, topics, audit)

            col_s1, col_s2, col_btn = st.columns([2.0, 1.5, 0.7])
            search_query = col_s1.text_input(
                "Cari teks review atau reviewId",
                placeholder="Contoh: otp, limit, gagal login, atau potongan reviewId...",
                key="re_search",
            )
            keyword_filter = col_s2.text_input(
                "Filter kata kunci topik / teks",
                placeholder="Contoh: bunga, cair, spam...",
                key="re_keyword",
            )
            col_btn.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
            col_btn.button("Reset Filter", on_click=_reset_review_explorer_filters, key="btn_reset_re", **_W_BUTTON)

            f1, f2, f3, f4, f5 = st.columns(5)
            topic_map = {tid: lbl for tid, lbl in opts["topics"]}
            selected_topics = f1.multiselect(
                "Topik (Prediksi Model)",
                list(topic_map.keys()),
                format_func=lambda tid: topic_map[tid],
                key="re_topics",
            )
            selected_scores = (
                f2.multiselect("Rating Score (CSV)", opts["scores"], key="re_scores")
                if opts["has_score"]
                else []
            )
            selected_sentiments = (
                f3.multiselect("Sentiment (CSV - Unverified)", opts["sentiments"], key="re_sentiments")
                if opts["has_sentiment"]
                else []
            )
            selected_issues = (
                f4.multiselect("Issue Category (CSV - Unverified)", opts["issue_categories"], key="re_issues")
                if opts["has_issue_category"]
                else []
            )
            if opts["has_severity"]:
                if opts["severity_audit_passed"]:
                    selected_severities = f5.multiselect("Severity Level (Tervalidasi)", opts["severities"], key="re_severities")
                else:
                    f5.multiselect(
                        "Severity Level (Belum Tervalidasi)",
                        ["Terkunci — Audit belum lulus"],
                        disabled=True,
                        key="re_severities_locked",
                        help="Filter severity baru aktif setelah 200 sampel pada outputs/label_audit_sample.csv selesai diaudit dan memenuhi ambang agreement.",
                    )
                    selected_severities = []
            else:
                selected_severities = []

            filtered_df = filter_reviews(
                reviews,
                search_query=search_query,
                topic_ids=selected_topics,
                keyword_filter=keyword_filter,
                sentiments=selected_sentiments,
                issue_categories=selected_issues,
                severities=selected_severities,
                score_values=selected_scores,
                severity_audit_passed=opts["severity_audit_passed"],
            )

            st.metric("Jumlah Review Sesuai Filter", f"{len(filtered_df):,} dari {len(reviews):,} review")

            if filtered_df.empty:
                st.warning("Tidak ada review yang cocok dengan kombinasi filter saat ini. Klik **Reset Filter** untuk mengembalikan semua data.")
            else:
                max_display = st.selectbox("Batas baris pada tabel", [50, 100, 250, 500], index=1, key="re_table_limit")
                preview_df = filtered_df.head(int(max_display)).copy()
                cols_to_show = [
                    c
                    for c in [
                        "reviewId", "content", "topic_id", "topic_keywords", "topic_split",
                        "score", "sentiment", "issue_category", "severity_level", "at",
                    ]
                    if c in preview_df.columns
                ]
                st.dataframe(preview_df[cols_to_show], **_W_DATAFRAME, hide_index=True)

                st.subheader("Detail Review Terpilih")
                review_choices = preview_df["reviewId"].astype(str).tolist()
                chosen_rid = st.selectbox(
                    "Pilih reviewId dari hasil filter untuk melihat detail lengkap",
                    review_choices,
                    key="re_detail_select",
                )
                detail_row = preview_df[preview_df["reviewId"].astype(str) == chosen_rid].iloc[0]
                d1, d2 = st.columns([1.4, 1.0])
                with d1:
                    st.markdown(f"**reviewId:** `{detail_row['reviewId']}`")
                    st.markdown(f"**doc_id (kelompok unik):** `{detail_row.get('doc_id', '-')}`")
                    st.markdown("**Teks Review Asli:**")
                    st.info(detail_row["content"])
                with d2:
                    st.markdown("**Hasil Model NLP:**")
                    tid_val = int(detail_row.get("topic_id", -2))
                    st.write(f"- Topic ID: `{tid_val}` ({topic_map.get(tid_val, '-')})")
                    st.write(f"- Split: `{detail_row.get('topic_split', '-')}`")
                    st.write(f"- Keyword Topik (c-TF-IDF): `{detail_row.get('topic_keywords', '-') or '-'}`")
                    st.markdown("**Atribut Bawaan CSV (bukan ground truth):**")
                    st.write(f"- Score: `{detail_row.get('score', '-')}` · Waktu: `{detail_row.get('at', '-')}`")
                    st.write(f"- Sentiment (CSV): `{detail_row.get('sentiment', '-')}`")
                    st.write(f"- Issue Category (CSV): `{detail_row.get('issue_category', '-')}`")
                    sev_badge = "Tervalidasi" if opts["severity_audit_passed"] else "Belum tervalidasi"
                    st.write(f"- Severity (CSV — {sev_badge}): `{detail_row.get('severity_level', '-')}`")

    with tab_audit:
        st.subheader("Data Quality Audit")
        if quality:
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Baris CSV Awal", f"{quality.get('raw_csv_rows', 0):,}")
            q2.metric("Duplikasi Tambahan", f"{quality.get('duplicate_extra_rows', 0):,}")
            q3.metric("Unique Review", f"{quality.get('unique_normalized_reviews', 0):,}")
            q4.metric("Pujian Generik Unik", f"{quality.get('generic_praise_unique_docs', 0):,}")

            if "sentiment_distribution" in quality:
                st.markdown("**Distribusi sentimen pada CSV (belum diverifikasi)**")
                st.dataframe(
                    pd.DataFrame(quality["sentiment_distribution"].items(), columns=["sentiment", "jumlah"]),
                    hide_index=True,
                )
            if (OUTPUT_DIR / "data_quality_report.md").exists():
                st.download_button(
                    "Unduh laporan audit data (.md)",
                    (OUTPUT_DIR / "data_quality_report.md").read_bytes(),
                    file_name="data_quality_report.md",
                )

        st.divider()
        st.subheader("Pemeriksaan Kualitas Cluster BERTopic (Validation Split)")
        topic_audit_path = OUTPUT_DIR / "topic_quality_review_template.csv"
        if topic_audit_path.exists():
            st.caption(
                "Template ini memakai sampel dokumen validation, bukan test. Isi skor koherensi topik dan relevansi kata kunci setelah membaca contoh review."
            )
            st.download_button(
                "Unduh template audit kualitas topik",
                topic_audit_path.read_bytes(),
                file_name="topic_quality_review_template.csv",
            )

        st.divider()
        st.subheader("Status Validasi Label `issue_category` dan `severity_level`")
        if audit.get("passed"):
            st.success(
                f"Audit label lulus. Issue category: {audit.get('agreement_issue_category', 0):.1%} · Severity: {audit.get('agreement_severity_level', 0):.1%}"
            )
        else:
            st.warning(audit.get("reason", "Label belum divalidasi oleh manusia."))
        if audit:
            st.json(audit)
        st.markdown(
            "Unduh sampel audit di bawah, isi **`manual_issue_category`** dan **`manual_severity_level`**, "
            "tandai setiap baris **`reviewed=true`**, lalu unggah kembali di sini untuk langsung mengevaluasi audit tanpa CMD. "
            "Severity filter baru aktif saat agreement keseluruhan dan per kelas memenuhi ambang serta setiap kelas memiliki sampel minimum."
        )
        if (OUTPUT_DIR / "label_audit_sample.csv").exists():
            st.download_button(
                "Unduh sampel audit label (CSV)",
                (OUTPUT_DIR / "label_audit_sample.csv").read_bytes(),
                file_name="label_audit_sample.csv",
                mime="text/csv",
                key="dl_label_audit_csv",
                **_W_DOWNLOAD,
            )
        audit_upload = st.file_uploader(
            "Upload Sampel Audit Label yang Sudah Diisi (.csv / .xlsx)",
            type=["csv", "xlsx"],
            key="label_audit_upload",
        )
        if audit_upload is not None:
            try:
                uploaded_audit = read_uploaded_table(audit_upload)
                required_audit_cols = {"reviewId", "manual_issue_category", "manual_severity_level", "reviewed"}
                missing_audit_cols = sorted(required_audit_cols - set(uploaded_audit.columns))
                if missing_audit_cols:
                    st.error(f"Kolom wajib tidak ditemukan pada file audit: {', '.join(missing_audit_cols)}")
                else:
                    reviewed_mask = uploaded_audit["reviewed"].astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y", "ya"})
                    st.caption(f"Baris terbaca: **{len(uploaded_audit):,}** · Baris `reviewed=true`: **{int(reviewed_mask.sum()):,}**")
                    st.dataframe(uploaded_audit.head(10), hide_index=True, **_W_DATAFRAME)
                    if st.button("Simpan & Evaluasi Audit Label Sekarang", type="primary", key="btn_save_label_audit", **_W_BUTTON):
                        new_audit = merge_and_evaluate_uploaded_audit(uploaded_audit, OUTPUT_DIR, cfg)
                        st.cache_data.clear()
                        if new_audit.get("passed"):
                            st.success(
                                f"Audit label lulus! Issue: {new_audit.get('agreement_issue_category', 0):.1%} · "
                                f"Severity: {new_audit.get('agreement_severity_level', 0):.1%}"
                            )
                        else:
                            st.warning(f"Audit tersimpan (status: {new_audit.get('status')}): {new_audit.get('reason')}")
                        st.rerun()
            except Exception as exc:
                st.error(f"Gagal memproses file audit label: {exc}")
        st.caption(
            "Label tambahan pada dataset tidak digunakan sebagai ground truth untuk clustering atau summarization. "
            "Nama pengguna dan gambar profil tidak dipakai dalam pipeline/dashboard."
        )


# ---------------------------------------------------------------------------
# App entry layout & navigation
# ---------------------------------------------------------------------------
st.markdown('<div class="hero"><h1>Kredivo Review Intelligence</h1><p>Topic discovery · Extractive summarization · Evidence-based evaluation</p></div>', unsafe_allow_html=True)

cfg = load_config()
status = read_json("run_status.json")
cfg["selected_model"] = (
    read_json("model_selection.json").get("selected_model")
    or cfg.get("selected_summary_model", "TextRank + MMR")
)
cfg["embedding_model"] = status.get("embedding_model") or cfg.get("embedding_model")
topics = read_csv("topics.csv")
keywords = read_csv("topic_keywords_ctfidf.csv")
sources = read_csv("summary_sources.csv")
summaries = read_csv("summaries.csv")
reviews = read_csv("reviews_assigned.csv")
quality = read_json("data_quality_report.json")
audit = read_json(
    "label_audit_status.json",
    {"passed": False, "status": "not_audited", "reason": "Audit belum dijalankan."},
)

PAGES = [
    "Overview",
    "Dataset Manager",
    "Topic Explorer",
    "Analyze New Reviews",
    "Review Explorer & Data Audit",
    "Pipeline Audit & Gap Analysis",
]

with st.sidebar:
    # --------------------------------------------------------------------------
    # Navigasi Halaman & Kontrol Eksekusi Pipeline di Sidebar
    # --------------------------------------------------------------------------
    st.header("Workspace")
    page = st.radio("Pilih Halaman", PAGES, key="nav_page")
    st.divider()
    st.header("Kontrol Pipeline")
    st.caption(f"Dataset aktif: `{cfg.get('dataset_path', 'data/kredivo_reviews_50k.csv')}`")
    st.caption(
        "Pipeline utama langsung mengeksekusi 1 arsitektur pemenang hasil evaluasi luar sistem (tanpa perbandingan ulang)."
    )
    if st.button("Jalankan Pipeline NLP", type="primary", **_W_BUTTON):
        try:
            with st.spinner("Menjalankan audit data, BERTopic, dan extractive summarization..."):
                run_res = run_pipeline()
            st.session_state.pop("new_review_analysis", None)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Pipeline selesai.")
            st.json(run_res)
            st.rerun()
        except Exception as exc:
            st.error(f"Pipeline gagal: {exc}")
            st.exception(exc)

    st.divider()
    model_ready = (OUTPUT_DIR / "bertopic_model").exists()
    emb_short = str(cfg.get("embedding_model") or "").split("/")[-1]
    st.caption(f"Artifact BERTopic: {'Tersedia' if model_ready else 'Belum tersedia'}")
    st.caption(f"Audit Severity: {'Lulus' if audit.get('passed') else 'Belum lulus'}")
    eval_info = get_evaluation_status_summary(OUTPUT_DIR)
    st.caption(f"Embedding aktif: {emb_short or '-'}")
    st.caption(f"Model terpilih: {cfg.get('selected_model') or 'TextRank + MMR'}")
    st.caption(f"Evaluasi ROUGE: {'Tersedia' if eval_info['rouge_available'] else 'Menunggu reference summary'}")

if topics.empty and page == "Overview":
    st.header("Overview · Data awal")
    initial = read_json("offline_sample_metadata.json").get("data_audit", {})
    if initial:
        c1, c2, c3 = st.columns(3)
        c1.metric("Ulasan CSV", f"{initial['raw_rows']:,}")
        c2.metric("Duplikat teks persis", f"{initial['exact_duplicate_content_extra']:,}")
        c3.metric("Dokumen unik informatif", f"{initial['informative_unique_normalized']:,}")
        st.caption("Audit awal CSV. Distribusi topik dan model produksi belum tersedia.")
    st.info("Jalankan Pipeline NLP dari sidebar untuk menghasilkan topik dan ringkasan.")
    st.stop()

if topics.empty and page not in ["Analyze New Reviews", "Dataset Manager", "Pipeline Audit & Gap Analysis"]:
    st.info(
        "Belum ada hasil pipeline. Pilih tombol **Jalankan Pipeline NLP** di panel kiri atau jalankan `python scripts/run_pipeline.py` dari folder proyek."
    )
    st.stop()

if page == "Overview":
    render_overview(status, quality, topics, summaries, cfg)
elif page == "Dataset Manager":
    render_dataset_manager()
elif page == "Pipeline Audit & Gap Analysis":
    render_pipeline_gap_analysis()
elif page == "Topic Explorer":
    if not cfg.get("selected_model") or summaries.empty or sources.empty:
        st.warning("Ringkasan model terpilih belum tersedia. Jalankan Pipeline NLP terlebih dahulu.")
    else:
        render_topic_explorer(topics, keywords, summaries, sources, reviews, audit)
elif page == "Analyze New Reviews":
    render_analyze_new_reviews(topics, keywords, cfg)
elif page == "Review Explorer & Data Audit":
    render_review_explorer_and_audit(reviews, topics, quality, audit)
