# ==============================================================================
# Modul evaluasi resmi berbasis ringkasan rujukan manusia (Gold Reference):
# Mengelola pembuatan template anotasi, perhitungan ROUGE-1/2/L, char n-gram F1,
# BERTScore, ablasi panjang kalimat, hingga tabel best/worst error analysis.
# ==============================================================================
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .summarization import summarize_topic, build_summary_texts, MODEL_NAMES


def create_reference_templates(assignments: pd.DataFrame, topics: pd.DataFrame, output_dir: Path, cfg: dict) -> None:
    """Buat lembar kerja anotasi manusia; kolom reference_summary sengaja dikosongkan."""
    # Ambil hanya topik terbesar dari split test (bukan train/val) untuk menjaga integritas holdout
    refs_path = output_dir / "reference_summaries_template.csv"
    examples_path = output_dir / "reference_examples.csv"
    test_docs = assignments[(assignments["topic_split"] == "test") & (assignments["topic_id"] >= 0)].copy()
    test_sizes = test_docs.groupby("topic_id").size().sort_values(ascending=False)
    chosen_topics = test_sizes.head(int(cfg["reference_topics"])).index.tolist()
    label_map = topics.set_index("topic_id")["topic_label"].to_dict() if not topics.empty else {}
    existing = pd.read_csv(refs_path, keep_default_na=False) if refs_path.exists() else pd.DataFrame()
    existing_map = {int(r.topic_id): r._asdict() for r in existing.itertuples(index=False)} if not existing.empty else {}
    rows, example_rows = [], []
    for tid in chosen_topics:
        group = test_docs[test_docs["topic_id"] == tid].copy()
        # Sampel deterministik dan bervariasi; tidak membuat ringkasan acuan otomatis.
        take = min(int(cfg["reference_examples_per_topic"]), len(group))
        examples = group.sample(n=take, random_state=int(cfg["random_state"]) + int(tid) + 100).sort_values("doc_id")
        ref_ids = []
        for row in examples.itertuples(index=False):
            try: ids = json.loads(row.source_review_ids)
            except Exception: ids = []
            if ids:
                rid = str(ids[0])
                ref_ids.append(rid)
                example_rows.append({"topic_id": int(tid), "doc_id": str(row.doc_id), "reviewId": rid, "content": row.content, "duplicate_count": int(row.duplicate_count)})
        old = existing_map.get(int(tid), {})
        evaluation_doc_ids = json.dumps(examples["doc_id"].astype(str).tolist(), ensure_ascii=False)
        same_evaluation_sample = str(old.get("evaluation_doc_ids", "")) == evaluation_doc_ids
        rows.append({
            "topic_id": int(tid),
            "topic_label": str(label_map.get(int(tid), "")),
            "test_unique_review_count": int(len(group)),
            "representative_review_ids": " | ".join(ref_ids),
            # Evaluasi memakai dokumen contoh yang sama persis dengan yang dibaca anotator.
            "evaluation_doc_ids": evaluation_doc_ids,
            "reference_summary": str(old.get("reference_summary", "")) if same_evaluation_sample else "",
            "annotator": str(old.get("annotator", "")) if same_evaluation_sample else "",
            "adjudicator": str(old.get("adjudicator", "")) if same_evaluation_sample else "",
            "annotation_notes": str(old.get("annotation_notes", "")) if same_evaluation_sample else "",
        })
    new_refs = pd.DataFrame(rows)
    # Pertahankan ringkasan manual yang telah diisi saat pipeline dijalankan ulang.
    new_refs.to_csv(refs_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(example_rows).to_csv(examples_path, index=False, encoding="utf-8-sig")

    # Template penilaian manusia untuk kualitas semantik dan faithfulness.
    human_path = output_dir / "human_evaluation_template.csv"
    human_rows = []
    for tid in chosen_topics:
        for model_name in MODEL_NAMES:
            human_rows.append({
                "topic_id": int(tid), "model": model_name,
                "summary_sentences": int(cfg.get("summary_sentences", 5)),
                "evaluation_doc_ids": "", "reference_summary": "", "prediction": "",
                "output_fingerprint": "",
                "groundedness_1_to_5": "", "faithfulness_1_to_5": "",
                "relevance_1_to_5": "", "coherence_1_to_5": "",
                "non_redundancy_1_to_5": "", "topic_alignment_1_to_5": "",
                "reviewer": "", "notes": ""
            })
    if not human_path.exists():
        pd.DataFrame(human_rows).to_csv(human_path, index=False, encoding="utf-8-sig")



def create_topic_quality_template(assignments: pd.DataFrame, topics: pd.DataFrame, output_dir: Path, cfg: dict) -> None:
    """Prepare a human inspection sheet from validation documents only.

    The examples help reviewers judge whether each cluster is coherent and whether
    its c-TF-IDF keywords represent the reviews. This template is not an automatic
    topic-quality score and must be completed by humans.
    """
    path = output_dir / "topic_quality_review_template.csv"
    validation = assignments[(assignments["topic_split"] == "validation") & (assignments["topic_id"] >= 0)].copy()
    if validation.empty:
        return
    ranked = topics[topics["topic_id"] >= 0].copy()
    validation_counts = validation.groupby("topic_id").size()
    ranked["_validation_count"] = ranked["topic_id"].map(validation_counts).fillna(0).astype(int)
    ranked = ranked[ranked["_validation_count"] > 0].sort_values("_validation_count", ascending=False)
    topic_ids = ranked.head(int(cfg.get("reference_topics", 30)))["topic_id"].astype(int).tolist()
    labels = topics.set_index("topic_id")["topic_label"].to_dict() if "topic_label" in topics else {}
    keywords = topics.set_index("topic_id")["keywords"].to_dict() if "keywords" in topics else {}
    old = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()
    old_map = {int(r.topic_id): r._asdict() for r in old.itertuples(index=False)} if not old.empty else {}
    rows = []
    for tid in topic_ids:
        group = validation[validation["topic_id"] == tid]
        if group.empty:
            continue
        take = min(5, len(group))
        examples = group.sample(n=take, random_state=int(cfg["random_state"]) + tid + 500).sort_values("doc_id")
        snippets = []
        review_ids = []
        for row in examples.itertuples(index=False):
            try:
                ids = json.loads(row.source_review_ids)
            except Exception:
                ids = []
            review_id = str(ids[0]) if ids else str(row.doc_id)
            review_ids.append(review_id)
            snippets.append(f"[{review_id}] {row.content}")
        previous = old_map.get(tid, {})
        current_review_ids = " | ".join(review_ids)
        current_label = str(labels.get(tid, ""))
        current_keywords = str(keywords.get(tid, ""))
        import hashlib
        fingerprint = hashlib.sha256("|".join([current_label, current_keywords, current_review_ids]).encode("utf-8")).hexdigest()
        same_topic_sample = str(previous.get("topic_fingerprint", "")) == fingerprint
        rows.append({
            "topic_id": int(tid),
            "topic_label_auto": current_label,
            "ctfidf_keywords": current_keywords,
            "validation_document_count": int(len(group)),
            "sample_review_ids": current_review_ids,
            "sample_reviews": "\n---\n".join(snippets),
            "topic_fingerprint": fingerprint,
            "human_topic_coherence_1_to_5": str(previous.get("human_topic_coherence_1_to_5", "")) if same_topic_sample else "",
            "human_keyword_relevance_1_to_5": str(previous.get("human_keyword_relevance_1_to_5", "")) if same_topic_sample else "",
            "is_mixed_topic": str(previous.get("is_mixed_topic", "")) if same_topic_sample else "",
            "reviewer": str(previous.get("reviewer", "")) if same_topic_sample else "",
            "notes": str(previous.get("notes", "")) if same_topic_sample else "",
        })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _character_f1(reference: str, prediction: str) -> float:
    # Hitung kemiripan karakter n-gram (n=1..6) sebagai metrik pelengkap ROUGE untuk teks ber-typo
    from collections import Counter
    from .preprocessing import topic_text
    scores = []
    for n in (1, 2, 3, 4, 5, 6):
        a, b = topic_text(reference), topic_text(prediction)
        x, y = Counter(a[i:i+n] for i in range(len(a)-n+1)), Counter(b[i:i+n] for i in range(len(b)-n+1))
        overlap = sum((x & y).values())
        if sum(x.values()) + sum(y.values()):
            scores.append(2*overlap / (sum(x.values()) + sum(y.values())))
    return float(np.mean(scores)) if scores else 0.0


def _rouge_scores(reference: str, prediction: str) -> dict:
    # Evaluasi F1-measure ROUGE-1, ROUGE-2, dan ROUGE-L terhadap reference_summary manusia
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise RuntimeError("Library rouge-score belum tersedia. Jalankan pip install -r requirements.txt.") from exc
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = scorer.score(str(reference), str(prediction))
    return {name: float(scores[name].fmeasure) for name in ["rouge1", "rouge2", "rougeL"]}


def _update_human_evaluation_template(predictions: pd.DataFrame, refs: pd.DataFrame,
                                      output_dir: Path) -> None:
    """Attach the exact held-out prediction to the manual scoring sheet.

    Existing human scores are preserved only when the prediction fingerprint is
    unchanged. Re-running with different model output clears stale ratings.
    """
    import hashlib
    path = output_dir / "human_evaluation_template.csv"
    old = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()
    old_map = {}
    if not old.empty and {"topic_id", "model"}.issubset(old.columns):
        old_map = {(int(row.topic_id), str(row.model)): row._asdict() for row in old.itertuples(index=False)}
    ref_ids = {}
    for row in refs.itertuples(index=False):
        ref_ids[int(row.topic_id)] = str(getattr(row, "evaluation_doc_ids", ""))

    score_columns = [
        "groundedness_1_to_5", "faithfulness_1_to_5", "relevance_1_to_5",
        "coherence_1_to_5", "non_redundancy_1_to_5", "topic_alignment_1_to_5",
    ]
    rows = []
    for row in predictions.itertuples(index=False):
        tid, model = int(row.topic_id), str(row.model)
        evaluation_doc_ids = ref_ids.get(tid, "")
        fingerprint_payload = "|".join([
            str(tid), model, str(int(row.summary_sentences)), evaluation_doc_ids,
            str(row.prediction), str(row.reference),
        ])
        fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
        previous = old_map.get((tid, model), {})
        same_output = str(previous.get("output_fingerprint", "")) == fingerprint
        record = {
            "topic_id": tid, "model": model,
            "summary_sentences": int(row.summary_sentences),
            "evaluation_doc_ids": evaluation_doc_ids,
            "reference_summary": str(row.reference),
            "prediction": str(row.prediction),
            "output_fingerprint": fingerprint,
        }
        for column in score_columns + ["reviewer", "notes"]:
            record[column] = str(previous.get(column, "")) if same_output else ""
        rows.append(record)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _human_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, keep_default_na=False)
    score_cols = [
        "groundedness_1_to_5", "faithfulness_1_to_5", "relevance_1_to_5",
        "coherence_1_to_5", "non_redundancy_1_to_5", "topic_alignment_1_to_5",
    ]
    for c in score_cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _add_bertscore(predictions: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, str]:
    """Add multilingual BERTScore F1 when the optional dependency is available."""
    if predictions.empty:
        predictions["bertscore_f1"] = np.nan
        return predictions, "no_predictions"
    try:
        from bert_score import score as bertscore
        precision, recall, f1 = bertscore(
            predictions["prediction"].astype(str).tolist(),
            predictions["reference"].astype(str).tolist(),
            model_type=str(cfg.get("bertscore_model", "bert-base-multilingual-cased")),
            lang="id", verbose=False,
        )
        predictions["bertscore_f1"] = f1.detach().cpu().numpy().astype(float)
        return predictions, "completed"
    except ImportError:
        predictions["bertscore_f1"] = np.nan
        return predictions, "dependency_missing_install_bert_score"
    except Exception as exc:
        predictions["bertscore_f1"] = np.nan
        return predictions, f"unavailable: {type(exc).__name__}: {exc}"


def run_evaluation(assignments: pd.DataFrame, topics: pd.DataFrame, keywords: pd.DataFrame,
                   output_dir: Path, cfg: dict, embedding_model=None) -> dict:
    # Mode fail-closed: abaikan evaluasi ROUGE jika reference_summary manusia masih kosong semua
    refs_path = output_dir / "reference_summaries_template.csv"
    if not refs_path.exists():
        return {"status": "awaiting_reference_summaries", "evaluated_topics": 0}
    refs = pd.read_csv(refs_path, keep_default_na=False)
    refs["reference_summary"] = refs["reference_summary"].astype(str).str.strip()
    refs = refs[refs["reference_summary"].ne("")].copy()
    if refs.empty:
        # Simpan keluaran evaluasi kosong dan bersihkan penilaian manusia yang sudah
        # tidak terikat pada reference/test sample yang aktif.
        pd.DataFrame(columns=["model", "rouge1", "rouge2", "rougeL", "keyword_coverage", "redundancy", "source_traceability_rate", "processing_seconds_mean"]).to_csv(output_dir / "evaluation_comparison.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "evaluation_predictions.csv", index=False)
        human_path = output_dir / "human_evaluation_template.csv"
        if human_path.exists():
            human = pd.read_csv(human_path, keep_default_na=False)
            for column in ["evaluation_doc_ids", "reference_summary", "prediction", "output_fingerprint", "groundedness_1_to_5", "faithfulness_1_to_5", "relevance_1_to_5", "coherence_1_to_5", "non_redundancy_1_to_5", "topic_alignment_1_to_5", "reviewer", "notes"]:
                if column in human:
                    human[column] = ""
            human.to_csv(human_path, index=False, encoding="utf-8-sig")
        return {"status": "awaiting_reference_summaries", "evaluated_topics": 0,
                "message": "Isi reference_summary dengan ringkasan yang ditulis manusia; jangan gunakan keluaran model sebagai referensi."}

    # Pastikan hanya dokumen uji yang persis tercantum di evaluation_doc_ids yang dievaluasi (fail-closed)
    test_docs = assignments[(assignments["topic_split"] == "test") & (assignments["topic_id"] >= 0)].copy()
    keyword_map = keywords.set_index("topic_id")["keywords"].to_dict() if not keywords.empty else {}
    pred_rows, ablation_rows = [], []
    base_budget = int(cfg.get("summary_sentences", 5))
    for ref in refs.itertuples(index=False):
        tid = int(ref.topic_id)
        topic_docs = test_docs[test_docs["topic_id"] == tid].copy()
        raw_eval_ids = str(getattr(ref, "evaluation_doc_ids", "")).strip()
        if not raw_eval_ids:
            raise ValueError(f"evaluation_doc_ids kosong untuk topic_id={tid}; evaluasi dihentikan agar tidak diam-diam memakai seluruh test topic.")
        try:
            parsed_ids = json.loads(raw_eval_ids)
            if not isinstance(parsed_ids, list) or not parsed_ids:
                raise ValueError("harus berupa JSON list yang tidak kosong")
            eval_doc_ids = set(str(x) for x in parsed_ids)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"evaluation_doc_ids tidak valid untuk topic_id={tid}: {raw_eval_ids}") from exc
        available_ids = set(topic_docs["doc_id"].astype(str))
        missing_ids = eval_doc_ids - available_ids
        if missing_ids:
            raise ValueError(f"evaluation_doc_ids untuk topic_id={tid} memuat {len(missing_ids)} dokumen yang bukan bagian test topic ini.")
        topic_docs = topic_docs[topic_docs["doc_id"].astype(str).isin(eval_doc_ids)].copy()
        if topic_docs.empty:
            raise ValueError(f"Tidak ada dokumen uji yang cocok untuk topic_id={tid}.")
        kw = [x.strip() for x in str(keyword_map.get(tid, "")).split("|") if x.strip()]
        for budget in sorted(set([1, 2, 3, base_budget])):
            sources, metrics = summarize_topic(
                topic_docs, n_sentences=budget, mmr_lambda=float(cfg["mmr_lambda"]),
                keywords=kw, topic_id=tid,
                textrank_neighbors=int(cfg.get("textrank_neighbors", 15)),
                embedding_model=embedding_model,
                embedding_model_name=str(cfg.get("embedding_model", "")),
                max_summary_words=int(cfg.get("summary_word_budget", 90)),
                topic_alignment_min_similarity=float(cfg.get("topic_alignment_min_similarity", 0.20)),
            )
            summaries = build_summary_texts(sources)
            for row in summaries.itertuples(index=False):
                rouge = _rouge_scores(str(ref.reference_summary), str(row.summary))
                met = metrics.get(row.model, {})
                record = {
                    "topic_id": tid, "topic_label": str(getattr(ref, "topic_label", "")),
                    "model": row.model, "summary_sentences": int(budget),
                    "prediction": str(row.summary), "reference": str(ref.reference_summary),
                    "test_unique_review_count": int(len(topic_docs)),
                    "source_review_count": int(topic_docs["source_review_count"].sum()),
                    "keyword_coverage": float(met.get("keyword_coverage", 0.0)),
                    "topic_alignment": float(met.get("topic_alignment", 0.0)),
                    "redundancy": float(met.get("redundancy", 0.0)),
                    "source_traceability_rate": float(met.get("source_traceability_rate", 0.0)),
                    "processing_seconds": float(met.get("processing_seconds", 0.0)),
                    "character_ngram_f1": _character_f1(str(ref.reference_summary), str(row.summary)),
                    "candidate_coverage": float(met.get("candidate_coverage", 0.0)),
                    "compression_ratio": float(met.get("compression_ratio", 0.0)),
                    **rouge,
                }
                if budget == base_budget:
                    pred_rows.append(record)
                ablation_rows.append(record)

    predictions = pd.DataFrame(pred_rows)
    ablation = pd.DataFrame(ablation_rows)
    predictions, bertscore_status = _add_bertscore(predictions, cfg)
    if not predictions.empty:
        _update_human_evaluation_template(predictions, refs, output_dir)
    predictions.to_csv(output_dir / "evaluation_predictions.csv", index=False, encoding="utf-8-sig")
    ablation.to_csv(output_dir / "summary_length_ablation.csv", index=False, encoding="utf-8-sig")
    if predictions.empty:
        return {"status": "no_evaluable_topics", "evaluated_topics": 0}

    human = _human_scores(output_dir / "human_evaluation_template.csv")
    if not human.empty:
        human_cols = [c for c in ["groundedness_1_to_5", "faithfulness_1_to_5", "relevance_1_to_5", "coherence_1_to_5", "non_redundancy_1_to_5", "topic_alignment_1_to_5"] if c in human]
        has_manual_scores = bool(human[human_cols].notna().any(axis=None)) if human_cols else False
        if human_cols and has_manual_scores:
            human_agg = human.groupby(["topic_id", "model"], as_index=False)[human_cols].mean()
            predictions = predictions.merge(human_agg, on=["topic_id", "model"], how="left")
            predictions.to_csv(output_dir / "evaluation_predictions.csv", index=False, encoding="utf-8-sig")

    comparison = predictions.groupby("model", as_index=False).agg(
        evaluated_topics=("topic_id", "nunique"),
        ROUGE_1=("rouge1", "mean"), ROUGE_2=("rouge2", "mean"), ROUGE_L=("rougeL", "mean"),
        keyword_coverage=("keyword_coverage", "mean"), topic_alignment=("topic_alignment", "mean"),
        redundancy=("redundancy", "mean"),
        source_traceability_rate=("source_traceability_rate", "mean"), processing_seconds_mean=("processing_seconds", "mean"),
    )
    if "character_ngram_f1" in predictions:
        for c in ["character_ngram_f1", "candidate_coverage", "compression_ratio", "bertscore_f1"]:
            comparison[c] = predictions.groupby("model")[c].mean().reindex(comparison["model"]).to_numpy()
    if not human.empty:
        for c in ["groundedness_1_to_5", "faithfulness_1_to_5", "relevance_1_to_5", "coherence_1_to_5", "non_redundancy_1_to_5", "topic_alignment_1_to_5"]:
            if c in predictions and predictions[c].notna().any():
                comparison[c] = predictions.groupby("model")[c].mean().reindex(comparison["model"]).to_numpy()
    comparison.to_csv(output_dir / "evaluation_comparison.csv", index=False, encoding="utf-8-sig")

    if not ablation.empty:
        ablation_summary = ablation.groupby(["model", "summary_sentences"], as_index=False).agg(
            ROUGE_1=("rouge1", "mean"), ROUGE_2=("rouge2", "mean"), ROUGE_L=("rougeL", "mean"),
            keyword_coverage=("keyword_coverage", "mean"), redundancy=("redundancy", "mean"),
            processing_seconds_mean=("processing_seconds", "mean"),
        )
        ablation_summary.to_csv(output_dir / "summary_length_ablation_comparison.csv", index=False, encoding="utf-8-sig")

    # 3 kasus terbaik dan terburuk per metode untuk dibahas pada error analysis.
    cases = []
    for model_name, group in predictions.groupby("model"):
        for label, selected in [("worst", group.nsmallest(3, "rougeL")), ("best", group.nlargest(3, "rougeL"))]:
            for row in selected.itertuples(index=False):
                cases.append({**row._asdict(), "case_type": label, "error_reason": "", "reviewer_notes": ""})
    pd.DataFrame(cases).to_csv(output_dir / "error_analysis_cases.csv", index=False, encoding="utf-8-sig")

    return {
        "status": "completed",
        "evaluated_topics": int(predictions["topic_id"].nunique()),
        "reference_rows": int(len(predictions)),
        "summary_sentences": base_budget,
        "bertscore_status": bertscore_status,
    }


def merge_uploaded_reference_summaries(uploaded_df: pd.DataFrame, output_dir: Path) -> tuple[Path, int]:
    """Merge human-written reference summaries from an uploaded CSV/XLSX into the active template."""
    refs_path = output_dir / "reference_summaries_template.csv"
    if not refs_path.exists() or refs_path.stat().st_size == 0:
        raise FileNotFoundError(
            "Template outputs/reference_summaries_template.csv belum tersedia. Jalankan pipeline utama terlebih dahulu."
        )
    if uploaded_df is None or uploaded_df.empty:
        raise ValueError("File reference summary kosong.")
    missing = [col for col in ("topic_id", "reference_summary") if col not in uploaded_df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file upload: {', '.join(missing)}")

    base = pd.read_csv(refs_path, keep_default_na=False)
    base_ids = pd.to_numeric(base["topic_id"], errors="coerce")
    base = base.loc[base_ids.notna()].copy()
    base["topic_id"] = base_ids.loc[base_ids.notna()].astype(int)

    up = uploaded_df.copy()
    up_ids = pd.to_numeric(up["topic_id"], errors="coerce")
    up = up.loc[up_ids.notna()].copy()
    if up.empty:
        raise ValueError("Tidak ada baris dengan topic_id numerik yang valid pada file upload.")
    up["topic_id"] = up_ids.loc[up_ids.notna()].astype(int)
    up = up.drop_duplicates("topic_id", keep="last").set_index("topic_id")

    editable_cols = [c for c in ("reference_summary", "annotator", "adjudicator", "annotation_notes") if c in up.columns]
    for col in editable_cols:
        if col not in base.columns:
            base[col] = ""
        mapped = base["topic_id"].map(
            {int(tid): ("" if pd.isna(val) else str(val).strip()) for tid, val in up[col].items()}
        )
        matched = mapped.notna()
        base.loc[matched, col] = mapped.loc[matched].astype(str)

    base.to_csv(refs_path, index=False, encoding="utf-8-sig")
    filled_count = int(base["reference_summary"].astype(str).str.strip().ne("").sum())
    return refs_path, filled_count


def reevaluate_from_saved_outputs(output_dir: Path, cfg: dict, embedding_model=None) -> dict:
    """Re-run ROUGE, ablation, and error analysis directly from saved evaluation topic outputs."""
    required = [
        "evaluation_document_topic_assignments.csv",
        "evaluation_topics.csv",
        "evaluation_topic_keywords_ctfidf.csv",
    ]
    missing = [name for name in required if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Artifact evaluasi belum lengkap ({', '.join(missing)}). Jalankan pipeline utama terlebih dahulu."
        )

    assignments = pd.read_csv(output_dir / "evaluation_document_topic_assignments.csv", keep_default_na=False, low_memory=False)
    assignments["topic_id"] = pd.to_numeric(assignments["topic_id"], errors="coerce").fillna(-1).astype(int)
    if "source_review_count" in assignments.columns:
        assignments["source_review_count"] = pd.to_numeric(assignments["source_review_count"], errors="coerce").fillna(1).astype(int)
    topics = pd.read_csv(output_dir / "evaluation_topics.csv", keep_default_na=False)
    topics["topic_id"] = pd.to_numeric(topics["topic_id"], errors="coerce").fillna(-1).astype(int)
    keywords = pd.read_csv(output_dir / "evaluation_topic_keywords_ctfidf.csv", keep_default_na=False)
    keywords["topic_id"] = pd.to_numeric(keywords["topic_id"], errors="coerce").fillna(-1).astype(int)

    eval_status = run_evaluation(assignments, topics, keywords, output_dir, cfg, embedding_model=embedding_model)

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
        run_status["evaluation"] = eval_status
        if gap_findings is not None:
            run_status["pipeline_gap_findings"] = gap_findings
        run_status_path.write_text(json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8")

    return eval_status
