"""Controlled BERTopic embedding-architecture comparison.

The model is selected on validation only. Test metrics are reported separately.
Conventional accuracy is computed only when manually reviewed labels exist.
"""
# ==============================================================================
# Benchmark komparatif kandidat Sentence Transformer embedding pada BERTopic:
# Seleksi model terbaik hanya memakai split validation; split test dipakai untuk
# pelaporan objektif (tanpa memengaruhi pemilihan model).
# ==============================================================================
from __future__ import annotations

import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score,
    precision_score, recall_score, silhouette_score, v_measure_score,
)
from sklearn.svm import LinearSVC

from .topics import _build_model, _encode_for_model
from .preprocessing import topic_text, tokenize_id


def dataset_fingerprint(docs: pd.DataFrame, cfg: dict | None = None) -> str:
    # Sidik jari SHA-256 dataset & parameter eksperimen untuk memastikan benchmark tidak stale
    fields = ["doc_id", "manual_issue_category_mode", "manual_sentiment_mode", "issue_category_mode", "first_seen_at"]
    available = [field for field in fields if field in docs]
    if available:
        ordered = docs[available].fillna("").astype(str).sort_values("doc_id" if "doc_id" in available else available[0])
        payload = ordered.to_csv(index=False, header=True)
    else:
        payload = str(len(docs))
    if cfg is not None:
        experiment_fields = [
            "embedding_candidates", "validation_size", "test_size", "random_state",
            "min_topic_size", "umap_n_neighbors", "umap_n_components",
            "embedding_benchmark_max_fit_docs", "embedding_benchmark_eval_docs",
            "embedding_batch_size", "device", "transform_batch_size", "max_fit_docs",
        ]
        experiment = {key: cfg.get(key) for key in experiment_fields}
        payload += "\nCONFIG\n" + json.dumps(experiment, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_indices(docs: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    # Pembagian kronologis train/validation/test jika kolom tanggal >=80% terisi
    n = len(docs)
    rng = np.random.default_rng(int(cfg.get("random_state", 42)))
    if "first_seen_at" in docs:
        dates = pd.to_datetime(docs["first_seen_at"], errors="coerce", format="mixed")
        if dates.notna().mean() >= 0.80:
            values = dates.fillna(dates.median()).astype("int64").to_numpy()
            order = np.argsort(values, kind="stable")
            strategy = "chronological_group_split"
        else:
            order = rng.permutation(n)
            strategy = "random_group_split_fallback_missing_dates"
    else:
        order = rng.permutation(n)
        strategy = "random_group_split_no_date_column"
    test_n = max(1, int(round(n * float(cfg.get("test_size", 0.15)))))
    val_n = max(1, int(round(n * float(cfg.get("validation_size", 0.15)))))
    if test_n + val_n >= n:
        raise ValueError("Dataset terlalu kecil untuk train/validation/test split.")
    test_idx = order[-test_n:]
    val_idx = order[-(test_n + val_n):-test_n]
    train_idx = order[:-(test_n + val_n)]
    return train_idx, val_idx, test_idx, strategy


def _window_cooccurrence(tokenized: list[list[str]], vocab: set[str], window_size: int) -> tuple[int, dict[str, set[int]]]:
    """Count sliding-window appearances for unigram and bigram topic terms."""
    term_windows: dict[str, set[int]] = {term: set() for term in vocab}
    has_multiword = any(" " in term for term in vocab)
    window_id = 0
    for tokens in tokenized:
        if not tokens:
            continue
        if len(tokens) <= window_size:
            windows = [tokens]
        else:
            windows = [tokens[i:i + window_size] for i in range(len(tokens) - window_size + 1)]
        for win in windows:
            seen = set(win)
            if has_multiword:
                seen.update(f"{win[i]} {win[i + 1]}" for i in range(len(win) - 1))
            for term in seen & vocab:
                term_windows[term].add(window_id)
            window_id += 1
    return window_id, term_windows


def _npmi(term_a: str, term_b: str, term_windows: dict[str, set[int]], total_windows: int, eps: float = 1e-12) -> float:
    import math
    if total_windows <= 0:
        return 0.0
    win_a = term_windows.get(term_a, set())
    win_b = term_windows.get(term_b, set())
    p_a = len(win_a) / total_windows
    p_b = len(win_b) / total_windows
    p_ab = len(win_a & win_b) / total_windows
    denom = -math.log(p_ab + eps)
    if denom == 0.0:
        return 0.0
    return float(math.log((p_ab + eps) / (p_a * p_b + eps)) / denom)


def _fallback_coherence_metrics(topic_words: list[list[str]], tokenized: list[list[str]]) -> tuple[float, float]:
    """Dependency-free C_V and C_NPMI coherence for environments without gensim (e.g. Python 3.14+)."""
    vocab = {word for words in topic_words for word in words}
    if not vocab or not tokenized:
        return float("nan"), float("nan")

    n_npmi, win_npmi = _window_cooccurrence(tokenized, vocab, window_size=10)
    n_cv, win_cv = _window_cooccurrence(tokenized, vocab, window_size=110)

    npmi_scores: list[float] = []
    cv_scores: list[float] = []
    for words in topic_words:
        present_npmi = [w for w in words if win_npmi.get(w)]
        if len(present_npmi) >= 2 and n_npmi > 0:
            pair_vals = [
                _npmi(present_npmi[i], present_npmi[j], win_npmi, n_npmi)
                for i in range(len(present_npmi))
                for j in range(i + 1, len(present_npmi))
            ]
            if pair_vals:
                npmi_scores.append(float(np.mean(pair_vals)))

        present_cv = [w for w in words if win_cv.get(w)]
        if len(present_cv) >= 2 and n_cv > 0:
            m = len(present_cv)
            mat = np.ones((m, m), dtype=float)
            for i in range(m):
                for j in range(i + 1, m):
                    val = _npmi(present_cv[i], present_cv[j], win_cv, n_cv)
                    mat[i, j] = val
                    mat[j, i] = val
            topic_vec = mat.sum(axis=0)
            topic_norm = float(np.linalg.norm(topic_vec))
            if topic_norm > 0:
                word_sims = []
                for i in range(m):
                    w_norm = float(np.linalg.norm(mat[i]))
                    if w_norm > 0:
                        word_sims.append(float(np.dot(mat[i], topic_vec) / (w_norm * topic_norm)))
                if word_sims:
                    cv_scores.append(float(np.mean(word_sims)))

    cv = float(np.mean(cv_scores)) if cv_scores else float("nan")
    npmi = float(np.mean(npmi_scores)) if npmi_scores else float("nan")
    return cv, npmi


def _coherence_metrics(model, validation_texts: list[str]) -> tuple[float, float, float]:
    # Hitung C_V, C_NPMI (pakai gensim jika tersedia, atau fallback internal untuk Python 3.14+), & Topic Diversity
    topic_words = []
    for topic_id in sorted(set(model.get_topics()) - {-1}):
        terms = model.get_topic(int(topic_id)) or []
        words = [str(word) for word, _ in terms[:10] if str(word).strip()]
        if words:
            topic_words.append(words)
    if not topic_words:
        return float("nan"), float("nan"), 0.0
    all_words = [word for topic in topic_words for word in topic]
    diversity = len(set(all_words)) / max(1, len(all_words))

    tokenized = [tokenize_id(text, remove_stopwords=True) for text in validation_texts]
    tokenized = [tokens for tokens in tokenized if tokens]
    if not tokenized:
        return float("nan"), float("nan"), float(diversity)

    cv, npmi = float("nan"), float("nan")
    try:
        from gensim.corpora import Dictionary
        from gensim.models import CoherenceModel
        dictionary = Dictionary(tokenized)
        if len(dictionary) > 0:
            cv = float(CoherenceModel(topics=topic_words, texts=tokenized, dictionary=dictionary, coherence="c_v").get_coherence())
            npmi = float(CoherenceModel(topics=topic_words, texts=tokenized, dictionary=dictionary, coherence="c_npmi").get_coherence())
    except Exception:
        pass

    if not (np.isfinite(cv) and np.isfinite(npmi)):
        fb_cv, fb_npmi = _fallback_coherence_metrics(topic_words, tokenized)
        if not np.isfinite(cv):
            cv = fb_cv
        if not np.isfinite(npmi):
            npmi = fb_npmi
    return float(cv), float(npmi), float(diversity)


def _label_metrics(
    train_embeddings: np.ndarray,
    train_labels: pd.Series,
    eval_embeddings: np.ndarray,
    eval_labels: pd.Series,
    predicted_topics: np.ndarray,
) -> dict:
    # Uji separabilitas embedding (LinearSVC) dan kemurnian klaster (ARI/NMI/V-Measure) terhadap label
    result = {
        "accuracy": np.nan, "precision_macro": np.nan, "recall_macro": np.nan,
        "macro_f1": np.nan, "weighted_f1": np.nan, "ari": np.nan,
        "nmi": np.nan, "v_measure": np.nan, "manual_label_support": 0,
    }
    train_mask = train_labels.notna() & train_labels.astype(str).str.strip().ne("") & ~train_labels.astype(str).str.casefold().isin({"unknown", "nan", "none", "unreviewed"})
    eval_mask = eval_labels.notna() & eval_labels.astype(str).str.strip().ne("") & ~eval_labels.astype(str).str.casefold().isin({"unknown", "nan", "none", "unreviewed"})
    if train_mask.sum() < 20 or eval_mask.sum() < 10:
        return result
    y_train = train_labels.loc[train_mask].astype(str)
    y_eval = eval_labels.loc[eval_mask].astype(str)
    if y_train.nunique() < 2 or y_eval.nunique() < 2:
        return result
    x_train = train_embeddings[np.flatnonzero(train_mask.to_numpy())]
    x_eval = eval_embeddings[np.flatnonzero(eval_mask.to_numpy())]
    classifier = LinearSVC(class_weight="balanced", random_state=42)
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_eval)
    result.update({
        "accuracy": float(accuracy_score(y_eval, predictions)),
        "precision_macro": float(precision_score(y_eval, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_eval, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_eval, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_eval, predictions, average="weighted", zero_division=0)),
        "manual_label_support": int(eval_mask.sum()),
    })
    cluster_labels = predicted_topics[eval_mask.to_numpy()]
    result["ari"] = float(adjusted_rand_score(y_eval, cluster_labels))
    result["nmi"] = float(normalized_mutual_info_score(y_eval, cluster_labels))
    result["v_measure"] = float(v_measure_score(y_eval, cluster_labels))
    return result


def _weak_issue_labels(series: pd.Series) -> pd.Series:
    # Kecualikan kategori kosong & general_satisfaction saat memakai label awal CSV sebagai metrik eksploratori
    labels = series.fillna("").astype(str).str.strip()
    excluded = {"", "unknown", "nan", "none", "general_satisfaction", "unclassified"}
    return labels.where(~labels.str.casefold().isin(excluded), pd.NA)


def _score(row: dict, has_gold_labels: bool) -> float:
    # Hitung skor gabungan komposit (bobot berlabel manusia vs proksi kualitas topik tak terawasi)
    def norm(value, low=0.0, high=1.0):
        if value is None or not np.isfinite(value):
            return np.nan
        return float(np.clip((float(value) - low) / (high - low), 0.0, 1.0))

    processing_seconds = max(0.0, float(row.get("processing_seconds", 0.0)))
    runtime_score = float(1.0 / (1.0 + np.log1p(processing_seconds)))
    if has_gold_labels and np.isfinite(row.get("macro_f1", np.nan)):
        values = [
            (0.21, norm(row.get("ari"))),
            (0.16, norm(row.get("nmi"))),
            (0.20, norm(row.get("macro_f1"))),
            (0.10, norm(row.get("accuracy"))),
            (0.10, norm(row.get("c_v"))),
            (0.05, norm(row.get("c_npmi"), -1.0, 1.0)),
            (0.05, norm(row.get("topic_diversity"))),
            (0.03, norm(row.get("document_coverage"))),
            (0.05, norm(row.get("silhouette"), -1.0, 1.0)),
            (0.05, runtime_score),
        ]
    else:
        values = [
            (0.30, norm(row.get("c_v"))),
            (0.20, norm(row.get("c_npmi"), -1.0, 1.0)),
            (0.20, norm(row.get("topic_diversity"))),
            (0.15, norm(row.get("document_coverage"))),
            (0.10, norm(row.get("silhouette"), -1.0, 1.0)),
            (0.05, runtime_score),
        ]
    valid = [(weight, value) for weight, value in values if np.isfinite(value)]
    if not valid:
        return float("nan")
    total_weight = sum(weight for weight, _ in valid)
    return float(sum(weight * value for weight, value in valid) / total_weight)


def _safe_silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float:
    # Hitung Cosine Silhouette pada dokumen non-outlier (maks 1500 sampel agar cepat)
    mask = labels >= 0
    if int(mask.sum()) < 20 or len(set(labels[mask].tolist())) < 2:
        return float("nan")
    sample_idx = np.flatnonzero(mask)
    if len(sample_idx) > 1500:
        sample_idx = np.random.default_rng(42).choice(sample_idx, 1500, replace=False)
    try:
        return float(silhouette_score(embeddings[sample_idx], labels[sample_idx], metric="cosine"))
    except Exception:
        return float("nan")


def run_embedding_benchmark(docs: pd.DataFrame, cfg: dict, output_dir: Path) -> dict:
    """Compare candidate sentence encoders; select on validation, report test only.

    A failed model is recorded and does not abort the remaining candidates.
    """
    import gc

    output_dir.mkdir(parents=True, exist_ok=True)
    informative = docs.loc[~docs["is_generic_praise"].astype(bool)].copy().reset_index(drop=True)
    if len(informative) < max(300, int(cfg.get("min_topic_size", 30)) * 5):
        raise ValueError("Dokumen informatif terlalu sedikit untuk benchmark embedding.")

    train_idx, val_idx, test_idx, split_strategy = _split_indices(informative, cfg)
    train = informative.iloc[train_idx].copy().reset_index(drop=True)
    validation = informative.iloc[val_idx].copy().reset_index(drop=True)
    test = informative.iloc[test_idx].copy().reset_index(drop=True)
    fit_limit = int(cfg.get("embedding_benchmark_max_fit_docs", 6000))
    if fit_limit > 0 and len(train) > fit_limit:
        train = train.sample(fit_limit, random_state=int(cfg.get("random_state", 42))).reset_index(drop=True)
    eval_limit = int(cfg.get("embedding_benchmark_eval_docs", 1500))
    if eval_limit > 0 and len(validation) > eval_limit:
        validation = validation.sample(eval_limit, random_state=int(cfg.get("random_state", 42)) + 1).reset_index(drop=True)
    if eval_limit > 0 and len(test) > eval_limit:
        test = test.sample(eval_limit, random_state=int(cfg.get("random_state", 42)) + 2).reset_index(drop=True)

    candidate_models = list(dict.fromkeys(str(x) for x in cfg.get("embedding_candidates", []) if str(x).strip()))
    if not candidate_models:
        candidate_models = [str(cfg.get("embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))]

    validation_rows: list[dict] = []
    test_rows: list[dict] = []
    failures: list[dict] = []

    for model_name in candidate_models:
        started = time.perf_counter()
        topic_model = None
        embedding_model = None
        try:
            # Latih BERTopic dengan kandidat encoder ini pada train, lalu transform ke validation & test
            model_cfg = dict(cfg)
            model_cfg["embedding_model"] = model_name
            topic_model = _build_model(model_cfg)
            embedding_model = topic_model.embedding_model

            train_texts = train["normalized_text"].map(topic_text).tolist()
            train_embeddings = _encode_for_model(embedding_model, train_texts, model_name, int(cfg.get("embedding_batch_size", 64)))
            train_topics, _ = topic_model.fit_transform(train_texts, embeddings=train_embeddings)

            val_texts = validation["normalized_text"].map(topic_text).tolist()
            val_embeddings = _encode_for_model(embedding_model, val_texts, model_name, int(cfg.get("embedding_batch_size", 64)))
            val_topics, _ = topic_model.transform(val_texts, embeddings=val_embeddings)
            val_topics = np.asarray(val_topics, dtype=int)

            test_texts = test["normalized_text"].map(topic_text).tolist()
            test_embeddings = _encode_for_model(embedding_model, test_texts, model_name, int(cfg.get("embedding_batch_size", 64)))
            test_topics, _ = topic_model.transform(test_texts, embeddings=test_embeddings)
            test_topics = np.asarray(test_topics, dtype=int)

            # Hitung metrik kualitas topik & uji label pada split validation
            c_v, c_npmi, diversity = _coherence_metrics(topic_model, val_texts)
            outlier_rate = float(np.mean(val_topics == -1))
            val_silhouette = _safe_silhouette(val_embeddings, val_topics)

            label_col = "manual_issue_category_mode"
            train_labels = train[label_col] if label_col in train else pd.Series([None] * len(train))
            val_labels = validation[label_col] if label_col in validation else pd.Series([None] * len(validation))
            test_labels = test[label_col] if label_col in test else pd.Series([None] * len(test))
            val_label_metrics = _label_metrics(train_embeddings, train_labels, val_embeddings, val_labels, val_topics)
            weak_train_labels = _weak_issue_labels(train.get("issue_category_mode", pd.Series([None] * len(train))))
            weak_val_labels = _weak_issue_labels(validation.get("issue_category_mode", pd.Series([None] * len(validation))))
            weak_val_metrics = _label_metrics(train_embeddings, weak_train_labels, val_embeddings, weak_val_labels, val_topics)
            weak_val_metrics = {f"weak_label_{key if key != 'manual_label_support' else 'support'}": value for key, value in weak_val_metrics.items()}
            elapsed = float(time.perf_counter() - started)

            base = {
                "embedding_model": model_name,
                "status": "completed",
                "train_documents": int(len(train)),
                "validation_documents": int(len(validation)),
                "test_documents": int(len(test)),
                "n_topics": int(len(set(val_topics.tolist()) - {-1})),
                "outlier_rate": outlier_rate,
                "document_coverage": 1.0 - outlier_rate,
                "c_v": c_v,
                "c_npmi": c_npmi,
                "topic_diversity": diversity,
                "silhouette": val_silhouette,
                "processing_seconds": elapsed,
                "split_strategy": split_strategy,
                **val_label_metrics,
                **weak_val_metrics,
            }
            has_gold = int(val_label_metrics.get("manual_label_support", 0)) > 0
            base["quality_score"] = _score(base, has_gold)
            base["selection_basis"] = "human_label_plus_topic_metrics" if has_gold else "unsupervised_topic_quality_proxy"
            validation_rows.append(base)

            # Catat metrik pada holdout test secara terpisah (hanya sebagai laporan akhir)
            test_c_v, test_c_npmi, test_diversity = _coherence_metrics(topic_model, test_texts)
            test_label_metrics = _label_metrics(train_embeddings, train_labels, test_embeddings, test_labels, test_topics)
            weak_test_labels = _weak_issue_labels(test.get("issue_category_mode", pd.Series([None] * len(test))))
            weak_test_metrics = _label_metrics(train_embeddings, weak_train_labels, test_embeddings, weak_test_labels, test_topics)
            weak_test_metrics = {f"weak_label_{key if key != 'manual_label_support' else 'support'}": value for key, value in weak_test_metrics.items()}
            test_rows.append({
                "embedding_model": model_name,
                "status": "completed",
                "n_topics": int(len(set(test_topics.tolist()) - {-1})),
                "outlier_rate": float(np.mean(test_topics == -1)),
                "document_coverage": float(np.mean(test_topics != -1)),
                "c_v": test_c_v,
                "c_npmi": test_c_npmi,
                "topic_diversity": test_diversity,
                "silhouette": _safe_silhouette(test_embeddings, test_topics),
                "processing_seconds": elapsed,
                "split_strategy": split_strategy,
                **test_label_metrics,
                **weak_test_metrics,
            })
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append({"embedding_model": model_name, "error": message})
            validation_rows.append({
                "embedding_model": model_name, "status": "failed", "quality_score": np.nan,
                "selection_basis": "not_evaluated", "processing_seconds": float(time.perf_counter() - started),
                "error": message, "split_strategy": split_strategy,
            })
            test_rows.append({"embedding_model": model_name, "status": "failed", "error": message, "split_strategy": split_strategy})
        finally:
            # Bersihkan model & cache CUDA setelah tiap kandidat selesai agar RAM tidak menumpuk
            del topic_model, embedding_model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    validation_df = pd.DataFrame(validation_rows)
    if not validation_df.empty:
        validation_df = validation_df.sort_values("quality_score", ascending=False, na_position="last").reset_index(drop=True)
    test_df = pd.DataFrame(test_rows)
    validation_df.to_csv(output_dir / "embedding_model_comparison_validation.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(output_dir / "embedding_model_comparison_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(failures, columns=["embedding_model", "error"]).to_csv(output_dir / "embedding_model_failures.csv", index=False, encoding="utf-8-sig")

    # Tetapkan model embedding pemenang berdasarkan quality_score tertinggi pada validation split
    successful = validation_df[validation_df.get("status", pd.Series(dtype=str)).eq("completed")] if not validation_df.empty else pd.DataFrame()
    selected = None
    if not successful.empty and successful["quality_score"].notna().any():
        selected = str(successful.sort_values("quality_score", ascending=False).iloc[0]["embedding_model"])
    selected_row = successful[successful["embedding_model"] == selected].iloc[0] if selected else None
    has_gold = bool(selected_row is not None and selected_row.get("selection_basis") == "human_label_plus_topic_metrics")
    result = {
        "selected_embedding_model": selected,
        "dataset_fingerprint": dataset_fingerprint(docs, cfg),
        "status": "selected_with_manual_labels" if selected and has_gold else ("provisional_selection_without_manual_labels" if selected else "no_valid_candidate_score"),
        "selection_split": "validation",
        "test_used_for_selection": False,
        "split_strategy": split_strategy,
        "manual_labels_available": has_gold,
        "weak_labels_available": bool(selected_row is not None and int(selected_row.get("weak_label_support", 0)) > 0),
        "weak_label_note": "Weak-label metrics use issue_category from the uploaded CSV, exclude general_satisfaction, and are exploratory only; they do not determine the winning embedding.",
        "selection_weights": (
            {"ari": 0.21, "nmi": 0.16, "macro_f1": 0.20, "accuracy": 0.10, "c_v": 0.10, "c_npmi": 0.05, "topic_diversity": 0.05, "document_coverage": 0.03, "silhouette": 0.05, "runtime": 0.05}
            if has_gold else
            {"c_v": 0.30, "c_npmi": 0.20, "topic_diversity": 0.20, "document_coverage": 0.15, "silhouette": 0.10, "runtime": 0.05}
        ),
        "candidate_count": len(candidate_models),
        "successful_candidate_count": int(len(successful)),
        "failed_candidate_count": int(len(failures)),
        "selected_quality_score": float(selected_row["quality_score"]) if selected_row is not None else None,
        "accuracy_note": "Accuracy, precision, recall, and F1 are computed only when reviewed manual_issue_category labels have adequate class support.",
    }
    (output_dir / "embedding_model_selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def create_topic_annotation_template(
    reviews: pd.DataFrame, output_path: Path, sample_size: int = 600,
    random_state: int = 42, annotation_path: Path | None = None,
) -> Path:
    """Create a unique-review manual topic-label template and preserve prior work."""
    data = reviews.copy()
    if "normalized_text" not in data:
        from .preprocessing import document_key
        data["normalized_text"] = data["content"].map(document_key)
    data = data.drop_duplicates("normalized_text").copy()
    if "doc_id" not in data:
        data["doc_id"] = data["normalized_text"].map(lambda value: hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16])
    if "issue_category" not in data:
        data["issue_category"] = "unlabeled"
    cats = data["issue_category"].fillna("unlabeled").astype(str)
    groups = []
    per_class = max(20, int(sample_size // max(1, cats.nunique())))
    rng = np.random.default_rng(random_state)
    for _, group in data.groupby(cats, sort=False):
        take = min(len(group), per_class)
        if take:
            groups.append(group.sample(take, random_state=int(rng.integers(0, 2**31 - 1))))
    sample = pd.concat(groups, ignore_index=True).drop_duplicates("normalized_text") if groups else data.head(0)
    if len(sample) < sample_size and len(data) > len(sample):
        remaining = data[~data["normalized_text"].isin(sample["normalized_text"])]
        sample = pd.concat([sample, remaining.sample(min(sample_size - len(sample), len(remaining)), random_state=random_state)], ignore_index=True)
    sample = sample.head(sample_size)
    if "reviewId" not in sample:
        sample["reviewId"] = [f"annotation-{i+1:06d}" for i in range(len(sample))]
    keep = [c for c in ["doc_id", "reviewId", "content", "score", "at", "manual_issue_category"] if c in sample]
    template = sample[keep].copy()
    for col in ["manual_issue_category", "annotator_1", "annotator_2", "adjudicated_label", "annotation_notes"]:
        if col not in template:
            template[col] = ""
        template[col] = template[col].fillna("").astype(str)
    template["reviewed"] = pd.Series(
        template.get("reviewed", False), index=template.index
    ).astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y", "ya"})
    if template["manual_issue_category"].astype(str).str.strip().ne("").any():
        template.loc[template["manual_issue_category"].astype(str).str.strip().ne(""), "reviewed"] = True

    def merge_existing(source_path: Path | None) -> None:
        if source_path is None or not source_path.exists() or not source_path.stat().st_size:
            return
        try:
            if source_path.suffix.casefold() in {".xlsx", ".xls"}:
                old = pd.read_excel(source_path, dtype=str).fillna("")
            else:
                old = pd.read_csv(source_path, keep_default_na=False)
            key = "doc_id" if "doc_id" in old and "doc_id" in template else ("reviewId" if "reviewId" in old and "reviewId" in template else None)
            if key is None:
                return
            old[key] = old[key].astype(str)
            old = old.drop_duplicates(key, keep="last").set_index(key)
            for col in ["manual_issue_category", "annotator_1", "annotator_2", "adjudicated_label", "annotation_notes", "reviewed"]:
                if col not in old:
                    continue
                mapped = template[key].astype(str).map(old[col].to_dict())
                mask = mapped.notna() & mapped.astype(str).str.strip().ne("")
                if col == "reviewed":
                    parsed_bool = mapped.loc[mask].astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y", "ya"})
                    template.loc[mask, col] = parsed_bool.to_numpy()
                else:
                    template.loc[mask, col] = mapped.loc[mask].astype(str).to_numpy()
        except Exception:
            return

    # Preserve local work first, then let the newly uploaded annotation file override it.
    merge_existing(output_path)
    merge_existing(annotation_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path

