# ==============================================================================
# Modul Topic Modeling berbasis BERTopic (SentenceTransformer + UMAP + HDBSCAN
# + c-TF-IDF) dengan pembagian split kronologis anti-leakage untuk evaluasi
# dan refit penuh korpus untuk model produksi.
# ==============================================================================
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .preprocessing import topic_text
from .topic_labeling import enrich_topic_labels


def _build_model(cfg: dict):
    # Bangun arsitektur BERTopic (Embedding -> UMAP reduksi dimensi -> HDBSCAN klastering -> c-TF-IDF)
    try:
        from bertopic import BERTopic
        from bertopic.vectorizers import ClassTfidfTransformer
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from .preprocessing import STOPWORDS_ID, NEGATION_AND_ISSUE_WORDS
        from umap import UMAP
        from hdbscan import HDBSCAN
    except ImportError as exc:
        raise RuntimeError(
            "Komponen BERTopic belum terpasang. Aktifkan virtual environment lalu jalankan "
            "pip install -r requirements.txt. Pastikan Python >= 3.10 terpasang."
        ) from exc

    # Bahasa Indonesia ditangani dengan multilingual sentence embeddings.
    embedding_model = SentenceTransformer(cfg["embedding_model"], device=cfg.get("device", "cpu"))
    # Gunakan unigram+bigram dengan mempertahankan negasi dan kata kendala dalam stop_words
    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        stop_words=sorted(STOPWORDS_ID - NEGATION_AND_ISSUE_WORDS),
        token_pattern=r"(?u)\b[\w]+\b",
        lowercase=True,
    )
    umap_model = UMAP(
        n_neighbors=int(cfg["umap_n_neighbors"]),
        n_components=int(cfg["umap_n_components"]),
        min_dist=0.0,
        metric="cosine",
        random_state=int(cfg["random_state"]),
        low_memory=True,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=int(cfg["min_topic_size"]),
        min_samples=5,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    return BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=False,
        nr_topics="auto",
        verbose=True,
    )


def unwrap_sentence_transformer(embedding_model):
    """Return the underlying SentenceTransformer from a BERTopic backend.

    BERTopic 0.17.4 wraps a SentenceTransformer in SentenceTransformerBackend
    after fit_transform. The backend exposes `.embedding_model`, not `.encode`.
    """
    if embedding_model is None:
        return None
    if hasattr(embedding_model, "encode"):
        return embedding_model
    nested = getattr(embedding_model, "embedding_model", None)
    if nested is not None and hasattr(nested, "encode"):
        return nested
    return embedding_model


def _encode_for_model(embedding_model, docs: list[str], model_name: str, batch_size: int) -> np.ndarray:
    # Model keluarga multilingual-E5 memerlukan awalan "query: " sesuai konvensi pelatihannya
    embedding_model = unwrap_sentence_transformer(embedding_model)
    prepared = [f"query: {doc}" for doc in docs] if model_name.casefold().startswith("intfloat/multilingual-e5") else docs
    return embedding_model.encode(
        prepared, batch_size=int(batch_size), convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )


def _transform_in_batches(model, docs: list[str], batch_size: int, cfg: dict) -> list[int]:
    # Proyeksikan dokumen non-fit (train sisa, validation, test) per batch agar hemat memori
    predictions: list[int] = []
    embedding_model = unwrap_sentence_transformer(getattr(model, "embedding_model", None))
    model_name = str(cfg.get("embedding_model", ""))
    for start in range(0, len(docs), batch_size):
        batch = docs[start:start + batch_size]
        embeddings = _encode_for_model(embedding_model, batch, model_name, batch_size)
        batch_topics, _ = model.transform(batch, embeddings=embeddings)
        predictions.extend(int(x) for x in batch_topics)
    return predictions


def fit_and_assign_topics(docs: pd.DataFrame, cfg: dict, output_dir: Path) -> tuple[pd.DataFrame, object, pd.DataFrame, pd.DataFrame]:
    """Fit BERTopic hanya pada train split; validation/test ditetapkan via transform().

    Dokumen pujian generik diberi topic_id=-2 dan tidak memengaruhi representasi topik.
    Dokumen outlier BERTopic tetap menggunakan topic_id=-1.
    """
    # Pisahkan dokumen informatif untuk klastering topik vs pujian generik (topic_id=-2)
    informative = docs.loc[~docs["is_generic_praise"].astype(bool)].copy().reset_index(drop=True)
    generic = docs.loc[docs["is_generic_praise"].astype(bool)].copy()
    if len(informative) < max(100, int(cfg["min_topic_size"]) * 3):
        raise ValueError(
            f"Dokumen informatif hanya {len(informative)}. Jumlah ini terlalu kecil untuk konfigurasi "
            f"min_topic_size={cfg['min_topic_size']}. Periksa filter pujian atau turunkan min_topic_size."
        )

    # Bagi train/validation/test per grup teks unik secara kronologis (jika tanggal >=80% valid) atau acak
    rng = np.random.default_rng(int(cfg["random_state"]))
    test_fraction = float(cfg.get("test_size", 0.15))
    validation_fraction = float(cfg.get("validation_size", 0.15))
    split_strategy = "random_group_split"
    if "first_seen_at" in informative:
        dates = pd.to_datetime(informative["first_seen_at"], errors="coerce", format="mixed")
        if dates.notna().mean() >= 0.80:
            # Unique normalized texts stay in exactly one split. Ordering by the
            # first observed timestamp makes the holdout represent future reviews.
            date_values = dates.fillna(dates.median()).astype("int64").to_numpy()
            order = np.argsort(date_values, kind="stable")
            split_strategy = "chronological_group_split"
        else:
            order = rng.permutation(len(informative))
    else:
        order = rng.permutation(len(informative))
    if test_fraction <= 0 or validation_fraction < 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("Konfigurasi split harus memenuhi test_size > 0, validation_size >= 0, dan total keduanya < 1.")
    test_n = max(1, int(round(len(informative) * test_fraction)))
    validation_n = int(round(len(informative) * validation_fraction)) if validation_fraction > 0 else 0
    if test_n + validation_n >= len(informative):
        raise ValueError("Ukuran validation/test menyisakan terlalu sedikit data train.")
    train_n = len(informative) - test_n - validation_n
    validation_idx = set(order[train_n:train_n + validation_n].tolist())
    test_idx = set(order[train_n + validation_n:].tolist())
    informative["split"] = [
        "test" if i in test_idx else ("validation" if i in validation_idx else "train")
        for i in range(len(informative))
    ]
    informative["split_strategy"] = split_strategy
    train = informative[informative["split"] == "train"].copy()
    validation = informative[informative["split"] == "validation"].copy()
    test = informative[informative["split"] == "test"].copy()

    # Batasi jumlah dokumen fitting BERTopic (max_fit_docs) khusus dari split train saja
    max_fit = int(cfg.get("max_fit_docs", 0))
    if max_fit > 0 and len(train) > max_fit:
        chosen = rng.choice(train.index.to_numpy(), size=max_fit, replace=False)
        fit = train.loc[chosen].copy()
    else:
        fit = train.copy()
    fit = fit.reset_index(drop=True)

    if len(fit) < int(cfg["min_topic_size"]) * 3:
        raise ValueError("Dokumen untuk fitting BERTopic terlalu sedikit dibanding min_topic_size.")

    # Latih BERTopic pada sampel train, lalu proyeksikan seluruh dokumen sisa via transform()
    model = _build_model(cfg)
    fit_texts = fit["normalized_text"].map(topic_text).tolist()
    embedding_model = getattr(model, "embedding_model", None)
    if embedding_model is not None:
        fit_embeddings = _encode_for_model(
            embedding_model, fit_texts, str(cfg.get("embedding_model", "")),
            int(cfg.get("embedding_batch_size", 64)),
        )
        fit_topics, _ = model.fit_transform(fit_texts, embeddings=fit_embeddings)
    else:
        # Compatibility path for test doubles and non-embedding BERTopic wrappers.
        fit_topics, _ = model.fit_transform(fit_texts)
    assigned = pd.Series(index=informative.index, dtype="int64")
    fit_topic_map = dict(zip(fit["doc_id"].astype(str), [int(x) for x in fit_topics]))
    informative["topic_id"] = informative["doc_id"].astype(str).map(fit_topic_map)
    assigned.loc[informative["topic_id"].notna()] = informative.loc[informative["topic_id"].notna(), "topic_id"].astype(int)

    # Dokumen train yang tidak masuk sampel fit dan seluruh test diproyeksikan ke topik hasil fit.
    fit_doc_ids = set(fit["doc_id"].astype(str))
    remaining = informative.loc[~informative["doc_id"].astype(str).isin(fit_doc_ids)].copy()
    if len(remaining):
        if embedding_model is not None:
            predicted = _transform_in_batches(
                model, remaining["normalized_text"].map(topic_text).tolist(),
                int(cfg["transform_batch_size"]), cfg,
            )
        else:
            predicted = []
            remaining_texts = remaining["normalized_text"].map(topic_text).tolist()
            for start in range(0, len(remaining_texts), int(cfg["transform_batch_size"])):
                batch_topics, _ = model.transform(remaining_texts[start:start + int(cfg["transform_batch_size"])])
                predicted.extend(int(x) for x in batch_topics)
        assigned.loc[remaining.index] = predicted

    # Gabungkan kembali dokumen pujian generik (-2) agar total ulasan tetap utuh untuk pelaporan
    informative["topic_id"] = assigned.astype(int).to_numpy()
    informative["topic_split"] = informative["split"]
    generic["topic_id"] = -2
    generic["topic_split"] = "excluded_generic"
    generic["split_strategy"] = split_strategy
    result = pd.concat([informative, generic], ignore_index=True)
    result["topic_id"] = result["topic_id"].astype(int)

    # Topik dari BERTopic dan kata kunci c-TF-IDF.
    info = model.get_topic_info().copy()
    keyword_rows = []
    for tid in sorted(set(informative["topic_id"].tolist())):
        if tid == -1:
            continue
        terms = model.get_topic(int(tid)) or []
        keyword_rows.append({
            "topic_id": int(tid),
            "keywords": " | ".join(str(term) for term, _ in terms[:int(cfg["n_keywords"])]),
            "keyword_scores": json.dumps([[str(t), float(s)] for t,s in terms[:int(cfg["n_keywords"])]], ensure_ascii=False),
        })
    keywords = pd.DataFrame(keyword_rows, columns=["topic_id", "keywords", "keyword_scores"])
    result = result.merge(keywords[["topic_id", "keywords"]], on="topic_id", how="left")

    # Ringkas statistik dokumen per topik dan perkaya dengan judul topik Bahasa Indonesia
    info = info.rename(columns={"Name": "bertopic_name", "Count": "fit_count"})
    info = info[[c for c in ["Topic", "bertopic_name", "fit_count"] if c in info]].rename(columns={"Topic":"topic_id"})
    counts = result[result["topic_id"] >= -1].groupby("topic_id", as_index=False).agg(
        unique_documents=("doc_id", "nunique"),
        total_source_reviews=("duplicate_count", "sum"),
        test_documents=("topic_split", lambda s: int((s == "test").sum())),
        validation_documents=("topic_split", lambda s: int((s == "validation").sum())),
        train_documents=("topic_split", lambda s: int((s == "train").sum())),
    )
    topics = counts.merge(info, on="topic_id", how="left").merge(keywords[["topic_id", "keywords"]], on="topic_id", how="left")
    topics = enrich_topic_labels(topics)
    topics = topics.sort_values(["total_source_reviews", "unique_documents"], ascending=False)

    # Simpan artefak model safetensors (tanpa bobot embedding ulang) jika diaktifkan di config
    if bool(cfg.get("save_topic_model", True)):
        model_path = output_dir / "bertopic_model"
        try:
            model.save(str(model_path), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
        except Exception as exc:
            (output_dir / "bertopic_model_save_warning.txt").write_text(str(exc), encoding="utf-8")
    return result, model, topics, keywords


def fit_full_corpus_topics(docs: pd.DataFrame, cfg: dict, output_dir: Path):
    """Refit the selected BERTopic architecture on all informative unique docs.

    This is the production model. The train/validation/test model remains
    separate and is used only for unbiased model and summarization evaluation.
    """
    # Ambil seluruh dokumen informatif (tanpa split train/val/test) untuk melatih model produksi
    informative = docs.loc[~docs["is_generic_praise"].astype(bool)].copy().reset_index(drop=True)
    generic = docs.loc[docs["is_generic_praise"].astype(bool)].copy().reset_index(drop=True)
    if len(informative) < int(cfg["min_topic_size"]) * 3:
        raise ValueError("Dokumen informatif terlalu sedikit untuk fitting model produksi BERTopic.")

    model = _build_model(cfg)
    texts = informative["normalized_text"].map(topic_text).tolist()
    embedding_model = getattr(model, "embedding_model", None)
    if embedding_model is not None:
        embeddings = _encode_for_model(
            embedding_model, texts, str(cfg.get("embedding_model", "")),
            int(cfg.get("embedding_batch_size", 64)),
        )
        topic_ids, _ = model.fit_transform(texts, embeddings=embeddings)
    else:
        topic_ids, _ = model.fit_transform(texts)

    # Tandai dokumen pujian generik sebagai -2 dan satukan ke tabel penetapan topik akhir
    informative["topic_id"] = [int(value) for value in topic_ids]
    informative["topic_split"] = "production"
    informative["split_strategy"] = "full_corpus_refit"
    generic["topic_id"] = -2
    generic["topic_split"] = "excluded_generic"
    generic["split_strategy"] = "full_corpus_refit"
    result = pd.concat([informative, generic], ignore_index=True)
    result["topic_id"] = result["topic_id"].astype(int)

    # Ekstrak daftar kata kunci c-TF-IDF dan skor kepentingannya per klaster topik
    keyword_rows = []
    for tid in sorted(set(informative["topic_id"].tolist())):
        if tid == -1:
            continue
        terms = model.get_topic(int(tid)) or []
        keyword_rows.append({
            "topic_id": int(tid),
            "keywords": " | ".join(str(term) for term, _ in terms[:int(cfg["n_keywords"])]),
            "keyword_scores": json.dumps([[str(term), float(score)] for term, score in terms[:int(cfg["n_keywords"])]], ensure_ascii=False),
        })
    keywords = pd.DataFrame(keyword_rows, columns=["topic_id", "keywords", "keyword_scores"])
    result = result.merge(keywords[["topic_id", "keywords"]], on="topic_id", how="left")

    info = model.get_topic_info().copy()
    info = info.rename(columns={"Name": "bertopic_name", "Count": "fit_count"})
    info = info[[col for col in ["Topic", "bertopic_name", "fit_count"] if col in info]].rename(columns={"Topic": "topic_id"})
    topics = result[result["topic_id"] >= -1].groupby("topic_id", as_index=False).agg(
        unique_documents=("doc_id", "nunique"),
        total_source_reviews=("duplicate_count", "sum"),
        production_documents=("doc_id", "nunique"),
    )
    topics = topics.merge(info, on="topic_id", how="left").merge(keywords[["topic_id", "keywords"]], on="topic_id", how="left")
    topics = enrich_topic_labels(topics)
    topics = topics.sort_values(["total_source_reviews", "unique_documents"], ascending=False)

    # Simpan model BERTopic produksi agar siap dipakai di halaman Analyze New Reviews
    if bool(cfg.get("save_topic_model", True)):
        model_path = output_dir / "bertopic_model"
        try:
            model.save(str(model_path), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
        except Exception as exc:
            (output_dir / "bertopic_model_save_warning.txt").write_text(str(exc), encoding="utf-8")
    return result, model, topics, keywords
