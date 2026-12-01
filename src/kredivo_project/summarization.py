# ==============================================================================
# Modul Multi-Document Extractive Summarization (TF-IDF, TextRank, TextRank+MMR,
# Semantic TextRank+MMR) dengan pemfilteran Sentence-Topic Alignment, pembatasan
# panjang ringkasan, penghindaran near-duplicate, dan pelacakan reviewId asli.
# ==============================================================================
from __future__ import annotations

import hashlib
import json
import re
import time
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from .preprocessing import (
    normalize_text, tokenize_id, split_sentences, is_generic_praise,
    _EMAIL_RE, _EMOJI_RE, _PHONE_RE, _LONG_ID_RE, _URL_RE,
)

# Keempat metode ekstraktif yang tersedia untuk komparasi maupun produksi
MODEL_NAMES = [
    "TF-IDF Sentence Ranking",
    "TextRank",
    "TextRank + MMR",
    "Semantic TextRank + MMR",
]

# Quality constraints shared by every summarizer so the comparison stays fair.
# A candidate needs at least this many content tokens (stopwords removed,
# negation kept) to be preferred. Shorter fragments such as "kredivo." or
# "tim." are only used when a topic has nothing more informative.
MIN_CONTENT_TOKENS = 3
# Two sentences are near-duplicates when most content tokens of the shorter
# one already appear in the other ("tidak pernah telat bayar" vs "padahal saya
# tidak pernah telat bayar"), or when their vectors are almost identical.
NEAR_DUPLICATE_CONTAINMENT = 0.8
NEAR_DUPLICATE_COSINE = 0.9

_LEADING_NOISE_RE = re.compile(r"^[\s,.;:!?\-–—)\]}*~_\"'’”]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_REPEATED_PUNCT_RE = re.compile(r"([,.;:!?])\1+")


def clean_display_sentence(sentence: str) -> str:
    """Readable form of an extracted sentence for the dashboard.

    Only surface noise is removed: emoji, stray leading punctuation, repeated
    punctuation, and all-caps shouting. Words are never added, replaced, or
    reordered. The exact original sentence is kept separately for evidence checks.
    """
    text = _EMOJI_RE.sub(" ", str(sentence or ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = _LEADING_NOISE_RE.sub("", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _REPEATED_PUNCT_RE.sub(r"\1", text).strip()
    if not text:
        return ""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 6 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.8:
        text = text.lower()
    if text[0].isalpha():
        text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text = text.rstrip(",;:") + "."
    return text


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", str(text), flags=re.UNICODE))


def build_sentence_pool(topic_docs: pd.DataFrame) -> pd.DataFrame:
    """Create exact sentence candidates and preserve exact review provenance."""
    grouped: dict[str, dict] = {}
    for row in topic_docs.itertuples(index=False):
        raw_variants = getattr(row, "source_variants", "")
        variants = []
        if raw_variants:
            try:
                parsed = json.loads(raw_variants)
                if isinstance(parsed, list):
                    variants = parsed
            except Exception:
                variants = []

        if not variants:
            ids = []
            try:
                ids = json.loads(getattr(row, "source_review_ids", "[]"))
            except Exception:
                pass
            variants = [{
                "content": str(getattr(row, "content", "")),
                "source_review_ids": ids or [str(getattr(row, "doc_id", "unknown"))],
                "occurrence_count": int(getattr(row, "duplicate_count", 1)),
            }]

        for variant in variants:
            raw = str(variant.get("content", ""))
            ids = [str(x) for x in variant.get("source_review_ids", [])]
            occurrence_count = int(variant.get("occurrence_count", 1))
            for sentence in split_sentences(raw):
                sentence = sentence.strip()
                norm = normalize_text(sentence)
                if (
                    len(tokenize_id(norm)) == 0
                    or is_generic_praise(norm)
                    or any(rx.search(sentence) for rx in (_EMAIL_RE, _PHONE_RE, _LONG_ID_RE, _URL_RE))
                ):
                    continue
                # Keep exact source variants separate. Similar normalized variants
                # are handled by semantic MMR rather than falsely sharing evidence IDs.
                if sentence not in grouped:
                    grouped[sentence] = {
                        "sentence": sentence,
                        "normalized_sentence": norm,
                        "source_ids": set(),
                        "source_occurrences": 0,
                    }
                grouped[sentence]["source_ids"].update(ids)
                grouped[sentence]["source_occurrences"] += occurrence_count

    rows = []
    for exact_sentence, item in grouped.items():
        sid = hashlib.sha1(exact_sentence.encode("utf-8")).hexdigest()[:16]
        ids = sorted(item["source_ids"])
        rows.append({
            "sentence_id": sid,
            "sentence": item["sentence"],
            "display_sentence": clean_display_sentence(item["sentence"]) or item["sentence"],
            "normalized_sentence": item["normalized_sentence"],
            "content_token_count": len(tokenize_id(item["normalized_sentence"], remove_stopwords=True)),
            "source_review_ids": json.dumps(ids, ensure_ascii=False),
            "source_review_count": len(ids),
            "source_occurrences": int(item["source_occurrences"]),
        })
    return pd.DataFrame(rows)


def _vectorize(sentences: list[str]):
    # Bangun matriks TF-IDF unigram+bigram sublinear untuk kemiripan leksikal antar-kalimat
    common = {
        "tokenizer": tokenize_id,
        "token_pattern": None,
        "lowercase": False,
        "ngram_range": (1, 2),
        "min_df": 1,
        "sublinear_tf": True,
    }
    try:
        return TfidfVectorizer(max_df=0.98, **common).fit_transform(sentences)
    except ValueError as exc:
        if "no terms remain" not in str(exc).casefold() and "empty vocabulary" not in str(exc).casefold():
            raise
        return TfidfVectorizer(max_df=1.0, **common).fit_transform(sentences)


def _rank_tfidf(matrix) -> np.ndarray:
    """Length-normalized TF-IDF relevance to reduce the long-sentence bias."""
    sums = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    nonzero = np.asarray(matrix.getnnz(axis=1)).ravel().astype(float)
    return sums / np.sqrt(np.maximum(nonzero, 1.0))


def _rank_textrank(matrix, n_neighbors: int = 15) -> np.ndarray:
    """PageRank over a sparse/dense k-nearest-neighbor similarity graph."""
    n = matrix.shape[0]
    if n <= 1:
        return np.ones(n, dtype=float)
    k = min(max(1, int(n_neighbors)), n - 1)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(matrix)
    distances = nn.kneighbors_graph(X=None, n_neighbors=k, mode="distance")
    similarities = distances.copy()
    similarities.data = np.clip(1.0 - similarities.data, 0.0, 1.0)
    similarities.eliminate_zeros()
    # Simetrikan graf k-NN agar perhitungan PageRank berlaku pada graf tidak berarah
    similarities = similarities.maximum(similarities.T).tocsr()
    graph = nx.from_scipy_sparse_array(similarities, edge_attribute="weight")
    if graph.number_of_edges() == 0:
        return np.full(n, 1.0 / n)
    scores = nx.pagerank(graph, weight="weight", max_iter=300, tol=1e-8)
    return np.array([scores[i] for i in range(n)], dtype=float)


def _minmax(values: np.ndarray) -> np.ndarray:
    # Normalkan skor relevansi ke rentang [0, 1] sebelum dipadukan dengan penalti MMR
    values = np.asarray(values, dtype=float)
    if not len(values) or values.max() <= values.min():
        return np.zeros_like(values)
    return (values - values.min()) / (values.max() - values.min())


def _content_token_sets(pool: pd.DataFrame) -> list[frozenset[str]]:
    return [frozenset(tokenize_id(text, remove_stopwords=True)) for text in pool["normalized_sentence"].astype(str)]


def _informativeness_tiers(pool: pd.DataFrame) -> np.ndarray:
    """0 = informative (>= MIN_CONTENT_TOKENS), 1 = two content tokens, 2 = fragment."""
    counts = pool["content_token_count"].to_numpy(dtype=int) if "content_token_count" in pool else np.full(len(pool), MIN_CONTENT_TOKENS)
    return np.where(counts >= MIN_CONTENT_TOKENS, 0, np.where(counts == 2, 1, 2))


def _is_near_duplicate(candidate: int, selected: list[int], token_sets: list[frozenset[str]], similarities: np.ndarray | None) -> bool:
    # Cegah dua kalimat yang hampir kembar (irisan token >= 0.8 atau cosinus >= 0.9) terpilih bersama
    tokens = token_sets[candidate]
    for position, chosen in enumerate(selected):
        other = token_sets[chosen]
        if tokens and other and len(tokens & other) / min(len(tokens), len(other)) >= NEAR_DUPLICATE_CONTAINMENT:
            return True
        if similarities is not None and float(similarities[position]) >= NEAR_DUPLICATE_COSINE:
            return True
    return False


def _row_similarities(matrix, row: int, selected: list[int]) -> np.ndarray | None:
    if not selected:
        return None
    return cosine_similarity(matrix[[row]], matrix[selected]).ravel()


def _select_ranked(
    scores: np.ndarray, matrix, tiers: np.ndarray, token_sets: list[frozenset[str]],
    word_counts: np.ndarray, n: int, max_words: int | None,
) -> list[int]:
    """Greedy top-k by score with the shared tier, near-duplicate, and word-budget rules."""
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, dtype=float), tiers))
    selected: list[int] = []
    words = 0
    for idx in order.tolist():
        if selected and _is_near_duplicate(idx, selected, token_sets, _row_similarities(matrix, idx, selected)):
            continue
        if max_words is not None and selected and words + int(word_counts[idx]) > int(max_words):
            continue
        selected.append(int(idx))
        words += int(word_counts[idx])
        if len(selected) >= n:
            break
    return selected


def _select_mmr(
    relevance: np.ndarray, matrix, n: int, lambda_mmr: float,
    tiers: np.ndarray | None = None, token_sets: list[frozenset[str]] | None = None,
    word_counts: np.ndarray | None = None, max_words: int | None = None,
) -> list[int]:
    """Maximal Marginal Relevance with the shared quality constraints.

    Informative candidates are exhausted before shorter fragments are considered.
    Near-duplicates and sentences that overflow the word budget are skipped.
    """
    size = len(relevance)
    n = min(max(1, int(n)), size)
    rel = _minmax(relevance)
    tiers = np.zeros(size, dtype=int) if tiers is None else np.asarray(tiers)
    word_counts = np.zeros(size, dtype=int) if word_counts is None else np.asarray(word_counts)
    lam = float(lambda_mmr)
    selected: list[int] = []
    words = 0
    visited = np.zeros(size, dtype=bool)
    max_similarity = np.zeros(size, dtype=float)
    for tier in sorted(set(tiers.tolist())):
        tier_mask = tiers == tier
        while len(selected) < n:
            available = tier_mask & ~visited
            if not available.any():
                break
            scores = np.where(available, lam * rel - (1.0 - lam) * max_similarity, -np.inf)
            best = int(np.argmax(scores))
            visited[best] = True
            if token_sets is not None and selected and _is_near_duplicate(best, selected, token_sets, _row_similarities(matrix, best, selected)):
                continue
            if max_words is not None and selected and words + int(word_counts[best]) > int(max_words):
                continue
            selected.append(best)
            words += int(word_counts[best])
            max_similarity = np.maximum(max_similarity, cosine_similarity(matrix, matrix[[best]]).ravel())
        if len(selected) >= n:
            break
    return selected


def _encode_semantic(texts: list[str], embedding_model, embedding_model_name: str | None = None) -> np.ndarray:
    if embedding_model is None:
        raise ValueError("Semantic TextRank + MMR membutuhkan sentence embedding model.")
    model_name = str(embedding_model_name or "").casefold()
    prepared = [f"query: {text}" for text in texts] if model_name.startswith("intfloat/multilingual-e5") else texts
    vectors = embedding_model.encode(
        prepared,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=64,
    )
    return np.asarray(vectors, dtype=np.float32)


def summarize_topic(
    topic_docs: pd.DataFrame,
    n_sentences: int = 5,
    mmr_lambda: float = 0.72,
    keywords: list[str] | None = None,
    topic_id: int | None = None,
    textrank_neighbors: int = 15,
    model_names: list[str] | None = None,
    embedding_model=None,
    embedding_model_name: str | None = None,
    max_summary_words: int | None = None,
    topic_alignment_min_similarity: float = 0.20,
) -> tuple[pd.DataFrame, dict]:
    pool = build_sentence_pool(topic_docs)
    empty_metrics = {
        "candidate_coverage": 0.0, "keyword_coverage": 0.0, "redundancy": 0.0,
        "source_traceability_rate": 0.0, "topic_alignment": 0.0,
        "compression_ratio": 0.0, "processing_seconds": 0.0,
    }
    if pool.empty:
        return pool, empty_metrics

    active_models = model_names or (MODEL_NAMES if embedding_model is not None else MODEL_NAMES[:3])
    if not set(active_models).issubset(MODEL_NAMES):
        raise ValueError("Metode summarization tidak dikenal")
    if "Semantic TextRank + MMR" in active_models and embedding_model is None:
        raise ValueError("Semantic TextRank + MMR membutuhkan embedding_model.")

    sentences = pool["sentence"].astype(str).tolist()
    vector_started = time.perf_counter()
    lexical_matrix = _vectorize(sentences)
    vectorization_seconds = time.perf_counter() - vector_started

    semantic_matrix = None
    alignment_scores = np.zeros(len(pool), dtype=float)
    semantic_seconds = 0.0
    if embedding_model is not None:
        semantic_started = time.perf_counter()
        semantic_matrix = _encode_semantic(sentences, embedding_model, embedding_model_name)
        doc_text_col = "normalized_text" if "normalized_text" in topic_docs else "content"
        doc_texts = topic_docs[doc_text_col].fillna("").astype(str).tolist()
        doc_embeddings = _encode_semantic(doc_texts, embedding_model, embedding_model_name)
        centroid = doc_embeddings.mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm > 0:
            centroid = centroid / centroid_norm
            alignment_scores = np.clip(semantic_matrix @ centroid, -1.0, 1.0)
        semantic_seconds = time.perf_counter() - semantic_started

        # Sentence-level topic alignment prevents off-topic clauses from a
        # multi-issue review from entering the summary for the wrong cluster.
        keep_mask = alignment_scores >= float(topic_alignment_min_similarity)
        minimum_keep = min(max(2, int(n_sentences)), len(pool))
        if int(keep_mask.sum()) < minimum_keep:
            top_idx = np.argsort(-alignment_scores, kind="stable")[:minimum_keep]
            keep_mask = np.zeros(len(pool), dtype=bool)
            keep_mask[top_idx] = True
        pool = pool.loc[keep_mask].reset_index(drop=True)
        lexical_matrix = lexical_matrix[keep_mask]
        semantic_matrix = semantic_matrix[keep_mask]
        alignment_scores = alignment_scores[keep_mask]
        sentences = pool["sentence"].astype(str).tolist()

    tfidf_started = time.perf_counter()
    tfidf_scores = _rank_tfidf(lexical_matrix) if any(m.startswith("TF-IDF") for m in active_models) else np.zeros(len(pool))
    tfidf_seconds = time.perf_counter() - tfidf_started

    textrank_started = time.perf_counter()
    lexical_textrank_scores = _rank_textrank(lexical_matrix, textrank_neighbors) if any(m.startswith("TextRank") and m != "Semantic TextRank + MMR" for m in active_models) else np.zeros(len(pool))
    lexical_textrank_seconds = time.perf_counter() - textrank_started

    semantic_textrank_scores = np.zeros(len(pool), dtype=float)
    semantic_rank_seconds = 0.0
    if semantic_matrix is not None and "Semantic TextRank + MMR" in active_models:
        semantic_started = time.perf_counter()
        centrality = _rank_textrank(semantic_matrix, textrank_neighbors)
        semantic_textrank_scores = 0.75 * _minmax(centrality) + 0.25 * _minmax(alignment_scores)
        semantic_rank_seconds = time.perf_counter() - semantic_started

    n = min(max(1, int(n_sentences)), len(pool))
    tiers = _informativeness_tiers(pool)
    token_sets = _content_token_sets(pool)
    word_counts = np.array([_word_count(text) for text in pool["display_sentence"].astype(str)], dtype=int)
    budget = int(max_summary_words) if max_summary_words is not None else None

    selection_seconds: dict[str, float] = {}

    def timed(name: str, fn):
        started = time.perf_counter()
        result = fn()
        selection_seconds[name] = time.perf_counter() - started
        return result

    selections: dict[str, tuple[list[int], np.ndarray, bool, object]] = {}
    if "TF-IDF Sentence Ranking" in active_models:
        selections["TF-IDF Sentence Ranking"] = (
            timed("TF-IDF Sentence Ranking", lambda: _select_ranked(tfidf_scores, lexical_matrix, tiers, token_sets, word_counts, n, budget)),
            tfidf_scores, False, lexical_matrix,
        )
    if "TextRank" in active_models:
        selections["TextRank"] = (
            timed("TextRank", lambda: _select_ranked(lexical_textrank_scores, lexical_matrix, tiers, token_sets, word_counts, n, budget)),
            lexical_textrank_scores, False, lexical_matrix,
        )
    if "TextRank + MMR" in active_models:
        selections["TextRank + MMR"] = (
            timed("TextRank + MMR", lambda: _select_mmr(lexical_textrank_scores, lexical_matrix, n, float(mmr_lambda), tiers, token_sets, word_counts, budget)),
            lexical_textrank_scores, True, lexical_matrix,
        )
    if semantic_matrix is not None and "Semantic TextRank + MMR" in active_models:
        selections["Semantic TextRank + MMR"] = (
            timed("Semantic TextRank + MMR", lambda: _select_mmr(semantic_textrank_scores, semantic_matrix, n, float(mmr_lambda), tiers, token_sets, word_counts, budget)),
            semantic_textrank_scores, True, semantic_matrix,
        )

    output_rows = []
    metrics: dict[str, dict] = {}
    source_tokens = sum(len(tokenize_id(str(text), False)) for text in topic_docs.get("content", pd.Series(dtype=str)))

    for model_name in active_models:
        if model_name not in selections:
            continue
        indices, scores, preserve_order, similarity_matrix = selections[model_name]
        chosen = pool.iloc[indices].copy().reset_index(drop=True)
        chosen["method_score"] = [float(scores[i]) for i in indices]
        if not preserve_order:
            chosen = chosen.sort_values("method_score", ascending=False, kind="stable").reset_index(drop=True)

        for rank, row in enumerate(chosen.itertuples(index=False), start=1):
            output_rows.append({
                "topic_id": int(topic_id) if topic_id is not None else -999,
                "model": model_name,
                "rank": rank,
                "sentence_id": row.sentence_id,
                "sentence": row.sentence,
                "display_sentence": getattr(row, "display_sentence", row.sentence),
                "source_review_ids": row.source_review_ids,
                "source_review_count": int(row.source_review_count),
                "source_occurrences": int(row.source_occurrences),
                "method_score": float(row.method_score),
                "topic_alignment_score": float(alignment_scores[pool.index[pool["sentence_id"] == row.sentence_id][0]]) if semantic_matrix is not None else 0.0,
            })

        selected_sents = chosen["sentence"].astype(str).tolist()
        selected_ids = chosen["sentence_id"].astype(str).tolist()
        chosen_idx = [int(pool.index[pool["sentence_id"] == sid][0]) for sid in selected_ids]
        metric_matrix = semantic_matrix if semantic_matrix is not None else lexical_matrix
        if len(chosen_idx) >= 2:
            pair_sim = cosine_similarity(metric_matrix[chosen_idx])
            vals = [float(pair_sim[i, j]) for i, j in combinations(range(len(chosen_idx)), 2)]
            redundancy = float(np.clip(np.mean(vals), 0.0, 1.0)) if vals else 0.0
        else:
            redundancy = 0.0

        if keywords:
            summary_tokens = tokenize_id(" ".join(selected_sents))
            kw_tokens = [tokenize_id(str(k)) for k in keywords]
            kw_tokens = [tokens for tokens in kw_tokens if tokens]
            matched = 0
            for phrase in kw_tokens:
                width = len(phrase)
                found = any(summary_tokens[i:i + width] == phrase for i in range(len(summary_tokens) - width + 1))
                matched += int(found)
            keyword_coverage = matched / max(1, len(kw_tokens))
        else:
            keyword_coverage = 0.0

        traceable = 0
        for raw_ids in chosen["source_review_ids"].astype(str):
            try:
                traceable += int(bool(json.loads(raw_ids)))
            except Exception:
                pass
        source_traceability_rate = traceable / max(1, len(chosen))

        if len(chosen_idx) and len(pool):
            coverage_sim = cosine_similarity(metric_matrix, metric_matrix[chosen_idx])
            candidate_coverage = float(np.clip(coverage_sim.max(axis=1).mean(), 0.0, 1.0))
        else:
            candidate_coverage = 0.0
        topic_alignment = float(np.mean(alignment_scores[chosen_idx])) if semantic_matrix is not None and chosen_idx else 0.0
        summary_tokens_count = sum(len(tokenize_id(text, False)) for text in selected_sents)

        # All methods share candidate extraction and, when enabled, semantic
        # topic-alignment filtering. Include shared work for fair runtime comparison.
        shared_runtime = vectorization_seconds + semantic_seconds
        sel_sec = float(selection_seconds.get(model_name, 0.0))
        if model_name == "TF-IDF Sentence Ranking":
            runtime = shared_runtime + tfidf_seconds + sel_sec
        elif model_name == "TextRank":
            runtime = shared_runtime + lexical_textrank_seconds + sel_sec
        elif model_name == "TextRank + MMR":
            runtime = shared_runtime + lexical_textrank_seconds + sel_sec
        else:
            runtime = shared_runtime + semantic_rank_seconds + sel_sec

        metrics[model_name] = {
            "candidate_coverage": candidate_coverage,
            "keyword_coverage": float(keyword_coverage),
            "redundancy": float(redundancy),
            "source_traceability_rate": float(source_traceability_rate),
            "topic_alignment": topic_alignment,
            "compression_ratio": summary_tokens_count / max(1, source_tokens),
            "processing_seconds": float(runtime),
            "shared_preprocessing_seconds": float(shared_runtime),
        }

    return pd.DataFrame(output_rows), metrics


def build_summary_texts(source_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if source_rows.empty:
        return pd.DataFrame(columns=["topic_id", "model", "summary", "selected_sentence_count", "summary_word_count"])
    for (topic_id, model), group in source_rows.groupby(["topic_id", "model"], sort=False):
        group = group.sort_values("rank")
        if "display_sentence" in group.columns:
            texts = [str(d or s) for d, s in zip(group["display_sentence"], group["sentence"])]
        else:
            texts = [clean_display_sentence(str(s)) or str(s) for s in group["sentence"]]
        summary = " ".join(texts)
        rows.append({
            "topic_id": int(topic_id),
            "model": model,
            "summary": summary,
            "selected_sentence_count": int(len(group)),
            "summary_word_count": int(len(re.findall(r"\w+", summary, flags=re.UNICODE))),
        })
    return pd.DataFrame(rows)
