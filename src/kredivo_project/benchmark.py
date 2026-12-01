"""Reference-free summarizer benchmark. Validation selects; test is report-only.

The proxy score is deliberately named a quality proxy, not accuracy. Human
reference evaluation is performed separately in evaluation.py.
"""
# ==============================================================================
# Benchmark pembanding model summarizer berbasis metrik intrinsik tanpa referensi:
# Seleksi pemenang wajib lulus exact_evidence_rate == 100% dan skor komposit
# tertinggi pada validation split; split test hanya untuk pelaporan objektif.
# ==============================================================================
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .summarization import MODEL_NAMES, summarize_topic, build_summary_texts

# Bobot metrik proksi kualitas intrinsik (bukan pengganti ROUGE/evaluasi manusia)
QUALITY_WEIGHTS = {
    "candidate_coverage": 0.28,
    "keyword_coverage": 0.19,
    "diversity": 0.19,
    "topic_alignment": 0.29,
    "runtime": 0.05,
}


def exact_evidence_rate(selected: pd.DataFrame, docs: pd.DataFrame) -> float:
    """Verify every selected sentence is present in every linked raw source variant."""
    lookup: dict[str, set[str]] = {}
    for row in docs.itertuples(index=False):
        try:
            variants = json.loads(getattr(row, "source_variants", "[]"))
            if not variants:
                variants = [{"content": row.content, "source_review_ids": json.loads(row.source_review_ids)}]
            for variant in variants:
                for review_id in variant["source_review_ids"]:
                    lookup.setdefault(str(review_id), set()).add(str(variant["content"]))
        except (ValueError, TypeError, KeyError, AttributeError):
            continue

    good = 0
    for row in selected.itertuples(index=False):
        try:
            ids = json.loads(row.source_review_ids)
        except (ValueError, TypeError):
            ids = []
        good += bool(ids) and all(
            any(str(row.sentence) in raw for raw in lookup.get(str(review_id), set()))
            for review_id in ids
        )
    return float(good / max(1, len(selected)))


def _quality_proxy(metrics: dict) -> float:
    diversity = 1.0 - float(metrics.get("redundancy", 0.0))
    try:
        processing_seconds = float(metrics.get("processing_seconds", 0.0))
    except (TypeError, ValueError):
        processing_seconds = 0.0
    if not math.isfinite(processing_seconds) or processing_seconds < 0:
        processing_seconds = 0.0
    # A bounded monotonic efficiency score keeps runtime on a 0..1 scale.
    # Runtime is a small tie-break contribution, never an accuracy metric.
    runtime_score = 1.0 / (1.0 + processing_seconds)
    values = {
        "candidate_coverage": float(metrics.get("candidate_coverage", 0.0)),
        "keyword_coverage": float(metrics.get("keyword_coverage", 0.0)),
        "diversity": diversity,
        "topic_alignment": float(metrics.get("topic_alignment", 0.0)),
        "runtime": runtime_score,
    }
    return float(sum(QUALITY_WEIGHTS[key] * values[key] for key in QUALITY_WEIGHTS))


def benchmark_split(assignments, keywords, cfg, split, embedding_model=None) -> pd.DataFrame:
    subset = assignments[(assignments.topic_split == split) & (assignments.topic_id >= 0)]
    kwmap = keywords.set_index("topic_id")["keywords"].to_dict() if not keywords.empty else {}
    rows = []
    for topic_id, group in subset.groupby("topic_id", sort=True):
        if len(group) < 2:
            continue
        group = group.sort_values("doc_id")
        cap = int(cfg.get("benchmark_docs_per_topic", 50))
        if len(group) > cap:
            group = group.sample(cap, random_state=int(cfg.get("random_state", 42)) + int(topic_id)).sort_values("doc_id")
        keywords_for_topic = [
            value.strip() for value in str(kwmap.get(topic_id, "")).split("|") if value.strip()
        ]
        sources, metrics = summarize_topic(
            group,
            n_sentences=int(cfg.get("summary_sentences", 5)),
            mmr_lambda=float(cfg.get("mmr_lambda", 0.72)),
            keywords=keywords_for_topic,
            topic_id=int(topic_id),
            textrank_neighbors=int(cfg.get("textrank_neighbors", 15)),
            embedding_model=embedding_model,
            embedding_model_name=str(cfg.get("embedding_model", "")),
            max_summary_words=int(cfg.get("summary_word_budget", 90)),
            topic_alignment_min_similarity=float(cfg.get("topic_alignment_min_similarity", 0.20)),
        )
        if sources.empty:
            continue
        for summary_row in build_summary_texts(sources).itertuples(index=False):
            if summary_row.selected_sentence_count < 1:
                continue
            model_metrics = metrics.get(summary_row.model, {})
            selected_sources = sources[sources.model == summary_row.model]
            evidence = exact_evidence_rate(selected_sources, group)
            diversity = 1.0 - float(model_metrics.get("redundancy", 0.0))
            quality = _quality_proxy(model_metrics)
            rows.append({
                "split": split,
                "topic_id": int(topic_id),
                "model": summary_row.model,
                "documents": int(len(group)),
                "summary": summary_row.summary,
                **model_metrics,
                "exact_evidence_rate": evidence,
                "diversity": diversity,
                "quality_score": quality,
                "selected_sentences": int(summary_row.selected_sentence_count),
                "summary_word_count": int(summary_row.summary_word_count),
            })
    return pd.DataFrame(rows)


def rank_models(cases: pd.DataFrame) -> pd.DataFrame:
    if cases.empty:
        return pd.DataFrame()
    expected_models = int(cases["model"].nunique())
    common = cases.groupby("topic_id").model.nunique()
    cases = cases[cases.topic_id.isin(common[common == expected_models].index)]
    if cases.empty:
        return pd.DataFrame()

    columns = [
        "candidate_coverage", "keyword_coverage", "redundancy", "diversity",
        "topic_alignment", "compression_ratio", "exact_evidence_rate",
        "processing_seconds", "quality_score",
    ]
    table = cases.groupby("model")[columns].mean().reset_index()
    table["evaluated_topics"] = cases.groupby("model").topic_id.nunique().reindex(table.model).to_numpy()
    table["eligible"] = table.exact_evidence_rate >= 1 - 1e-12
    table["selection_basis"] = "validation_proxy_not_accuracy"
    return table.sort_values(
        ["eligible", "quality_score", "candidate_coverage", "model"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def run_benchmark(assignments, keywords, out: Path, cfg, embedding_model=None) -> dict:
    validation = benchmark_split(assignments, keywords, cfg, "validation", embedding_model=embedding_model)
    ranking = rank_models(validation)
    test = benchmark_split(assignments, keywords, cfg, "test", embedding_model=embedding_model)
    test_ranking = rank_models(test)
    ranking.to_csv(out / "validation_model_comparison.csv", index=False, encoding="utf-8-sig")
    test_ranking.to_csv(out / "test_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat([validation, test], ignore_index=True).to_csv(out / "benchmark_cases.csv", index=False, encoding="utf-8-sig")

    selected = None if ranking.empty or not bool(ranking.iloc[0].eligible) else str(ranking.iloc[0].model)
    result = {
        "selected_model": selected,
        "status": "selected_by_validation_proxy" if selected else "insufficient_validation_evidence",
        "selection_basis": (
            "validation quality proxy: 28% candidate coverage, 19% keyword coverage, "
            "19% diversity, 29% topic alignment, 5% bounded runtime efficiency; "
            "exact source evidence must be 100%. This proxy is not accuracy."
        ),
        "quality_weights": QUALITY_WEIGHTS,
        "validation_topics": int(validation.topic_id.nunique()) if not validation.empty else 0,
        "test_topics": int(test.topic_id.nunique()) if not test.empty else 0,
        "test_used_for_selection": False,
    }
    (out / "model_selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
