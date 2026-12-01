# ==============================================================================
# Manajemen konfigurasi terpusat proyek (path direktori, parameter default
# pipeline NLP, dan helper pembacaan/penyimpanan config.json).
# ==============================================================================
from __future__ import annotations
import json
from pathlib import Path

# Path utama direktori proyek relatif terhadap lokasi file modul ini
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CONFIG_PATH = ROOT / "config.json"

# Konfigurasi default yang dipakai jika config.json belum ada atau field belum diisi
DEFAULT_CONFIG = {
    "dataset_path": "data/kredivo_reviews_50k.csv",
    "text_column": "content",
    "id_column": "reviewId",
    # Pembagian data kronologis: sisa (70%) menjadi train, 15% val, 15% test
    "validation_size": 0.15,
    "test_size": 0.15,
    "random_state": 42,
    # Batas dokumen pelatihan BERTopic dan ukuran batch transformasi
    "max_fit_docs": 12000,
    "transform_batch_size": 512,
    # Model embedding & summarizer final terpilih hasil benchmark perbandingan
    "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "selected_summary_model": "TextRank + MMR",
    # Daftar kandidat embedding yang dibandingkan pada skrip benchmark eksternal
    "embedding_candidates": [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "LazarusNLP/all-indo-e5-small-v4",
        "LazarusNLP/all-nusabert-base-v4",
        "intfloat/multilingual-e5-base",
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    ],
    "embedding_batch_size": 64,
    "embedding_benchmark_max_fit_docs": 6000,
    "embedding_benchmark_eval_docs": 1500,
    "device": "cpu",
    # Parameter clustering topik BERTopic (HDBSCAN + UMAP) dan representasi c-TF-IDF
    "min_topic_size": 30,
    "umap_n_neighbors": 15,
    "umap_n_components": 5,
    "n_keywords": 12,
    # Anggaran ringkasan ekstraktif per topik beserta filter & bobot TextRank + MMR
    "summary_sentences": 5,
    "summary_word_budget": 90,
    "topic_alignment_min_similarity": 0.20,
    "mmr_lambda": 0.72,
    "textrank_neighbors": 15,
    # Parameter sampling referensi evaluasi & ambang batas lolos label audit (fail-closed)
    "reference_topics": 30,
    "reference_examples_per_topic": 15,
    "audit_sample_size": 200,
    "audit_min_agreement": 0.80,
    "audit_min_class_agreement": 0.70,
    "audit_min_class_support": 10,
    "stopword_removal": True,
    "save_topic_model": True,
    # Ambang minimum kemiripan semantik saat inferensi ulasan baru & model BERTScore
    "inference_min_similarity": 0.42,
    "bertscore_model": "bert-base-multilingual-cased",
    "benchmark_docs_per_topic": 50,
}

def load_config(path: Path | None = None) -> dict:
    # Muat config.json dan gabungkan di atas DEFAULT_CONFIG agar key selalu lengkap
    path = path or CONFIG_PATH
    if not path.exists():
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2, ensure_ascii=False), encoding="utf-8")
        return DEFAULT_CONFIG.copy()
    user_cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg = DEFAULT_CONFIG.copy()
    cfg.update(user_cfg)
    return cfg

def resolve_path(value: str | Path) -> Path:
    # Ubah path relatif di config menjadi path absolut terhadap root proyek
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def save_config(config: dict, path: Path | None = None) -> Path:
    """Persist user-selected dataset and pipeline configuration."""
    target = path or CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
