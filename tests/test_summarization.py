import json
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kredivo_project.summarization import summarize_topic, build_summary_texts, MODEL_NAMES

def sample_docs():
    rows = [
        {"doc_id":"a", "content":"Aplikasi sering gagal saat login. Kode OTP tidak masuk.", "source_review_ids":json.dumps(["r1"]), "duplicate_count":1},
        {"doc_id":"b", "content":"Saya tidak bisa login karena OTP tidak diterima.", "source_review_ids":json.dumps(["r2"]), "duplicate_count":1},
        {"doc_id":"c", "content":"Login aplikasi gagal setelah pembaruan.", "source_review_ids":json.dumps(["r3"]), "duplicate_count":1},
        {"doc_id":"d", "content":"Aplikasi lambat ketika membuka halaman pembayaran.", "source_review_ids":json.dumps(["r4"]), "duplicate_count":1},
    ]
    return pd.DataFrame(rows)

def test_three_extractors_return_source_traceable_sentences():
    outputs, metrics = summarize_topic(sample_docs(), n_sentences=2, keywords=["login", "otp"], topic_id=4)
    assert set(outputs["model"]) == set(MODEL_NAMES[:3])
    assert len(outputs) == 6
    assert outputs["source_review_ids"].map(lambda x: len(json.loads(x)) > 0).all()
    assert set(metrics) == set(MODEL_NAMES[:3])
    assert all(0 <= m["keyword_coverage"] <= 1 for m in metrics.values())
    assert all(0 <= m["source_traceability_rate"] <= 1 for m in metrics.values())
    summaries = build_summary_texts(outputs)
    assert len(summaries) == 3
    assert summaries["summary"].str.len().gt(0).all()


def test_source_ids_are_not_shared_between_normalized_but_different_raw_sentences():
    from kredivo_project.data import make_unique_documents
    from kredivo_project.summarization import build_sentence_pool
    raw = pd.DataFrame([
        {"reviewId": "r-slang", "content": "Gak bisa login", "score": 1, "issue_category": "login_biometric", "severity_level": "high"},
        {"reviewId": "r-formal", "content": "Tidak bisa login", "score": 1, "issue_category": "login_biometric", "severity_level": "high"},
    ])
    from kredivo_project.preprocessing import normalize_text, is_generic_praise
    raw["normalized_text"] = raw["content"].map(normalize_text)
    docs = make_unique_documents(raw)
    assert len(docs) == 1
    pool = build_sentence_pool(docs)
    mapping = {row.sentence: set(json.loads(row.source_review_ids)) for row in pool.itertuples(index=False)}
    assert mapping["Gak bisa login"] == {"r-slang"}
    assert mapping["Tidak bisa login"] == {"r-formal"}


def test_vectorizer_relaxes_max_df_for_homogeneous_short_texts():
    # Common tokens can all be pruned at max_df=0.98 in tiny topic clusters.
    docs = pd.DataFrame([
        {"doc_id": "u1", "content": "pembayaran tagihan gagal", "source_review_ids": json.dumps(["r1"]), "duplicate_count": 1},
        {"doc_id": "u2", "content": "pembayaran tagihan gagal ..", "source_review_ids": json.dumps(["r2"]), "duplicate_count": 1},
        {"doc_id": "u3", "content": "pembayaran tagihan gagal !!!", "source_review_ids": json.dumps(["r3"]), "duplicate_count": 1},
    ])
    outputs, metrics = summarize_topic(docs, n_sentences=2, keywords=["membantu"], topic_id=9)
    assert set(outputs["model"]) == set(MODEL_NAMES[:3])
    assert len(outputs) > 0
    assert all(0 <= value["redundancy"] <= 1 for value in metrics.values())


def test_semantic_textrank_mmr_uses_embedding_and_topic_alignment():
    import numpy as np
    class FakeEmbeddingModel:
        def encode(self, texts, **kwargs):
            vocab = ["login", "otp", "limit", "bunga", "gagal", "pembayaran"]
            matrix = []
            for text in texts:
                low = str(text).casefold()
                matrix.append([float(word in low) for word in vocab])
            arr = np.asarray(matrix, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.maximum(norms, 1e-9)
    docs = sample_docs()
    outputs, metrics = summarize_topic(
        docs, n_sentences=2, keywords=["login", "otp"], topic_id=4,
        model_names=["Semantic TextRank + MMR"],
        embedding_model=FakeEmbeddingModel(),
        embedding_model_name="fake-indonesian-embedding",
        max_summary_words=30,
        topic_alignment_min_similarity=0.0,
    )
    assert not outputs.empty
    assert set(outputs["model"]) == {"Semantic TextRank + MMR"}
    assert metrics["Semantic TextRank + MMR"]["topic_alignment"] > 0


def test_summarizer_filters_fragments_near_duplicates_and_cleans_display_emoji():
    from kredivo_project.benchmark import exact_evidence_rate
    from kredivo_project.preprocessing import _EMOJI_RE
    docs = pd.DataFrame([
        {"doc_id": "1", "content": "kredivo. y turun. tim.", "source_review_ids": json.dumps(["r1"]), "duplicate_count": 1},
        {"doc_id": "2", "content": "tidak pernah telat bayar.", "source_review_ids": json.dumps(["r2"]), "duplicate_count": 1},
        {"doc_id": "3", "content": "padahal saya tidak pernah telat bayar.", "source_review_ids": json.dumps(["r3"]), "duplicate_count": 1},
        {"doc_id": "4", "content": "TIDAK PERNAH TELAT BAYAR.", "source_review_ids": json.dumps(["r4"]), "duplicate_count": 1},
        {"doc_id": "5", "content": "aplikasi pinjaman yang sangat membantu 😇 🙏 karena prosesnya cepat.", "source_review_ids": json.dumps(["r5"]), "duplicate_count": 1},
        {"doc_id": "6", "content": "limit kredit saya mendadak diturunkan padahal tagihan selalu lunas.", "source_review_ids": json.dumps(["r6"]), "duplicate_count": 1},
        {"doc_id": "7", "content": "akun kredivo terblokir tanpa pemberitahuan jelas setelah pelunasan.", "source_review_ids": json.dumps(["r7"]), "duplicate_count": 1},
    ])
    outputs, _ = summarize_topic(docs, n_sentences=3, keywords=["pinjaman", "limit", "akun"], topic_id=0)
    summaries = build_summary_texts(outputs)
    assert exact_evidence_rate(outputs, docs) == 1.0
    for model_name in MODEL_NAMES[:3]:
        model_rows = outputs[outputs["model"] == model_name]
        shown = model_rows["display_sentence"].astype(str).tolist()
        # Fragments are deprioritized while >= 3-content-token candidates are available.
        assert not any(s.casefold().rstrip(".") in {"kredivo", "y turun", "tim"} for s in shown)
        # Near-duplicate variants of "tidak pernah telat bayar" appear at most once.
        telat_count = sum("telat bayar" in s.casefold() for s in shown)
        assert telat_count <= 1
        # Display text and summary have emoji stripped.
        assert all(not _EMOJI_RE.search(s) for s in shown)
        summary_text = summaries.loc[summaries["model"] == model_name, "summary"].iloc[0]
        assert not _EMOJI_RE.search(summary_text)

