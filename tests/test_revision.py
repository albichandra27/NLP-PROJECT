import json
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from kredivo_project.preprocessing import normalize_text, topic_text, document_key, is_generic_praise
from kredivo_project.summarization import summarize_topic, build_sentence_pool
from kredivo_project.benchmark import exact_evidence_rate, run_benchmark, _quality_proxy


def test_clean_reaction_and_private_patterns():
    s = normalize_text('GABISA login 😡👍🏽 email abc@example.com https://example.com 081234567890')
    assert 'tidak bisa login' in s and 'emoji_marah' in s
    assert 'example' not in s and '081234567890' not in s
    assert topic_text(s) == 'tidak bisa login email'
    assert document_key('login gagal 😡') == document_key('login gagal')
    assert is_generic_praise(normalize_text('👍👍'))
    assert not is_generic_praise(normalize_text('tidak bisa login 😡'))


def test_single_model_and_evidence():
    docs = pd.DataFrame([{'doc_id':str(i),'content':t,'source_review_ids':json.dumps([str(i)]),'duplicate_count':1} for i,t in enumerate(['Pembayaran gagal setelah update','Tagihan sudah dibayar tetapi belum tercatat','Bagus 👍','Hubungi 081234567890'])])
    pool = build_sentence_pool(docs)
    assert len(pool) == 2
    selected, metrics = summarize_topic(docs, 2, model_names=['TF-IDF Sentence Ranking'])
    assert set(selected.model) == {'TF-IDF Sentence Ranking'}
    assert exact_evidence_rate(selected, docs) == 1
    assert 0 <= metrics['TF-IDF Sentence Ranking']['candidate_coverage'] <= 1


def test_no_validation_no_winner(tmp_path):
    docs = pd.DataFrame([{'doc_id':str(i),'content':t,'source_review_ids':json.dumps([str(i)]),'duplicate_count':1,'topic_id':0,'topic_split':'test'} for i,t in enumerate(['Pembayaran gagal','Tagihan belum tercatat','Tidak bisa bayar'])])
    result = run_benchmark(docs,pd.DataFrame([{'topic_id':0,'keywords':'bayar | tagihan'}]),tmp_path,{'summary_sentences':2})
    assert result['selected_model'] is None
    assert result['test_topics'] == 1


def test_quality_proxy_includes_bounded_runtime_without_calling_it_accuracy():
    fast = _quality_proxy({
        "candidate_coverage": 0.8, "keyword_coverage": 0.7,
        "redundancy": 0.2, "topic_alignment": 0.9,
        "processing_seconds": 0.2,
    })
    slow = _quality_proxy({
        "candidate_coverage": 0.8, "keyword_coverage": 0.7,
        "redundancy": 0.2, "topic_alignment": 0.9,
        "processing_seconds": 2.0,
    })
    assert 0.0 <= slow < fast <= 1.0


def test_quality_proxy_handles_missing_or_invalid_runtime():
    baseline = _quality_proxy({
        "candidate_coverage": 0.5, "keyword_coverage": 0.5,
        "redundancy": 0.5, "topic_alignment": 0.5,
    })
    invalid = _quality_proxy({
        "candidate_coverage": 0.5, "keyword_coverage": 0.5,
        "redundancy": 0.5, "topic_alignment": 0.5,
        "processing_seconds": float("nan"),
    })
    assert baseline == invalid
