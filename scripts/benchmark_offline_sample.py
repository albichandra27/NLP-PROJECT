"""Quick reproducible real-data comparison, using unverified CSV category labels as proxy groups.
Not a BERTopic evaluation or production model selection. Run from the project folder.
"""
# ==============================================================================
# Skrip uji cepat offline berbasis sampel data asli menggunakan label kategori
# bawaan CSV (hanya sebagai proxy grup, bukan evaluasi BERTopic ataupun seleksi
# model produksi resmi).
# ==============================================================================
import sys
from pathlib import Path
import json
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
# Arahkan import ke folder src/ proyek
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from kredivo_project.data import make_unique_documents
from kredivo_project.preprocessing import normalize_text, document_key, tokenize_id, is_generic_praise
from kredivo_project.benchmark import benchmark_split, rank_models
from kredivo_project.config import load_config, resolve_path


def main():
    # Muat konfigurasi dan baca kolom minimal untuk audit serta penyampelan cepat
    cfg = load_config()
    raw = pd.read_csv(resolve_path(cfg['dataset_path']), usecols=['reviewId','content','issue_category'])
    # Hitung ringkasan kualitas awal data mentah sebelum deduplikasi dan penyaringan
    audit = {'raw_rows':len(raw),'empty_content':int(raw.content.fillna('').str.strip().eq('').sum()),'duplicate_review_ids':int(raw.reviewId.duplicated().sum()),'exact_duplicate_content_extra':int(raw.content.duplicated().sum())}
    raw = raw.dropna(subset=['reviewId','content','issue_category']).drop_duplicates('reviewId').copy()
    # Cek hasil normalisasi awal untuk menghitung pujian generik dan kemunculan token emoji
    raw['normalized_text'] = raw.content.map(normalize_text)
    audit['normalized_empty'] = int(raw.normalized_text.eq('').sum())
    audit['reaction_or_generic_nonempty'] = int(raw.normalized_text.map(lambda t: bool(t) and is_generic_praise(t)).sum())
    audit['emoji_token_rows'] = int(raw.normalized_text.str.contains(r'\bemoji_').sum())
    # Gunakan document_key agar duplikat yang identik setelah normalisasi ikut terdeteksi
    raw['normalized_text'] = raw.content.map(document_key)
    informative = raw[raw.normalized_text.ne('') & ~raw.normalized_text.map(is_generic_praise)].drop_duplicates('normalized_text')
    audit['informative_unique_normalized'] = len(informative)
    # Ambil maksimal 8 kategori besar (>=130 ulasan) di luar kategori umum/lainnya
    cats = informative.issue_category.value_counts()
    groups = cats[(cats >= 130) & (~cats.index.isin(['general_satisfaction','other','unknown']))].head(8).index
    samples, kws = [], []
    for tid, category in enumerate(groups):
        # Ambil 130 sampel per kategori lalu bagi menjadi train (50), val (40), test (40)
        group = informative[informative.issue_category == category].sample(130,random_state=42+tid)
        docs = make_unique_documents(group).reset_index(drop=True)
        docs['topic_id'] = tid
        docs['topic_split'] = ['train']*50+['validation']*40+['test']*40
        # Ekstrak kata kunci kategori hanya dari porsi train agar tidak bocor ke val/test
        v = CountVectorizer(tokenizer=tokenize_id, token_pattern=None, lowercase=False, ngram_range=(1,2), min_df=2)
        mat = v.fit_transform(docs.iloc[:50].normalized_text)
        freqs = mat.sum(axis=0).A1
        top = sorted(zip(v.get_feature_names_out(),freqs),key=lambda x:(-x[1],x[0]))[:12]
        kws.append({'topic_id':tid,'keywords':' | '.join(k for k,_ in top),'proxy_category':category})
        samples.append(docs)
    ass = pd.concat(samples,ignore_index=True)
    kw = pd.DataFrame(kws)
    # Jalankan benchmark summarizer pada split validation dan test secara terpisah
    val = benchmark_split(ass,kw,cfg,'validation'); test = benchmark_split(ass,kw,cfg,'test')
    ranking = pd.concat([rank_models(val).assign(split='validation'),rank_models(test).assign(split='test')],ignore_index=True)
    # Simpan hasil pemeringkatan, contoh kasus, dan metadata audit ke folder outputs/
    out = ROOT/'outputs'; out.mkdir(exist_ok=True)
    ranking.to_csv(out/'offline_sample_comparison.csv',index=False)
    pd.concat([val,test],ignore_index=True).merge(kw[['topic_id','proxy_category']],on='topic_id').to_csv(out/'offline_sample_cases.csv',index=False)
    (out/'offline_sample_metadata.json').write_text(json.dumps({'purpose':'CSV category proxy benchmark; not BERTopic; no gold summaries','groups':list(groups),'documents':len(ass),'train_per_group':50,'validation_per_group':40,'test_per_group':40,'data_audit':audit},indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2)); print(ranking.to_string(index=False))

if __name__ == '__main__':
    main()
