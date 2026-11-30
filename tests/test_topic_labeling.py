import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kredivo_project.topic_labeling import (
    classify_topic_kind,
    enrich_topic_labels,
    format_topic_label,
)


def test_b1_topic_labeling_classifies_substantive_vs_praise_cleanly():
    assert classify_topic_kind("bagus bagus | baik bagus | good | nice", 8) == "praise_reaction"
    assert classify_topic_kind("alus | muantap | gacor | mmbntu | bguss", 9) == "praise_reaction"
    assert classify_topic_kind("best | terbaik terbaik | terbaik | terbaik best", 24) == "praise_reaction"

    assert classify_topic_kind("pin | lupa pin | reset | reset pin | login", 32) == "substantive"
    assert format_topic_label("pin | lupa pin | reset | reset pin | login", 32) == "Masalah Login, OTP & Reset PIN"

    assert classify_topic_kind("mudah mudah | mudah digunakan | simple | gampang", 5) == "substantive"
    assert format_topic_label("mudah mudah | mudah digunakan | simple | gampang", 5) == "Kemudahan Penggunaan & UI/UX"

    assert format_topic_label("ongkir gratis | paket rusak | kurir telat", 3) == "Ongkir Gratis · Paket Rusak · Kurir Telat"
    assert format_topic_label("", -1) == "Outlier / belum terkelompok"


def test_enrich_topic_labels_disambiguates_and_matches_production_outputs():
    synthetic = pd.DataFrame([
        {"topic_id": -1, "keywords": ""},
        {"topic_id": 0, "keywords": "limit | naik limit | limit besar"},
        {"topic_id": 1, "keywords": "limit | naik | limitnya | limit baru"},
        {"topic_id": 2, "keywords": "jos | mantap mantap | sipp"},
    ])
    enriched = enrich_topic_labels(synthetic)
    assert enriched.loc[enriched["topic_id"] == -1, "topic_kind"].iloc[0] == "outlier"
    assert enriched.loc[enriched["topic_id"] == 2, "topic_kind"].iloc[0] == "praise_reaction"
    pos_labels = enriched.loc[enriched["topic_id"] >= 0, "topic_label"].tolist()
    assert len(pos_labels) == len(set(pos_labels))
    assert all("|" not in lbl for lbl in pos_labels)

    topics_path = ROOT / "outputs" / "topics.csv"
    if topics_path.exists():
        prod = pd.read_csv(topics_path, keep_default_na=False)
        pos = prod[prod["topic_id"].astype(int) >= 0]
        assert "topic_kind" in prod.columns
        assert int(pos["topic_label"].duplicated().sum()) == 0
        assert not pos["topic_label"].astype(str).str.contains(r"\|", regex=True).any()
        assert (prod.loc[prod["topic_id"].astype(int) == 8, "topic_kind"] == "praise_reaction").all()
        assert (prod.loc[prod["topic_id"].astype(int) == 32, "topic_kind"] == "substantive").all()


def test_web_focus_substantive_topics_filter_toggle():
    if not (ROOT / "outputs" / "topics.csv").exists():
        return
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception

    # Overview focus checkbox defaults to True (hides praise clusters)
    overview_cb = at.checkbox(key="overview_focus_substantive_topics")
    assert overview_cb.value is True

    # Topic Explorer keeps substantive topics cleanly labeled and hides praise by default
    at.sidebar.radio(key="nav_page").set_value("Topic Explorer")
    at.run()
    assert not at.exception
    explorer_cb = at.checkbox(key="explorer_focus_substantive_topics")
    assert explorer_cb.value is True
    options = at.selectbox(key="topic_explorer_select").options
    assert str(options[0]).startswith("#1 — Pinjaman, Skor & Akun Diblokir (ID 0")
    assert str(options[1]).startswith("#2 — Kemudahan Penggunaan & UI/UX (ID 5")
    assert str(options[2]).startswith("#3 — Limit & Kenaikan Limit (ID 2")
    assert any("Masalah Login, OTP & Reset PIN" in str(opt) for opt in options)
    assert not any("Bagus / Good / Nice" in str(opt) for opt in options)
    assert any("Pinjaman, Skor & Akun Diblokir" in str(sh.value) for sh in at.subheader)

    # Switching sort mode to BERTopic ID keeps IDs monotonically increasing (0 -> 2 -> 3 -> 5)
    at.selectbox(key="explorer_topic_sort").select("ID Topik BERTopic (Berurutan 0, 1, 2, ...)").run()
    assert not at.exception
    id_sorted_opts = at.selectbox(key="topic_explorer_select").options
    assert "(ID 0 " in str(id_sorted_opts[0])
    assert "(ID 2 " in str(id_sorted_opts[1])
    assert "(ID 3 " in str(id_sorted_opts[2])
    assert "(ID 5 " in str(id_sorted_opts[3])

    # Toggling filter off brings praise topics back with monotonic #1..N / ID 0..N order
    explorer_cb = at.checkbox(key="explorer_focus_substantive_topics")
    explorer_cb.uncheck()
    at.run()
    assert not at.exception
    options_all = at.selectbox(key="topic_explorer_select").options
    assert "(ID 0 " in str(options_all[0])
    assert "(ID 1 " in str(options_all[1])
    assert "(ID 2 " in str(options_all[2])
    assert any("Apresiasi Umum: Bagus / Good / Nice" in str(opt) for opt in options_all)
