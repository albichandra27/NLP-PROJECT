import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kredivo_project.data import load_reviews, make_unique_documents, build_quality_report

def test_load_reviews_csv_and_column_mapping(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame({"review_text": ["OTP tidak masuk", "OTP tidak masuk", "Limit turun"], "id": ["a", "b", "c"], "score": [1, 1, 2]}).to_csv(path, index=False)
    reviews = load_reviews(path, text_column="review_text", id_column="id")
    docs = make_unique_documents(reviews)
    assert len(reviews) == 3
    assert len(docs) == 2
    assert docs["duplicate_count"].max() == 2

def test_load_reviews_xlsx_and_generate_ids(tmp_path):
    path = tmp_path / "reviews.xlsx"
    pd.DataFrame({"ulasan": ["Aplikasi lambat", "Pembayaran gagal"]}).to_excel(path, index=False)
    reviews = load_reviews(path, text_column="ulasan", id_column=None)
    assert len(reviews) == 2
    assert reviews["reviewId"].str.startswith("generated-").all()

def test_quality_report_separates_raw_duplicates_and_informative_docs(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame({"reviewId": ["a", "b", "c"], "content": ["bagus", "bagus", "OTP tidak masuk"]}).to_csv(path, index=False)
    reviews = load_reviews(path)
    docs = make_unique_documents(reviews)
    report = build_quality_report(reviews, docs)
    assert report["raw_review_count"] == 3
    assert report["unique_normalized_reviews"] == 2
    assert report["generic_praise_review_count"] == 2


def test_xlsx_export_creates_unique_valid_sheet_names():
    from io import BytesIO
    from openpyxl import load_workbook
    from kredivo_project.exporting import build_xlsx_bytes

    payload = build_xlsx_bytes({
        "topic/results": pd.DataFrame({"topic_id": [1], "summary": ["Pembayaran gagal"]}),
        "topic:results": pd.DataFrame({"topic_id": [2], "summary": ["Limit turun"]}),
    })
    workbook = load_workbook(BytesIO(payload), read_only=True)
    assert len(workbook.sheetnames) == 2
    assert workbook.sheetnames[0] != workbook.sheetnames[1]
    assert all(len(name) <= 31 for name in workbook.sheetnames)
