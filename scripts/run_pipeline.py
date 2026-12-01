# ==============================================================================
# Skrip CLI untuk menjalankan pipeline utama secara langsung (tanpa UI Streamlit).
# Secara default hanya menjalankan 1 model final terbaik (benchmark eksternal
# hanya aktif jika diberi flag --with-benchmarks).
# ==============================================================================
import argparse
from pathlib import Path
import sys
# Tambahkan folder src/ ke sys.path agar modul kredivo_project bisa diimpor dari luar paket
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kredivo_project.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan pipeline NLP Kredivo Review Summarization.")
    # Flag opsional agar benchmark eksternal hanya dijalankan saat diminta eksplisit
    parser.add_argument(
        "--with-benchmarks",
        action="store_true",
        help="Jalankan ulang perbandingan multi-model embedding dan summarizer eksternal.",
    )
    args = parser.parse_args()
    # Eksekusi pipeline end-to-end lalu tampilkan ringkasan status outputnya
    result = run_pipeline(run_benchmarks=args.with_benchmarks)
    print("\nSTATUS PIPELINE")
    for key, value in result.items():
        print(f"{key}: {value}")
