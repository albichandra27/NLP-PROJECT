import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kredivo_project.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan pipeline NLP Kredivo Review Summarization.")
    parser.add_argument(
        "--with-benchmarks",
        action="store_true",
        help="Jalankan ulang perbandingan multi-model embedding dan summarizer eksternal.",
    )
    args = parser.parse_args()
    result = run_pipeline(run_benchmarks=args.with_benchmarks)
    print("\nSTATUS PIPELINE")
    for key, value in result.items():
        print(f"{key}: {value}")
