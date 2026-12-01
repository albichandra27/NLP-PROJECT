"""External experiment runner for multi-embedding, multi-summarizer, and ROUGE comparisons."""
# ==============================================================================
# Runner eksperimen terpisah (di luar aplikasi produksi) untuk melakukan:
# 1) Perbandingan multi-model embedding, dan
# 2) Perbandingan multi-model summarizer + evaluasi ROUGE/BERTScore.
# ==============================================================================

from pathlib import Path
import sys

# Arahkan import ke folder src/ proyek
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kredivo_project.pipeline import run_pipeline


def main() -> None:
    """Execute full offline comparative benchmarks outside the main production web app."""
    # Panggil run_pipeline dengan run_benchmarks=True khusus untuk riset/komparasi model
    result = run_pipeline(run_benchmarks=True)
    print("\nSTATUS BENCHMARK EKSTERNAL")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
