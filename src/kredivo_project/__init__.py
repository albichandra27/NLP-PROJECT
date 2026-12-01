# ==============================================================================
# Inisialisasi paket kredivo_project dan pengaturan direktori cache Numba agar
# aman saat UMAP/HDBSCAN dijalankan di berbagai lingkungan OS/user.
# ==============================================================================
import os
import tempfile

# Arahkan cache kompilasi Numba ke folder sementara sistem bila belum disetel
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "numba_cache")

"""Topic-Based, Evidence-Grounded Multi-Document Extractive Summarization."""
__version__ = "1.0.0"
