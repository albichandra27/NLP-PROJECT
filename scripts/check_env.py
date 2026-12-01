"""Lightweight environment and hardware readiness check for teammates.

Uses only the Python standard library so it can run before installing
dependencies or creating `.venv`. Does not execute heavy NLP models.
"""
# ==============================================================================
# Pemeriksaan kesiapan perangkat keras & dependensi Python sebelum setup/running.
# Sengaja hanya memakai pustaka standar Python agar bisa dijalankan lebih awal.
# ==============================================================================
from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Ambang batas minimum spesifikasi lingkungan agar pipeline BERTopic berjalan lancar
ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 10)
MIN_RAM_GB = 7.5
REC_RAM_GB = 15.0
MIN_DISK_GB = 5.0


def _get_ram_gb() -> tuple[float | None, float | None]:
    """Return (total_gb, available_gb) using OS APIs without external packages."""
    system = platform.system()
    try:
        # Gunakan Windows API GlobalMemoryStatusEx agar tidak perlu menginstal psutil
        if system == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024 ** 3
                return stat.ullTotalPhys / gb, stat.ullAvailPhys / gb
        elif system == "Linux":
            # Baca kapasitas RAM langsung dari /proc/meminfo pada sistem Linux
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            total_kb = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
            avail_kb = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)
            if total_kb:
                kb_to_gb = 1024 ** 2
                total = int(total_kb.group(1)) / kb_to_gb
                avail = int(avail_kb.group(1)) / kb_to_gb if avail_kb else None
                return total, avail
        elif system == "Darwin":
            # Ambil total RAM macOS lewat perintah sysctl
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            total = int(out) / (1024 ** 3)
            return total, None
    except Exception:
        pass
    return None, None


def _get_gpu_summary() -> str:
    # Deteksi ketersediaan GPU NVIDIA lewat utilitas nvidia-smi jika terpasang
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out:
                return (
                    f"NVIDIA GPU terdeteksi ({out.splitlines()[0].strip()}) — default pakai CPU; "
                    "jika PyTorch CUDA sudah terpasang, opsional set device='cuda' di config.json"
                )
        except Exception:
            pass
    return "Tidak ada GPU NVIDIA terdeteksi (CPU mode didukung penuh)"


def _parse_requirements(req_path: Path) -> list[tuple[str, str, str | None]]:
    """Return list of (package_name, spec_line, marker) from requirements.txt."""
    items: list[tuple[str, str, str | None]] = []
    if not req_path.exists():
        return items
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        # Abaikan komentar dan pisahkan environment marker (misal batas versi Python)
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        marker = None
        if ";" in line:
            line, marker = [part.strip() for part in line.split(";", 1)]
        name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip()
        if name:
            items.append((name, line, marker))
    return items


def _marker_applies(marker: str | None) -> bool:
    # Evaluasi environment marker sederhana seperti 'python_version < "3.14"'
    if not marker:
        return True
    match = re.fullmatch(r'python_version\s*<\s*["\'](\d+)\.(\d+)["\']', marker)
    if match:
        limit = (int(match.group(1)), int(match.group(2)))
        return sys.version_info[:2] < limit
    return True


def main() -> int:
    # Tampilkan informasi OS, versi Python, dan status virtual environment (.venv)
    print("=== CEK SPESIFIKASI & ENVIRONMENT PROYEK ===")
    print(f"Folder proyek  : {ROOT}")
    print(f"Sistem operasi : {platform.system()} {platform.release()} ({platform.machine()})")

    py_ok = sys.version_info >= MIN_PYTHON
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    py_label = f"{platform.python_version()} ({sys.executable})"
    print(f"Python aktif   : {py_label} -> {'OK' if py_ok else 'TERLALU LAMA (minimal 3.10)'}")
    print(f"Mode venv      : {'Aktif (.venv / virtual env)' if in_venv else 'Global/system Python'}")

    venv_py = ROOT / ".venv" / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    print(f"Folder .venv   : {'Tersedia (' + str(venv_py) + ')' if venv_py.exists() else 'Belum dibuat (jalankan run_windows.bat atau ./run_unix.sh)'}")

    # Cek kapasitas CPU, RAM, sisa ruang disk, serta ketersediaan GPU
    cpus = os.cpu_count() or 1
    total_ram, avail_ram = _get_ram_gb()
    ram_ok = total_ram is None or total_ram >= MIN_RAM_GB
    if total_ram is not None:
        avail_txt = f", tersedia {avail_ram:.1f} GB" if avail_ram is not None else ""
        rec_note = "OK (>= 16 GB disarankan)" if total_ram >= REC_RAM_GB else ("CUKUP (minimal 8 GB; 16 GB lebih nyaman)" if ram_ok else "RENDAH (< 8 GB)")
        print(f"CPU / RAM      : {cpus} thread | Total {total_ram:.1f} GB{avail_txt} -> {rec_note}")
    else:
        print(f"CPU / RAM      : {cpus} thread | RAM tidak terbaca otomatis")

    disk_free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    disk_ok = disk_free_gb >= MIN_DISK_GB
    print(f"Disk kosong    : {disk_free_gb:.1f} GB -> {'OK' if disk_ok else 'PERHATIAN (< 5 GB)'}")
    print(f"Akselerasi GPU : {_get_gpu_summary()}")

    # Verifikasi keberadaan file utama proyek dan dataset aktif di config.json
    print("\n=== CEK FILE PROYEK ===")
    cfg_path = ROOT / "config.json"
    req_path = ROOT / "requirements.txt"
    app_path = ROOT / "app.py"
    dataset_path = ROOT / "data" / "kredivo_reviews_50k.csv"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw_ds = Path(cfg.get("dataset_path", "data/kredivo_reviews_50k.csv"))
            dataset_path = raw_ds if raw_ds.is_absolute() else ROOT / raw_ds
        except Exception as exc:
            print(f"config.json    : ERROR ({exc})")
    for label, path in [("app.py", app_path), ("config.json", cfg_path), ("requirements", req_path), ("Dataset aktif", dataset_path)]:
        status = f"OK ({path.name})" if path.exists() else f"TIDAK ADA ({path})"
        print(f"{label:15s}: {status}")

    # Periksa setiap paket di requirements.txt menggunakan importlib.metadata
    print("\n=== CEK DEPENDENSI PYTHON ===")
    reqs = _parse_requirements(req_path)
    missing: list[str] = []
    skipped: list[str] = []
    installed_count = 0
    for name, spec, marker in reqs:
        if not _marker_applies(marker):
            skipped.append(f"{name} (dilewati di Python {sys.version_info.major}.{sys.version_info.minor}; ada fallback bawaan)")
            continue
        try:
            ver = importlib.metadata.version(name)
            installed_count += 1
            print(f"  [OK]   {spec:<30s} -> terpasang {ver}")
        except importlib.metadata.PackageNotFoundError:
            missing.append(spec)
            print(f"  [MISS] {spec:<30s} -> belum terpasang")

    for note in skipped:
        print(f"  [INFO] {note}")

    # Ringkas status kesiapan akhir untuk memudahkan pengguna atau rekan tim
    print("\n=== RINGKASAN ===")
    if not py_ok:
        print("STATUS: PERLU UPGRADE PYTHON -> Instal Python 3.10+ (disarankan 3.11 - 3.14).")
        return 1
    if missing:
        if venv_py.exists() and not in_venv:
            print(
                f"STATUS: Python sistem belum berisi {len(missing)} paket (normal jika memakai .venv). "
                f"Cek .venv dengan: {venv_py} scripts/check_env.py"
            )
        else:
            print(f"STATUS: SIAP SETUP -> {len(missing)} paket belum terpasang. Jalankan run_windows.bat (Windows) atau ./run_unix.sh (Linux/macOS).")
        return 0
    print(f"STATUS: SIAP DIPAKAI -> Python {platform.python_version()} dan semua {installed_count} dependensi sudah terpasang.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
