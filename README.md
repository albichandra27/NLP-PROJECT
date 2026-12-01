# Kredivo Topic-Based Summarization

Aplikasi Streamlit untuk analisis ulasan pelanggan Kredivo berbahasa Indonesia menggunakan **BERTopic**, **c-TF-IDF**, dan **multi-document extractive summarization** berbasis bukti (`reviewId` traceability).

> **Penting untuk anggota tim:** gunakan folder utama (root) repositori ini (`app.py`, `run_windows.bat`, `run_unix.sh`). Folder `Kredivo_Topic_Based_Summarization/` hanya arsip versi awal.

---

## 1. Spesifikasi Perangkat & Prasyarat

Sebelum mulai, pastikan perangkat memenuhi spesifikasi berikut:

| Komponen | Minimum | Disarankan |
|---|---|---|
| **Sistem Operasi** | Windows 10/11, Linux, atau macOS | Windows 10/11, macOS, atau Ubuntu/Linux modern |
| **Python** | **3.10 atau lebih baru** | **3.11 – 3.14** (launcher otomatis menyesuaikan versi Python yang terpasang) |
| **Git** | Git terpasang (atau unduh ZIP dari GitHub) | Git CLI |
| **RAM** | **8 GB** | **16 GB** (lebih nyaman untuk benchmark 5 model embedding) |
| **Ruang Disk Kosong** | **5 GB** | **10 GB** (untuk `.venv`, PyTorch, cache model Hugging Face, dan hasil `outputs/`) |
| **GPU** | Tidak wajib (CPU didukung penuh) | Opsional (NVIDIA CUDA jika PyTorch CUDA terpasang) |
| **Internet** | Diperlukan saat setup pertama & unduhan model | Bisa offline setelah paket & model tersimpan di cache lokal |

---

## 2. Mulai dari Nol (Step-by-Step Setelah Clone GitHub)

### Ringkasan Cepat: Harus Ngapain & Klik Apa Saja? (Windows)
1. **Clone repo** (atau ekstrak ZIP ke folder biasa) dan buka folder `NLP_ProjectAkhir_Summarization`.
2. **Cek spesifikasi laptop** dengan membuka CMD/PowerShell di folder tersebut lalu ketik `py -3 scripts\check_env.py` (pastikan Python `>= 3.10`, RAM `>= 8 GB`, disk kosong `>= 10 GB`).
3. **Setup & buka aplikasi pertama kali:** di File Explorer, **klik dua kali `run_windows.bat`**.
   - Tunggu ~4–11 menit saat unduh & pasang paket (`.venv`) sampai browser otomatis membuka `http://localhost:8501`. *(Jangan tutup jendela hitam terminal selama dashboard dipakai.)*
4. **Di dalam dashboard Streamlit (kondisi awal masih kosong/bersih):**
   - *(Opsional)* Klik **Dataset Manager** di sidebar kiri jika ingin mengunggah dataset CSV/XLSX lain (kalau tidak upload, otomatis memakai dataset bawaan `data/kredivo_reviews_50k.csv`).
   - Klik tombol **Jalankan Pipeline NLP** di sidebar kiri untuk menjalankan pipeline produksi secara langsung menggunakan arsitektur pemenang (**`paraphrase-multilingual-MiniLM-L12-v2` + `TextRank + MMR`**) tanpa mengulang proses komparasi multi-model (proses pertama mengunduh model Hugging Face; pasang charger dan matikan auto-sleep laptop).
   - *(Opsional — untuk eksperimen komparasi eksternal)* Jalankan `python scripts/run_benchmarks.py` (atau `python scripts/run_pipeline.py --with-benchmarks`) di terminal bila ingin menjalankan ulang perbandingan 5 kandidat embedding dan 4 metode summarization secara terpisah di luar antarmuka utama.
   - Setelah selesai, klik 6 halaman utama di sidebar: **Overview** (dilengkapi kartu **Arsitektur Terbaik Aktif**), **Dataset Manager**, **Topic Explorer**, **Analyze New Reviews** (bisa klik **Isi Contoh Demo** → **Analyze Manual Reviews**), **Review Explorer & Data Audit**, dan **Pipeline Audit & Gap Analysis**.
5. **Membuka ulang di hari berikutnya:** setelah `.venv` sudah terpasang, cukup **klik dua kali `run_dashboard_windows.bat`** untuk langsung membuka dashboard. *(Jika baru `git pull` dari GitHub dan ada update dependensi, baru klik `run_windows.bat` lagi.)*

---

### Langkah 1 — Clone repositori
```bash
git clone https://github.com/indhhryn/NLP_ProjectAkhir_Summarization.git
cd NLP_ProjectAkhir_Summarization
```

### Langkah 2 — Cek spesifikasi laptop & versi Python

**Cara termudah (1 perintah — tanpa perlu install library apa pun):**

- **Windows (PowerShell / CMD):**
  ```powershell
  py -3 scripts\check_env.py
  ```
  *(jika perintah `py` tidak ada, gunakan `python scripts\check_env.py`)*
- **Linux / macOS:**
  ```bash
  python3 scripts/check_env.py
  ```

Script di atas langsung memeriksa versi Python, RAM, sisa disk, GPU, file proyek (`config.json`, `data/kredivo_reviews_50k.csv`), serta status paket.

**Cek manual (opsional, misalnya jika Python belum terpasang):**
- **Windows PowerShell:**
  ```powershell
  py -0p                                                              # daftar versi Python terpasang
  python --version                                                    # versi Python default
  [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)  # total RAM (GB)
  Get-PSDrive D, C | Select-Object Name, @{N='FreeGB';E={[math]::Round($_.Free/1GB,1)}}
  ```
- **Linux / macOS:**
  ```bash
  python3 --version
  free -h        # cek RAM (Linux); macOS: sysctl -n hw.memsize
  df -h .        # cek sisa disk folder proyek
  ```
- Jika Python belum terpasang, unduh dari [python.org](https://www.python.org/downloads/) (versi 3.11–3.14). **Di Windows, centang *"Add python.exe to PATH"* dan *"Install py launcher"*** saat instalasi.

### Langkah 3 — Setup & Jalankan Aplikasi

#### Opsi A — Otomatis (Disarankan)
- **Windows:** klik dua kali `run_windows.bat` (atau jalankan `.\run_windows.bat` dari terminal).
- **Linux / macOS:**
  ```bash
  chmod +x run_unix.sh
  ./run_unix.sh
  ```

Launcher otomatis akan:
1. Mendeteksi interpreter Python `>= 3.10` yang tersedia di laptop Anda (prioritas `3.15` → `3.10`, lalu `py -3` / `python` / `python3`).
2. Membuat virtual environment lokal `.venv` (atau membuat ulang otomatis jika `.venv` rusak / memakai Python `< 3.10`).
3. Menginstal semua dependensi dari `requirements.txt` sesuai versi Python Anda (`gensim` otomatis dilewati pada Python `>= 3.14` karena sudah digantikan fallback koherensi bawaan).
4. Membuka dashboard Streamlit di browser (`http://localhost:8501`).

> **Opsional:** jika ingin memaksa versi Python tertentu, set variabel lingkungan `PYTHON_BIN` sebelum menjalankan launcher.
> Contoh Windows CMD: `set PYTHON_BIN=py -3.12 && run_windows.bat`
> Contoh Linux/macOS: `PYTHON_BIN=python3.12 ./run_unix.sh`

#### Opsi B — Setup Manual via Terminal
```bash
# 1. Buat virtual environment (.venv) dengan Python 3.10+ yang tersedia
#    Windows: py -3 -m venv .venv   (atau: python -m venv .venv)
#    Linux/macOS: python3 -m venv .venv
python -m venv .venv

# 2. Aktifkan virtual environment
#    Windows PowerShell:
.venv\Scripts\Activate.ps1
#    Windows CMD:
#    .venv\Scripts\activate.bat
#    Linux/macOS:
#    source .venv/bin/activate

# 3. Instal dependensi
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Cek ulang environment & jalankan dashboard
python scripts/check_env.py
streamlit run app.py
```

### Langkah 4 — Menjalankan Ulang di Sesi Berikutnya & Update dari GitHub
Setelah `.venv` terpasang sekali, Anda tidak perlu setup ulang:
- **Buka dashboard saja:** klik dua kali `run_dashboard_windows.bat` (Windows) atau jalankan `.venv/bin/python -m streamlit run app.py` (Linux/macOS).
- **Jalankan pipeline NLP produksi lewat terminal:** klik dua kali `run_pipeline_windows.bat` atau jalankan `python scripts/run_pipeline.py`.
- **Jalankan benchmark multi-model eksternal (opsional):** `python scripts/run_benchmarks.py` (atau `python scripts/run_pipeline.py --with-benchmarks`).
- **Jalankan unit test:** aktifkan `.venv`, lalu jalankan `pytest`.
- **Saat ada update baru di GitHub (`git pull`):**
  - `.venv/`, cache model Hugging Face, dan folder `outputs/` di laptop Anda **tidak terhapus**.
  - Jika yang berubah hanya UI (`app.py`), langsung buka `run_dashboard_windows.bat`.
  - Jika `requirements.txt` berubah, jalankan `run_windows.bat` (`./run_unix.sh`).
  - Jika daftar model (`embedding_candidates`) atau parameter BERTopic/UMAP/HDBSCAN di `config.json` berubah, klik **Jalankan Pipeline NLP** untuk memperbarui hasil model.

---

## 3. Alur Kerja di Dashboard (Apa yang Harus Dilakukan Setelah Aplikasi Terbuka)

1. Buka halaman **Dataset Manager** (dataset bawaan `data/kredivo_reviews_50k.csv` sudah tersedia, atau unggah dataset CSV/XLSX Anda sendiri dan petakan kolom teks/ID/metadata).
2. Tinjau ringkasan jumlah baris awal, ulasan kosong, duplikasi ternormalisasi, dokumen unik, dan profil pujian generik. File dataset asli tidak akan ditimpa.
3. Klik **Jalankan Pipeline NLP** pada sidebar kiri untuk mengeksekusi pipeline produksi secara deterministik dengan model pemenang hasil seleksi eksternal (**`paraphrase-multilingual-MiniLM-L12-v2`** + **`TextRank + MMR`**, tanpa mekanisme fallback ke metode baseline lemah).
   - *Tips sebelum menjalankan pipeline pertama kali:* pasang charger laptop, matikan auto-sleep, pastikan internet stabil untuk mengunduh model Hugging Face (~1–2 GB untuk model produksi; hingga ~3,5–4,2 GB bila menjalankan semua kandidat benchmark), dan tutup aplikasi berat lain bila RAM 8 GB.
4. *(Opsional — untuk eksperimen perbandingan eksternal)* Jalankan `python scripts/run_benchmarks.py` (atau `python scripts/run_pipeline.py --with-benchmarks`) untuk mengevaluasi 5 kandidat embedding (melatih hingga 6.000 dokumen dan menguji 1.500 validation + 1.500 test per kandidat) serta 4 metode extractive summarization pada split validation/test yang sama, sekaligus menyiapkan `outputs/topic_annotation_template.csv`.
5. Buka ke-6 halaman dashboard (**Overview**, **Dataset Manager**, **Topic Explorer**, **Analyze New Reviews**, **Review Explorer & Data Audit**, dan **Pipeline Audit & Gap Analysis**) untuk memeriksa kartu **Arsitektur Terbaik Aktif**, topik BERTopic, kata kunci c-TF-IDF, ringkasan `TextRank + MMR`, keterlacakan `reviewId` sumber, outlier (`-1`), serta temuan audit kualitas data.
6. Untuk mengevaluasi atau memperbarui **ROUGE** dan **BERTScore**, isi `outputs/reference_summaries_template.csv` dengan ringkasan acuan tulisan manusia berdasarkan `outputs/reference_examples.csv`, lalu unggah melalui halaman **Dataset Manager** (atau jalankan evaluasi terpisah lewat `outputs/`). Lengkapi pula `outputs/human_evaluation_template.csv` bila ingin menambahkan penilaian skala Likert 1–5 atas groundedness/relevance/coherence.
7. Unduh hasil per file CSV di folder `outputs/` atau ekspor workbook Excel (`.xlsx`) multi-sheet dari **Dataset Manager**.

---

## 4. Fitur Utama Sistem

- Upload dataset CSV/XLSX serta pemetaan kolom teks review, ID review, dan metadata opsional.
- Audit kualitas data, deteksi duplikasi ternormalisasi, serta pelacakan `reviewId` dan varian teks asli.
- Topic clustering pada ulasan informatif dengan BERTopic (`MiniLM-L12-v2`) + ekstraksi kata kunci c-TF-IDF & rule-based domain topic labeling.
- Eksekusi langsung arsitektur peringkasan pemenang **`TextRank + MMR`** secara deterministik (dengan Sentence-Level Topic Alignment, anti-redundansi, dan 100% keterlacakan `reviewId`, tanpa fallback baseline lemah).
- Skrip benchmark eksternal terpisah (`scripts/run_benchmarks.py`) untuk membandingkan 5 arsitektur sentence embedding dan 4 metode extractive summarization (`TF-IDF Sentence Ranking`, `TextRank`, `TextRank + MMR`, `Semantic TextRank + MMR`) di luar antarmuka utama.
- Pencatatan gap pipeline otomatis & form temuan manual pada dashboard **Pipeline Audit & Gap Analysis**.
- Ekspor workbook XLSX multi-sheet untuk hasil NLP, evaluasi model, dan audit pipeline.

---

## 5. Kebijakan Evaluasi & Safeguard Dataset

### Topic modeling & embedding architectures
- Accuracy, Precision, Recall, Macro-F1, dan Weighted-F1 dihitung menggunakan eksperimen *frozen-embedding + Linear SVM* hanya ketika label manual `manual_issue_category` yang berstatus `reviewed=true` tersedia.
- Weak-label Accuracy/Macro-F1 dari kolom CSV `issue_category` (setelah mengeluarkan `general_satisfaction`) ditampilkan terpisah hanya sebagai eksplorasi dan **tidak** menentukan pemenang model.
- ARI, NMI, dan V-measure membandingkan cluster BERTopic dengan label manual; C_V, C_NPMI, topic diversity, document coverage, outlier rate, silhouette, dan waktu proses mengukur kualitas topik unsupervised.

### Summarization methods
- ROUGE-1, ROUGE-2, ROUGE-L, dan BERTScore F1 dibandingkan terhadap ringkasan acuan manusia.
- Candidate coverage, keyword coverage, topic alignment, redundancy, compression ratio, dan runtime dilaporkan sebagai metrik pendukung; faithfulness tetap memerlukan tinjauan manusia.

### Safeguard data
- Teks dideduplikasi berdasarkan bentuk ternormalisasi untuk fitting model, sementara seluruh `reviewId`, varian persis, dan `duplicate_count` tetap disimpan.
- Grup duplikat tidak boleh lintas partisi train, validation, dan test; jika kolom tanggal memadai, split bersifat kronologis (70% train / 15% validation / 15% test).
- Model produksi di-refit pada seluruh dokumen unik informatif setelah seleksi pada validation selesai.
- Outlier BERTopic (`topic_id = -1`) tetap dipertahankan sebagai outlier, sedangkan pujian generik (`topic_id = -2`) dihitung pada overview namun dikecualikan dari clustering topik.

---

## 6. File Output Penting (`outputs/`)

| File | Fungsi |
|---|---|
| `data_quality_report.json/.md` | Profil dataset dan audit kualitas awal |
| `unique_documents.csv` | Dokumen unik ternormalisasi beserta pemetaan `reviewId` |
| `embedding_model_comparison_validation.csv` | Hasil benchmark 5 kandidat embedding pada validation |
| `embedding_model_comparison_test.csv` | Laporan holdout test untuk kandidat embedding |
| `embedding_model_selection.json` | Embedding terpilih, status seleksi, dan bobot skor |
| `embedding_model_failures.csv` | Kandidat embedding yang gagal dimuat/dievaluasi |
| `evaluation_document_topic_assignments.csv` | Assignment holdout split untuk evaluasi |
| `document_topic_assignments.csv` | Assignment produksi setelah refit full-corpus |
| `topics.csv` | Ringkasan daftar topik produksi |
| `topic_keywords_ctfidf.csv` | Kata kunci c-TF-IDF per topik |
| `validation_model_comparison.csv` | Seleksi summarizer pada validation split |
| `test_model_comparison.csv` | Laporan summarizer pada holdout test split |
| `model_selection.json` | Satu metode summarizer produksi terpilih |
| `summary_sources.csv` | Kalimat terpilih beserta `reviewId` sumbernya |
| `summaries.csv` | Ringkasan ekstraktif produksi per topik |
| `evaluation_comparison.csv` | Perbandingan ROUGE, BERTScore, dan metrik pendukung |
| `human_evaluation_template.csv` | Lembar penilaian kualitas ringkasan oleh manusia |
| `pipeline_gap_report.csv` | Hasil deteksi gap pipeline otomatis |
| `pipeline_gap_notes.csv` | Catatan gap tambahan dari pengguna |
| `run_status.json` | Metadata eksekusi pipeline terbaru |

---

## 7. Troubleshooting Umum

- **`Python >= 3.10 tidak ditemukan` saat menjalankan `run_windows.bat`:**
  Instal Python 3.11–3.14 dari [python.org](https://www.python.org/downloads/) dan centang *Add python.exe to PATH* + *py launcher*. Jika Python sudah terpasang di lokasi khusus, jalankan `set PYTHON_BIN="C:\path\to\python.exe"` lalu `run_windows.bat`.
- **PowerShell memblokir `.venv\Scripts\Activate.ps1`:**
  Jalankan perintah berikut pada sesi PowerShell saat ini sebelum aktivasi:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .venv\Scripts\Activate.ps1
  ```
- **Pengguna Python 3.14 & `gensim`:**
  Tidak perlu instal Visual Studio Build Tools. `requirements.txt` otomatis melewati `gensim` pada Python `>= 3.14`, dan perhitungan `c_v` / `c_npmi` ditangani oleh implementasi bawaan di `src/kredivo_project/embedding_benchmark.py`.
- **Proses benchmark embedding terlalu berat / RAM terbatas:**
  Sesuaikan `embedding_benchmark_max_fit_docs` (misal ke `3000`) atau `max_fit_docs` di `config.json` jika perangkat memiliki RAM mepet 8 GB.
- **Unduhan model Hugging Face gagal:**
  Pastikan koneksi internet aktif pada eksekusi pertama dan ruang disk kosong minimal 5–10 GB. Setelah unduhan pertama selesai, model tersimpan di cache Hugging Face dan dapat dijalankan offline.

---

## 8. Catatan Penting Evaluasi

- Pemilihan model embedding pertama tanpa label manual berstatus **provisional unsupervised selection**, bukan pemenang akurasi tervalidasi.
- ROUGE dan BERTScore tidak ditampilkan sebelum `reference_summaries_template.csv` diisi manusia secara independen.
- Ekspor `.xlsx` merupakan workbook praktis untuk pelaporan; artifact `.csv` di `outputs/` tetap menjadi sumber mesin yang reproducible.
