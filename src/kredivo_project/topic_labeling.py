"""Post-hoc human-readable topic labeling and topic-kind classification for BERTopic outputs.

Clustering assignments (`topic_id`) and c-TF-IDF `keywords` remain untouched.
This module only converts pipe-delimited c-TF-IDF keywords into concise Indonesian
topic titles and marks pure applause/slang-reaction clusters so the dashboard can
highlight substantive product, service, and financial-issue topics by default.
"""
# ==============================================================================
# Pelabelan topik otomatis pasca-BERTopic:
# Mengubah kata kunci mentah c-TF-IDF menjadi judul topik Bahasa Indonesia yang
# mudah dibaca serta memisahkan klaster pujian umum vs klaster isu substantif.
# ==============================================================================
from __future__ import annotations

import re
import pandas as pd

# Token pujian/ekspresi umum non-isu untuk mendeteksi klaster yang hanya berisi apresiasi ringan
_GENERIC_REACTION_TOKENS = {
    "bagus", "bgus", "bguss", "baik", "baikk", "baik2", "mantap", "mantapp",
    "mantab", "mantep", "manteb", "mantp", "mantaapp", "matapp", "mantul",
    "jos", "joss", "josjis", "gandos", "top", "markotop", "oke", "ok", "okay",
    "yes", "oh", "lah", "sip", "sipp", "good", "nice", "best", "very",
    "amazing", "recommend", "recommended", "rekomendasi", "rekomended",
    "rekomend", "keren", "kren", "membantu", "membantuku", "membtu",
    "mmbntu", "mmbantu", "membatu", "mebatu", "terbantu", "puas", "puass",
    "memuaskan", "memuas", "terima", "kasih", "makasih", "thanks", "sangat",
    "sekali", "banget", "sanget", "skli", "sangad", "aplikasi", "aplikasinya",
    "kredivo", "kreditvo", "nya", "sih", "mah", "deh", "dech", "nih", "dong",
    "ya", "ye", "pokok", "pokoke", "pokonya", "pokoknya", "lanjutkan",
    "pertahankan", "jempol", "bintang", "5", "4", "dulu", "berbicara",
    "selalu", "tetap", "semoga", "smoga", "sukses", "maju", "berhasil",
    "amanah", "luar", "biasa", "luarbiasa", "istimewa", "semua", "semuanya",
    "memang", "emang", "lebih", "cukup", "lumayan", "lumyan", "sejauh", "far",
    "so", "gacor", "alus", "muantap", "satset", "andalkan", "love", "cinta",
    "bahagia", "bermanfaat", "buat", "kalian", "diwaktu", "saat", "ketika",
    "membutuhkan", "kesulitan", "mdh2", "bokek", "win", "pling", "jg", "dn",
    "lg", "atas", "ku", "sya", "tai", "hebat", "topp", "alhamdulillah",
    "cepat", "tepat", "lancar", "merasa", "kebutuhan", "bisa", "menggunakan",
    "terbaik", "terkeren", "paling", "termurah",
}

# Core issue / product-feature signals: if present in top keywords, the cluster is substantive.
_HARD_SUBSTANTIVE_TOKENS = {
    "error", "eror", "bug", "blokir", "diblokir", "hapus", "salah", "gunakan",
    "telat", "dc", "spam", "telpon", "telfon", "telvon", "telpon2", "call",
    "sms", "pin", "reset", "login", "otp", "tagihan", "bayar", "limit",
    "limitnya", "naik", "naikin", "bunga", "bunganya", "tenor", "tenornya",
    "cicilan", "cair", "cairnya", "pencairan", "ditolak", "tolak", "susah",
    "sulit", "cs", "chat", "chatnya", "bot", "pelayanan", "pelayanannya",
    "layanan", "layanannya", "respon", "responnya", "admin", "adminnya",
    "murah", "promo", "promonya", "voucher", "vouchernya", "diskon",
    "diskonnya", "bonus", "bonusnya", "bonus2", "listrik", "pulsa", "token",
    "daftar", "daftarnya", "pendaftaran", "pendaftarannya", "registrasi",
    "upgrade", "premium", "darurat", "mendesak", "mendadak", "urgent",
    "keuangan", "finansial", "keluarga", "tangga", "ekonomi", "perekonomian",
    "pendidikan", "sekolah", "kuliah", "modal", "usaha", "bisnis", "buka",
    "dibuka", "berputar", "koneksi", "hp", "nomor", "score", "scor", "skor",
    "kecewa", "mengecewakan", "jelek", "sampah", "busuk", "payah", "payahh",
    "tolol", "penipu", "tipu", "download", "mencoba", "indonesia", "rakyat",
    "mudah", "simpel", "simple", "gampang", "nyaman", "praktis", "transaksi",
    "transaksinya", "belanja", "berbelanja", "proses", "prosesnya", "verifikasi",
    "akurat", "persetujuan", "aman", "terpercaya", "solusi", "mengatasi",
    "masalah", "ribet", "acc", "lolos", "pinjam", "pinjaman", "minjem",
    "pengajuan", "kredit", "logout", "gangguan", "kedepannya", "kedepan",
    "uninstall", "pribadi", "sehari", "harian", "sehari2", "berobat",
}

# Ordered from specific issue/feature signals to broader themes.
# Format: (label, phrases_or_tokens, min_score)
_SUBSTANTIVE_THEME_RULES: list[tuple[str, tuple[str, ...], int]] = [
    ("Bug & Aplikasi Tidak Bisa Dibuka", ("bisa dibuka", "bisa buka", "banyak bug", "download ulang"), 1),
    ("Aplikasi Lemot, Loading & Koneksi", ("berputar putar", "berputar", "iklan bug", "koneksi", "agak sulit", "lemot", "lambat", "muter"), 1),
    ("Masalah Login, OTP & Reset PIN", ("lupa pin", "reset pin", "ganti pin", "bisa login", "otp", "pin tidak", "reset"), 1),
    ("Kendala Nomor HP Login Tidak Aktif / Hilang", ("nomor hp", "no hp", "tidak aktif", "hp hilang", "login hp", "hp baru"), 2),
    ("Akun Diblokir Permanen Tiba-Tiba", ("blokir permanen", "tiba blokir", "tiba2 blokir", "diblokir", "tanpa alasan"), 1),
    ("Permintaan Hapus Data & Uninstall Aplikasi", ("uninstall aplikasi", "hapus aplikasi", "uninstall", "2026"), 2),
    ("Keamanan & Penghapusan Data Pribadi", ("tolong hapus", "salah gunakan", "hapus data", "data pribadi", "gunakan data"), 1),
    ("Sinkronisasi Tagihan & Sudah Bayar", ("sudah bayar", "disuruh bayar", "bayar tapi", "aplikasi tagihan", "mau bayar", "setelah pelunasan"), 1),
    ("Penagihan DC & Permohonan ACC", ("dc ny", "acc min", "tolong acc"), 2),
    ("Penagihan & Debt Collector", ("telat sehari", "baru telat", "telat 7", "telat 5", "datang kerumah", "didatangi dc"), 1),
    ("Spam Telepon & SMS Penagihan", ("spam telfon", "spam telpon", "spam sms", "spam call", "spam"), 1),
    ("Telepon Penagihan Berulang", ("masih telpon", "telpon terus", "telfon", "ditelpon", "telvon", "telpon2", "panggilan"), 1),
    ("Layanan CS, Live Chat & Bot", ("live chat", "cs tidak", "chatnya", "bot", "cs"), 1),
    ("Penurunan & Skor Kredit", ("score turun", "kenapa score", "scor", "rating 1", "score sudah"), 1),
    ("Pinjaman, Skor & Akun Diblokir", ("aplikasi pinjaman", "akun blokir", "kredit score", "pinjaman mudah"), 2),
    ("Pinjaman & Kemudahan Layanan Aplikasi", ("pinjaman", "proses", "mudah", "pelayanan"), 4),
    ("Limit Tidak Naik Setelah Bayar", ("limit tidak", "tidak naik", "tidak balik", "padahal bayar", "bayar lancar"), 2),
    ("Nominal Limit Awal Kecil (100rb–150rb)", ("100k", "150rb", "150 rb", "limit cuma", "limit cuman", "150"), 1),
    ("Apresiasi Pemberian Limit Besar", ("kasih limit", "limit kasih", "kasih besar"), 1),
    ("Harapan & Doa Kenaikan Limit", ("smoga", "smoga bisa", "smoga limit", "makin naik"), 2),
    ("Limit & Kenaikan Limit", ("naik limit", "naikin", "limit besar", "limitnya", "limit"), 1),
    ("Suku Bunga Pinjaman", ("bunga ringan", "bunga kecil", "bunga rendah", "bunganya", "bunga"), 1),
    ("Pilihan Tenor & Masa Tunggu", ("nunggu 3", "3 bulan", "tenor"), 2),
    ("Fleksibilitas & Tenor Panjang", ("tenor panjang", "tenornya", "tenor lama", "12 bulan", "24 bulan", "6 bulan", "tenor"), 1),
    ("Kecepatan Pencairan (5 Menit Cair)", ("5 menit", "cepat cair", "cairnya", "langsung cair", "cair cepat"), 1),
    ("Proses Pencairan Dana", ("pencairan cepat", "cepat pencairan", "pencairan mudah", "pencairan", "pencairannya"), 1),
    ("Kecepatan Pelayanan Pelanggan", ("pelayanan cepat", "layanan cepat", "cepat layanan", "cepat pelayanan"), 1),
    ("Kecepatan Respon Layanan", ("respon cepat", "fast respon", "responnya", "respon"), 1),
    ("Keramahan & Kemudahan Pelayanan", ("mudah pelayanan", "layanan mudah", "pelayanan mudah", "ramah pelayanan"), 1),
    ("Apresiasi Pelayanan Baik", ("kasih pelayanan", "atas pelayanan", "pelayanan baik", "atas layanannya"), 2),
    ("Kepuasan Layanan Pelanggan", ("pelayanan kredivo", "layanan kredivo", "puas layanan", "puas pelayanan"), 1),
    ("Kualitas Pelayanan Pelanggan", ("pelayanan", "pelayanannya", "layanan", "pelayanan bagus"), 1),
    ("Upgrade Akun Premium & Update Aplikasi", ("upgrade premium", "akun premium", "upgrade limit", "upgrade", "update"), 1),
    ("Voucher & Promo Diskon Belanja", ("voucher diskon", "banyak voucher", "promo voucher", "vouchernya", "voucher"), 1),
    ("Promo, Iklan & Penawaran Menarik", ("banyak promo", "banyak promonya", "promo menarik", "promonya", "promo", "iklan"), 1),
    ("Bonus Cicilan & Promo Akhir Bulan", ("bonus cicilan", "akhir bulan", "banyak bonus2", "bonusnya", "bonus"), 1),
    ("Pembelian Pulsa & Token Listrik", ("token listrik", "beli token", "pulsa listrik", "pembelian pulsa", "listrik", "token"), 1),
    ("Pembayaran & Belanja Online", ("transaksi aplikasi", "berbelanja aplikasi", "belanja online", "bisa pembayaran"), 1),
    ("Transaksi Belanja & Diskon", ("banyak diskon", "transaksi cepat", "transaksi mudah", "berbelanja", "diskon", "transaksi", "transaksinya"), 1),
    ("Harga Murah & Pembelian Pulsa", ("pulsa murah", "lebih murah", "mudah murah", "murah banget", "murah"), 1),
    ("Kredit Barang & Pembelian Cicilan", ("kredit barang", "kredit kredivo", "kredit cepat", "buat kredit", "kreditvo"), 1),
    ("Kemudahan Cara Pendaftaran", ("daftarnya", "daftar mudah", "daftar cepat", "daftar gampang", "mudah daftar"), 1),
    ("Pendaftaran & Registrasi Akun", ("proses pendaftaran", "pendaftaran mudah", "pendaftaran cepat", "registrasi", "pendaftaran"), 1),
    ("Pendaftaran Susah & Ditolak", ("daftar susah", "susah daftar", "daftar tolak", "baru daftar"), 1),
    ("Pendaftaran Berulang Gagal Lolos", ("kali daftar", "daftar tidak", "pernah lolos", "daftar gagal"), 1),
    ("Kemudahan Penggunaan & UI/UX", ("mudah digunakan", "mudah gunakan", "simple", "simpel", "gampang"), 1),
    ("Kejelasan & Kemudahan Aplikasi", ("mudah membantu", "membantu mudah", "pahami sangat", "membantu memudahkan"), 1),
    ("Kenyamanan & Kepraktisan Aplikasi", ("sangat praktis", "aman nyaman", "nyaman mudah", "praktis", "nyaman"), 1),
    ("Kemudahan Transaksi & Merchant", ("mudah kredivo", "kredivo semua", "superindo", "semua lebih"), 1),
    ("Pengajuan Ditolak Tanpa Alasan", ("ditolak pengajuan", "pengajuan ditolak", "selalu ditolak", "ditolak terus", "alasan tidak", "ditolak"), 1),
    ("Pengajuan Belum Pernah ACC", ("pernah acc", "kaga pernah", "belum pernah", "pernah lolos"), 1),
    ("Ketidakpuasan Penolakan ACC", ("acc tidak", "tidak acc", "tidak membantu", "tidak puas"), 1),
    ("Keluhan Aplikasi Payah & Penolakan", ("sangat membatu", "tolak sangat", "payah", "payahh"), 2),
    ("Penolakan Pengajuan Berulang", ("selalu tolak", "pengajuan selalu"), 1),
    ("Kendala Gangguan & Susah ACC", ("logout sendiri", "acc susah", "sulit acc", "pengajuan susah", "gangguan", "susah", "sulit"), 1),
    ("Verifikasi Akurat & Persetujuan", ("cepat terpercaya", "verifikasi cepat", "persetujuan", "cepat akurat", "verifikasi", "akurat"), 1),
    ("Kemudahan Proses Pengajuan", ("mudah proses", "proses mudah", "mudah prosesnya"), 1),
    ("Kecepatan Proses Pengajuan", ("proses cepat", "cepat prosesnya", "prosesnya", "cepat proses"), 1),
    ("Proses Cepat Tanpa Ribet", ("ribet proses", "cepat tanpa", "proses tidak"), 2),
    ("Proses Praktis Tanpa Ribet", ("ribet cepat", "tidak ribet", "tanpa ribet", "ribet"), 1),
    ("Status & Prosedur Pengajuan", ("masih proses", "sesuai prosedur", "tolong proses", "prosedur", "proses cpt"), 1),
    ("Kelancaran Proses & Pencairan", ("kredivo proses", "pencairan terima", "kasih proses"), 1),
    ("Kendala Pinjam Tunai / Ajukan Ulang", ("pinjam lagi", "bisa pinjam", "pinjam tunai", "pinjam lgi"), 1),
    ("Kendala Tidak Bisa Mengajukan Pinjaman", ("lg tidak", "pinjamam", "bisa minjem", "bisa pengajuan", "pakai tidak"), 1),
    ("Harapan Persetujuan (ACC) Pengajuan", ("semoga acc", "semoga lancar", "acc semoga", "semoga pengajuan"), 1),
    ("Permohonan Pinjaman Mendesak", ("semoga pinjaman", "minta tolong", "pinjaman sya", "setujui pinjaman", "berobat"), 1),
    ("Keluhan Keras & Kekecewaan Aplikasi", ("aplikasi sampah", "aplikasi jelek", "aplikasi busuk", "aplikasi tolol", "aplikasi buruk", "penipu", "tipu"), 1),
    ("Komunikasi Admin & Penagihan", ("admin tidak", "adminnya", "pake nada", "admin", "bos"), 1),
    ("Kendala Pengguna Baru Setelah Download", ("baru download", "jangan download", "download aplikasi", "download"), 1),
    ("Pengalaman Pengguna Baru Mencoba", ("coba dulu", "pertama mencoba", "coba coba", "mencoba", "dicoba"), 1),
    ("Dana Darurat Keuangan", ("dana darurat", "saat darurat", "keadaan darurat", "butuh dana", "darurat"), 1),
    ("Kebutuhan Dana Mendesak / Urgent", ("kebutuhan mendesak", "kebutuhan mendadak", "keperluan mendadak", "mendesak", "mendadak", "urgent"), 1),
    ("Solusi Masalah Keuangan & Finansial", ("masalah keuangan", "masalah finansial", "kondisi keuangan", "finansial", "keuangan"), 1),
    ("Kebutuhan Keuangan Rumah Tangga", ("kebutuhan keluarga", "rumah tangga", "membantu keluarga", "keluarga", "tangga"), 1),
    ("Kebutuhan Transaksi Sehari-Hari", ("kebutuhan sehari", "sehari hari", "kebutuhan harian", "harian", "sehari2"), 1),
    ("Dukungan Ekonomi Pengguna", ("membantu ekonomi", "membantu perekonomian", "perekonomian", "ekonomi", "merantau"), 1),
    ("Pembiayaan Pendidikan & Sekolah", ("biaya pendidikan", "pendidikan anak", "sekolah anak", "pendidikan", "sekolah", "kuliah"), 1),
    ("Pembiayaan Modal Usaha & Bisnis", ("modal usaha", "membantu modal", "membantu usaha", "bisnis", "modal"), 1),
    ("Aplikasi Aman & Terpercaya", ("terpercaya aplikasi", "aplikasi terpercaya", "aman aplikasi", "terpercaya"), 1),
    ("Kepercayaan & Amanah Platform", ("terpercaya bagus", "terpercaya sangat", "baik terpercaya", "amanah terpercaya"), 1),
    ("Keamanan & Kredibilitas Platform", ("aman terpercaya", "bagus aman", "aman banget", "terpecaya"), 1),
    ("Keamanan Cicilan & Proses Cepat", ("aman cicilan", "cepat aman", "aman cepat", "aman mudah"), 1),
    ("Respon Cepat & Profesionalitas", ("cepat profesional", "aplikasi cepat", "respon aplikasi"), 1),
    ("Solusi Mengatasi Masalah", ("solusi tepat", "mengatasi masalah", "solusi terbaik", "solusi"), 1),
    ("Harapan Perbaikan Aplikasi ke Depan", ("lebih baik", "kedepannya semoga", "kedepan semakin", "semakin baik"), 1),
    ("Dampak Aplikasi untuk Masyarakat", ("masyarakat indonesia", "rakyat indonesia", "membantu rakyat", "indonesia"), 1),
]

_PRAISE_SUBTHEME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Apresiasi Umum: Terima Kasih & Membantu", ("terima kasih", "kasih sangat", "membantu terima", "makasih")),
    ("Apresiasi Umum: Bintang 5 & Rating", ("bintang 5", "kasih bintang", "5 bintang", "bintang")),
    ("Apresiasi Umum: Puas & Memuaskan", ("puas", "memuaskan", "puas sangat", "puass", "membantu puas")),
    ("Apresiasi Umum: Rekomendasi Pengguna", ("rekomendasi", "recommended", "rekomended", "recommend")),
    ("Apresiasi Umum: Doa & Harapan Lancar", ("smoga", "smoga bisa", "smoga sukses", "smoga lancar", "makin naik")),
    ("Apresiasi Umum: Doa & Harapan Sukses", ("sukses selalu", "sukses terus", "semoga sukses", "tambah sukses")),
    ("Apresiasi Umum: Luar Biasa & Istimewa", ("luar biasa", "istimewa", "amazing", "luarbiasa")),
    ("Apresiasi Umum: Cukup Baik / So Far So Good", ("sejauh bagus", "cukup baik", "far so", "bagus sih")),
    ("Apresiasi Umum: Slang Pujian (Alus / Gacor / Mantap)", ("alus", "muantap", "gacor", "bguss", "mantapp", "mantep", "poll")),
    ("Apresiasi Umum: Mantap & Jos", ("jos", "joss", "mantap mantap", "mantul", "top markotop", "pokoke", "pokok")),
    ("Apresiasi Umum: Ok / Sip / Oke", ("ok", "oke", "yes", "okay", "sip", "ok sip", "sipp")),
    ("Apresiasi Umum: Terbaik / Best", ("best", "terbaik", "best aplikasi", "aplikasi terbaik", "terbaik kredivo")),
    ("Apresiasi Umum: Merasa Terbantu", ("terbantu kredivo", "alhamdulillah kredivo", "membantu ku", "membantuku", "terbantu")),
    ("Apresiasi Umum: Cepat & Mantap", ("cepat tepat", "mantap cepat", "bagus cepat", "cepat bagus", "lancar cepat")),
    ("Apresiasi Umum: Bagus / Good / Nice", ("bagus bagus", "good", "nice", "aplikasi bagus", "kredivo bagus")),
    ("Apresiasi Umum: Sangat Membantu Pengguna", ("membantu sangat", "membantu bagus", "sangat membantu", "selalu membantu", "membantu membantu")),
]


def _parse_keyword_list(keywords: str) -> list[str]:
    # Pecah string kata kunci dipisahkan pipe ("a | b | c") menjadi list terurut
    return [part.strip() for part in str(keywords or "").split("|") if part.strip()]


def _extract_tokens(kw_list: list[str]) -> list[str]:
    # Ekstrak seluruh kata alfanumerik dari frasa kata kunci untuk pencocokan tingkat token
    tokens: list[str] = []
    for phrase in kw_list:
        for tok in re.findall(r"\w+", phrase.casefold(), flags=re.UNICODE):
            tokens.append(tok)
    return tokens


def _match_rule_score(kw_list: list[str], tokens_set: set[str], candidates: tuple[str, ...]) -> int:
    # Beri bobot lebih tinggi (+2) untuk kecocokan frasa multi-kata dibanding kata tunggal (+1)
    phrases_set = {p.casefold() for p in kw_list}
    joined = " | ".join(phrases_set)
    score = 0
    for term in candidates:
        t = term.casefold()
        if " " in t:
            if t in phrases_set or t in joined:
                score += 2
        elif t in tokens_set or t in phrases_set:
            score += 1
    return score


def _clean_keyword_fallback(keywords: str, prefix: str = "") -> str:
    """Clean deduplicated fallback title from raw c-TF-IDF keywords for unseen datasets."""
    kw_list = _parse_keyword_list(keywords)
    if not kw_list:
        return "Topik tanpa kata kunci"
    seen_words: set[str] = set()
    picked: list[str] = []
    for phrase in kw_list:
        words = [w for w in re.findall(r"\w+", phrase.casefold()) if len(w) >= 2]
        if not words:
            continue
        unique_phrase_words = list(dict.fromkeys(words))
        novel = [w for w in unique_phrase_words if w not in seen_words]
        if not novel:
            continue
        seen_words.update(unique_phrase_words)
        picked.append(" ".join(unique_phrase_words).title())
        if len(picked) >= 3:
            break
    if not picked:
        picked = [kw_list[0].title()]
    title = " · ".join(picked)
    return f"{prefix}{title}" if prefix else title


def _is_top_keywords_pure_praise(kw_list: list[str]) -> bool:
    # Cek apakah 4 kata kunci teratas didominasi kata pujian tanpa sinyal keluhan/fitur nyata
    top_phrases = kw_list[:4]
    top_tokens = _extract_tokens(top_phrases)
    if not top_tokens:
        return False
    if any(tok in _HARD_SUBSTANTIVE_TOKENS and tok not in _GENERIC_REACTION_TOKENS for tok in top_tokens):
        return False
    praise_hits = sum(1 for tok in top_tokens if tok in _GENERIC_REACTION_TOKENS)
    if praise_hits / len(top_tokens) >= 0.75:
        all_tokens = _extract_tokens(kw_list)
        hard_all = sum(
            1 for tok in all_tokens if tok in _HARD_SUBSTANTIVE_TOKENS and tok not in _GENERIC_REACTION_TOKENS
        )
        # Keep clusters that prominently feature genuine complaint/feature words even outside top 4.
        return hard_all <= 1
    return False


def classify_topic_kind(keywords: str, topic_id: int = 0) -> str:
    """Classify a topic as 'outlier', 'praise_reaction', or 'substantive'."""
    tid = int(topic_id)
    if tid == -1:
        return "outlier"
    if tid == -2:
        return "praise_reaction"

    kw_list = _parse_keyword_list(keywords)
    if not kw_list:
        return "substantive"

    if _is_top_keywords_pure_praise(kw_list):
        return "praise_reaction"

    tokens = _extract_tokens(kw_list)
    tokens_set = set(tokens)
    for _, phrases, min_score in _SUBSTANTIVE_THEME_RULES:
        if _match_rule_score(kw_list, tokens_set, phrases) >= min_score:
            return "substantive"

    praise_ratio = sum(1 for t in tokens if t in _GENERIC_REACTION_TOKENS) / max(1, len(tokens))
    return "praise_reaction" if praise_ratio >= 0.70 else "substantive"


def format_topic_label(keywords: str, topic_id: int = 0) -> str:
    """Convert raw c-TF-IDF keyword strings into a concise human-readable topic title."""
    tid = int(topic_id)
    if tid == -1:
        return "Outlier / belum terkelompok"
    if tid == -2:
        return "Pujian generik (dikecualikan dari clustering)"

    kw_list = _parse_keyword_list(keywords)
    if not kw_list:
        return "Topik tanpa kata kunci"
    tokens_set = set(_extract_tokens(kw_list))

    # Gunakan aturan subtema pujian untuk klaster praise_reaction, atau aturan isu untuk klaster substantif
    if classify_topic_kind(keywords, tid) == "praise_reaction":
        best_praise: str | None = None
        best_praise_score = 0
        for idx, (praise_label, phrases) in enumerate(_PRAISE_SUBTHEME_RULES):
            matched = _match_rule_score(kw_list, tokens_set, phrases)
            if matched >= 1:
                weighted = matched * 100 - idx
                if weighted > best_praise_score:
                    best_praise_score = weighted
                    best_praise = praise_label
        return best_praise or _clean_keyword_fallback(keywords, prefix="Apresiasi Umum: ")

    best_label: str | None = None
    best_score = 0
    for idx, (label, phrases, min_score) in enumerate(_SUBSTANTIVE_THEME_RULES):
        matched = _match_rule_score(kw_list, tokens_set, phrases)
        if matched >= min_score:
            weighted = matched * 100 - idx
            if weighted > best_score:
                best_score = weighted
                best_label = label

    return best_label or _clean_keyword_fallback(keywords)


def enrich_topic_labels(topics_df: pd.DataFrame) -> pd.DataFrame:
    """Populate `topic_label` (disambiguated when needed) and `topic_kind` on a topics table."""
    if topics_df is None or topics_df.empty:
        return topics_df

    df = topics_df.copy()
    kw_col = "keywords" if "keywords" in df.columns else ("topic_keywords" if "topic_keywords" in df.columns else None)
    if kw_col is None:
        df["topic_kind"] = df["topic_id"].astype(int).map(
            lambda t: "outlier" if t == -1 else ("praise_reaction" if t == -2 else "substantive")
        )
        return df

    raw_labels: list[str] = []
    kinds: list[str] = []
    for row in df.itertuples(index=False):
        tid = int(getattr(row, "topic_id", 0))
        kw = str(getattr(row, kw_col, "") or "")
        kinds.append(classify_topic_kind(kw, tid))
        raw_labels.append(format_topic_label(kw, tid))

    df["topic_kind"] = kinds
    df["topic_label"] = raw_labels

    # Disambiguate colliding topic labels cleanly so charts and dropdowns never merge clusters.
    pos_mask = df["topic_id"].astype(int) >= 0
    counts = df.loc[pos_mask, "topic_label"].value_counts()
    dup_labels = set(counts[counts > 1].index)
    if dup_labels:
        for idx in df.index[pos_mask]:
            lbl = str(df.at[idx, "topic_label"])
            if lbl not in dup_labels:
                continue
            tid = int(df.at[idx, "topic_id"])
            kw = str(df.at[idx, kw_col] or "")
            cue = _clean_keyword_fallback(kw)
            lbl_words = set(re.findall(r"\w+", lbl.casefold()))
            cue_parts = [
                p.strip() for p in cue.split("·")
                if p.strip() and not set(re.findall(r"\w+", p.casefold())).issubset(lbl_words)
            ]
            suffix = cue_parts[0] if cue_parts else f"Klaster #{tid}"
            df.at[idx, "topic_label"] = f"{lbl} — {suffix}"

    counts2 = df.loc[pos_mask, "topic_label"].value_counts()
    dup_labels2 = set(counts2[counts2 > 1].index)
    if dup_labels2:
        for idx in df.index[pos_mask]:
            lbl = str(df.at[idx, "topic_label"])
            if lbl in dup_labels2:
                df.at[idx, "topic_label"] = f"{lbl} [#{int(df.at[idx, 'topic_id'])}]"

    return df
