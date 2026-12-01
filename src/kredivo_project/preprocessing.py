# ==============================================================================
# Modul prapemrosesan teks ulasan Bahasa Indonesia (normalisasi slang/emoji,
# pembersihan PII, tokenisasi aman negasi, deduplikasi berbasis kunci teks, dan
# pemecah kalimat yang menjaga keutuhan teks sumber).
# ==============================================================================
from __future__ import annotations
import html
import re
import unicodedata
from collections import Counter

# Normalisasi dibuat konservatif. Negasi seperti "tidak", "belum", dan "bukan"
# sengaja dipertahankan karena dapat membalik makna sebuah ulasan.
SLANG_MAP = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "enggak": "tidak", "tdk": "tidak", "ngga": "tidak", "ndak": "tidak",
    "bgt": "banget", "bgtt": "banget", "yg": "yang", "dgn": "dengan",
    "krn": "karena", "karna": "karena", "aja": "saja", "aj": "saja",
    "apk": "aplikasi", "app": "aplikasi", "udh": "sudah", "udah": "sudah",
    "blm": "belum", "belom": "belum", "dr": "dari", "trs": "terus",
    "tp": "tapi", "klo": "kalau", "kl": "kalau", "sm": "sama",
    "sy": "saya", "aq": "saya", "km": "kamu", "bs": "bisa",
    "gmn": "bagaimana", "knp": "kenapa", "ngak": "tidak", "gaes": "teman",
    "trimakasih": "terima kasih", "makasih": "terima kasih", "trims": "terima kasih",
    "bngt": "banget", "bgt": "banget", "gbs": "tidak bisa", "gabisa": "tidak bisa",
    "gakbisa": "tidak bisa", "lemot": "lambat", "eror": "error", "verivikasi": "verifikasi",
    "terimakasih": "terima kasih", "ngga": "tidak", "susahh": "susah", "baguss": "bagus"
}

# Stopword ringan: tidak menghapus negasi, kata keluhan, atau kata domain.
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "saya", "aku", "kami",
    "kita", "kamu", "anda", "dia", "mereka", "nya", "untuk", "pada", "dengan",
    "karena", "agar", "atau", "juga", "telah", "akan", "saja",
    "aja", "dalam", "oleh", "sebagai", "ada", "adalah", "jadi", "dapat", "nya", "the", "a", "an", "is", "are", "was", "were"
}
# Kata negasi dan kata kunci kendala wajib lolos meskipun ada penghapusan stopword
NEGATION_AND_ISSUE_WORDS = {"tidak", "belum", "bukan", "jangan", "kurang", "gagal", "error", "macet", "bisa"}

# Hanya frasa pujian umum yang berdiri sendiri yang dikeluarkan dari kandidat topik.
# Keluhan singkat seperti "tidak bisa login" tetap dipertahankan.
# Preserve common review emoji as interpretable tokens instead of deleting every emoji.
# The untouched original review text is still retained for extractive sentence selection.
EMOJI_MAP = {
    "❤️": "emoji_suka", "❤": "emoji_suka", "😍": "emoji_suka", "🥰": "emoji_suka",
    "😀": "emoji_senang", "😃": "emoji_senang", "😄": "emoji_senang", "😊": "emoji_senang",
    "👍": "emoji_jempol", "🙏": "emoji_terima_kasih", "😂": "emoji_tertawa", "🤣": "emoji_tertawa",
    "😢": "emoji_sedih", "😭": "emoji_sedih", "😞": "emoji_kecewa", "😔": "emoji_kecewa",
    "😡": "emoji_marah", "🤬": "emoji_marah", "👎": "emoji_tidak_suka",
    "😤": "emoji_marah", "😠": "emoji_marah", "😩": "emoji_kecewa", "🤔": "emoji_bingung",
    "😅": "emoji_senang", "😁": "emoji_senang", "🤩": "emoji_suka", "🙄": "emoji_kecewa",
    "💯": "emoji_suka", "⭐": "emoji_bintang", "🔥": "emoji_suka", "✅": "emoji_setuju",
    "❌": "emoji_tidak_suka", "😒": "emoji_kecewa", "🙂": "emoji_senang",
}

# Daftar frasa reaksi/pujian generik yang tidak informatif jika muncul sendirian
GENERIC_PRAISE = {
    "mantap", "mantap sekali", "mantap banget", "bagus", "bagus sekali", "sangat bagus",
    "baik", "baik sekali", "oke", "ok", "good", "great", "terbaik", "keren", "mantul",
    "sip", "jos", "top", "memuaskan", "sangat memuaskan", "sangat membantu",
    "sangat membantu sekali", "membantu sekali", "terima kasih", "terimakasih", "thanks",
    "thank you", "recommended", "love", "bintang lima", "5 bintang", "bagus banget",
    "oke banget", "mantap jiwa", "terima kasih banyak", "nice", "excellent", "puas", "sangat puas"
}

# Pola regex untuk pembersihan URL, PII (email/HP/ID panjang), emoji sisa, dan token
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+62|62|0)8(?:[ .-]?\d){7,12}(?!\w)")
_LONG_ID_RE = re.compile(r"(?<!\w)\d{10,}(?!\w)")
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0E\uFE0F\u200D\u20E3]")
_TOKEN_RE = re.compile(r"(?u)\b[\w]+\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?])[\"'’”)]*\s*|[\r\n]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    # Normalkan encoding/HTML, petakan emoji ke token bermakna, hapus URL/PII, lalu petakan slang
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    # Urutkan dari emoji terpanjang (termasuk variasi multi-karakter) sebelum emoji tunggal
    for symbol, token in sorted(EMOJI_MAP.items(), key=lambda item: len(item[0]), reverse=True):
        text = text.replace(symbol, f" {token} ")
    text = _EMOJI_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    text = _LONG_ID_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)@[\w.]+", " ", text)
    text = text.casefold()
    text = re.sub(r"<[^>]+>", " ", text)
    # Rapatkan huruf berulang ekstrem (misal "bagussss" -> "bagus" via rule r"\1")
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    text = re.sub(r"[^\w\s'’-]", " ", text, flags=re.UNICODE)
    tokens = _TOKEN_RE.findall(text)
    tokens = [word for t in tokens for word in SLANG_MAP.get(t, t).split()]
    tokens = [t for t in tokens if not (len(t) == 1 and t.isalpha())]
    return _SPACE_RE.sub(" ", " ".join(tokens)).strip()


def tokenize_id(value: str, remove_stopwords: bool = True) -> list[str]:
    # Tokenisasi teks Bahasa Indonesia sambil mempertahankan kata negasi & kata masalah
    tokens = [t for t in _TOKEN_RE.findall(normalize_text(value)) if not t.startswith("emoji_")]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS_ID or t in NEGATION_AND_ISSUE_WORDS]
    return tokens


def is_generic_praise(normalized: str) -> bool:
    # Deteksi ulasan pendek yang hanya berisi angka, stopword, tawa, atau pujian generik
    words = [token for token in normalized.split() if not token.startswith("emoji_")]
    if not words or all(t.isdigit() or t in STOPWORDS_ID or re.fullmatch(r"(?:ha|he|hi|wk|wkwk)+", t) for t in words):
        return True
    # Only remove standalone reactions; mixed feedback retains its context.
    return " ".join(words) in GENERIC_PRAISE


def topic_text(value: str) -> str:
    """Exclude reaction tokens from topic features; keep negation and domain words."""
    # Token emoji dikecualikan agar representasi topik c-TF-IDF fokus pada kata isu/domain
    return " ".join(t for t in normalize_text(value).split() if not t.startswith("emoji_"))


def document_key(value: object) -> str:
    """Canonical textual key: emoji variants of the same text stay in one split."""
    # Kunci kanonik berbasis teks tanpa emoji sehingga ulasan kembar beda emoji masuk grup sama
    norm = normalize_text(value)
    words = " ".join(t for t in norm.split() if not t.startswith("emoji_"))
    return words or norm


def split_sentences(text: str) -> list[str]:
    """Split Indonesian review text without requiring whitespace after punctuation.

    The original review wording is retained for evidence traceability. Decimal
    numbers, dates, common Indonesian abbreviations, and URLs are protected
    before sentence boundaries are detected.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []

    protected: dict[str, str] = {}

    def protect(value: str) -> str:
        # Ganti sementara pola bertitik (URL/tanggal/singkatan) agar tidak terpotong jadi kalimat baru
        token = f"ZXQPROTECTED{len(protected)}QXZ"
        protected[token] = value
        return token

    # URLs can contain dots, but terminal punctuation belongs to the sentence.
    def protect_url(match):
        value = match.group(0)
        trailing = ""
        while value and value[-1] in ".,!?;:)]}":
            trailing = value[-1] + trailing
            value = value[:-1]
        return (protect(value) if value else "") + trailing

    raw = re.sub(r"https?://\S+|www\.\S+", protect_url, raw, flags=re.I)
    # Preserve dates such as 3/9/2026 and decimal/thousand separators such as 2.5 or 1.000.000.
    raw = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", lambda m: protect(m.group(0)), raw)
    raw = re.sub(r"(?<=\d)\.(?=\d)", lambda m: protect("."), raw)
    # Common abbreviations in Indonesian reviews should not end a sentence.
    abbreviations = r"\b(?:dr|prof|pt|cv|no|tgl|dll|dsb|dst|spt|yth|hlm|dkk|a\.n)\."
    raw = re.sub(abbreviations, lambda m: protect(m.group(0)), raw, flags=re.I)

    # Split after terminal punctuation even when the next sentence has no space:
    # e.g. "2026.Krn". Newlines are also hard boundaries.
    parts = re.split(r"(?<=[.!?])[.!?]*[\"'’”)]*\s*|[\n]+", raw)
    restored = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Kembalikan placeholder token ke teks asli persis seperti ulasan sumber
        for token, original in protected.items():
            part = part.replace(token, original)
        # Remove separators left by a punctuation boundary, but keep original text.
        if part:
            restored.append(part)
    return restored or [str(text).strip()]


def corpus_profile(texts: list[str]) -> dict:
    # Profil panjang token & proporsi ulasan satu kalimat untuk statistik laporan kualitas data
    lengths = [len(tokenize_id(t, remove_stopwords=False)) for t in texts]
    counts = Counter(lengths)
    return {
        "n_documents": len(texts),
        "median_tokens": float(sorted(lengths)[len(lengths)//2]) if lengths else 0.0,
        "one_or_two_tokens": sum(n <= 2 for n in lengths),
        "one_sentence_share": sum(len(split_sentences(t)) <= 1 for t in texts) / max(1, len(texts)),
        "token_length_distribution": dict(counts),
    }
