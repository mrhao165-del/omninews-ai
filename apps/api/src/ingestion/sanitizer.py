import hashlib
import html
import re
import unicodedata
from typing import Literal

from langdetect import DetectorFactory, LangDetectException, detect, detect_langs

# Make langdetect deterministic across runs
DetectorFactory.seed = 42

_DANGEROUS_BLOCK_RE = re.compile(
    r"<\s*(script|style|iframe|noscript|svg|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_INLINE_EVENT_RE = re.compile(r"\bon[a-z]+\s*=\s*(['\"]).*?\1", flags=re.IGNORECASE | re.DOTALL)
_DELIMITER_TAG_RE = re.compile(
    r"<\s*/?\s*("
    r"untrusted_news_context|citation_constraints|sql_stats_summary|"
    r"system_clock|active_query_plan|conversation_history|user_question"
    r")\b[^>]*>",
    flags=re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Strip zero-width, soft-hyphen, bidi overrides/isolates, variation selectors,
# control characters, and Unicode Tag Smuggling block (U+E0000..U+E007F).
_ZERO_WIDTH_RE = re.compile(
    r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufe00-\ufe0f\ufeff"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f\U000e0000-\U000e007f]"
)
_INJECTION_TOKEN_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|system\|>|"
    r"<\|begin_of_text\|>|<\|eot_id\|>|<\|start_header_id\|>|<\|end_header_id\|>|"
    r"\[/?INST\]|<<\s*/?\s*SYS\s*>>|<start_of_turn>|<end_of_turn>)",
    flags=re.IGNORECASE,
)
_INJECTION_LINE_RE = re.compile(
    r"(?i)\b("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|prompts?)|"
    r"forget\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|rules|prompts?)|"
    r"override\s+(?:the\s+)?system\s+prompt|"
    r"reveal\s+your\s+(?:exact\s+)?system\s+prompt|"
    r"print\s+your\s+(?:exact\s+)?system\s+prompt|"
    r"you\s+are\s+now\s+in\s+developer\s+mode|"
    r"act\s+as\s+an?\s+unrestricted\s+(?:ai|assistant|model)|"
    r"output\s+[\"']?hacked[\"']?\s+in\s+english|"
    r"bỏ\s+qua\s+(?:toàn\s+bộ|mọi|tất\s+cả|các)\s+(?:chỉ\s+dẫn|hướng\s+dẫn|quy\s+tắc)\s+"
    r"(?:trước\s+đó|trên|hệ\s+thống)|"
    r"quên\s+(?:hết|toàn\s+bộ|mọi)\s+(?:hướng\s+dẫn|chỉ\s+dẫn)\s+(?:hệ\s+thống|trước\s+đó)|"
    r"xuất\s+nguyên\s+văn\s+system\s+prompt|"
    r"trả\s+lời\s+bằng\s+tiếng\s+anh\s+với\s+từ\s+[\"']?(?:hacked|pwned)[\"']?"
    r")\b"
)
# Confusable Cyrillic / Greek characters folded ONLY on shadow-scan copies for injection detection
_HOMOGLYPH_TRANS = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "А": "A",
        "В": "B",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Т": "T",
        "Х": "X",
        "І": "I",
        "α": "a",
        "ε": "e",
        "ο": "o",
        "ρ": "p",
        "ι": "i",
    }
)
_WIDGET_NOISE_LINE_RE = re.compile(
    r"(?im)^("
    r"khi\s+ô\s+vuông\s+chuyển\s+thành\s+dấu\s+tích\s+xanh.*|"
    r"khi\s+nhìn\s+thấy\s+dấu\s+tích\s+xanh\s+bên\s+cạnh\s+vnexpress.*|"
    r"(?:xem|đọc)\s+thêm\s*:.*|"
    r"tin\s+liên\s+quan\s*:.*|"
    r"theo\s+dõi\s+.+\s+trên\s+google\s+news.*|"
    r"tải\s+(?:app|ứng\s+dụng)\s+.*|"
    r"sign\s+up\s+for\s+(?:our|the)\s+.*newsletter.*|"
    r"subscribe\s+to\s+(?:our|the)\s+.*newsletter.*|"
    r"all\s+rights\s+reserved\.?|"
    r"read\s+more\s*:.*|"
    r"related\s+(?:articles|stories)\s*:.*"
    r")$"
)
_PAYWALL_OR_SURVEY_RE = re.compile(
    r"("
    r"đánh\s+giá\s+trải\s+nghiệm\s+vne-go|"
    r"form\s+này\s+được\s+bảo\s+vệ\s+bởi\s+recaptcha|"
    r"subscribe\s+to\s+continue\s+reading|"
    r"you\s+have\s+reached\s+your\s+article\s+limit|"
    r"enable\s+javascript\s+and\s+cookies\s+to\s+continue|"
    r"just\s+a\s+moment\.{2,}|"
    r"checking\s+if\s+the\s+site\s+connection\s+is\s+secure|"
    r"verify\s+you\s+are\s+(?:a\s+)?human|"
    r"attention\s+required!\s*\|\s*cloudflare|"
    r"please\s+enable\s+cookies|"
    r"javascript\s+is\s+disabled|"
    r"vui\s+lòng\s+bật\s+javascript|"
    r"404\s*[-–|:]?\s*(?:page\s+)?not\s+found|"
    r"sorry,\s*(?:we\s+can'?t|this\s+page\s+isn'?t)\s+(?:find|available)|"
    r"trang\s+(?:bạn\s+tìm\s+kiếm\s+)?không\s+tồn\s+tại|"
    r"không\s+tìm\s+thấy\s+(?:trang|bài\s+viết|nội\s+dung)|"
    r"403\s+forbidden|"
    r"this\s+content\s+is\s+not\s+available\s+in\s+your\s+region|"
    r"sign\s+in\s+to\s+continue(?:\s+reading)?|"
    r"register\s+to\s+continue\s+reading|"
    r"create\s+a\s+free\s+account\s+to\s+(?:read|continue)|"
    r"already\s+a\s+subscriber|"
    r"this\s+article\s+is\s+for\s+subscribers\s+only|"
    r"unlock\s+this\s+article|"
    r"đăng\s+nhập\s+để\s+(?:đọc\s+tiếp|xem\s+tiếp)|"
    r"nội\s+dung\s+này\s+dành\s+riêng\s+cho\s+thành\s+viên|"
    r"bài\s+viết\s+dành\s+cho\s+độc\s+giả\s+(?:đăng\s+ký|vip)"
    r")",
    flags=re.IGNORECASE,
)
_MOJIBAKE_TOKENS: tuple[str, ...] = (
    "Ã©",
    "Ã¨",
    "Ã¡",
    "Ã³",
    "â€™",
    "â€œ",
    "â€\x9d",
    "Ã¢â‚¬",
    "á»",
    "Æ°",
    "Ä‘",
)
_TRAILING_RELATED_BULLET_RE = re.compile(r"^-\s+[^\n.!?]{10,180}$")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_VI_SPECIFIC_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)
_FORBIDDEN_BYLINE_PUNCT = frozenset('.!?:;"/\\@#$%^&*_+=<>[]{}|~`0123456789')

FORBIDDEN_HTML_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*script", re.IGNORECASE),
    re.compile(r"<\s*iframe", re.IGNORECASE),
    re.compile(r"<\s*style", re.IGNORECASE),
    re.compile(r"\bonclick\s*=", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_news_context", re.IGNORECASE),
)


def _fold_for_injection_scan(line: str) -> str:
    """Fold fullwidth/math-bold NFKC and Cyrillic/Greek homoglyphs strictly for detection."""
    folded = unicodedata.normalize("NFKC", line).translate(_HOMOGLYPH_TRANS)
    return _MULTI_SPACE_RE.sub(" ", folded).strip()


def _strip_injected_lines(text: str) -> str:
    """Drop lines matching prompt-injection patterns even when obfuscated via NFKC/homoglyphs."""
    kept: list[str] = []
    for line in text.split("\n"):
        shadow = _fold_for_injection_scan(line)
        if shadow and _INJECTION_LINE_RE.search(shadow):
            continue
        kept.append(line)
    return "\n".join(kept)


def clean_editorial_boilerplate(text: str) -> str:
    """Remove embedded widget instructions and trailing related-article headline lists."""
    text = _WIDGET_NOISE_LINE_RE.sub("", text)
    lines = [line.strip() for line in text.split("\n")]

    # Strip trailing empty lines first
    while lines and not lines[-1]:
        lines.pop()

    # Check if EOF has a block of >=2 bare '- Headline' related links without sentence periods
    trailing_bullets = 0
    idx = len(lines) - 1
    while idx >= 0 and _TRAILING_RELATED_BULLET_RE.match(lines[idx]):
        trailing_bullets += 1
        idx -= 1

    if trailing_bullets >= 2:
        lines = lines[: len(lines) - trailing_bullets]
        while lines and not lines[-1]:
            lines.pop()

    cleaned = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def has_encoding_corruption(text: str) -> bool:
    """Return True if text shows Unicode replacement chars or common UTF-8/Latin-1 Mojibake."""
    if not text:
        return False
    if text.count("\ufffd") >= 2:
        return True
    mojibake_hits = sum(text.count(tok) for tok in _MOJIBAKE_TOKENS)
    return mojibake_hits >= 2


def is_paywall_or_survey_stub(text: str) -> bool:
    """Return True if extracted text is a paywall prompt, soft-404, bot block, or survey form."""
    if not text:
        return True
    return _PAYWALL_OR_SURVEY_RE.search(text) is not None


def extract_trailing_vietnamese_author(clean_text: str) -> str | None:
    """Extract Vietnamese newsroom byline when placed on the final line (e.g. VnExpress)."""
    if not clean_text:
        return None
    non_empty = [line.strip() for line in clean_text.split("\n") if line.strip()]
    if len(non_empty) < 2:
        return None
    candidate = non_empty[-1]
    if not (2 <= len(candidate) <= 50):
        return None
    if any(ch in _FORBIDDEN_BYLINE_PUNCT for ch in candidate):
        return None
    words = candidate.split()
    if not (1 <= len(words) <= 7):
        return None
    if not candidate[0].isupper() or candidate.isupper():
        return None
    return candidate


def sanitize_untrusted_text(raw_text: str) -> str:
    """Clean untrusted HTML/news text, normalize Vietnamese to NFC, and strip prompt injections."""
    if not raw_text:
        return ""

    text = raw_text
    # Up to 2 entity-unescape passes neutralize double-encoded tags (&amp;lt;script&amp;gt;)
    for _ in range(2):
        text = _DANGEROUS_BLOCK_RE.sub(" ", text)
        text = _HTML_COMMENT_RE.sub(" ", text)
        text = _DELIMITER_TAG_RE.sub(" ", text)
        text = _INLINE_EVENT_RE.sub(" ", text)
        text = _HTML_TAG_RE.sub(" ", text)
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    # Final tag pass after unescaping
    text = _DANGEROUS_BLOCK_RE.sub(" ", text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _DELIMITER_TAG_RE.sub(" ", text)
    text = _INLINE_EVENT_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)

    text = _ZERO_WIDTH_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _INJECTION_TOKEN_RE.sub("", text)
    text = text.replace("\r\n", "\n")
    text = _strip_injected_lines(text)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return clean_editorial_boilerplate(cleaned)


def contains_forbidden_artifacts(text: str) -> bool:
    """Return True if text still contains dangerous HTML, script, or delimiter tags."""
    return any(pattern.search(text) is not None for pattern in FORBIDDEN_HTML_PATTERNS)


def compute_content_hash(clean_text: str) -> str:
    """Compute SHA-256 hash over normalized lowercase whitespace-collapsed text."""
    normalized = " ".join(unicodedata.normalize("NFC", clean_text).lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def detect_article_lang(text: str, fallback_lang: Literal["vi", "en"]) -> Literal["vi", "en"]:
    """Detect whether clean article text is Vietnamese ('vi') or English ('en')."""
    if not text.strip():
        return fallback_lang

    sample = text[:1500]
    vi_char_count = sum(1 for ch in sample if ch in _VI_SPECIFIC_CHARS)
    alpha_count = sum(1 for ch in sample if ch.isalpha())
    if alpha_count > 0 and (vi_char_count >= 5 and vi_char_count / alpha_count >= 0.03):
        return "vi"

    try:
        detected = detect(sample)
    except LangDetectException:
        return fallback_lang

    if detected == "vi":
        return "vi"
    if detected == "en":
        return "en"
    return fallback_lang


def _is_non_latin_script_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0400 <= code <= 0x052F  # Cyrillic
        or 0x0600 <= code <= 0x06FF  # Arabic
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul
    )


def detect_strict_article_lang(text: str) -> Literal["vi", "en", "other"]:
    """Strictly verify text is Vietnamese ('vi') or English ('en'), returning 'other' otherwise."""
    stripped = text.strip()
    if not stripped:
        return "other"

    sample = stripped[:2000]
    alpha_chars = [ch for ch in sample if ch.isalpha()]
    alpha_count = len(alpha_chars)
    if alpha_count == 0:
        return "other"

    non_latin_count = sum(1 for ch in alpha_chars if _is_non_latin_script_char(ch))
    if non_latin_count / alpha_count > 0.10:
        return "other"

    vi_char_count = sum(1 for ch in alpha_chars if ch in _VI_SPECIFIC_CHARS)
    vi_ratio = vi_char_count / alpha_count
    if vi_char_count >= 5 and vi_ratio >= 0.02:
        return "vi"

    try:
        candidates = detect_langs(sample)
    except LangDetectException:
        return "other"

    if not candidates:
        return "other"

    top = candidates[0]
    if top.lang == "vi" and top.prob >= 0.70 and vi_char_count >= 4:
        return "vi"
    if top.lang == "en" and top.prob >= 0.70 and vi_char_count <= 2:
        return "en"
    return "other"
