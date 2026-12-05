import re
import unicodedata

from src.nlp.schemas import ExtractedEntity

_WS_RE = re.compile(r"\s+")
_EN_EYEBROW_RE = re.compile(
    r"^(?:Tech|Markets|Finance|Investing|Business|Politics|Economy)\s+(?=[A-Z])"
)
_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (("'", "'"), ('"', '"'), ("“", "”"), ("‘", "’"))


def _strip_balanced_outer_quotes(text: str) -> str:
    for q_open, q_close in _QUOTE_PAIRS:
        if len(text) >= 4 and text.startswith(q_open) and text.endswith(q_close):
            inner = text[1:-1].strip()
            if q_open not in inner and q_close not in inner:
                return inner
    return text


# High-precision bilingual headline phrase replacements for zero-key offline EN -> VI cluster titles
_HEADLINE_PHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bunveils\b", re.IGNORECASE), "ra mắt"),
    (re.compile(r"\blaunches\b", re.IGNORECASE), "trình làng"),
    (re.compile(r"\bannounces\b", re.IGNORECASE), "công bố"),
    (re.compile(r"\bholds\s+interest\s+rates\s+steady\b", re.IGNORECASE), "giữ nguyên lãi suất"),
    (
        re.compile(r"\bholds\s+benchmark\s+interest\s+rates\s+steady\b", re.IGNORECASE),
        "giữ nguyên lãi suất điều hành",
    ),
    (re.compile(r"\bcuts\s+interest\s+rates\b", re.IGNORECASE), "hạ lãi suất"),
    (re.compile(r"\braises\s+interest\s+rates\b", re.IGNORECASE), "tăng lãi suất"),
    (
        re.compile(r"\btightens\s+semiconductor\s+export\s+controls\b", re.IGNORECASE),
        "siết kiểm soát xuất khẩu bán dẫn",
    ),
    (re.compile(r"\bexport\s+controls\b", re.IGNORECASE), "kiểm soát xuất khẩu"),
    (re.compile(r"\bsupply\s+chains?\b", re.IGNORECASE), "chuỗi cung ứng"),
    (
        re.compile(r"\bdata\s+centers?(?!\s+satellites?)\b", re.IGNORECASE),
        "trung tâm dữ liệu",
    ),
    (re.compile(r"\bartificial\s+intelligence\b", re.IGNORECASE), "trí tuệ nhân tạo"),
)


def build_vietnamese_cluster_title(
    title: str,
    lang: str,
    entities: list[ExtractedEntity] | None = None,
) -> str:
    """Build a clean Vietnamese canonical cluster title from either a VI or EN article headline.

    - Native Vietnamese titles are normalized and returned directly.
    - English-only initial cluster titles localize known geopolitical/institutional entity names
      and key journalistic verbs, prefixed with '[Quốc tế]' until a Vietnamese article joins
      the cluster and promotes its native headline.
    """
    clean = _strip_balanced_outer_quotes(
        unicodedata.normalize("NFC", _WS_RE.sub(" ", title)).strip()
    )
    if not clean:
        return "Sự kiện tin tức đang cập nhật"

    if lang == "vi":
        return clean[:240]

    localized = _EN_EYEBROW_RE.sub("", clean).strip()
    if entities:
        # Replace longer English entity mentions with curated Vietnamese canonical names
        curated_locs_orgs = sorted(
            [
                e
                for e in entities
                if e.is_curated
                and len(e.mention_text) >= 3
                and e.mention_text.lower() != e.canonical_name.lower()
            ],
            key=lambda x: len(x.mention_text),
            reverse=True,
        )
        for ent in curated_locs_orgs:
            pattern = re.compile(rf"(?<![^\W_]){re.escape(ent.mention_text)}(?![^\W_])", re.I)
            localized = pattern.sub(ent.canonical_name, localized)

    for rx, vi_phrase in _HEADLINE_PHRASE_MAP:
        localized = rx.sub(vi_phrase, localized)

    localized = _WS_RE.sub(" ", localized).strip()
    if not localized.startswith("[Quốc tế]"):
        localized = f"[Quốc tế] {localized}"
    return localized[:240]
