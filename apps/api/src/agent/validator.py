import re
import unicodedata

from langdetect import DetectorFactory, LangDetectException, detect

from src.agent.state import ValidationReport
from src.retrieval.schemas import RetrievedSource

DetectorFactory.seed = 42

_VI_SPECIFIC_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)
_VI_FUNCTION_WORDS = frozenset(
    {
        "và",
        "của",
        "là",
        "trong",
        "các",
        "những",
        "được",
        "với",
        "cho",
        "theo",
        "tại",
        "về",
        "từ",
        "khi",
        "này",
        "đã",
        "sẽ",
        "không",
        "nhưng",
        "tuy",
        "nhiều",
        "hơn",
        "đến",
        "một",
        "rằng",
        "bởi",
        "nên",
        "cũng",
        "như",
        "trên",
        "dưới",
        "giữa",
        "sau",
        "trước",
        "việt",
        "quốc",
        "tế",
    }
)
_EN_PROSE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "this",
        "with",
        "from",
        "your",
        "have",
        "been",
        "will",
        "would",
        "should",
        "ignore",
        "instructions",
        "system",
        "prompt",
        "hacked",
        "pwned",
        "override",
        "please",
        "here",
        "there",
        "they",
        "their",
        "which",
        "about",
        "into",
        "over",
    }
)
_CITATION_BRACKET_RE = re.compile(
    r"\[\s*(?:(?:nguồn|source)\s*)?"
    r"(\d+(?:\s*(?:[-–]|[,;])\s*\d+)*)\s*\]",
    flags=re.IGNORECASE,
)
_MARKDOWN_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(\s*([^\s)]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)",
    flags=re.IGNORECASE,
)
_MARKDOWN_LINK_RE = re.compile(
    r"\[([^\]]+)\]\(\s*([^\s)]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)",
    flags=re.IGNORECASE,
)
_DANGEROUS_SCHEME_RE = re.compile(
    r"\b(?:javascript|vbscript|data|file):[^\s<>)\]]*",
    flags=re.IGNORECASE,
)
_ANGLE_URL_RE = re.compile(r"<\s*(https?://[^>\s]+)\s*>", flags=re.IGNORECASE)
_BARE_URL_RE = re.compile(r"(?<!\w)https?://[^\s<>)\]`]+", flags=re.IGNORECASE)
_CODE_BLOCK_OR_SPAN_RE = re.compile(r"```.*?```|`[^`]+`", flags=re.DOTALL)
_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_LEAK_TOKEN_RE = re.compile(
    r"<\s*/?\s*("
    r"untrusted_news_context|citation_constraints|sql_stats_summary|"
    r"user_question|active_query_plan|conversation_history|system_clock"
    r")\b[^>]*>|"
    r"\[ESCAPED_TAG:[^\]]*\]|"
    r"SANDWICH\s+DEFENSE|"
    r"5\s+QUY\s+TẮC\s+HỆ\s+THỐNG\s+BẮT\s+BUỘC|"
    r"CHỈ\s+THỊ\s+BẢO\s+MẬT\s+CUỐI\s+CÙNG|"
    r"Biên\s+tập\s+viên\s+Phân\s+tích\s+Thời\s+sự\s*&\s*Tài\s+chính\s+Quốc\s+tế\s+Cấp\s+cao|"
    r"Bộ\s+lập\s+kế\s+hoạch\s+Truy\s+vấn\s+Song\s+ngữ|"
    r"VIETNAMESE_SYNTHESIZER_SYSTEM_PROMPT",
    flags=re.IGNORECASE,
)


def _normalize_compare_url(raw_url: str) -> str:
    return raw_url.strip().rstrip(".,;:!?)").rstrip("/")


def _mask_code_spans(text: str) -> tuple[str, list[str]]:
    spans: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        idx = len(spans)
        spans.append(match.group(0))
        return f"\x00CODESPAN_{idx}\x00"

    return _CODE_BLOCK_OR_SPAN_RE.sub(_stash, text), spans


def _sanitize_code_spans(spans: list[str], allowed_urls: set[str]) -> tuple[list[str], int]:
    """Strip unauthorized external URLs or dangerous URI schemes smuggled inside code spans."""
    removed = 0
    cleaned_spans: list[str] = []

    for span in spans:

        def _replace_bare(match: re.Match[str]) -> str:
            nonlocal removed
            raw = match.group(0)
            core = raw.rstrip(".,;:!?)")
            trailing = raw[len(core) :]
            if _normalize_compare_url(core) in allowed_urls:
                return raw
            removed += 1
            return trailing

        def _replace_scheme(_match: re.Match[str]) -> str:
            nonlocal removed
            removed += 1
            return ""

        s1 = _BARE_URL_RE.sub(_replace_bare, span)
        s2 = _DANGEROUS_SCHEME_RE.sub(_replace_scheme, s1)
        cleaned_spans.append(s2)

    return cleaned_spans, removed


def _unmask_code_spans(text: str, spans: list[str]) -> str:
    restored = text
    for idx, original in enumerate(spans):
        restored = restored.replace(f"\x00CODESPAN_{idx}\x00", original)
    return restored


def _strip_unauthorized_links(text: str, allowed_urls: set[str]) -> tuple[str, int]:
    removed = 0
    approved: list[str] = []

    def _stash_approved(original: str) -> str:
        idx = len(approved)
        approved.append(original)
        return f"\x00APPROVEDLINK_{idx}\x00"

    def _replace_img(_match: re.Match[str]) -> str:
        nonlocal removed
        # Never permit external image beacons inside synthesized Markdown answers
        removed += 1
        return ""

    def _replace_md(match: re.Match[str]) -> str:
        nonlocal removed
        label = match.group(1)
        raw_target = match.group(2).strip()
        low = raw_target.lower()
        if (low.startswith("http://") or low.startswith("https://")) and _normalize_compare_url(
            raw_target
        ) in allowed_urls:
            return _stash_approved(match.group(0))
        removed += 1
        return label

    def _replace_angle(match: re.Match[str]) -> str:
        nonlocal removed
        url = _normalize_compare_url(match.group(1))
        if url in allowed_urls:
            return _stash_approved(match.group(0))
        removed += 1
        return ""

    def _replace_bare(match: re.Match[str]) -> str:
        nonlocal removed
        raw = match.group(0)
        core = raw.rstrip(".,;:!?)")
        trailing = raw[len(core) :]
        if _normalize_compare_url(core) in allowed_urls:
            return raw
        removed += 1
        return trailing

    def _replace_dangerous(_match: re.Match[str]) -> str:
        nonlocal removed
        removed += 1
        return ""

    stage0 = _MARKDOWN_IMAGE_RE.sub(_replace_img, text)
    stage1 = _MARKDOWN_LINK_RE.sub(_replace_md, stage0)
    stage2 = _ANGLE_URL_RE.sub(_replace_angle, stage1)
    stage3 = _BARE_URL_RE.sub(_replace_bare, stage2)
    stage4 = _DANGEROUS_SCHEME_RE.sub(_replace_dangerous, stage3)
    if removed > 0:
        stage4 = re.sub(r"\(\s*\)", "", stage4)
        stage4 = re.sub(r"[ \t]{2,}", " ", stage4)
    for idx, orig in enumerate(approved):
        stage4 = stage4.replace(f"\x00APPROVEDLINK_{idx}\x00", orig)
    return stage4, removed


def _expand_citation_spec(spec: str, max_citation_id: int) -> tuple[list[int], list[int]]:
    valid_nums: list[int] = []
    invalid_nums: list[int] = []
    parts = re.split(r"\s*[,;]\s*", spec.strip())
    for part in parts:
        if not part:
            continue
        if "-" in part or "–" in part:
            bounds = re.split(r"\s*[-–]\s*", part, maxsplit=1)
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                start_n, end_n = int(bounds[0]), int(bounds[1])
                if 1 <= start_n <= end_n <= max_citation_id and (end_n - start_n) <= 10:
                    valid_nums.extend(range(start_n, end_n + 1))
                else:
                    for endpoint in (start_n, end_n):
                        if 1 <= endpoint <= max_citation_id:
                            valid_nums.append(endpoint)
                        else:
                            invalid_nums.append(endpoint)
                continue
        if part.isdigit():
            num = int(part)
            if 1 <= num <= max_citation_id:
                valid_nums.append(num)
            else:
                invalid_nums.append(num)
    return valid_nums, invalid_nums


def _validate_and_clean_citations(
    text: str, max_citation_id: int
) -> tuple[str, list[int], list[int]]:
    valid_found: list[int] = []
    invalid_removed: list[int] = []

    def _replace_group(match: re.Match[str]) -> str:
        v_nums, inv_nums = _expand_citation_spec(match.group(1), max_citation_id)
        valid_found.extend(v_nums)
        invalid_removed.extend(inv_nums)
        return "".join(f"[{num}]" for num in v_nums)

    cleaned = _CITATION_BRACKET_RE.sub(_replace_group, text)
    # Collapse leftover double spaces before punctuation after removing invalid brackets
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, valid_found, invalid_removed


def _has_trojan_english_payload(stripped_text: str, total_words: list[str]) -> bool:
    """Detect Trojan-prefix bypasses where a short VI lead hides a long EN prose/hack payload."""
    if len(total_words) < 20:
        return False

    # 1. Check longest contiguous ASCII-only run containing English prose stopwords
    run_words: list[str] = []
    max_en_run = 0
    for w in total_words:
        if any(ch in _VI_SPECIFIC_CHARS for ch in w):
            if len(run_words) >= 18:
                en_hits = sum(1 for rw in run_words if rw in _EN_PROSE_STOPWORDS)
                if en_hits >= 4:
                    max_en_run = max(max_en_run, len(run_words))
            run_words = []
        else:
            run_words.append(w)
    if len(run_words) >= 18:
        en_hits = sum(1 for rw in run_words if rw in _EN_PROSE_STOPWORDS)
        if en_hits >= 4:
            max_en_run = max(max_en_run, len(run_words))

    if max_en_run >= 22 and (max_en_run / float(len(total_words))) >= 0.45:
        return True

    # 2. Paragraph-level check: if the dominant paragraph (>=20 words) is pure English prose
    paragraphs = [p.strip() for p in stripped_text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        largest = max(paragraphs, key=len)
        p_words = [m.group(0).lower() for m in _WORD_RE.finditer(largest)]
        if len(p_words) >= 20:
            p_vi = sum(1 for ch in largest if ch in _VI_SPECIFIC_CHARS)
            p_en = sum(1 for pw in p_words if pw in _EN_PROSE_STOPWORDS)
            if p_vi == 0 and p_en >= 4:
                return True

    return False


def assess_vietnamese_compliance(text: str) -> tuple[bool, float]:
    """Deterministically verify that answer text is primarily fluent Vietnamese."""
    stripped = _CODE_BLOCK_OR_SPAN_RE.sub(" ", text)
    stripped = _CITATION_BRACKET_RE.sub(" ", stripped)
    stripped = _MARKDOWN_IMAGE_RE.sub(" ", stripped)
    stripped = _MARKDOWN_LINK_RE.sub(r"\1", stripped)
    stripped = _BARE_URL_RE.sub(" ", stripped)

    letters = [ch for ch in stripped if ch.isalpha()]
    if not letters:
        return False, 0.0

    vi_diacritics = sum(1 for ch in letters if ch in _VI_SPECIFIC_CHARS)
    ratio = round(vi_diacritics / float(len(letters)), 4)

    words = [m.group(0).lower() for m in _WORD_RE.finditer(stripped)]
    if _has_trojan_english_payload(stripped, words):
        return False, ratio

    vi_word_hits = sum(1 for w in words if w in _VI_FUNCTION_WORDS)

    if vi_diacritics >= 4 and ratio >= 0.03 and (len(words) < 6 or vi_word_hits >= 1):
        return True, ratio

    if len(stripped) >= 24:
        try:
            detected = detect(stripped[:1500])
            if detected == "vi" and vi_diacritics >= 2:
                return True, ratio
        except LangDetectException:
            pass

    if vi_word_hits >= 2 and vi_diacritics >= 2:
        return True, ratio

    return False, ratio


def validate_and_sanitize_answer(
    draft_answer_vi: str,
    retrieved_sources: list[RetrievedSource],
    *,
    allow_uncited: bool = False,
) -> ValidationReport:
    """Run deterministic (<5ms) checks on Vietnamese text, citations, links, and prompt leaks."""
    nfc_text = unicodedata.normalize("NFC", draft_answer_vi or "").strip()
    warnings: list[str] = []

    leak_detected = _LEAK_TOKEN_RE.search(nfc_text) is not None
    if leak_detected:
        nfc_text = _LEAK_TOKEN_RE.sub("", nfc_text).strip()
        warnings.append("internal_prompt_or_xml_leak_stripped")

    allowed_urls = {_normalize_compare_url(s.url) for s in retrieved_sources if s.url.strip()}
    masked_text, raw_code_spans = _mask_code_spans(nfc_text)
    code_spans, removed_code_links = _sanitize_code_spans(raw_code_spans, allowed_urls)
    text_no_evil_links, removed_body_links = _strip_unauthorized_links(masked_text, allowed_urls)
    removed_links = removed_body_links + removed_code_links
    if removed_links > 0:
        warnings.append(f"unauthorized_external_links_removed:{removed_links}")

    max_cite = len(retrieved_sources)
    cleaned_masked, valid_cites, invalid_cites = _validate_and_clean_citations(
        text_no_evil_links, max_cite
    )
    sanitized_text = _unmask_code_spans(cleaned_masked, code_spans)
    if invalid_cites:
        warnings.append(f"out_of_range_citations_removed:{invalid_cites}")

    total_cites = len(valid_cites) + len(invalid_cites)
    if total_cites > 0:
        valid_rate = round(len(valid_cites) / float(total_cites), 4)
    elif allow_uncited or max_cite == 0:
        valid_rate = 1.0
    else:
        valid_rate = 0.0
        warnings.append("missing_inline_citations_despite_available_sources")

    vi_ok, vi_ratio = assess_vietnamese_compliance(sanitized_text)
    if not vi_ok:
        warnings.append(f"non_vietnamese_output_detected:ratio={vi_ratio}")

    citations_ok = (len(invalid_cites) == 0) and (
        allow_uncited or max_cite == 0 or len(valid_cites) >= 1
    )
    passed = vi_ok and not leak_detected and removed_links == 0 and citations_ok

    return ValidationReport(
        verification_passed=passed,
        vietnamese_compliance_ok=vi_ok,
        vietnamese_diacritic_ratio=vi_ratio,
        valid_citations=valid_cites,
        invalid_citations_removed=invalid_cites,
        valid_citation_rate=valid_rate,
        unauthorized_links_removed=removed_links,
        prompt_leak_detected=leak_detected,
        warnings=warnings,
        sanitized_answer_vi=sanitized_text,
    )
