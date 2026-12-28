"""Versioned v2 single-source evidence engine, publisher normalization, and fact canonicalization.

Pure deterministic Python over clean article text. Zero LLM calls, zero ONNX loads, and zero
hardcoded article UUIDs, URLs, human labels, or evaluation category tags.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field

from src.core.config import Settings

V2_POLICY_PREFIX = "v2-single-source-"
V2_DEFAULT_POLICY_VERSION = "v2-single-source-01"
V2_RULESET_REVISION = "rules-vi-en-2026-12-28-r1"

PUBLISHER_CANONICAL_MAP: dict[str, str] = {
    "vnexpress": "vnexpress",
    "cafef": "cafef",
    "tuoitre": "tuoitre",
    "vneconomy": "vneconomy",
    "thanhnien": "thanhnien",
    "dantri": "dantri",
    "vietnamnet": "vietnamnet",
    "baochinhphu": "baochinhphu",
    "nhandan": "nhandan",
    "aljazeera": "aljazeera",
    "cnbc": "cnbc",
    "techcrunch": "techcrunch",
    "theverge": "theverge",
    "hackernews": "hackernews",
    "arxiv": "arxiv",
    "reuters": "reuters",
    "bloomberg": "bloomberg",
    "ft": "ft",
    "ap": "ap",
    "afp": "afp",
}

_KNOWN_EXTERNAL_WIRE_NAMES: dict[str, str] = {
    "vnexpress": "vnexpress",
    "cafef": "cafef",
    "tuổi trẻ": "tuoitre",
    "tuoitre": "tuoitre",
    "vneconomy": "vneconomy",
    "thanh niên": "thanhnien",
    "reuters": "reuters",
    "bloomberg": "bloomberg",
    "associated press": "ap",
    "afp": "afp",
    "cnbc": "cnbc",
    "financial times": "ft",
    "wall street journal": "wsj",
    "techcrunch": "techcrunch",
    "the verge": "theverge",
    "al jazeera": "aljazeera",
    "ttxvn": "ttxvn",
}

# --- Boilerplate, update timestamp, pagination, and tracking stripping (Section 3.2.4) ---

_BOILERPLATE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:cập nhật|đăng lúc|xuất bản|updated|published|last modified)"
        r"(?:\s+(?:lúc|ngày|at|on))?\s*:?\s*"
        r"(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:am|pm|utc|gmt[+-]\d+|ict))?"
        r"(?:\s*,?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4})?"
        r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}(?:\s*,?\s*\d{1,2}:\d{2})?"
        r"|\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2})?z?)?)"
    ),
    re.compile(r"(?i)\b(?:trang|page)\s+\d+(?:\s*(?:/|of)\s*\d+)?\b"),
    re.compile(
        r"(?i)\b(?:mã\s*(?:qc|quảng cáo|bài|tin)|ad\s*id|promo\s*code|utm_[a-z]+)\s*[:=#]?\s*\w+"
    ),
    re.compile(r"(?i)\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|utc|gmt[+-]\d+|ict)?\b"),
)

_FOOTER_LINE_RE = re.compile(
    r"(?i)^(?:\s*(?:xem thêm|đọc thêm|tin liên quan|nguồn ảnh|ảnh:|video:|"
    r"bản quyền|copyright|all rights reserved|subscribe|sign up for|follow us|"
    r"cập nhật lúc|updated at|tags?:|từ khóa:)\b)"
)

_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")
_DATE_YMD_RE = re.compile(r"\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b")
_NUM_WITH_UNIT_RE = re.compile(
    r"(?i)(?P<prefix>\$|usd\s*)?(?P<num>\d+(?:[.,]\d+)*)\s*"
    r"(?P<unit>%|phần trăm|percent|percentage points?|điểm phần trăm|"
    r"tỷ\s*usd|tỷ\s*đồng|nghìn\s*tỷ|tỷ|triệu\s*usd|triệu\s*đồng|triệu|"
    r"billion|million|trillion|thousand|usd|vnd|eur|gbp|gw|mw|kwh|nm|tb|gb|"
    r"nhân sự|doanh nghiệp|người|khách hàng|mẫu|bệnh nhân|công ty|"
    r"companies|firms|respondents|patients|samples|employees|users|jobs|bps|basis points)?"
)

# --- Syndication / repost attribution patterns (Section 3.2.2) ---

_REPOST_ATTR_RE = re.compile(
    r"(?i)(?:^|[\s(\[—–-])(?:theo|nguồn|dẫn nguồn|tổng hợp từ|trích từ|"
    r"according to|source|originally published (?:by|on|in)|republished from|via)\s*:?\s*"
    r"(?P<pub>vnexpress|cafef|tuổi trẻ|tuoitre|vneconomy|thanh niên|reuters|bloomberg|"
    r"associated press|afp|cnbc|financial times|wall street journal|techcrunch|"
    r"the verge|al jazeera|ttxvn)\b"
)
_WIRE_DATELINE_RE = re.compile(r"(?i)\((?P<pub>reuters|ap|afp|bloomberg|ttxvn)\)\s*[-—–:]")
_ORIGINAL_REPORTING_COUNTER_RE = re.compile(
    r"(?i)\b(?:phóng viên của chúng tôi|trao đổi riêng với|phỏng vấn độc quyền|"
    r"khảo sát riêng của|our own analysis|in an exclusive interview with|"
    r"according to our survey|we independently verified)\b"
)

# --- E1: Primary source document & role-bound direct quote patterns ---

_E1_FORMAL_DOC_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:nghị định|thông tư|quyết định|nghị quyết|luật|chỉ thị|dự thảo)\s+"
    r"(?:số\s+)?\d+(?:/\d{4}(?:/[A-ZĐa-zđ-]+)?)?|"
    r"arxiv:\s*\d{4}\.\d{4,5}|"
    r"form\s+(?:10-k|10-q|8-k|s-1)|"
    r"(?:executive order|directive|regulation|bill|act)\s+(?:no\.?\s*)?(?:\(eu\)\s*)?\d+[\w./-]*|"
    r"rfc\s+\d{3,5}"
    r")\b"
)

_E1_NAMED_REPORT_RE = re.compile(
    r"(?i)\b(?:báo cáo|nghiên cứu|khảo sát|sách trắng|công bố chính thức|tài liệu kỹ thuật|"
    r"report|study|survey|whitepaper|working paper|technical report|benchmark report|filing)\b"
    r"[^.;]{0,120}\b(?:của|từ|do|by|from|published by|released by|issued by)\s+"
    r"[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ&.-]+(?:\s+[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ&.-]+){0,5}"
)

_E1_NAMED_REPORT_REV_RE = re.compile(
    r"(?i)\b(?:ngân hàng nhà nước|bộ tài chính|bộ công thương|bộ thông tin|bộ khoa học|"
    r"tổng cục thống kê|ngân hàng thế giới|world bank|imf|fed|federal reserve|sec|ecb|"
    r"stanford|mit|openai|anthropic|deepmind|nvidia|gartner|mckinsey|oecd|who|unesco)\b"
    r"[^.;]{0,90}\b(?:công bố|phát hành|ban hành|published|released|issued|filed)\b"
    r"[^.;]{0,90}\b(?:báo cáo|nghiên cứu|khảo sát|số liệu|dữ liệu|tài liệu|quy định|"
    r"report|study|survey|dataset|paper|guidance|filing|findings)\b"
)

_E1_ROLE_TITLES = (
    r"(?:tổng giám đốc|phó tổng giám đốc|giám đốc điều hành|giám đốc kỹ thuật|giám đốc tài chính|"
    r"giám đốc nghiên cứu|giám đốc|chủ tịch hội đồng quản trị|chủ tịch|phó chủ tịch|"
    r"bộ trưởng|thứ trưởng|thống đốc|phó thống đốc|vụ trưởng|cục trưởng|viện trưởng|"
    r"chuyên gia trưởng|kinh tế trưởng|nhà nghiên cứu chính|giáo sư|tiến sĩ|trưởng nhóm|"
    r"ceo|cfo|cto|coo|chief executive|chief economist|chief scientist|chief technology officer|"
    r"managing director|research director|director|chair(?:man|woman|person)?|president|"
    r"minister|governor|commissioner|professor|lead researcher|principal scientist|head of [a-z]+)"
)

_E1_PERSON_NAME = r"[A-ZĐÀ-Ỹ][a-zđà-ỹ]+(?:\s+[A-ZĐÀ-Ỹ][a-zđà-ỹ]+){1,3}"
_E1_SPEECH_VERB = (
    r"(?:cho biết|khẳng định|nhận định|chia sẻ|nhấn mạnh|tiết lộ|giải thích|phát biểu|nêu rõ|"
    r"trao đổi|said|stated|explained|told|confirmed|noted|emphasized|argued|disclosed)"
)

_E1_ROLE_QUOTE_RE = re.compile(
    rf"(?:"
    rf"(?:ông|bà|ts\.?|gs\.?|mr\.?|ms\.?|dr\.?|prof\.?)?\s*{_E1_PERSON_NAME}"
    rf"\s*(?:,\s*|\s*-\s*)\s*{_E1_ROLE_TITLES}\b[^.;]{{0,100}}\b{_E1_SPEECH_VERB}\b"
    rf"|"
    rf"\b{_E1_SPEECH_VERB}\b[^.;]{{0,80}}{_E1_PERSON_NAME}\s*(?:,\s*|\s*-\s*){_E1_ROLE_TITLES}\b"
    rf"|"
    rf"(?:[\"\u201c][^\"\u201d]{{12,300}}[\"\u201d])[^.;]{{0,90}}"
    rf"(?:{_E1_PERSON_NAME}[^.;]{{0,50}}{_E1_ROLE_TITLES}|{_E1_ROLE_TITLES}[^.;]{{0,50}}{_E1_PERSON_NAME})"
    rf")",
    re.IGNORECASE,
)

_E1_METHODOLOGY_RE = re.compile(
    r"(?i)\b(?:"
    r"khảo sát\s+(?:trên\s+)?\d[\d.,]*\s+(?:doanh nghiệp|người|mẫu|khách hàng|hộ|chuyên gia)|"
    r"phương pháp\s+(?:nghiên cứu|đo lường|phân tích|hồi quy|thực nghiệm|kiểm định|chọn mẫu)|"
    r"bộ dữ liệu\s+(?:gồm|với|trên)\s+\d[\d.,]*|"
    r"trong cuộc phỏng vấn\s+(?:riêng|trực tiếp|độc quyền|chuyên sâu)|"
    r"phỏng vấn\s+(?:trực tiếp|riêng)\s+(?:kéo dài|tại|với)|"
    r"methodology\b[^.;]{0,60}\b(?:sample|dataset|survey|cohort|experiment|benchmark|regression)|"
    r"(?:survey|study|dataset|cohort|sample)\s+(?:of|covering|comprising)\s+\d[\d.,]*\s+"
    r"(?:firms|companies|respondents|patients|articles|samples|participants|benchmarks)|"
    r"in an (?:exclusive|in-depth|direct)\s+interview\b"
    r")"
)

# --- E2: Concrete quantitative facts & dated milestones ---

_E2_QUANT_UNIT_RE = re.compile(
    r"(?i)(?:\$\s*\d+(?:[.,]\d+)*\s*(?:billion|million|trillion|thousand|b|m|k)?\b|"
    r"\b\d+(?:[.,]\d+)*\s*(?:%(?!\w)|(?:phần trăm|percent|percentage points?|điểm phần trăm|"
    r"tỷ\s*usd|tỷ\s*đồng|nghìn\s*tỷ|triệu\s*usd|triệu\s*đồng|tỷ|triệu|"
    r"billion|million|trillion|usd|vnd|eur|gbp|gw|mw|nm|bps|basis points|"
    r"doanh nghiệp|nhân sự|kỹ sư|mẫu|khách hàng|tỷ lệ|companies|firms|employees|respondents|"
    r"samples|benchmarks|tokens|parameters)\b))"
)

_E2_MILESTONE_RE = re.compile(
    r"(?i)\b(?:ngày\s+\d{1,2}[/-]\d{1,2}(?:[/-]20\d{2})?|quý\s+[iv1-4]+(?:/20\d{2})?|"
    r"tháng\s+\d{1,2}/20\d{2}|q[1-4]\s*20\d{2}|(?:january|february|march|april|may|june|july|"
    r"august|september|october|november|december)\s+\d{1,2},?\s*20\d{2})\b"
    r"[^.;]{0,80}\b(?:ký kết|ban hành|có hiệu lực|khởi công|ra mắt|công bố|phê duyệt|triển khai|"
    r"signed|enacted|took effect|launched|approved|deployed|released|announced)\b"
)

# --- E3: Analytical depth (4 distinct structured reasoning types across paragraphs) ---

_E3_PATTERNS: dict[str, re.Pattern[str]] = {
    "causal": re.compile(
        r"(?i)(?:"
        r"\b(?:nguyên nhân|cơ chế|động lực chính|yếu tố cốt lõi)\b[^.;]{4,140}"
        r"\b(?:là do|dẫn đến|khiến|làm cho|giúp|tác động trực tiếp|tạo ra)\b|"
        r"\b(?:bắt nguồn từ|xuất phát từ)\b[^.;]{4,120}\b(?:nên|kéo theo|dẫn tới)\b|"
        r"\b(?:the primary driver|underlying mechanism|root cause|caused by|driven by)\b"
        r"[^.;]{4,140}\b(?:resulting in|leading to|which forces|enabling|triggers|explains why)\b"
        r")"
    ),
    "methodology": re.compile(
        r"(?i)(?:"
        r"\b(?:quy trình|phương pháp|kiến trúc|mô hình|khung đánh giá)\b[^.;]{4,140}"
        r"\b(?:sử dụng|dựa trên|được kiểm định|đo lường|tách biệt|huấn luyện|chuẩn hóa)\b|"
        r"\b(?:experimental protocol|evaluation framework|methodology|architecture|pipeline)\b"
        r"[^.;]{4,140}\b(?:measures|evaluates|isolates|controls for|trains on|validates|uses)\b"
        r")"
    ),
    "comparison": re.compile(
        r"(?i)(?:"
        r"\b(?:so với|đối chiếu giữa|khác với|trái ngược với)\b[^.;]{4,140}"
        r"\b(?:cao hơn|thấp hơn|nhanh hơn|chậm hơn|tăng|giảm|cho thấy|vượt trội|hạn chế hơn)\b|"
        r"\b(?:compared (?:with|to|against)|in contrast to|relative to|unlike)\b[^.;]{4,140}"
        r"\b(?:higher|lower|faster|slower|outperforms|lags|shows|exceeds|reduces|increases)\b"
        r")"
    ),
    "implication": re.compile(
        r"(?i)(?:"
        r"\b(?:đánh đổi giữa|rủi ro lớn nhất|rào cản cốt lõi|giới hạn thực thi|hệ lụy dài hạn|"
        r"tác động cấu trúc)\b[^.;]{4,140}\b(?:và|nằm ở|đối với|buộc|đòi hỏi|ảnh hưởng)\b|"
        r"\b(?:trade-?off between|key bottleneck|structural risk|long-term implication|"
        r"regulatory constraint)\b[^.;]{4,140}\b(?:and|remains|forces|requires|limits|reshapes)\b"
        r")"
    ),
}

# --- E4: Referenceability anchor (s_a) & separate-sentence scope/consequence (s_b != s_a) ---

_E4_ANCHOR_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:nghị định|thông tư|quyết định|luật|chỉ thị|nghị quyết)\s+(?:số\s+)?\d+[\w./-]*|"
    r"\barxiv:\s*\d{4}\.\d{4,5}\b|"
    r"\b(?:form\s+(?:10-k|10-q|8-k)|directive\s+\d+[\w./-]*|regulation\s+[\w()/.-]+|"
    r"act\s+20\d{2}|executive order\s+\d+)\b|"
    r"\b(?:phiên bản|version|release|chip|kiến trúc|mô hình|model)\s+"
    r"(?:v?\d+\.\d+|[A-Z][A-Za-z0-9-]{2,}\s*(?:\d+[A-Za-z0-9.]*)?)|"
    r"\b(?:báo cáo|nghiên cứu|chỉ số|benchmark|hội nghị|thỏa thuận|hiệp định)\s+"
    r"[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ-]+(?:\s+[\wĐđÀ-ỹ0-9.-]+){1,5}|"
    r"\b(?:có hiệu lực từ|effective\s+(?:from|on|as of))\s+(?:ngày\s+)?"
    r"(?:\d{1,2}[/-]\d{1,2}[/-]20\d{2}|"
    r"20\d{2}-\d{2}-\d{2}|(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+\d{1,2},?\s*20\d{2}|quý\s+[iv1-4]+/20\d{2})"
    r")"
)

_E4_SCOPE_CONSEQUENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"áp dụng (?:đối với|cho|tại)|phạm vi áp dụng|đối tượng chịu tác động|"
    r"điều kiện (?:thực thi|tuân thủ|áp dụng|triển khai)|chế tài xử phạt|"
    r"hệ quả (?:trực tiếp|pháp lý|kinh tế|dài hạn)|có hiệu lực (?:từ|kể từ)|"
    r"bắt buộc (?:các|doanh nghiệp|tổ chức|ngân hàng)|"
    r"applies to|scope of application|covered entities|compliance requires|"
    r"enforcement (?:begins|requires|penalties)|implementation conditions|"
    r"downstream (?:impact|consequence|obligation)|takes effect (?:on|from)|"
    r"mandatory for"
    r")\b"
)

# --- Ephemeral / price-table / broadcast-schedule & promotional detectors ---

_EPHEMERAL_TITLE_OR_BODY_RE = re.compile(
    r"(?i)\b(?:"
    r"giá vàng hôm nay|bảng giá vàng|tỷ giá ngoại tệ ngày|tỷ giá trung tâm hôm nay|"
    r"bảng giá xăng dầu|lịch phát sóng|lịch thi đấu hôm nay|kết quả xổ số|dự báo thời tiết|"
    r"điểm tin nhanh|tin vắn cuối ngày|tổng hợp giá nông sản hôm nay|"
    r"daily (?:gold|oil|crypto|stock) price|live price table|tv broadcast schedule|"
    r"weather forecast|lottery results|morning news brief|daily market ticker"
    r")\b"
)
_PRICE_ROW_RE = re.compile(
    r"(?i)(?:mua vào|bán ra|niêm yết|chênh lệch|bid|ask|sjc|pnj|doji|"
    r"usd/vnd|eur/vnd|vn-index)\s*[:\-]?\s*\d"
)

_PROMOTIONAL_RE = re.compile(
    r"(?i)\b(?:"
    r"thông cáo báo chí|bài viết tài trợ|nội dung quảng cáo|tin tài trợ|"
    r"liên hệ hotline|đăng ký ngay hôm nay|ưu đãi giảm giá|mã giảm giá|khuyến mãi đặc biệt|"
    r"sponsored content|paid partnership|advertorial|press release|"
    r"limited-time offer|use promo code|call our hotline|book now for \d+%"
    r")\b"
)


@dataclass(frozen=True, slots=True)
class SentenceSpan:
    para_idx: int
    sent_idx: int
    text: str


@dataclass(frozen=True, slots=True)
class SingleSourceEvidenceResult:
    e1_primary_source: int
    e2_concrete_facts: int
    e3_analytical_depth: int
    e4_reference_value: int
    total_score: int
    eligible_for_upgrade: bool
    proposed_tier: str
    ephemeral_blocked: bool
    promotional_detected: bool
    conflict_pending_review: bool
    evidence_codes: list[str] = field(default_factory=list)
    block_reason: str | None = None

    @property
    def breakdown(self) -> dict[str, int]:
        return {
            "e1_primary_source": self.e1_primary_source,
            "e2_concrete_facts": self.e2_concrete_facts,
            "e3_analytical_depth": self.e3_analytical_depth,
            "e4_reference_value": self.e4_reference_value,
        }


def is_v2_single_source_policy(policy_version: str) -> bool:
    """Return True when the active policy version selects the v2 single-source calibration rules."""
    return policy_version.strip().startswith(V2_POLICY_PREFIX)


def compute_policy_config_hash(settings: Settings) -> str:
    """Deterministic SHA-256 hash of the active scoring/retention policy configuration."""
    payload = {
        "policy_version": settings.news_retention_policy_version,
        "ruleset_revision": (
            V2_RULESET_REVISION
            if is_v2_single_source_policy(settings.news_retention_policy_version)
            else "v1-baseline"
        ),
        "retention_days": settings.news_retention_days,
        "important_retention_days": settings.news_important_retention_days,
        "high_value_retention_days": settings.news_high_value_retention_days,
        "v1_important_threshold": settings.news_important_score_threshold,
        "v1_high_value_threshold": settings.news_high_value_score_threshold,
        "v2_single_source_important_threshold": settings.news_single_source_important_threshold,
        "v2_single_source_high_value_threshold": settings.news_single_source_high_value_threshold,
        "archive_max_per_cluster": settings.news_archive_max_per_cluster,
        "near_dup_hamming_max": settings.ingest_near_dup_hamming_max,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def normalize_publisher_id(source_slug: str) -> str:
    """Normalize a source slug (e.g. vnexpress_sohoa) to its canonical publisher family."""
    clean = unicodedata.normalize("NFC", source_slug).strip().casefold()
    prefix = re.split(r"[_:/-]+", clean, maxsplit=1)[0]
    return PUBLISHER_CANONICAL_MAP.get(prefix, prefix)


def detect_external_repost_attribution(
    title: str, lead: str | None, content: str, own_publisher: str
) -> str | None:
    """Return canonical attributed external publisher if text is a repost without own reporting."""
    full_text = unicodedata.normalize("NFC", f"{title}\n{lead or ''}\n{content}")
    if _ORIGINAL_REPORTING_COUNTER_RE.search(full_text):
        return None
    own_norm = normalize_publisher_id(own_publisher)
    head_and_tail = f"{title}\n{lead or ''}\n{content[:360]}\n{content[-220:]}"
    for pattern in (_WIRE_DATELINE_RE, _REPOST_ATTR_RE):
        match = pattern.search(head_and_tail)
        if match:
            raw_pub = match.group("pub").strip().casefold()
            mapped = _KNOWN_EXTERNAL_WIRE_NAMES.get(raw_pub, normalize_publisher_id(raw_pub))
            if mapped and mapped != own_norm:
                return mapped
    return None


def _strip_boilerplate(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text)
    for pattern in _BOILERPLATE_STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def _canonical_number_token(num_raw: str, unit_raw: str | None, prefix_raw: str | None) -> str:
    token = num_raw.strip()
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        parts = token.split(",")
        if len(parts[-1]) == 3 and all(len(p) == 3 for p in parts[1:]):
            token = "".join(parts)
        else:
            token = token.replace(",", ".")
    elif "." in token:
        parts = token.split(".")
        if len(parts[-1]) == 3 and all(len(p) == 3 for p in parts[1:]):
            token = "".join(parts)

    try:
        val = float(token)
        canonical_num = str(int(val)) if val.is_integer() else f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        canonical_num = token

    unit_map = {
        "%": "pct",
        "phần trăm": "pct",
        "percent": "pct",
        "percentage point": "pct_pt",
        "percentage points": "pct_pt",
        "điểm phần trăm": "pct_pt",
        "tỷ": "bn",
        "billion": "bn",
        "triệu": "mn",
        "million": "mn",
        "trillion": "tn",
        "nghìn tỷ": "tn",
        "tỷ usd": "bn_usd",
        "triệu usd": "mn_usd",
        "tỷ đồng": "bn_vnd",
        "triệu đồng": "mn_vnd",
        "usd": "usd",
        "$": "usd",
        "vnd": "vnd",
        "eur": "eur",
        "gbp": "gbp",
        "bps": "bps",
        "basis points": "bps",
    }
    unit_key = ""
    if unit_raw:
        u_low = re.sub(r"\s+", " ", unit_raw.strip().casefold())
        unit_key = unit_map.get(u_low, u_low)
    elif prefix_raw and ("$" in prefix_raw or "usd" in prefix_raw.casefold()):
        unit_key = "usd"
    return f"{canonical_num}:{unit_key}" if unit_key else canonical_num


def extract_canonical_material_numbers(title: str, lead: str | None, content: str) -> set[str]:
    """Normalize quantitative tokens and dates after stripping update/page/ad boilerplate."""
    lines = [
        line
        for line in unicodedata.normalize("NFC", f"{title}\n{lead or ''}\n{content}").splitlines()
        if line.strip() and not _FOOTER_LINE_RE.match(line)
    ]
    cleaned = _strip_boilerplate("\n".join(lines))
    tokens: set[str] = set()

    for m in _DATE_YMD_RE.finditer(cleaned):
        tokens.add(f"date:{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}")
    for m in _DATE_DMY_RE.finditer(cleaned):
        tokens.add(f"date:{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}")

    no_dates = _DATE_YMD_RE.sub(" ", _DATE_DMY_RE.sub(" ", cleaned))
    for m in _NUM_WITH_UNIT_RE.finditer(no_dates):
        num = m.group("num")
        if not num:
            continue
        unit = m.group("unit")
        prefix = m.group("prefix")
        # Ignore bare 4-digit years when no unit/currency is attached to avoid date noise
        if not unit and not prefix and len(num) == 4 and num.startswith(("19", "20")):
            continue
        tokens.add(_canonical_number_token(num, unit, prefix))
    return tokens


def _segment_paragraphs_and_sentences(
    title: str, lead: str | None, content: str
) -> tuple[list[tuple[int, str]], list[SentenceSpan]]:
    raw_blocks = [
        unicodedata.normalize("NFC", b).strip()
        for b in [title, lead or "", *re.split(r"\n\s*\n+", unicodedata.normalize("NFC", content))]
        if b and b.strip()
    ]
    paragraphs: list[tuple[int, str]] = []
    sentences: list[SentenceSpan] = []
    seen_norm_sentences: set[str] = set()
    p_idx = 0
    s_idx = 0

    for block in raw_blocks:
        clean_lines = [
            line.strip()
            for line in block.splitlines()
            if line.strip() and not _FOOTER_LINE_RE.match(line)
        ]
        if not clean_lines:
            continue
        para_text = _strip_boilerplate(" ".join(clean_lines)).strip()
        if not para_text:
            continue
        p_idx += 1
        paragraphs.append((p_idx, para_text))
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZĐÀ-Ỹ0-9\"\u201c])", para_text)
        for part in parts:
            sent = part.strip()
            if len(sent) < 8:
                continue
            norm_key = re.sub(r"\s+", " ", sent.casefold())
            if norm_key in seen_norm_sentences:
                continue
            seen_norm_sentences.add(norm_key)
            s_idx += 1
            sentences.append(SentenceSpan(para_idx=p_idx, sent_idx=s_idx, text=sent))

    return paragraphs, sentences


def analyze_single_source_evidence(
    *,
    title: str,
    lead_excerpt: str | None,
    clean_content: str,
    lang: str,
    settings: Settings,
) -> SingleSourceEvidenceResult:
    """Evaluate single-source evidence signals E1..E4 on clean text with sentence citations."""
    del lang  # Rules handle bilingual VI/EN patterns uniformly over NFC text
    full_nfc = unicodedata.normalize("NFC", f"{title}\n{lead_excerpt or ''}\n{clean_content}")
    paragraphs, sentences = _segment_paragraphs_and_sentences(title, lead_excerpt, clean_content)
    evidence_codes: list[str] = []

    # --- E1: Primary source documents & direct role-attributed quotes (0 / 25 / 40) ---
    e1_anchors: dict[str, int] = {}
    has_methodology_or_interview_cond = False
    method_sent: int | None = None

    for span in sentences:
        for match in _E1_FORMAL_DOC_RE.finditer(span.text):
            key = f"doc:{re.sub(r'\\s+', '_', match.group(0).casefold())}"
            e1_anchors.setdefault(key, span.sent_idx)
        for rep_re in (_E1_NAMED_REPORT_RE, _E1_NAMED_REPORT_REV_RE):
            rep_match = rep_re.search(span.text)
            if rep_match:
                key = f"report:{re.sub(r'\\W+', '_', rep_match.group(0)[:48].casefold())}"
                e1_anchors.setdefault(key, span.sent_idx)
        q_match = _E1_ROLE_QUOTE_RE.search(span.text)
        if q_match:
            key = f"quote:{re.sub(r'\\W+', '_', q_match.group(0)[:40].casefold())}"
            e1_anchors.setdefault(key, span.sent_idx)
        if _E1_METHODOLOGY_RE.search(span.text):
            has_methodology_or_interview_cond = True
            if method_sent is None:
                method_sent = span.sent_idx

    if len(e1_anchors) >= 2 or (len(e1_anchors) >= 1 and has_methodology_or_interview_cond):
        e1 = 40
    elif len(e1_anchors) == 1:
        e1 = 25
    else:
        e1 = 0

    for idx_k, (key, s_loc) in enumerate(list(e1_anchors.items())[:3]):
        kind = key.split(":", 1)[0]
        evidence_codes.append(f"e1:{kind}#{idx_k + 1}@s{s_loc}")
    if method_sent is not None and e1 > 0:
        evidence_codes.append(f"e1:methodology@s{method_sent}")

    # --- E2: Concrete quantitative facts & subject-action milestones (0 / 10 / 20) ---
    e2_facts: dict[str, int] = {}
    price_row_hits = len(_PRICE_ROW_RE.findall(full_nfc))
    ephemeral_header = bool(_EPHEMERAL_TITLE_OR_BODY_RE.search(full_nfc))
    for span in sentences:
        if _PRICE_ROW_RE.search(span.text) and len(span.text.split()) < 16:
            continue
        words = span.text.split()
        if len(words) < 6:
            continue
        for m in _E2_QUANT_UNIT_RE.finditer(span.text):
            token = re.sub(r"\s+", " ", m.group(0).strip().casefold())
            canon = _canonical_number_token(
                re.sub(r"[^0-9.,]", "", token) or token,
                re.sub(r"[\d.,$\s]+", " ", token).strip() or None,
                "$" if "$" in token else None,
            )
            e2_facts.setdefault(f"quant:{canon}", span.sent_idx)
        m_mile = _E2_MILESTONE_RE.search(span.text)
        if m_mile:
            e2_facts.setdefault(f"milestone:s{span.sent_idx}", span.sent_idx)

    if len(e2_facts) >= 2:
        e2 = 20
    elif len(e2_facts) == 1:
        e2 = 10
    else:
        e2 = 0

    if e2 > 0:
        locs = sorted({str(s) for s in list(e2_facts.values())[:4]}, key=int)
        evidence_codes.append(f"e2:facts({len(e2_facts)})@s{','.join(locs)}")

    # --- E3: Analytical depth across distinct reasoning types & paragraphs (0 / 10 / 20) ---
    e3_hits: list[tuple[str, int]] = []
    for p_idx, p_text in paragraphs:
        if len(p_text.split()) < 18:
            continue
        for r_type, r_pattern in _E3_PATTERNS.items():
            if r_pattern.search(p_text):
                e3_hits.append((r_type, p_idx))

    distinct_types = {r_type for r_type, _ in e3_hits}
    distinct_paras = {p_idx for _, p_idx in e3_hits}
    has_two_distinct_pairs = any(t1 != t2 and p1 != p2 for t1, p1 in e3_hits for t2, p2 in e3_hits)
    if has_two_distinct_pairs and len(distinct_types) >= 2 and len(distinct_paras) >= 2:
        e3 = 20
    elif e3_hits:
        e3 = 10
    else:
        e3 = 0

    seen_e3: set[tuple[str, int]] = set()
    for r_type, p_idx in e3_hits:
        if (r_type, p_idx) not in seen_e3 and len(seen_e3) < 4:
            seen_e3.add((r_type, p_idx))
            evidence_codes.append(f"e3:{r_type}@p{p_idx}")

    # --- E4: Referenceability anchor (s_a) & scope/consequence (s_b != s_a) (0 / 10 / 20) ---
    anchor_sents = [span.sent_idx for span in sentences if _E4_ANCHOR_RE.search(span.text)]
    scope_sents = [
        span.sent_idx for span in sentences if _E4_SCOPE_CONSEQUENCE_RE.search(span.text)
    ]
    e4 = 0
    if anchor_sents:
        a_sent = anchor_sents[0]
        other_scope = next((s for s in scope_sents if s != a_sent), None)
        if other_scope is not None:
            e4 = 20
            evidence_codes.append(f"e4:anchor@s{a_sent}+scope@s{other_scope}")
        else:
            e4 = 10
            evidence_codes.append(f"e4:anchor@s{a_sent}")

    total_s = e1 + e2 + e3 + e4

    # --- Ephemeral / price-table / promotional conflict guards ---
    ephemeral_blocked = (ephemeral_header or price_row_hits >= 3) and e1 == 0 and e3 == 0
    promotional_detected = bool(_PROMOTIONAL_RE.search(full_nfc))
    has_strong_evidence = e1 >= 25 or (e2 == 20 and e3 == 20)

    if promotional_detected and has_strong_evidence:
        evidence_codes.append("conflict:promotional_vs_primary_evidence")
        return SingleSourceEvidenceResult(
            e1_primary_source=e1,
            e2_concrete_facts=e2,
            e3_analytical_depth=e3,
            e4_reference_value=e4,
            total_score=total_s,
            eligible_for_upgrade=False,
            proposed_tier="pending_review",
            ephemeral_blocked=ephemeral_blocked,
            promotional_detected=True,
            conflict_pending_review=True,
            evidence_codes=evidence_codes,
            block_reason="promotional_evidence_conflict",
        )

    if promotional_detected:
        evidence_codes.append("guard:promotional_single_source")
        return SingleSourceEvidenceResult(
            e1_primary_source=e1,
            e2_concrete_facts=e2,
            e3_analytical_depth=e3,
            e4_reference_value=e4,
            total_score=total_s,
            eligible_for_upgrade=False,
            proposed_tier="standard",
            ephemeral_blocked=ephemeral_blocked,
            promotional_detected=True,
            conflict_pending_review=False,
            evidence_codes=evidence_codes,
            block_reason="promotional_single_source",
        )

    if ephemeral_blocked:
        evidence_codes.append("guard:ephemeral_or_price_table")
        return SingleSourceEvidenceResult(
            e1_primary_source=e1,
            e2_concrete_facts=e2,
            e3_analytical_depth=e3,
            e4_reference_value=e4,
            total_score=total_s,
            eligible_for_upgrade=False,
            proposed_tier="standard",
            ephemeral_blocked=True,
            promotional_detected=False,
            conflict_pending_review=False,
            evidence_codes=evidence_codes,
            block_reason="ephemeral_or_digest_single_source",
        )

    eligible_for_upgrade = has_strong_evidence
    imp_th = settings.news_single_source_important_threshold
    high_th = settings.news_single_source_high_value_threshold

    if eligible_for_upgrade and total_s >= high_th and e1 >= 25 and e3 >= 10 and e4 >= 10:
        tier = "high_value"
    elif eligible_for_upgrade and total_s >= imp_th:
        tier = "important"
    else:
        tier = "standard"

    return SingleSourceEvidenceResult(
        e1_primary_source=e1,
        e2_concrete_facts=e2,
        e3_analytical_depth=e3,
        e4_reference_value=e4,
        total_score=total_s,
        eligible_for_upgrade=eligible_for_upgrade,
        proposed_tier=tier,
        ephemeral_blocked=False,
        promotional_detected=False,
        conflict_pending_review=False,
        evidence_codes=evidence_codes,
        block_reason=None,
    )
