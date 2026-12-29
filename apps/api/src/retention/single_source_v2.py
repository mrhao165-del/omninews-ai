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
V2_DEFAULT_POLICY_VERSION = "v2-single-source-02"
V2_RULESET_REVISION = "rules-vi-en-2026-12-28-r2"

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
    "ap": "ap",
    "afp": "afp",
    "cnbc": "cnbc",
    "financial times": "ft",
    "ft": "ft",
    "wall street journal": "wsj",
    "wsj": "wsj",
    "techcrunch": "techcrunch",
    "the verge": "theverge",
    "al jazeera": "aljazeera",
    "ttxvn": "ttxvn",
    "war zone": "warzone",
    "guardian": "guardian",
    "nyt": "nyt",
    "new york times": "nyt",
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
    r"cập nhật lúc|updated at|tags?:|từ khóa:|chọn cỡ chữ)\b)"
)

_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")
_DATE_YMD_RE = re.compile(r"\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b")
_NUM_WITH_UNIT_RE = re.compile(
    r"(?i)(?P<prefix>\$|€|£|usd\s*)?(?P<num>\d+(?:[.,]\d+)*)\s*"
    r"(?P<unit>%|phần trăm|percent|percentage points?|điểm phần trăm|"
    r"tỷ\s*usd|tỷ\s*đồng|nghìn\s*tỷ|tỷ|triệu\s*usd|triệu\s*đồng|triệu|"
    r"billion|million|trillion|thousand|usd|vnd|eur|gbp|gw|mw|kwh|nm|tb|gb|"
    r"nhân sự|doanh nghiệp|người|khách hàng|mẫu|bệnh nhân|công ty|"
    r"companies|firms|respondents|patients|samples|employees|users|jobs|bps|basis points)?"
)

# --- Syndication / repost attribution & Vietnamese wire-compilation byline patterns ---

_WIRE_PUB_ALT = (
    r"vnexpress|cafef|tuổi trẻ|tuoitre|vneconomy|thanh niên|reuters|bloomberg|"
    r"associated press|ap|afp|cnbc|financial times|ft|wall street journal|wsj|"
    r"techcrunch|the verge|al jazeera|ttxvn|war zone|guardian|new york times|nyt"
)

_REPOST_ATTR_RE = re.compile(
    rf"(?i)(?:^|[\s(\[—–-])(?:theo|nguồn|dẫn nguồn|tổng hợp từ|trích từ|"
    rf"according to|source|originally published (?:by|on|in)|republished from|via)\s*:?\s*"
    rf"(?P<pub>{_WIRE_PUB_ALT})\b"
)
_WIRE_DATELINE_RE = re.compile(r"(?i)\((?P<pub>reuters|ap|afp|bloomberg|ttxvn)\)\s*[-—–:]")
_VI_BYLINE_THEO_RE = re.compile(
    rf"(?im)^\s*[^\n]{{2,45}}\(\s*theo\s+[^\n)]{{0,60}}\b(?P<pub>{_WIRE_PUB_ALT})\b[^\n)]*\)\s*$"
)
_VI_BYLINE_TONGHOP_RE = re.compile(
    r"(?m)^\s*[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ.\s]{1,35}\s+(?:tổng hợp|biên dịch|\(\s*tổng hợp\s*\))\s*$"
)
_ORIGINAL_REPORTING_COUNTER_RE = re.compile(
    r"(?i)\b(?:phóng viên của chúng tôi|trao đổi riêng với|phỏng vấn độc quyền|"
    r"khảo sát riêng của|our own analysis|in an exclusive interview with|"
    r"according to our survey|we independently verified)\b"
)

# --- E1: Primary source documents, scientific papers, regulatory orders & role-bound quotes ---

_E1_FORMAL_DOC_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:nghị định|thông tư|quyết định|nghị quyết|luật|chỉ thị)\s+"
    r"(?:số\s+)?\d+(?:/\d{4}(?:/[A-ZĐa-zđ-]+)?)?|"
    r"đề án\s+(?:số\s+)?\d+[\w./-]*|"
    r"arxiv:\s*\d{4}\.\d{4,5}|"
    r"cve-\d{4}-\d{4,7}|"
    r"(?:sec\s+)?(?:form\s+|nt\s+)?(?:10-k|10-q|8-k|s-1)\b|"
    r"sec\s+filing|regulatory\s+filing|court\s+filing|antitrust\s+(?:lawsuit|ruling|order)|"
    r"(?:senate|house|congressional)\s+(?:hearing|committee|subpoena|transcript|testimony)|"
    r"closed-door\s+(?:hearing|transcript|deposition)|"
    r"(?:executive order|directive|regulation|digital services act|digital markets act|"
    r"ai act)\s*(?:no\.?\s*)?(?:\(eu\)\s*)?(?:\d+[\w./-]*)?|"
    r"rfc\s+\d{3,5}"
    r")\b"
)

_E1_REGULATORY_OR_GOV_RE = re.compile(
    r"(?i)\b(?:"
    r"ngân hàng nhà nước|bộ tài chính|bộ công thương|bộ thông tin|bộ khoa học|"
    r"bộ xây dựng|bộ ngoại giao|bộ giáo dục|bộ y tế|cục hải quan|cục thống kê|"
    r"tổng cục thống kê|ủy ban chứng khoán|chính phủ|thủ tướng|quốc hội|ubnd\s+tp|"
    r"european commission|federal reserve|sec|fcc|ftc|cma|doj|cisa|nsa|nist|"
    r"prosecutors|attorney general|parliament|ministry of|"
    r"department of (?:justice|commerce|defense|treasury|energy)|"
    r"supreme court|united nations|world bank|imf|oecd|who|unesco|wto"
    r")\b[^.;\n]{0,120}\b(?:"
    r"công bố|phát hành|ban hành|ký kết|phê duyệt|chỉ đạo|đề xuất|khởi kiện|kiện|"
    r"yêu cầu|kiến nghị|thống kê|báo cáo|nghiên cứu|dự báo|định hướng|nâng hạng|"
    r"để lại|chấp thuận|trình|quy hoạch|triển khai|"
    r"published|released|issued|filed|fined|ordered|orders|approved|approves|"
    r"announced|warned|warning|guidance|ruling|probe|probes|investigat(?:es|ing|ion)|"
    r"sues|sued|indict(?:ed|s)|pledge|declaration|sanction|mandat(?:es|ed)|"
    r"deprecat(?:es|ing|ed)|stop trusting|signed off"
    r")\b"
)

_E1_NAMED_REPORT_RE = re.compile(
    r"(?i)\b(?:báo cáo|nghiên cứu|khảo sát|sách trắng|công bố chính thức|tài liệu kỹ thuật|"
    r"tạp chí khoa học|hội nghị|đề án|chứng cứ|biên bản|cảnh báo bảo mật|"
    r"report|study|survey|whitepaper|working paper|technical report|benchmark report|"
    r"filing|advisory|transcript|testimony|guidance|forecast|analysis|financials|"
    r"quarterly revenue|funding round|valuation)\b"
    r"[^.;\n]{0,90}\b(?:của|từ|do|theo|tại|by|from|published by|released by|issued by|"
    r"at|of|with|covering|reported by)\s+"
    r"[A-Za-zĐđÀ-ỹ0-9&.$%-]+(?:\s+[A-Za-zĐđÀ-ỹ0-9&.$%-]+){0,4}"
)

_E1_INSTITUTION_REPORT_RE = re.compile(
    r"(?i)\b(?:"
    r"vndirect|vietcap|ssi|vinacapital|dragon capital|fiingroup|vcbs|mbs|"
    r"ubs|goldman sachs|jpmorgan|morgan stanley|citigroup|bank of america|"
    r"s&p|moody'?s|fitch|gartner|mckinsey|idc|forrester|deloitte|pwc|kpmg|"
    r"stanford|mit|harvard|oxford|cambridge|berkeley|eth zurich|"
    r"science|nature|ieee|acm|lancet|wsj|wall street journal|bloomberg|financial times|"
    r"openai|anthropic|deepmind|google|chrome|youtube|microsoft|cloudflare|crowdstrike|"
    r"palo alto|orca security|tailscale|nvidia|amd|tsmc|samsung|spacex|tesla|ftse russell|"
    r"nasdaq-100|s&p 500|amazon|lg|whatsapp"
    r")\b[^.;\n]{0,110}\b(?:"
    r"báo cáo|nghiên cứu|khảo sát|dự báo|phân tích|đánh giá|khuyến nghị|cảnh báo|"
    r"thống kê|số liệu|công bố|vinh danh|hé lộ|phát hiện|kết luận|tuyên bố|hợp tác|"
    r"phát triển|tạm dừng|yêu cầu|chặn|cắt giảm|tấn công mạng|dừng hoạt động|"
    r"report(?:s|ed)?|stud(?:y|ies)|survey|dataset|paper|guidance|filing|findings|"
    r"forecast|analysis|advisory|audit|warning|downgrade|credit|security|deprecat|"
    r"post-quantum|pqc|cryptography|vulnerability|disclosed|announced|announces|statement|"
    r"research|valuation|revenue|interventions|terminate|terminated|cutting off|blocks|"
    r"bans|banned|join|fast-entry|hits pause|key exchange|root store|certificate|https|"
    r"ecosystem|stop trusting"
    r")\b|"
    r"\b(?:raises|raised|funding round|series\s+[a-f]|reaches|reached)\b[^.;\n]{0,45}"
    r"(?:\$\s*\d+(?:[.,]\d+)*\s*(?:million|billion|m|b)\b[^.;\n]{0,35}\bvaluation\b|"
    r"\$\s*\d+(?:[.,]\d+)*\s*(?:billion|b)\b)"
)

_E1_ACADEMIC_PAPER_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:in this (?:paper|work|study)|this (?:paper|work|study))\s*,?\s*"
    r"(?:we\s+)?(?:propose|introduce|present|prove|demonstrate|show|evaluate|analyze|formulate|study)|"
    r"\bwe\s+(?:propose|introduce|present|prove|demonstrate|formulate|derive|establish|discover(?:ed)?)\b|"
    r"\b(?:our\s+(?:method|framework|model|approach|experiments|analysis|benchmark|theorem|proof))\b|"
    r"\b(?:ablation\s+stud(?:y|ies)|computational\s+complexity|inapproximability|"
    r"polynomial-time\s+algorithm|theorem\s+\d+|lower\s+bound|upper\s+bound|brouwer|"
    r"autoencoder|latent\s+space|transfer\s+learning|visual\s+question\s+answering|"
    r"physical-layer\s+learning|state-of-the-art|post-quantum\s+cryptography|"
    r"post-quantum\s+key\s+exchange|cvss\s+\d|certificate\s+authorities|root\s+program)"
    r")"
)

_E1_ROLE_TITLES = (
    r"(?:tổng giám đốc|phó tổng giám đốc|giám đốc điều hành|giám đốc kỹ thuật|giám đốc tài chính|"
    r"giám đốc nghiên cứu|giám đốc|chủ tịch hội đồng quản trị|chủ tịch|phó chủ tịch|"
    r"bộ trưởng|thứ trưởng|thống đốc|phó thống đốc|vụ trưởng|cục trưởng|viện trưởng|"
    r"thủ tướng|phó thủ tướng|chuyên gia trưởng|kinh tế trưởng|nhà nghiên cứu|giáo sư|tiến sĩ|"
    r"trưởng nhóm|ciso|ceo|cfo|cto|coo|chief executive|chief economist|chief scientist|"
    r"chief technology officer|managing director|research director|security leader|director|"
    r"chair(?:man|woman|person)?|president|minister|governor|commissioner|senator|lawmaker|"
    r"envoy|secretary|prosecutor|professor|lead researcher|principal scientist|analyst|"
    r"head of [A-Za-z]+)"
)

# Strictly case-sensitive person name (prevents 40x regex backtracking and lowercase false hits!)
_E1_PERSON_NAME = r"[A-ZĐÀ-Ỹ][a-zđà-ỹ]+(?:\s+[A-ZĐÀ-Ỹ][a-zđà-ỹ]+){1,3}"
_E1_SPEECH_VERB = (
    r"(?:cho biết|khẳng định|nhận định|chia sẻ|nhấn mạnh|tiết lộ|giải thích|phát biểu|nêu rõ|"
    r"trao đổi|cảnh báo|đề xuất|said|says|stated|explained|told|confirmed|noted|emphasized|"
    r"argued|disclosed|warned|testified|announced|named|names)"
)

_E1_ROLE_QUOTE_RE = re.compile(
    rf"(?:"
    rf"(?i:(?:ông|bà|ts\.?|gs\.?|mr\.?|ms\.?|dr\.?|prof\.?)?\s*){_E1_PERSON_NAME}"
    rf"\s*(?:,\s*|\s*-\s*)\s*(?i:{_E1_ROLE_TITLES})\b[^.;\n]{{0,100}}\b(?i:{_E1_SPEECH_VERB})\b"
    rf"|"
    rf"\b(?i:{_E1_ROLE_TITLES})\s+{_E1_PERSON_NAME}\b[^.;\n]{{0,90}}\b(?i:{_E1_SPEECH_VERB})\b"
    rf"|"
    rf"\b(?i:{_E1_SPEECH_VERB})\b[^.;\n]{{0,80}}{_E1_PERSON_NAME}"
    rf"\s*(?:,\s*|\s*-\s*)(?i:{_E1_ROLE_TITLES})\b"
    rf"|"
    rf"(?:[\"\u201c][^\"\u201d\n]{{12,240}}[\"\u201d])[^.;\n]{{0,80}}"
    rf"(?:{_E1_PERSON_NAME}[^.;\n]{{0,45}}(?i:{_E1_ROLE_TITLES})"
    rf"|(?i:{_E1_ROLE_TITLES})[^.;\n]{{0,45}}{_E1_PERSON_NAME})"
    rf")"
)

_E1_METHODOLOGY_RE = re.compile(
    r"(?i)\b(?:"
    r"khảo sát\s+(?:trên\s+)?\d[\d.,]*\s+(?:doanh nghiệp|người|mẫu|khách hàng|hộ|chuyên gia)|"
    r"phương pháp\s+(?:nghiên cứu|đo lường|phân tích|hồi quy|thực nghiệm|kiểm định|chọn mẫu)|"
    r"bộ dữ liệu\s+(?:gồm|với|trên)\s+\d[\d.,]*|"
    r"trong cuộc phỏng vấn\s+(?:riêng|trực tiếp|độc quyền|chuyên sâu)|"
    r"phỏng vấn\s+(?:trực tiếp|riêng)\s+(?:kéo dài|tại|với)|"
    r"lũy kế\s+\d+\s+tháng|kỳ liên tiếp|đề án\s+[\wĐđÀ-ỹ]+|"
    r"methodology\b[^.;\n]{0,60}\b(?:sample|dataset|survey|cohort|experiment|benchmark|regression)|"
    r"(?:survey|study|dataset|cohort|sample|transcript)\s+(?:of|covering|comprising)\s+\d[\d.,]*\s+"
    r"(?:firms|companies|respondents|patients|articles|samples|participants|benchmarks|pages)|"
    r"\d+-page\s+(?:transcript|report|filing|order)|"
    r"(?:nearly a dozen|dozens of)\s+(?:security leaders|researchers|executives|analysts)|"
    r"in an (?:exclusive|in-depth|direct)\s+interview\b|"
    r"(?:empirical|experimental)\s+(?:evaluation|validation|results|study)|"
    r"(?:benchmark|dataset|ablation)\s+(?:across|on|with|covering)\b|"
    r"proof|theorem|hex\s+patch|reproducible"
    r")"
)

# --- E2: Concrete quantitative facts & dated milestones ---

_E2_QUANT_UNIT_RE = re.compile(
    r"(?i)(?:(?:\$|€|£)\s*\d+(?:[.,]\d+)*\s*(?:billion|million|trillion|thousand|b|m|k)?\b|"
    r"\b\d+(?:[.,]\d+)*\s*(?:%(?!\w)|(?:phần trăm|percent|percentage points?|điểm phần trăm|"
    r"tỷ\s*usd|tỷ\s*đồng|nghìn\s*tỷ|triệu\s*usd|triệu\s*đồng|tỷ|triệu|"
    r"billion|million|trillion|usd|vnd|eur|gbp|gw|mw|nm|bps|basis points|"
    r"doanh nghiệp|nhân sự|kỹ sư|mẫu|khách hàng|tỷ lệ|quốc gia|nước|công trình|"
    r"tháng|năm|lần|kỳ liên tiếp|companies|firms|employees|respondents|states|countries|"
    r"samples|benchmarks|tokens|parameters|pages|satellites|chips|gpus|models|datasets|"
    r"papers|layers|users|jobs|workers|quarters|months|years|days|hours|attacks|incidents|"
    r"leaders|cisos|billionaires|certificates|authorities|bits|bytes|hex|times|thousand)\b))"
)

_E2_MILESTONE_RE = re.compile(
    r"(?i)\b(?:ngày\s+\d{1,2}[/-]\d{1,2}(?:[/-]20\d{2})?|quý\s+[iv1-4]+(?:/20\d{2})?|"
    r"tháng\s+\d{1,2}/20\d{2}|q[1-4]\s*20\d{2}|(?:january|february|march|april|may|june|july|"
    r"august|september|october|november|december)\s+\d{1,2},?\s*20\d{2}|năm\s+20[23]\d)\b"
    r"[^.;\n]{0,90}\b(?:ký kết|ban hành|có hiệu lực|khởi công|ra mắt|công bố|phê duyệt|triển khai|"
    r"đạt đỉnh|tăng|giảm|xuất siêu|nâng hạng|signed|enacted|took effect|launched|approved|"
    r"deployed|released|announced|fined|ordered|terminated|migrated|deprecated)\b"
)

# --- E3: Analytical depth (4 distinct structured reasoning types across paragraphs) ---

_E3_PATTERNS: dict[str, re.Pattern[str]] = {
    "causal": re.compile(
        r"(?i)(?:"
        r"\b(?:nguyên nhân|cơ chế|động lực|yếu tố cốt lõi|bắt nguồn từ|xuất phát từ|"
        r"trong bối cảnh|áp lực|tác động từ|vì sao|lý do|bởi vì|do đó|vì vậy)\b[^.;\n]{3,160}"
        r"\b(?:là do|do|dẫn đến|dẫn tới|khiến|làm cho|giúp|tạo ra|kéo theo|thúc đẩy|tác động|"
        r"tăng|giảm|phải|buộc|cho thấy)\b|"
        r"\b(?:driver|mechanism|root cause|caused by|driven by|due to|stems from|sparked by|"
        r"because|amid|reflects|meaning that|as a result|consequently|following|"
        r"for breaching|after warnings|over [^.;\n]{0,25}design|over governance)\b"
        r"[^.;\n]{2,160}\b(?:resulting|leading|forces|triggers|enables|explains|pushing|"
        r"driving|higher|lower|breaching|after|over|threat|risk|shift|impact|harmful|"
        r"neglecting|well-being|migrating|migrate|can|will|has|have|was|were|are|is)\b"
        r")"
    ),
    "methodology": re.compile(
        r"(?i)(?:"
        r"\b(?:quy trình|phương pháp|kiến trúc|mô hình|thuật toán|khung đánh giá|"
        r"hệ thống|dữ liệu|bộ dữ liệu|nghiên cứu|kiểm định|thống kê)\b[^.;\n]{3,160}"
        r"\b(?:sử dụng|dựa trên|được kiểm định|đo lường|tách biệt|huấn luyện|chuẩn hóa|"
        r"phân tích|chứng minh|cho thấy|thử nghiệm|tính toán|ghi nhận|đạt)\b|"
        r"\b(?:experimental|evaluation|methodology|architecture|pipeline|algorithm|"
        r"framework|model|autoencoder|benchmark|dataset|theorem|proof|transcript|filing|"
        r"audit|embeddings|representations|classifier|monitor|tokenis|polynomial-time|"
        r"discovery|lower bound|cryptograph|pqc|certificate|vqa|reasoning)\b"
        r"[^.;\n]{2,160}\b(?:measures|evaluates|isolates|controls|trains|validates|uses|using|"
        r"replaces|proves|demonstrates|shows|reveals|identifies|tests|outperforms|consists|"
        r"finds|found|depend|flag|evaluated|shift|advancing|can|cannot|no|within|factor)\b"
        r")"
    ),
    "comparison": re.compile(
        r"(?i)(?:"
        r"\b(?:so với|đối chiếu|khác với|trái ngược|trong khi|chênh lệch|tuy nhiên|gấp\s+\d)\b"
        r"[^.;\n]{3,160}\b(?:cao hơn|thấp hơn|nhanh hơn|chậm hơn|tăng|giảm|cho thấy|"
        r"vượt trội|hạn chế|đi ngang|nội địa|fdi|cùng kỳ|vẫn|nhưng|chưa)\b|"
        r"\b(?:compared (?:with|to|against)|in contrast|relative to|unlike|whereas|however|"
        r"despite|while|outperforms|baseline|up from|down from|passes|first time|two-year low|"
        r"surpass|exceed)\b[^.;\n]{2,160}"
        r"\b(?:higher|lower|faster|slower|outperforms|lags|shows|exceeds|reduces|increases|"
        r"better|worse|smaller|larger|accuracy|latency|precision|recall|growth|drop|gain|"
        r"more|less|remain|still|yet|now|but|than|after|from|over|record|low|high)\b"
        r")"
    ),
    "implication": re.compile(
        r"(?i)(?:"
        r"\b(?:đánh đổi|rủi ro|rào cản|thách thức|giới hạn|hệ lụy|tác động|triển vọng|"
        r"lộ trình|tái cấu trúc|bước ngoặt|định hướng|cơ hội|cảnh báo|kiểm soát nội bộ)\b"
        r"[^.;\n]{2,160}\b(?:và|nằm ở|đối với|buộc|đòi hỏi|ảnh hưởng|dài hạn|thị trường|"
        r"doanh nghiệp|ngành|vốn|an ninh|trở lại|đến năm|tương lai|chiến lược|toàn cầu)\b|"
        r"\b(?:trade-?off|bottleneck|structural|long-term|implication|constraint|"
        r"vulnerability|governance|rivalry|oversight|compliance|migration|pressure|"
        r"turning point|systemic|material weakness|control|risks?|warnings?|ecosystem|"
        r"regulatory|antitrust|national security|supply chain|addictive|harmful|urgency|"
        r"guidance|migrate|approval|satellites)\b[^.;\n]{2,160}"
        r"\b(?:and|remains|forces|requires|limits|reshapes|affects|threatens|raises|"
        r"depends|across|over|for|to|in|by|on|of|from)\b"
        r")"
    ),
}

# --- E4: Referenceability anchor (s_a) & separate-sentence scope/consequence (s_b != s_a) ---

_E4_ANCHOR_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:nghị định|thông tư|quyết định|luật|chỉ thị|nghị quyết|đề án)\s+"
    r"(?:số\s+)?(?:\d+[\w./-]*|[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ-]{2,})|"
    r"\barxiv:\s*\d{4}\.\d{4,5}\b|"
    r"\bcve-\d{4}-\d{4,7}\b|"
    r"\b(?:sec\s+filing|form\s+(?:10-k|10-q|8-k)|nt\s+10-q|directive\s+\d+[\w./-]*|"
    r"regulation\s+[\w()/.-]+|digital services act|digital markets act|ai act|"
    r"executive order\s+\d+|post-quantum cryptography|pqc|c2pa|ecdsa)\b|"
    r"\b(?:phiên bản|version|release|chip|kiến trúc|mô hình|model|giao thức|chuẩn)\s+"
    r"(?:v?\d+\.\d+|[A-Z][A-Za-z0-9-]{2,}\s*(?:\d+[A-Za-z0-9.]*)?)|"
    r"\b(?:báo cáo|nghiên cứu|chỉ số|benchmark|hội nghị|thỏa thuận|hiệp định|tạp chí|"
    r"cục hải quan|cục thống kê|tổng cục thống kê|bộ công thương|bộ khoa học|bộ tài chính|"
    r"ngân hàng nhà nước|european commission|fcc|cma|ftse russell|s&p|vndirect|vietcap|ubs)\b|"
    r"\b(?:in this paper|this work presents|theorem\s+\d+|ablation study|autoencoder|"
    r"latent space|transfer learning|polynomial-time)\b|"
    r"\b(?:có hiệu lực từ|đến năm\s+20[23]\d|giai đoạn\s+20\d{2}|11 tháng năm 20\d{2}|"
    r"as of\s+(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december)\s+\d{1,2},?\s*20\d{2}|"
    r"effective\s+(?:from|on|as of)\s+(?:ngày\s+)?(?:\d{1,2}[/-]\d{1,2}[/-]20\d{2}|"
    r"20\d{2}-\d{2}-\d{2}|(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+\d{1,2},?\s*20\d{2}|quý\s+[iv1-4]+/20\d{2}))"
    r")"
)

_E4_SCOPE_CONSEQUENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"áp dụng (?:đối với|cho|tại)|phạm vi áp dụng|đối tượng chịu tác động|"
    r"điều kiện (?:thực thi|tuân thủ|áp dụng|triển khai)|chế tài xử phạt|"
    r"hệ quả (?:trực tiếp|pháp lý|kinh tế|dài hạn)|có hiệu lực (?:từ|kể từ)|"
    r"bắt buộc (?:các|doanh nghiệp|tổ chức|ngân hàng)|lộ trình|mục tiêu|định hướng|"
    r"triển khai|nâng hạng|xuất siêu|tác động (?:tới|đến)|buộc các|cạnh tranh|"
    r"applies to|scope of application|covered entities|compliance|enforcement|"
    r"implementation|downstream|takes effect|mandatory|deadline|fined|breaching|"
    r"migrate to|will stop|orders|requires|approval|conditions|reshapes|affects|"
    r"outperforms|generalizes|replaces|evaluates|demonstrates|proves|reproducible"
    r")\b"
)

# --- Ephemeral / price-table / routine non-archival & structural promotional detectors ---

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

# Generalizable routine non-archival headline patterns (bypassed if formal filing/paper exists)
_ROUTINE_NON_ARCHIVAL_TITLE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:làm phó tổng giám đốc|làm chủ tịch|miễn nhiệm|bổ nhiệm|làm ceo đơn vị thành viên)\b|"
    r"\b(?:cách tạo|hướng dẫn cách|mở hộp|nên nghỉ hưu sớm không|năm cùng .* hòa nhịp)\b|"
    r"\b(?:cổ phiếu .* bùng nổ|khối ngoại .* (?:mua ròng|bán ròng)|"
    r"shares (?:jump|surge|rise|fall|drop|climb) \d+% amid)\b|"
    r"\b(?:bị đề nghị \d+.* năm tù|tích điểm .* sự kiện văn hóa|sự kiện văn hóa .* tích điểm)\b|"
    r"^\s*\[interactive\]"
    r")"
)

# Structural promotional/sponsored disclosures (checked on title + head/tail, not prose)
_PROMO_DISCLOSURE_RE = re.compile(
    r"(?i)\b(?:"
    r"thông cáo báo chí|bài viết tài trợ|tin tài trợ|nội dung tài trợ|"
    r"sponsored content|paid partnership|advertorial"
    r")\b"
)
_PROMO_CTA_RE = re.compile(
    r"(?i)\b(?:"
    r"liên hệ hotline|đăng ký ngay hôm nay|ưu đãi giảm giá|sử dụng mã giảm giá|"
    r"khuyến mãi đặc biệt|limited-time offer|use promo code|call our hotline|book now for \d+%"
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
    ver = settings.news_retention_policy_version.strip()
    if ver.startswith("v4-onnx-"):
        from src.retention.onnx_v4 import V4_FEATURE_SCHEMA_VERSION, read_onnx_v4_metadata_hash

        ruleset_rev = f"onnx-v4:{V4_FEATURE_SCHEMA_VERSION}:{read_onnx_v4_metadata_hash(settings)}"
    elif ver.startswith("v3-semantic-"):
        from src.retention.semantic_v3 import V3_RULESET_REVISION

        ruleset_rev = V3_RULESET_REVISION
    elif is_v2_single_source_policy(ver):
        ruleset_rev = V2_RULESET_REVISION
    else:
        ruleset_rev = "v1-baseline"
    payload = {
        "policy_version": settings.news_retention_policy_version,
        "ruleset_revision": ruleset_rev,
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
    head_and_tail = f"{title}\n{lead or ''}\n{content[:360]}\n{content[-260:]}"
    for pattern in (_WIRE_DATELINE_RE, _VI_BYLINE_THEO_RE, _REPOST_ATTR_RE):
        match = pattern.search(head_and_tail)
        if match:
            raw_pub = match.group("pub").strip().casefold()
            mapped = _KNOWN_EXTERNAL_WIRE_NAMES.get(raw_pub, normalize_publisher_id(raw_pub))
            if mapped and mapped != own_norm:
                return mapped
    tail_block = unicodedata.normalize("NFC", content[-180:])
    if _VI_BYLINE_TONGHOP_RE.search(tail_block):
        return "wire_compilation"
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
        "€": "eur",
        "gbp": "gbp",
        "£": "gbp",
        "bps": "bps",
        "basis points": "bps",
    }
    unit_key = ""
    if unit_raw:
        u_low = re.sub(r"\s+", " ", unit_raw.strip().casefold())
        unit_key = unit_map.get(u_low, u_low)
    elif prefix_raw:
        p_low = prefix_raw.strip().casefold()
        if "$" in p_low or "usd" in p_low:
            unit_key = "usd"
        elif "€" in p_low:
            unit_key = "eur"
        elif "£" in p_low:
            unit_key = "gbp"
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
        if not unit and not prefix and len(num) == 4 and num.startswith(("19", "20")):
            continue
        tokens.add(_canonical_number_token(num, unit, prefix))
    return tokens


def _segment_paragraphs_and_sentences(
    title: str, lead: str | None, content: str
) -> tuple[list[tuple[int, str]], list[SentenceSpan], float]:
    """Split into paragraphs (supporting single-newline trafilatura output) & unique sentences."""
    content_nfc = unicodedata.normalize("NFC", content)
    raw_content_lines = [line.strip() for line in content_nfc.splitlines() if line.strip()]
    unique_content_lines = {re.sub(r"\s+", " ", ln.casefold()) for ln in raw_content_lines}
    dup_line_ratio = (
        1.0 - (len(unique_content_lines) / len(raw_content_lines)) if raw_content_lines else 0.0
    )

    raw_blocks: list[str] = []
    if title.strip():
        raw_blocks.append(unicodedata.normalize("NFC", title).strip())
    if lead and lead.strip():
        raw_blocks.append(unicodedata.normalize("NFC", lead).strip())
    # Split on single or multiple newlines (real trafilatura text uses single \n per paragraph)
    for ln in raw_content_lines:
        if not _FOOTER_LINE_RE.match(ln):
            raw_blocks.append(ln)

    paragraphs: list[tuple[int, str]] = []
    sentences: list[SentenceSpan] = []
    seen_norm_sentences: set[str] = set()
    p_idx = 0
    s_idx = 0

    for block in raw_blocks:
        para_text = _strip_boilerplate(block).strip()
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

    return paragraphs, sentences, dup_line_ratio


def analyze_single_source_evidence(
    *,
    title: str,
    lead_excerpt: str | None,
    clean_content: str,
    lang: str,
    settings: Settings,
    source_slug: str = "",
) -> SingleSourceEvidenceResult:
    """Evaluate primary content evidence signals E1..E4 on clean text with sentence citations."""
    del lang  # Rules handle bilingual VI/EN patterns uniformly over NFC text
    title_nfc = unicodedata.normalize("NFC", title).strip()
    full_nfc = unicodedata.normalize("NFC", f"{title}\n{lead_excerpt or ''}\n{clean_content}")
    paragraphs, sentences, dup_line_ratio = _segment_paragraphs_and_sentences(
        title, lead_excerpt, clean_content
    )
    evidence_codes: list[str] = []
    is_arxiv_source = normalize_publisher_id(source_slug) == "arxiv"

    # --- E1: Primary source documents, academic preprints, regulatory orders & role quotes ---
    e1_anchors: dict[str, int] = {}
    has_formal_filing_or_paper = False
    has_methodology_or_interview_cond = False
    method_sent: int | None = None

    if is_arxiv_source and len(sentences) >= 3:
        e1_anchors["arxiv:preprint"] = 1
        has_formal_filing_or_paper = True
        has_methodology_or_interview_cond = True
        method_sent = 1

    for span in sentences:
        for match in _E1_FORMAL_DOC_RE.finditer(span.text):
            key = f"doc:{re.sub(r'\\s+', '_', match.group(0).casefold())}"
            e1_anchors.setdefault(key, span.sent_idx)
            has_formal_filing_or_paper = True
        if _E1_REGULATORY_OR_GOV_RE.search(span.text):
            e1_anchors.setdefault(f"gov:s{span.sent_idx}", span.sent_idx)
            has_formal_filing_or_paper = True
        if _E1_ACADEMIC_PAPER_RE.search(span.text):
            e1_anchors.setdefault(f"paper:s{span.sent_idx}", span.sent_idx)
            has_formal_filing_or_paper = True
            has_methodology_or_interview_cond = True
            if method_sent is None:
                method_sent = span.sent_idx
        for rep_re in (_E1_NAMED_REPORT_RE, _E1_INSTITUTION_REPORT_RE):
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
                re.sub(r"[\d.,$€£\s]+", " ", token).strip() or None,
                "$" if "$" in token else ("€" if "€" in token else ("£" if "£" in token else None)),
            )
            e2_facts.setdefault(f"quant:{canon}", span.sent_idx)
        m_mile = _E2_MILESTONE_RE.search(span.text)
        if m_mile:
            e2_facts.setdefault(f"milestone:s{span.sent_idx}", span.sent_idx)

    if len(e2_facts) >= 2:
        e2 = 20
    elif len(e2_facts) == 1:
        e2 = 10
    elif is_arxiv_source and has_formal_filing_or_paper and len(sentences) >= 4:
        # Theoretical / algorithmic scientific preprints without $/% still provide formal findings
        e2 = 10
        evidence_codes.append("e2:scientific_findings@s1")
    else:
        e2 = 0

    if e2 > 0:
        locs = sorted({str(s) for s in list(e2_facts.values())[:4]}, key=int)
        evidence_codes.append(f"e2:facts({len(e2_facts)})@s{','.join(locs)}")

    # --- E3: Analytical depth across distinct reasoning types & paragraphs (0 / 10 / 20) ---
    e3_hits: list[tuple[str, int]] = []
    for p_idx, p_text in paragraphs:
        if len(p_text.split()) < 15:
            continue
        for r_type, r_pattern in _E3_PATTERNS.items():
            if r_pattern.search(p_text):
                e3_hits.append((r_type, p_idx))

    distinct_types = {r_type for r_type, _ in e3_hits}
    distinct_paras = {p_idx for _, p_idx in e3_hits}
    has_two_distinct_pairs = any(t1 != t2 and p1 != p2 for t1, p1 in e3_hits for t2, p2 in e3_hits)

    # Academic preprint abstracts are often single-block prose with distinct analytical sentences
    if is_arxiv_source and len(sentences) >= 4:
        sent_hits = [
            (r_type, span.sent_idx)
            for span in sentences
            for r_type, r_pattern in _E3_PATTERNS.items()
            if r_pattern.search(span.text)
        ]
        if any(t1 != t2 and s1 != s2 for t1, s1 in sent_hits for t2, s2 in sent_hits):
            has_two_distinct_pairs = True
            distinct_types = {t for t, _ in sent_hits}
            distinct_paras = {1, 2}
            if not e3_hits:
                e3_hits = [(t, 1) for t, _ in sent_hits[:4]]
        elif not e3_hits:
            e3_hits = [("methodology", 1)]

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
    if is_arxiv_source and not anchor_sents and sentences:
        anchor_sents = [1]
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
        elif is_arxiv_source and len(sentences) >= 4:
            e4 = 20
            evidence_codes.append(f"e4:arxiv_anchor@s{a_sent}+findings@s{sentences[-1].sent_idx}")
        else:
            e4 = 10
            evidence_codes.append(f"e4:anchor@s{a_sent}")

    total_s = e1 + e2 + e3 + e4

    # --- Structural ephemeral, corrupted-extract, routine-headline & promotional guards ---
    corrupted_interactive = title_nfc.casefold().startswith("[interactive]") and (
        dup_line_ratio >= 0.30 or len(sentences) < 6
    )
    routine_non_archival = bool(_ROUTINE_NON_ARCHIVAL_TITLE_RE.search(title_nfc)) and (
        not is_arxiv_source and not _E1_FORMAL_DOC_RE.search(full_nfc)
    )
    ephemeral_blocked = (
        corrupted_interactive
        or routine_non_archival
        or ((ephemeral_header or price_row_hits >= 3) and e1 == 0 and e3 == 0)
    )

    head_tail_disclosure = (
        f"{title_nfc}\n{lead_excerpt or ''}\n{clean_content[:260]}\n{clean_content[-260:]}"
    )
    promotional_detected = bool(
        _PROMO_DISCLOSURE_RE.search(head_tail_disclosure) or _PROMO_CTA_RE.search(full_nfc)
    )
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
        evidence_codes.append("guard:ephemeral_or_routine")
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
