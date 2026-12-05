import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from src.nlp.schemas import EntityType, ExtractedEntity, RawEntitySpan

DEFAULT_ALIASES_PATH = Path(__file__).resolve().parent / "resources" / "entity_aliases.json"
MAX_DB_ENTITY_LEN = 160

_EDGE_PUNCT_RE = re.compile(
    r"^[\s\"'“”‘’`()\[\]{}<>,.;:!?/\\|-]+|[\s\"'“”‘’`()\[\]{}<>,;:!?/\\|-]+$"
)
_POSSESSIVE_RE = re.compile(r"(?:'s|’s)$", re.IGNORECASE)
_LEADING_THE_RE = re.compile(r"^the\s+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Reject pure numbers, bare percentages, currency amounts, or bare dates masquerading as entities
_PURE_NUMBER_OR_AMOUNT_RE = re.compile(
    r"^[+-]?[$€£¥₫]?\s*\d+(?:[.,:/-]\d+)*\s*"
    r"(?:%|bps|usd|vnd|eur|jpy|cny|gbp|đồng|tỷ|triệu|nghìn|ngàn|"
    r"tỷ\s*usd|triệu\s*usd|tỷ\s*đồng|nghìn\s*tỷ|"
    r"million|billion|trillion|mn|bn|k|m|b|"
    r"năm|tháng|ngày|giờ|phút|q[1-4]|quý\s*[1-4]|"
    r"years?|months?|days?|hours?|weeks?)?$",
    re.IGNORECASE,
)

# Leading honorifics, legal roles, and journalistic prefixes stripped ONLY on person entities
_PERSON_PREFIX_RE = re.compile(
    r"^(?:ông|bà|anh|chị|bị\s+cáo|bị\s+can|nguyên\s+đơn|nạn\s+nhân|"
    r"luật\s+sư|ls\.?|tiến\s+sĩ|ts\.?|giáo\s+sư|gs\.?|tỷ\s+phú|triệu\s+phú|"
    r"doanh\s+nhân|nhà\s+sáng\s+lập|đồng\s+sáng\s+lập|chuyên\s+gia|phóng\s+viên|"
    r"tổng\s+thống|thủ\s+tướng|chủ\s+tịch|bộ\s+trưởng|thống\s+đốc|"
    r"tổng\s+giám\s+đốc|giám\s+đốc\s+điều\s+hành|"
    r"ceo|cfo|cto|coo|founder|co-founder|billionaire|lawyer|attorney|"
    r"president|prime\s+minister|chairman|chairwoman|chair|governor|senator|minister|secretary|"
    r"mr\.?|mrs\.?|ms\.?|dr\.?|prof\.?)\s+",
    re.IGNORECASE,
)

_GENERIC_STOP_ENTITIES: frozenset[str] = frozenset(
    {
        "cong_ty",
        "doanh_nghiep",
        "tap_doan",
        "ngan_hang",
        "ngan_hang_trung_uong",
        "chinh_phu",
        "nha_nuoc",
        "bo_tai_chinh",
        "co_quan",
        "to_chuc",
        "thi_truong",
        "co_phieu",
        "chung_khoan",
        "lai_suat",
        "ty_gia",
        "lam_phat",
        "nha_dau_tu",
        "nha_dau_tu_nuoc_ngoai",
        "khoi_ngoai",
        "tu_doanh",
        "chuyen_gia",
        "nguoi_dung",
        "khach_hang",
        "the_gioi",
        "quoc_te",
        "trong_nuoc",
        "chung_toi",
        "chung_ta",
        "company",
        "companies",
        "corporation",
        "firm",
        "firms",
        "bank",
        "banks",
        "central_bank",
        "interest_rate",
        "interest_rates",
        "benchmark_interest_rate",
        "benchmark_interest_rates",
        "benchmark_rates",
        "exchange_rate",
        "inflation",
        "government",
        "officials",
        "analysts",
        "investors",
        "foreign_investors",
        "researchers",
        "authors",
        "market",
        "markets",
        "revenue",
        "profit",
        "growth",
        "shares",
        "stock",
        "stocks",
        "ceo",
        "cfo",
        "cto",
        "hr",
        "pr",
        "ir",
        "qa",
        "aa",
        "bb",
        "cc",
        "president",
        "chairman",
        "usd",
        "vnd",
        "we",
        "they",
        "our",
        "it",
        "he",
        "she",
        "this",
        "that",
        "these",
        "those",
    }
)


@dataclass(frozen=True)
class AliasTarget:
    canonical_name: str
    normalized_key: str
    entity_type: EntityType


def fold_vietnamese_ascii(text: str) -> str:
    """Fold Vietnamese & Latin diacritics (including đ/Đ) into clean lowercase ASCII."""
    nfc = unicodedata.normalize("NFC", text)
    mapped = nfc.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", mapped)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def make_normalized_key(text: str) -> str:
    """Create a deterministic ASCII snake_case key capped at 160 chars for DB uniqueness."""
    folded = fold_vietnamese_ascii(text)
    slug = _SLUG_NON_ALNUM_RE.sub("_", folded).strip("_")
    return slug[:MAX_DB_ENTITY_LEN].rstrip("_")


def clean_mention_surface(raw_text: str, entity_type: EntityType) -> str:
    """Normalize whitespace, strip outer punctuation/possessives, and clean person honorifics."""
    text = unicodedata.normalize("NFC", raw_text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _EDGE_PUNCT_RE.sub("", text).strip()
    text = _POSSESSIVE_RE.sub("", text).strip()

    if entity_type in ("organization", "location", "product_tech", "financial_metric"):
        without_the = _LEADING_THE_RE.sub("", text).strip()
        if len(without_the) >= 2:
            text = without_the

    if entity_type == "person":
        for _ in range(3):
            candidate = _PERSON_PREFIX_RE.sub("", text).strip()
            if len(candidate) >= 3 and any(ch.isalpha() for ch in candidate):
                text = candidate
            else:
                break

    return text[:MAX_DB_ENTITY_LEN].strip()


def _alias_lookup_variants(cleaned_surface: str) -> list[str]:
    """Generate exact-NFC lowercase and ASCII-folded lookup keys for alias matching."""
    lowered = _WHITESPACE_RE.sub(" ", cleaned_surface.lower()).strip()
    folded_space = _WHITESPACE_RE.sub(" ", fold_vietnamese_ascii(cleaned_surface)).strip()
    slug = make_normalized_key(cleaned_surface)
    variants = [lowered, folded_space, slug]
    return list(dict.fromkeys(v for v in variants if v))


# Single-syllable Vietnamese country names that collide with common Vietnamese personal names
_AMBIGUOUS_GAZETTEER_ALIASES: frozenset[str] = frozenset(
    {"mỹ", "anh", "đức", "pháp", "nga", "nhật", "vn", "us", "uk", "wb", "un"}
)
_GAZ_WORD_RE = re.compile(r"[^\W_]+\+*", flags=re.UNICODE)


class EntityCanonicalizer:
    """Cross-lingual (VI <-> EN) named entity normalizer, noise filter, and span deduplicator."""

    def __init__(self, aliases_path: Path | None = None) -> None:
        path = aliases_path or DEFAULT_ALIASES_PATH
        self._lookup: dict[str, AliasTarget] = {}
        self._contextual_lookup: dict[tuple[EntityType, str], AliasTarget] = {}
        self._gazetteer_by_first: dict[str, list[tuple[tuple[str, ...], AliasTarget]]] = {}
        self._load_aliases(path)

    def _load_aliases(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        seen_gaz: dict[tuple[str, ...], AliasTarget] = {}
        for item in entries:
            target = AliasTarget(
                canonical_name=str(item["canonical_name"])[:MAX_DB_ENTITY_LEN],
                normalized_key=make_normalized_key(str(item["normalized_key"])),
                entity_type=item["entity_type"],
            )
            all_names = [target.canonical_name, target.normalized_key, *item.get("aliases", [])]
            for alias in all_names:
                alias_clean = _EDGE_PUNCT_RE.sub("", str(alias).strip())
                for key in _alias_lookup_variants(alias_clean):
                    self._lookup[key] = target

                # Build O(1) first-token N-gram hash index for unambiguous curated surface forms
                low_surface = _WHITESPACE_RE.sub(" ", alias_clean.lower()).strip()
                if (
                    len(low_surface) >= 3
                    and "_" not in low_surface
                    and low_surface not in _AMBIGUOUS_GAZETTEER_ALIASES
                ):
                    tok_tuple = tuple(_GAZ_WORD_RE.findall(low_surface))
                    if tok_tuple and not (len(tok_tuple) == 1 and len(tok_tuple[0]) < 3):
                        seen_gaz[tok_tuple] = target

            ctx_map = item.get("contextual_aliases", {})
            if isinstance(ctx_map, dict):
                for ctx_type, ctx_aliases in ctx_map.items():
                    for alias in ctx_aliases:
                        alias_clean = _EDGE_PUNCT_RE.sub("", str(alias).strip())
                        for key in _alias_lookup_variants(alias_clean):
                            self._contextual_lookup[(ctx_type, key)] = target

        for pat_tokens, gaz_target in seen_gaz.items():
            self._gazetteer_by_first.setdefault(pat_tokens[0], []).append((pat_tokens, gaz_target))
        for first_tok in self._gazetteer_by_first:
            self._gazetteer_by_first[first_tok].sort(key=lambda pair: len(pair[0]), reverse=True)

    def extract_gazetteer_matches(self, text: str) -> list[RawEntitySpan]:
        """O(Words) hash-indexed N-gram scan (<0.05ms) for unambiguous curated entities."""
        if not text or not self._gazetteer_by_first:
            return []
        nfc_text = unicodedata.normalize("NFC", text)
        word_matches = list(_GAZ_WORD_RE.finditer(nfc_text))
        if not word_matches:
            return []

        low_words = [m.group(0).lower() for m in word_matches]
        n_words = len(word_matches)
        spans: list[RawEntitySpan] = []
        idx = 0
        while idx < n_words:
            cands = self._gazetteer_by_first.get(low_words[idx])
            if not cands:
                idx += 1
                continue

            matched_step = 1
            for pat_tokens, target in cands:
                k = len(pat_tokens)
                if idx + k > n_words or tuple(low_words[idx : idx + k]) != pat_tokens:
                    continue
                start_ch = word_matches[idx].start()
                end_ch = word_matches[idx + k - 1].end()
                max_span_chars = sum(len(t) for t in pat_tokens) + 2 * k
                if end_ch - start_ch > max_span_chars:
                    continue
                matched_str = nfc_text[start_ch:end_ch]
                # Require short 3-char acronyms ("Fed", "SEC", "FPT", "AMD") to have uppercase
                if len(matched_str) <= 3 and matched_str.islower():
                    continue
                spans.append(
                    RawEntitySpan(
                        text=matched_str,
                        entity_type=target.entity_type,
                        confidence=0.86,
                        char_start=start_ch,
                        char_end=end_ch,
                    )
                )
                matched_step = k
                break
            idx += matched_step
        return spans

    def canonicalize_span(self, span: RawEntitySpan) -> ExtractedEntity | None:
        """Clean, validate, and canonicalize a single raw GLiNER span; return None if noise."""
        mention_raw = unicodedata.normalize("NFC", _WHITESPACE_RE.sub(" ", span.text)).strip()
        mention_raw = _EDGE_PUNCT_RE.sub("", mention_raw).strip()
        if not mention_raw:
            return None

        cleaned = clean_mention_surface(mention_raw, span.entity_type)
        if len(cleaned) < 2:
            return None
        if not any(ch.isalpha() for ch in cleaned):
            return None
        if _PURE_NUMBER_OR_AMOUNT_RE.match(cleaned):
            return None

        variants = _alias_lookup_variants(cleaned)

        # 1. Contextual type-specific aliases first (e.g. "Anh" as location -> Vương quốc Anh)
        for variant in variants:
            ctx_matched = self._contextual_lookup.get((span.entity_type, variant))
            if ctx_matched is not None:
                return ExtractedEntity(
                    mention_text=mention_raw[:MAX_DB_ENTITY_LEN],
                    canonical_name=ctx_matched.canonical_name,
                    normalized_key=ctx_matched.normalized_key,
                    entity_type=ctx_matched.entity_type,
                    confidence=round(float(span.confidence), 4),
                    is_curated=True,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )

        # Uppercase "US" -> Hoa Kỳ (lowercase "us" pronoun is rejected below)
        if cleaned == "US":
            us_target = self._lookup.get("hoa_ky")
            if us_target is not None:
                return ExtractedEntity(
                    mention_text=mention_raw[:MAX_DB_ENTITY_LEN],
                    canonical_name=us_target.canonical_name,
                    normalized_key=us_target.normalized_key,
                    entity_type=us_target.entity_type,
                    confidence=round(float(span.confidence), 4),
                    is_curated=True,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )

        # 2. Global curated aliases
        for variant in variants:
            matched = self._lookup.get(variant)
            if matched is not None:
                return ExtractedEntity(
                    mention_text=mention_raw[:MAX_DB_ENTITY_LEN],
                    canonical_name=matched.canonical_name,
                    normalized_key=matched.normalized_key,
                    entity_type=matched.entity_type,
                    confidence=round(float(span.confidence), 4),
                    is_curated=True,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )

        norm_key = make_normalized_key(cleaned)
        if len(norm_key) < 2 or norm_key in _GENERIC_STOP_ENTITIES:
            return None

        # Reject uncurated 2-char lowercase pronouns/prepositions (e.g. "we", "in", "on", "an")
        if len(cleaned) <= 2 and cleaned.islower():
            return None

        # Reject uncurated numeric or 2-letter credit-grade financial_metric fragments (e.g. "AA")
        if span.entity_type == "financial_metric" and (
            any(ch.isdigit() for ch in cleaned) or len(norm_key) <= 2
        ):
            return None

        canonical_display = cleaned
        if cleaned.islower() and len(cleaned) > 3:
            canonical_display = cleaned.title()

        return ExtractedEntity(
            mention_text=mention_raw[:MAX_DB_ENTITY_LEN],
            canonical_name=canonical_display[:MAX_DB_ENTITY_LEN],
            normalized_key=norm_key,
            entity_type=span.entity_type,
            confidence=round(float(span.confidence), 4),
            is_curated=False,
            char_start=span.char_start,
            char_end=span.char_end,
        )

    def deduplicate_and_canonicalize(self, spans: list[RawEntitySpan]) -> list[ExtractedEntity]:
        """Apply character-span NMS followed by normalized_key deduplication within an article."""
        if not spans:
            return []

        sorted_spans = sorted(
            spans,
            key=lambda s: (round(s.confidence, 4), s.char_end - s.char_start),
            reverse=True,
        )
        accepted_spans: list[RawEntitySpan] = []
        for candidate in sorted_spans:
            if candidate.char_end <= candidate.char_start:
                continue
            overlaps = any(
                candidate.char_start < kept.char_end and kept.char_start < candidate.char_end
                for kept in accepted_spans
            )
            if not overlaps:
                accepted_spans.append(candidate)

        accepted_spans.sort(key=lambda s: s.char_start)

        by_key: dict[str, ExtractedEntity] = {}
        for raw_span in accepted_spans:
            ent = self.canonicalize_span(raw_span)
            if ent is None:
                continue
            existing = by_key.get(ent.normalized_key)
            if existing is None:
                by_key[ent.normalized_key] = ent
            elif ent.confidence > existing.confidence or (
                ent.is_curated and not existing.is_curated
            ):
                best_mention = (
                    ent.mention_text
                    if len(ent.mention_text) >= len(existing.mention_text)
                    else existing.mention_text
                )
                by_key[ent.normalized_key] = ent.model_copy(
                    update={
                        "confidence": max(ent.confidence, existing.confidence),
                        "mention_text": best_mention,
                        "is_curated": ent.is_curated or existing.is_curated,
                    }
                )

        return sorted(by_key.values(), key=lambda e: (-e.confidence, e.normalized_key))

    def resolve_query_entity_key(self, raw_name: str) -> str | None:
        """Resolve a free-form VI/EN entity filter string to its canonical normalized_key."""
        mention_raw = unicodedata.normalize("NFC", _WHITESPACE_RE.sub(" ", raw_name)).strip()
        mention_raw = _EDGE_PUNCT_RE.sub("", mention_raw).strip()
        if not mention_raw:
            return None

        probe_types: tuple[EntityType, ...] = (
            "organization",
            "location",
            "person",
            "product_tech",
            "financial_metric",
        )
        for etype in probe_types:
            span = RawEntitySpan(
                text=mention_raw,
                entity_type=etype,
                confidence=1.0,
                char_start=0,
                char_end=len(mention_raw),
            )
            ent = self.canonicalize_span(span)
            if ent is not None and ent.is_curated:
                return ent.normalized_key

        for fallback_type in ("person", "organization"):
            span = RawEntitySpan(
                text=mention_raw,
                entity_type=fallback_type,
                confidence=1.0,
                char_start=0,
                char_end=len(mention_raw),
            )
            ent = self.canonicalize_span(span)
            if ent is not None:
                return ent.normalized_key

        if _PURE_NUMBER_OR_AMOUNT_RE.match(mention_raw):
            return None
        slug = make_normalized_key(mention_raw)
        if len(slug) < 2 or slug in _GENERIC_STOP_ENTITIES:
            return None
        return slug

    def resolve_filter_keys(self, raw_names: list[str]) -> list[str]:
        """Resolve and deduplicate a list of raw entity filter names preserving order."""
        resolved: list[str] = []
        seen: set[str] = set()
        for raw in raw_names:
            key = self.resolve_query_entity_key(raw)
            if key and key not in seen:
                seen.add(key)
                resolved.append(key)
        return resolved
