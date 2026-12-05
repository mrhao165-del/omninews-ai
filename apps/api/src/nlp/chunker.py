import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime

from src.nlp.schemas import ChunkDraft

_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…;])\s+")
_INLINE_WS_RE = re.compile(r"[ \t]+")
_MIN_STANDALONE_CHUNK_TOKENS = 45


def format_context_header(
    *,
    source_name: str,
    lang: str,
    published_at: datetime,
    title: str,
) -> str:
    """Format the spec-mandated bilingual context header (§4.1 of 02_DATA_AND_NLP_SPEC.md)."""
    dt_utc = (
        published_at.astimezone(UTC) if published_at.tzinfo else published_at.replace(tzinfo=UTC)
    )
    date_str = dt_utc.strftime("%Y-%m-%d")
    clean_source = _INLINE_WS_RE.sub(" ", source_name.replace("\n", " ")).strip() or "Unknown"
    clean_title = _INLINE_WS_RE.sub(" ", title.replace("\n", " ")).strip()
    if len(clean_title) > 220:
        clean_title = clean_title[:217].rstrip() + "..."
    lang_upper = lang.strip().upper() or "VI"
    return (
        f"[NGUỒN: {clean_source} | NGÔN NGỮ: {lang_upper} | "
        f"NGÀY ĐĂNG: {date_str} | TIÊU ĐỀ: {clean_title}]"
    )


class SemanticNewsChunker:
    """Paragraph- and sentence-aware chunker with exact token budget & zero-stub guarantees."""

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        *,
        target_tokens: int = 380,
        max_tokens: int = 450,
        overlap_tokens: int = 60,
        model_max_tokens: int = 512,
    ) -> None:
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be strictly smaller than target_tokens")
        if target_tokens > max_tokens:
            raise ValueError("target_tokens must not exceed max_tokens")

        self._encode = encode_fn or self._fallback_encode
        self._decode = decode_fn or self._fallback_decode
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.model_max_tokens = model_max_tokens

    @staticmethod
    def _fallback_encode(text: str) -> list[int]:
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return list(range(len(tokens)))

    @staticmethod
    def _fallback_decode(token_ids: list[int]) -> str:
        _ = token_ids
        return ""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encode(text))

    def _split_oversized_unit(self, text: str, hard_cap: int) -> list[str]:
        """Recursively split an oversized paragraph into sentences, then exact token windows."""
        if self.count_tokens(text) <= hard_cap:
            return [text]

        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) > 1:
            packed_lines: list[str] = []
            l_buf: list[str] = []
            for ln in lines:
                if self.count_tokens(ln) > hard_cap:
                    if l_buf:
                        packed_lines.append("\n".join(l_buf))
                        l_buf = []
                    packed_lines.extend(self._split_oversized_unit(ln, hard_cap))
                else:
                    cand = "\n".join([*l_buf, ln]) if l_buf else ln
                    if self.count_tokens(cand) <= hard_cap:
                        l_buf.append(ln)
                    else:
                        if l_buf:
                            packed_lines.append("\n".join(l_buf))
                        l_buf = [ln]
            if l_buf:
                packed_lines.append("\n".join(l_buf))
            if len(packed_lines) > 1 or self.count_tokens(packed_lines[0]) <= hard_cap:
                return packed_lines

        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) > 1:
            packed_sents: list[str] = []
            buf: list[str] = []
            for sent in sentences:
                s_toks = self.count_tokens(sent)
                if s_toks > hard_cap:
                    if buf:
                        packed_sents.append(" ".join(buf))
                        buf = []
                    packed_sents.extend(self._hard_token_windows(sent, hard_cap))
                else:
                    cand = " ".join([*buf, sent]) if buf else sent
                    if self.count_tokens(cand) <= hard_cap:
                        buf.append(sent)
                    else:
                        if buf:
                            packed_sents.append(" ".join(buf))
                        buf = [sent]
            if buf:
                packed_sents.append(" ".join(buf))
            return packed_sents

        return self._hard_token_windows(text, hard_cap)

    def _hard_token_windows(self, text: str, hard_cap: int) -> list[str]:
        """Guaranteed fallback for unpunctuated walls of text exceeding hard_cap tokens."""
        ids = self._encode(text)
        if len(ids) <= hard_cap:
            return [text]

        step = max(16, hard_cap - self.overlap_tokens)
        windows: list[str] = []
        sample_decoded = self._decode(ids[: min(8, len(ids))]).strip()
        if sample_decoded:
            for start in range(0, len(ids), step):
                piece_ids = ids[start : start + hard_cap]
                decoded = self._decode(piece_ids).strip()
                if decoded:
                    windows.append(decoded)
                if start + hard_cap >= len(ids):
                    break
            return windows if windows else [text[: hard_cap * 4]]

        words = text.split()
        if len(words) > 1:
            w_cap = max(16, int(len(words) * (hard_cap / max(1, len(ids)))))
            w_step = max(8, w_cap - max(4, self.overlap_tokens // 2))
            for start in range(0, len(words), w_step):
                windows.append(" ".join(words[start : start + w_cap]))
                if start + w_cap >= len(words):
                    break
            return windows

        c_cap = max(64, int(len(text) * (hard_cap / max(1, len(ids)))))
        c_step = max(32, c_cap - 64)
        for start in range(0, len(text), c_step):
            windows.append(text[start : start + c_cap])
            if start + c_cap >= len(text):
                break
        return windows

    def _extract_overlap_tail(self, units: list[str], budget_tokens: int) -> list[str]:
        """Keep trailing sentences up to exact joined budget_tokens (including separators)."""
        if budget_tokens <= 0 or not units:
            return []

        fine_units: list[str] = []
        for u in units[-3:]:
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(u) if s.strip()]
            fine_units.extend(sents if sents else [u])

        tail: list[str] = []
        for item in reversed(fine_units):
            cand_tail = [item, *tail]
            cand_toks = self.count_tokens("\n\n".join(cand_tail))
            if cand_toks <= budget_tokens:
                tail = cand_tail
            elif not tail:
                words = item.split()
                if len(words) > 6:
                    keep_w = max(6, min(len(words) - 1, budget_tokens // 2))
                    sub = " ".join(words[-keep_w:])
                    if self.count_tokens(sub) <= budget_tokens + 10:
                        tail = [sub]
                break
            else:
                break

        return tail

    def chunk_article(
        self,
        *,
        clean_content: str,
        title: str,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> list[ChunkDraft]:
        """Split clean_content into context-enriched chunks with zero tiny stubs."""
        normalized = unicodedata.normalize("NFC", clean_content).strip()
        clean_title_nfc = unicodedata.normalize("NFC", title).strip()
        if not normalized:
            normalized = clean_title_nfc

        header = format_context_header(
            source_name=source_name,
            lang=lang,
            published_at=published_at,
            title=title,
        )
        # Account for <s>, </s> (+2) and newline/BPE merge margin (+4)
        header_tokens = self.count_tokens(header + "\n")
        available_body_max = max(
            64, min(self.max_tokens, self.model_max_tokens - header_tokens - 6)
        )
        effective_target = min(self.target_tokens, available_body_max)
        effective_overlap = min(self.overlap_tokens, max(0, effective_target // 3))

        raw_paragraphs = [p.strip() for p in _PARA_SPLIT_RE.split(normalized) if p.strip()]
        if not raw_paragraphs:
            raw_paragraphs = [normalized]

        # Drop redundant title line at Paragraph 0 (e.g. ArXiv) since header has TIÊU ĐỀ
        if len(raw_paragraphs) > 1 and clean_title_nfc:
            p0_norm = _INLINE_WS_RE.sub(" ", raw_paragraphs[0]).strip().lower().rstrip(".")
            t_norm = _INLINE_WS_RE.sub(" ", clean_title_nfc).strip().lower().rstrip(".")
            if p0_norm == t_norm:
                raw_paragraphs = raw_paragraphs[1:]

        # Pre-merge tiny leading headings/stubs (< 45 tokens) into the following paragraph
        merged_paragraphs: list[str] = []
        idx_p = 0
        while idx_p < len(raw_paragraphs):
            cur_p = raw_paragraphs[idx_p]
            if self.count_tokens(cur_p) < _MIN_STANDALONE_CHUNK_TOKENS and idx_p + 1 < len(
                raw_paragraphs
            ):
                raw_paragraphs[idx_p + 1] = f"{cur_p}\n{raw_paragraphs[idx_p + 1]}"
                idx_p += 1
                continue
            merged_paragraphs.append(cur_p)
            idx_p += 1

        atomic_units: list[str] = []
        for para in merged_paragraphs:
            atomic_units.extend(self._split_oversized_unit(para, available_body_max))

        raw_chunks: list[str] = []
        current_units: list[str] = []
        overlap_unit_count = 0

        for unit in atomic_units:
            candidate_joined = "\n\n".join([*current_units, unit]) if current_units else unit
            cand_tokens = self.count_tokens(candidate_joined)

            if current_units and cand_tokens > available_body_max:
                cur_joined = "\n\n".join(current_units)
                # Guard against flushing a tiny stub (< 45 tokens): merge & split smoothly instead
                if self.count_tokens(cur_joined) < _MIN_STANDALONE_CHUNK_TOKENS:
                    re_split = self._split_oversized_unit(candidate_joined, available_body_max)
                    raw_chunks.extend(re_split[:-1])
                    current_units = [re_split[-1]]
                    overlap_unit_count = 0
                    continue

                raw_chunks.append(cur_joined)
                overlap_tail = self._extract_overlap_tail(current_units, effective_overlap)
                with_overlap = "\n\n".join([*overlap_tail, unit]) if overlap_tail else unit
                if overlap_tail and self.count_tokens(with_overlap) <= available_body_max:
                    current_units = [*overlap_tail, unit]
                    overlap_unit_count = len(overlap_tail)
                else:
                    current_units = [unit]
                    overlap_unit_count = 0
            else:
                current_units.append(unit)

            cur_tokens_now = self.count_tokens("\n\n".join(current_units))
            if cur_tokens_now >= effective_target and len(current_units) > overlap_unit_count:
                raw_chunks.append("\n\n".join(current_units))
                overlap_tail = self._extract_overlap_tail(current_units, effective_overlap)
                current_units = list(overlap_tail)
                overlap_unit_count = len(current_units)

        if current_units and len(current_units) > overlap_unit_count:
            trailing_new_units = current_units[overlap_unit_count:]
            trailing_text = "\n\n".join(current_units)
            new_only_text = "\n\n".join(trailing_new_units)
            if raw_chunks and self.count_tokens(new_only_text) < _MIN_STANDALONE_CHUNK_TOKENS:
                merged_candidate = raw_chunks[-1] + "\n\n" + new_only_text
                if self.count_tokens(merged_candidate) <= available_body_max:
                    raw_chunks[-1] = merged_candidate
                else:
                    raw_chunks.append(trailing_text)
            else:
                raw_chunks.append(trailing_text)
        elif not raw_chunks and current_units:
            raw_chunks.append("\n\n".join(current_units))

        drafts: list[ChunkDraft] = []
        max_ctx_subtokens = self.model_max_tokens - 2  # Reserve <s> and </s>
        for idx, body_text in enumerate(raw_chunks):
            clean_body = body_text.strip()
            if not clean_body:
                continue
            contextualized = f"{header}\n{clean_body}"
            # Include +2 for <s> and </s> so token_count reflects true model sequence length
            subtoks = self.count_tokens(contextualized)
            if subtoks > max_ctx_subtokens:
                trimmed_windows = self._hard_token_windows(clean_body, available_body_max - 4)
                clean_body = trimmed_windows[0].strip()
                contextualized = f"{header}\n{clean_body}"
                subtoks = self.count_tokens(contextualized)

            drafts.append(
                ChunkDraft(
                    chunk_index=idx,
                    chunk_text=clean_body,
                    contextualized_text=contextualized,
                    token_count=max(1, subtoks + 2),
                )
            )

        return drafts
