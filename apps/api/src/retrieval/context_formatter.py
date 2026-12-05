import re
import unicodedata
from xml.sax.saxutils import escape, quoteattr

from src.retrieval.schemas import RetrievedSource

# Neutralize any attempt inside scraped web text to spoof or close control XML boundaries
_CONTROL_TAG_RE = re.compile(
    r"<\s*(/?)\s*("
    r"untrusted_news_context|source|system|instructions|user_query|user_question|"
    r"assistant|sql_stats_summary|citation_constraints|conversation_history|"
    r"active_query_plan|system_clock"
    r")\b([^>]*)>",
    re.IGNORECASE,
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffe\uffff]")


def _strip_control_chars(value: str) -> str:
    nfc = unicodedata.normalize("NFC", value)
    return _CTRL_CHARS_RE.sub("", nfc)


def escape_untrusted_xml_tags(text: str) -> str:
    """Neutralize spoofed control tags and escape XML metacharacters in untrusted news text."""
    cleaned = _strip_control_chars(text).strip()
    neutralized = _CONTROL_TAG_RE.sub(
        lambda m: f"[ESCAPED_TAG:{m.group(1)}{m.group(2).lower()}]",
        cleaned,
    )
    return escape(neutralized)


def format_untrusted_context_xml(sources: list[RetrievedSource]) -> str:
    """Wrap retrieved news excerpts inside strict <untrusted_news_context> XML boundaries."""
    if not sources:
        return '<untrusted_news_context count="0" />'

    blocks: list[str] = [f'<untrusted_news_context count="{len(sources)}">']
    for src in sources:
        safe_source_name = quoteattr(_strip_control_chars(src.source_name))
        safe_lang = quoteattr(_strip_control_chars(src.lang))
        safe_pub = quoteattr(_strip_control_chars(src.published_at))
        safe_sent = quoteattr(_strip_control_chars(src.sentiment_label))
        safe_url = quoteattr(_strip_control_chars(src.url))
        safe_title = quoteattr(_strip_control_chars(src.title))
        safe_excerpt = escape_untrusted_xml_tags(src.excerpt)

        blocks.append(
            f'  <source citation_id="{src.citation_id}" '
            f"lang={safe_lang} "
            f"source_name={safe_source_name} "
            f"published_at={safe_pub} "
            f"sentiment={safe_sent} "
            f"url={safe_url} "
            f"title={safe_title}>\n"
            f"{safe_excerpt}\n"
            "  </source>"
        )
    blocks.append("</untrusted_news_context>")
    return "\n".join(blocks)
