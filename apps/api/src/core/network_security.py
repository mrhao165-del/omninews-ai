import asyncio
import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx

_BLOCKED_EXACT_HOSTS = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "broadcasthost",
        "localtest.me",
        "lvh.me",
        "vcap.me",
        "0.0.0.0",  # noqa: S104
    }
)
_BLOCKED_HOST_SUFFIXES = (
    ".local",
    ".internal",
    ".localhost",
    ".arpa",
    ".nip.io",
    ".sslip.io",
    ".xip.io",
    ".localtest.me",
    ".lvh.me",
    ".vcap.me",
)
_ALLOWED_HTML_MIMES = (
    "text/html",
    "application/xhtml+xml",
)
_SNIFFABLE_TEXT_MIMES = frozenset({"", "text/plain"})
_META_CHARSET_RE = re.compile(
    rb"<meta[^>]+charset=['\"]?\s*([a-zA-Z0-9_-]+)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SafeHtmlFetchResult:
    """Outcome of a safe redirect-checked, size-bounded, MIME-checked HTML fetch."""

    ok: bool
    final_url: str
    html_text: str | None = None
    status_code: int = 0
    content_type: str = ""
    failure_reason: str | None = None


def is_global_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if an IP is globally routable (never private/loopback/link-local)."""
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def is_safe_public_http_url(raw_url: str) -> bool:
    """Block SSRF vectors (schemes, localhost, rebinding domains, private/link-local IPs)."""
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return False

    if parsed.scheme not in ("http", "https"):
        return False
    if not parsed.hostname or parsed.username or parsed.password:
        return False

    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_EXACT_HOSTS:
        return False
    if any(host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES):
        return False

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        # Hostname rather than literal IP; require at least one dot (public FQDN)
        return "." in host

    return is_global_ip(ip_obj)


async def is_safe_resolved_public_url(raw_url: str, *, allow_nxdomain: bool = False) -> bool:
    """Validate URL syntax AND verify via async DNS that every resolved IP is globally routable."""
    if not is_safe_public_http_url(raw_url):
        return False

    parsed = urlparse(raw_url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    try:
        ip_obj = ipaddress.ip_address(host)
        return is_global_ip(ip_obj)
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return allow_nxdomain
    except OSError:
        return False

    if not infos:
        return False

    for info in infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0]).split("%", maxsplit=1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            return False
        if not is_global_ip(resolved_ip):
            return False
    return True


def _decode_html_bytes(raw_bytes: bytes, declared_encoding: str | None) -> str:
    candidates: list[str] = []
    if declared_encoding and declared_encoding.strip():
        candidates.append(declared_encoding.strip())
    meta_match = _META_CHARSET_RE.search(raw_bytes[:4096])
    if meta_match:
        candidates.append(meta_match.group(1).decode("ascii", errors="ignore").strip())
    candidates.extend(["utf-8", "windows-1258", "latin-1"])

    seen: set[str] = set()
    for enc in candidates:
        norm = enc.lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        try:
            return raw_bytes.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw_bytes.decode("utf-8", errors="replace")


async def safe_fetch_html_document(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = 2_097_152,
    max_redirects: int = 5,
    allow_nxdomain: bool = False,
    blocked_url_predicate: Callable[[str], bool] | None = None,
) -> SafeHtmlFetchResult:
    """Fetch an HTML article safely with per-hop SSRF validation, MIME checks, and byte cap."""
    current_url = url.strip()
    if blocked_url_predicate and blocked_url_predicate(current_url):
        return SafeHtmlFetchResult(
            ok=False,
            final_url=current_url,
            failure_reason="unsafe_or_media_redirect",
        )
    if not await is_safe_resolved_public_url(current_url, allow_nxdomain=allow_nxdomain):
        return SafeHtmlFetchResult(
            ok=False,
            final_url=current_url,
            failure_reason="unsafe_or_media_redirect",
        )

    retried_transient = False
    hops = 0
    while hops <= max_redirects:
        try:
            async with client.stream("GET", current_url, follow_redirects=False) as resp:
                status_code = resp.status_code

                if status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location", "").strip()
                    if not location or hops >= max_redirects:
                        return SafeHtmlFetchResult(
                            ok=False,
                            final_url=current_url,
                            status_code=status_code,
                            failure_reason="unsafe_or_media_redirect",
                        )
                    next_url = urljoin(current_url, location)
                    if blocked_url_predicate and blocked_url_predicate(next_url):
                        return SafeHtmlFetchResult(
                            ok=False,
                            final_url=next_url,
                            status_code=status_code,
                            failure_reason="unsafe_or_media_redirect",
                        )
                    if not await is_safe_resolved_public_url(
                        next_url, allow_nxdomain=allow_nxdomain
                    ):
                        return SafeHtmlFetchResult(
                            ok=False,
                            final_url=next_url,
                            status_code=status_code,
                            failure_reason="unsafe_or_media_redirect",
                        )
                    current_url = next_url
                    hops += 1
                    continue

                if status_code in (429, 503) and not retried_transient:
                    retried_transient = True
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 2.0
                    await asyncio.sleep(min(delay, 5.0))
                    continue

                if status_code >= 400:
                    return SafeHtmlFetchResult(
                        ok=False,
                        final_url=current_url,
                        status_code=status_code,
                        failure_reason="http_error",
                    )

                raw_ctype = resp.headers.get("content-type", "")
                ctype = raw_ctype.lower().split(";", 1)[0].strip()
                is_strict_html_mime = any(
                    ctype.startswith(allowed) for allowed in _ALLOWED_HTML_MIMES
                )
                if not is_strict_html_mime and ctype not in _SNIFFABLE_TEXT_MIMES:
                    return SafeHtmlFetchResult(
                        ok=False,
                        final_url=current_url,
                        status_code=status_code,
                        content_type=ctype,
                        failure_reason="invalid_content_type",
                    )

                content_len_hdr = resp.headers.get("content-length", "").strip()
                if content_len_hdr.isdigit() and int(content_len_hdr) > max_bytes:
                    return SafeHtmlFetchResult(
                        ok=False,
                        final_url=current_url,
                        status_code=status_code,
                        content_type=ctype,
                        failure_reason="response_too_large",
                    )

                buf = bytearray()
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    if len(buf) + len(chunk) > max_bytes:
                        return SafeHtmlFetchResult(
                            ok=False,
                            final_url=current_url,
                            status_code=status_code,
                            content_type=ctype,
                            failure_reason="response_too_large",
                        )
                    buf.extend(chunk)

                raw_bytes = bytes(buf)
                if not raw_bytes:
                    return SafeHtmlFetchResult(
                        ok=False,
                        final_url=current_url,
                        status_code=status_code,
                        content_type=ctype,
                        failure_reason="extraction_empty",
                    )

                # Guard against binary/non-HTML payloads when MIME is empty or text/plain
                head_prefix = raw_bytes[:512].lstrip().lower()
                has_html_sig = (
                    b"<html" in head_prefix
                    or b"<!doctype html" in head_prefix
                    or b"<article" in head_prefix
                )
                if not is_strict_html_mime and not has_html_sig:
                    return SafeHtmlFetchResult(
                        ok=False,
                        final_url=current_url,
                        status_code=status_code,
                        content_type=ctype,
                        failure_reason="invalid_content_type",
                    )

                html_text = _decode_html_bytes(raw_bytes, resp.encoding)
                return SafeHtmlFetchResult(
                    ok=True,
                    final_url=current_url,
                    html_text=html_text,
                    status_code=status_code,
                    content_type=ctype or "text/html",
                )
        except httpx.HTTPError:
            return SafeHtmlFetchResult(
                ok=False,
                final_url=current_url,
                failure_reason="http_error",
            )

    return SafeHtmlFetchResult(
        ok=False,
        final_url=current_url,
        failure_reason="unsafe_or_media_redirect",
    )
