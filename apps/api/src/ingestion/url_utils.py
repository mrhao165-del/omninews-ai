from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "yclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "spm",
        "ncid",
        "sr_share",
        "igshid",
        "ocid",
        "_ga",
        "_gl",
        "traffic_source",
        "taid",
        "cmpid",
        "ito",
        "at_medium",
        "at_campaign",
    }
)

NON_ARTICLE_PATH_MARKERS: tuple[str, ...] = (
    "/video/",
    "/videos/",
    "/podcast/",
    "/podcasts/",
    "/photo/",
    "/photos/",
    "/gallery/",
    "/slideshow/",
    "/infographics/",
    "/interactive/",
    "/live-tv",
    "/sports/",
    "/sport/",
    "/horoscope/",
    "/weather/",
    "/crossword/",
    "/quiz/",
    "/login",
    "/signin",
    "/sign-in",
    "/register",
    "/signup",
    "/subscribe",
    "/subscription",
    "/paywall",
    "/404",
    "/error",
    "/tag/",
    "/tags/",
    "/author/",
    "/authors/",
    "/category/",
    "/search",
)

NON_ARTICLE_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".mp4",
    ".mp3",
    ".wav",
    ".avi",
    ".mov",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".zip",
)

NON_ARTICLE_HOSTS: frozenset[str] = frozenset(
    {
        "video.vnexpress.net",
        "youtube.com",
        "www.youtube.com",
        "youtu.be",
        "vimeo.com",
        "open.spotify.com",
        "github.com",
        "www.github.com",
        "gist.github.com",
        "gitlab.com",
        "x.com",
        "twitter.com",
        "t.co",
        "facebook.com",
        "www.facebook.com",
        "m.facebook.com",
        "instagram.com",
        "www.instagram.com",
        "tiktok.com",
        "www.tiktok.com",
        "reddit.com",
        "www.reddit.com",
        "old.reddit.com",
    }
)


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL by enforcing https, lowercasing host, and removing tracking parameters."""
    stripped = raw_url.strip()
    parsed = urlparse(stripped)
    if not parsed.scheme or not parsed.netloc:
        return stripped

    orig_scheme = parsed.scheme.lower()
    scheme = "https" if orig_scheme in {"http", "https"} else orig_scheme
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port and not (orig_scheme in {"http", "https"} and port in {80, 443}):
        netloc = f"{host}:{port}"
    else:
        netloc = host

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_params.sort(key=lambda item: (item[0], item[1]))
    query = urlencode(filtered_params)

    return urlunparse((scheme, netloc, path, "", query, ""))


def is_non_article_media_url(url: str) -> bool:
    """Return True if the URL points to video, audio, gallery, binary, or non-article media."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()

    if host in NON_ARTICLE_HOSTS:
        return True
    if any(path.endswith(ext) for ext in NON_ARTICLE_EXTENSIONS):
        return True
    if any(marker in path for marker in NON_ARTICLE_PATH_MARKERS):
        return True
    return False


def is_blocked_redirect_target(url: str) -> bool:
    """Return True if URL points to non-article media, login/error page, or bare homepage."""
    parsed = urlparse(url.strip())
    if is_non_article_media_url(url):
        return True
    if parsed.path in {"", "/"}:
        return True
    return False


def infer_topic_from_url(url: str, default_topic: str) -> str:
    """Refine canonical topic using clear URL section markers when available."""
    path = urlparse(url.strip()).path.lower()
    if any(
        seg in path
        for seg in ("/business/", "/companies/", "/startups/", "/venture/", "/doanh-nghiep/")
    ):
        return "business"
    if any(seg in path for seg in ("/economy/", "/finance/", "/markets/")):
        return "finance_macro"
    if any(seg in path for seg in ("/ai/", "/artificial-intelligence/")):
        return "tech_ai"
    return default_topic
