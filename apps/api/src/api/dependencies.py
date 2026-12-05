import asyncio
import ipaddress
from collections.abc import Callable
from typing import Any, TypeVar, cast

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from src.agent.checkpointer import create_memory_checkpointer
from src.agent.graph import OmniNewsAgentRuntime
from src.core.config import get_settings
from src.retrieval.sql_analytics import TrendAnalyticsService

_F = TypeVar("_F", bound=Callable[..., Any])


_TRUSTED_PROXY_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _is_trusted_proxy_peer(peer: str) -> bool:
    clean_peer = peer.strip()
    if clean_peer in ("testclient", "127.0.0.1", "::1", ""):
        return True
    try:
        ip_obj = ipaddress.ip_address(clean_peer)
        return any(ip_obj in net for net in _TRUSTED_PROXY_NETWORKS)
    except ValueError:
        return False


def resolve_rate_limit_client_ip(request: Request) -> str:
    """Resolve client IP, trusting rightmost X-Forwarded-For only from private/loopback proxies."""
    peer = request.client.host if request.client is not None else ""
    if get_settings().api_trust_proxy_headers and _is_trusted_proxy_peer(peer):
        xff = request.headers.get("x-forwarded-for", "")
        if xff.strip():
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for candidate in reversed(parts):
                try:
                    ipaddress.ip_address(candidate)
                    return candidate
                except ValueError:
                    continue
        x_real = request.headers.get("x-real-ip", "").strip()
        if x_real:
            try:
                ipaddress.ip_address(x_real)
                return x_real
            except ValueError:
                pass
    return peer or get_remote_address(request)


limiter = Limiter(key_func=resolve_rate_limit_client_ip, headers_enabled=False)


def rate_limit_exempt() -> bool:
    """Dynamically exempt requests when IP rate limiting is disabled (e.g. unit test mode)."""
    return not get_settings().should_enforce_rate_limit


def typed_rate_limit(limit_provider: Callable[[], str]) -> Callable[[_F], _F]:
    """Typed wrapper around slowapi Limiter.limit compatible with mypy --strict."""
    decorator = limiter.limit(limit_provider, exempt_when=rate_limit_exempt)

    def _apply(func: _F) -> _F:
        return cast(_F, decorator(func))

    return _apply


def get_agent_runtime(request: Request) -> OmniNewsAgentRuntime:
    """Resolve app-scoped OmniNewsAgentRuntime, lazily creating fallback if lifespan skipped."""
    runtime = getattr(request.app.state, "agent_runtime", None)
    if runtime is None:
        settings = get_settings()
        runtime = OmniNewsAgentRuntime(
            settings=settings,
            checkpointer=create_memory_checkpointer(),
        )
        request.app.state.agent_runtime = runtime
        request.app.state.checkpointer_backend = "memory"
    return cast(OmniNewsAgentRuntime, runtime)


def get_trend_analytics_service(request: Request) -> TrendAnalyticsService:
    """Resolve shared TrendAnalyticsService reusing loaded EntityCanonicalizer."""
    svc = getattr(request.app.state, "trend_analytics_service", None)
    if svc is not None:
        return cast(TrendAnalyticsService, svc)
    runtime = get_agent_runtime(request)
    request.app.state.trend_analytics_service = runtime.analytics_service
    return runtime.analytics_service


def get_ingest_lock(request: Request) -> asyncio.Lock:
    """Return process-wide async lock preventing overlapping manual/cron ingestions."""
    lock = getattr(request.app.state, "ingest_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        request.app.state.ingest_lock = lock
    return cast(asyncio.Lock, lock)
