import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import structlog
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from src.agent.observability import configure_langsmith_tracing
from src.core.config import Settings, get_settings

logger = structlog.get_logger(__name__)
ProviderRole = Literal["fast", "synth"]

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", flags=re.DOTALL | re.IGNORECASE)


def configure_langsmith_env(settings: Settings) -> bool:
    """Activate LangSmith tracing environment variables strictly when an API key is set."""
    return configure_langsmith_tracing(settings)


def _is_fast_failover_error(exc: Exception) -> bool:
    """Detect 429/401/403/503/504/timeout errors for instant failover when backups exist."""
    if isinstance(exc, TimeoutError | asyncio.TimeoutError):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    if status_code in (401, 402, 403, 404, 429, 503, 504):
        return True

    err_type = type(exc).__name__.lower()
    if any(
        k in err_type for k in ("ratelimit", "resourceexhausted", "permission", "auth", "timeout")
    ):
        return True

    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "quota",
            "too many requests",
            "unauthorized",
            "invalid api key",
            "401",
            "403",
            "404",
            "503",
            "504",
            "unavailable",
            "not_found",
            "deadline_exceeded",
            "timed out",
        )
    )


def _is_transient_overload_error(exc: Exception) -> bool:
    """Distinguish momentary 503/504/timeout server overloads from 429 quota/auth locks."""
    if isinstance(exc, TimeoutError | asyncio.TimeoutError):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    if status_code == 429 or status_code in (401, 402, 403, 404):
        return False
    if status_code in (503, 504):
        return True

    err_type = type(exc).__name__.lower()
    if any(k in err_type for k in ("ratelimit", "resourceexhausted", "permission", "auth")):
        return False
    if "timeout" in err_type:
        return True

    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "quota",
            "401",
            "403",
            "404",
            "not_found",
        )
    ):
        return False
    return any(
        tok in msg for tok in ("503", "504", "unavailable", "deadline_exceeded", "timed out")
    )


def _extract_chunk_text(content: Any) -> str:
    """Normalize string or multimodal list chunk content returned by Gemini/OpenAI/Groq."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def _build_structured_runnable[TModel: BaseModel](
    model: BaseChatModel, schema: type[TModel]
) -> Any:
    if isinstance(model, ChatGoogleGenerativeAI):
        return model.with_structured_output(schema, method="json_schema")
    if isinstance(model, ChatGroq):
        low_name = str(getattr(model, "model_name", "") or "").lower()
        method: Literal["json_schema", "json_mode"] = (
            "json_schema" if "gpt-oss" in low_name else "json_mode"
        )
        return model.with_structured_output(schema, method=method)
    return model.with_structured_output(schema)


def _format_exc_reason(exc: Exception) -> str:
    detail = str(exc).strip()
    return f"{type(exc).__name__}: {detail}"[:200] if detail else type(exc).__name__


def _coerce_structured_output[TModel: BaseModel](raw: Any, schema: type[TModel]) -> TModel:
    if isinstance(raw, schema):
        return raw
    if isinstance(raw, dict):
        return schema.model_validate(raw)
    if isinstance(raw, BaseMessage):
        raw_txt = _extract_chunk_text(raw.content)
    else:
        raw_txt = str(raw or "")
    fence_match = _JSON_FENCE_RE.search(raw_txt)
    payload_str = fence_match.group(1) if fence_match else raw_txt.strip()
    return schema.model_validate_json(payload_str)


@dataclass(frozen=True)
class LLMProviderSpec:
    """Single provider endpoint in the ordered LLM fallback cascade."""

    name: str
    fast_model: BaseChatModel
    synth_model: BaseChatModel


@dataclass(frozen=True)
class LLMCallResult[TModel: BaseModel]:
    """Result envelope for structured JSON outputs from LLMRouter."""

    value: TModel
    provider_used: str
    attempts: int
    latency_ms: float
    failovers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LLMStreamResult:
    """Result envelope for token-streamed Vietnamese synthesis."""

    text: str
    provider_used: str
    ttft_ms: float
    total_ms: float
    failovers: list[str] = field(default_factory=list)


class AllLLMProvidersFailedError(RuntimeError):
    """Raised when every provider in the configured fallback cascade fails."""


class MidStreamInterruptedError(RuntimeError):
    """Raised when an active stream fails after partial chunks were emitted downstream."""

    def __init__(self, provider: str, partial_chars: int, reason: str) -> None:
        self.provider = provider
        self.partial_chars = partial_chars
        self.reason = reason
        super().__init__(
            f"Stream interrupted mid-response on {provider} after {partial_chars} chars: {reason}"
        )


class LLMRouter:
    """Zero-downtime Multi-LLM fallback router: Gemini -> Groq -> OpenRouter -> Ollama."""

    def __init__(
        self,
        settings: Settings | None = None,
        providers: list[LLMProviderSpec] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        configure_langsmith_env(self.settings)
        self._providers: list[LLMProviderSpec] = (
            list(providers) if providers is not None else self._build_default_providers()
        )
        self._cooldown_until: dict[str, float] = {}

    @property
    def provider_names(self) -> list[str]:
        """Return ordered provider identifiers currently registered."""
        return [p.name for p in self._providers]

    def _build_gemini_chat_model(
        self,
        *,
        model_name: str,
        api_key: SecretStr,
        timeout_s: float,
        temperature: float,
    ) -> BaseChatModel:
        s = self.settings
        low_name = model_name.lower()
        kwargs: dict[str, Any] = {
            "model": model_name,
            "google_api_key": api_key,
            "timeout": timeout_s,
            "max_retries": 0,
        }
        if "flash-lite" not in low_name and "gemini-3" not in low_name:
            kwargs["temperature"] = temperature
        if "gemini-2." in low_name:
            kwargs["thinking_budget"] = s.gemini_thinking_budget
        elif "gemini-3" in low_name or "gemini-4" in low_name:
            eff_level = (
                "low"
                if (s.gemini_thinking_level == "minimal" and "lite" not in low_name)
                else s.gemini_thinking_level
            )
            kwargs["thinking_level"] = eff_level
        return ChatGoogleGenerativeAI(**kwargs)

    def _build_groq_chat_model(
        self,
        *,
        model_name: str,
        api_key: SecretStr,
        timeout_s: float,
        temperature: float,
    ) -> BaseChatModel:
        low_name = model_name.lower()
        kwargs: dict[str, Any] = {
            "model_name": model_name,
            "groq_api_key": api_key,
            "request_timeout": timeout_s,
            "max_retries": 0,
            "temperature": temperature,
        }
        if "gpt-oss" in low_name:
            kwargs["reasoning_effort"] = "low"
        elif "qwen3" in low_name:
            kwargs["reasoning_effort"] = "none"
        return ChatGroq(**kwargs)

    def _build_default_providers(self) -> list[LLMProviderSpec]:
        s = self.settings
        built: list[LLMProviderSpec] = []

        if s.gemini_api_key.strip():
            gem_key = SecretStr(s.gemini_api_key.strip())
            built.append(
                LLMProviderSpec(
                    name="gemini",
                    fast_model=self._build_gemini_chat_model(
                        model_name=s.gemini_fast_model,
                        api_key=gem_key,
                        timeout_s=s.llm_json_timeout_sec,
                        temperature=0.1,
                    ),
                    synth_model=self._build_gemini_chat_model(
                        model_name=s.gemini_synth_model,
                        api_key=gem_key,
                        timeout_s=s.llm_synth_timeout_sec,
                        temperature=0.2,
                    ),
                )
            )

        raw_k2 = s.gemini_api_key_2.strip()
        if raw_k2 and raw_k2 != s.gemini_api_key.strip():
            gem_key_2 = SecretStr(raw_k2)
            built.append(
                LLMProviderSpec(
                    name="gemini_key2",
                    fast_model=self._build_gemini_chat_model(
                        model_name=s.gemini_fast_model,
                        api_key=gem_key_2,
                        timeout_s=s.llm_json_timeout_sec,
                        temperature=0.1,
                    ),
                    synth_model=self._build_gemini_chat_model(
                        model_name=s.gemini_synth_model,
                        api_key=gem_key_2,
                        timeout_s=s.llm_synth_timeout_sec,
                        temperature=0.2,
                    ),
                )
            )

        if s.groq_api_key.strip():
            groq_key = SecretStr(s.groq_api_key.strip())
            built.append(
                LLMProviderSpec(
                    name="groq",
                    fast_model=self._build_groq_chat_model(
                        model_name=s.groq_model,
                        api_key=groq_key,
                        timeout_s=s.llm_json_timeout_sec,
                        temperature=0.1,
                    ),
                    synth_model=self._build_groq_chat_model(
                        model_name=s.groq_model,
                        api_key=groq_key,
                        timeout_s=s.llm_synth_timeout_sec,
                        temperature=0.2,
                    ),
                )
            )

        if s.openrouter_api_key.strip():
            or_key = SecretStr(s.openrouter_api_key.strip())
            built.append(
                LLMProviderSpec(
                    name="openrouter",
                    fast_model=ChatOpenAI(
                        model=s.openrouter_model,
                        api_key=or_key,
                        base_url=s.openrouter_base_url,
                        request_timeout=s.llm_json_timeout_sec,
                        max_retries=0,
                        temperature=0.1,
                    ),
                    synth_model=ChatOpenAI(
                        model=s.openrouter_model,
                        api_key=or_key,
                        base_url=s.openrouter_base_url,
                        request_timeout=s.llm_synth_timeout_sec,
                        max_retries=0,
                        temperature=0.2,
                    ),
                )
            )

        if s.ollama_base_url.strip():
            built.append(
                LLMProviderSpec(
                    name="ollama",
                    fast_model=ChatOllama(
                        model=s.ollama_model,
                        base_url=s.ollama_base_url.strip(),
                        temperature=0.1,
                    ),
                    synth_model=ChatOllama(
                        model=s.ollama_model,
                        base_url=s.ollama_base_url.strip(),
                        temperature=0.2,
                    ),
                )
            )

        # Register distinct Gemini backup models (per-model & per-key quota isolation)
        # AFTER primary -> gemini_key2 -> Groq -> OpenRouter -> Ollama fallback chain.
        gemini_key_pairs: list[tuple[str, str]] = []
        raw_k1 = s.gemini_api_key.strip()
        raw_k2 = s.gemini_api_key_2.strip()
        if raw_k1:
            gemini_key_pairs.append(("gemini", raw_k1))
        if raw_k2 and raw_k2 != raw_k1:
            gemini_key_pairs.append(("gemini_key2", raw_k2))
        primary_set = {s.gemini_fast_model.strip(), s.gemini_synth_model.strip()}
        for prefix, raw_key in gemini_key_pairs:
            gem_key = SecretStr(raw_key)
            for backup_mdl in s.gemini_backup_models:
                clean_mdl = backup_mdl.strip()
                if not clean_mdl or clean_mdl in primary_set:
                    continue
                built.append(
                    LLMProviderSpec(
                        name=f"{prefix}:{clean_mdl}",
                        fast_model=self._build_gemini_chat_model(
                            model_name=clean_mdl,
                            api_key=gem_key,
                            timeout_s=s.llm_json_timeout_sec,
                            temperature=0.1,
                        ),
                        synth_model=self._build_gemini_chat_model(
                            model_name=clean_mdl,
                            api_key=gem_key,
                            timeout_s=s.llm_synth_timeout_sec,
                            temperature=0.2,
                        ),
                    )
                )

        return built

    def _ordered_candidates(self) -> list[LLMProviderSpec]:
        """Prioritize healthy providers while placing cooled-down providers last as emergency."""
        now_mono = time.monotonic()
        ready: list[LLMProviderSpec] = []
        cooling: list[LLMProviderSpec] = []
        for spec in self._providers:
            until = self._cooldown_until.get(spec.name, 0.0)
            if until > now_mono:
                cooling.append(spec)
            else:
                ready.append(spec)
        return [*ready, *cooling]

    def _mark_cooldown(self, provider_name: str, *, transient: bool = False) -> None:
        ttl = (
            self.settings.llm_transient_cooldown_sec
            if transient
            else self.settings.llm_rate_limit_cooldown_sec
        )
        self._cooldown_until[provider_name] = time.monotonic() + ttl

    async def invoke_structured[TModel: BaseModel](
        self,
        schema: type[TModel],
        messages: Sequence[BaseMessage],
        *,
        role: ProviderRole = "fast",
    ) -> LLMCallResult[TModel]:
        """Invoke structured JSON generation with instant 429 failover and bounded retry."""
        candidates = self._ordered_candidates()
        if not candidates:
            raise AllLLMProvidersFailedError(
                "No LLM providers configured (set GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, or OLLAMA_BASE_URL)."
            )

        t0 = time.perf_counter()
        timeout_sec = (
            self.settings.llm_json_timeout_sec
            if role == "fast"
            else self.settings.llm_synth_timeout_sec
        )
        attempts = 0
        failovers: list[str] = []
        errors: list[str] = []

        for p_idx, spec in enumerate(candidates):
            has_next = p_idx < (len(candidates) - 1)
            model = spec.fast_model if role == "fast" else spec.synth_model
            max_tries = 1 + self.settings.llm_max_retries

            for try_idx in range(max_tries):
                attempts += 1
                try:
                    runnable = _build_structured_runnable(model, schema)
                    raw_out = await asyncio.wait_for(
                        runnable.ainvoke(list(messages)),
                        timeout=timeout_sec,
                    )
                    if raw_out is None:
                        raise ValueError("Structured output returned None")
                    parsed = _coerce_structured_output(raw_out, schema)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return LLMCallResult(
                        value=parsed,
                        provider_used=spec.name,
                        attempts=attempts,
                        latency_ms=elapsed_ms,
                        failovers=failovers,
                    )
                except Exception as exc:
                    reason = _format_exc_reason(exc)
                    errors.append(f"{spec.name}[try={try_idx}]: {reason}")
                    fast_fail = _is_fast_failover_error(exc)
                    is_transient = _is_transient_overload_error(exc)
                    if fast_fail:
                        self._mark_cooldown(spec.name, transient=is_transient)
                        if has_next:
                            failovers.append(spec.name)
                            logger.warning(
                                "llm_fast_failover_triggered",
                                from_provider=spec.name,
                                reason=reason,
                            )
                            break
                    if try_idx < (max_tries - 1):
                        await asyncio.sleep(0.15)
                    elif has_next:
                        self._mark_cooldown(spec.name, transient=is_transient)
                        failovers.append(spec.name)
                        logger.warning(
                            "llm_provider_exhausted_failover",
                            from_provider=spec.name,
                            reason=reason,
                        )

        raise AllLLMProvidersFailedError(
            f"All LLM providers failed for {schema.__name__}: {' | '.join(errors)}"
        )

    async def astream_text(
        self,
        messages: Sequence[BaseMessage],
        *,
        role: ProviderRole = "synth",
        on_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> LLMStreamResult:
        """Stream assistant text preserving LangChain stream events and pre-TTFT failover."""
        candidates = self._ordered_candidates()
        if not candidates:
            raise AllLLMProvidersFailedError("No LLM providers configured for streaming synthesis.")

        t0 = time.perf_counter()
        timeout_sec = (
            self.settings.llm_json_timeout_sec
            if role == "fast"
            else self.settings.llm_synth_timeout_sec
        )
        failovers: list[str] = []
        errors: list[str] = []

        for p_idx, spec in enumerate(candidates):
            has_next = p_idx < (len(candidates) - 1)
            model = spec.fast_model if role == "fast" else spec.synth_model
            max_tries = 1 + self.settings.llm_max_retries

            for try_idx in range(max_tries):
                chunks: list[str] = []
                ttft_ms: float | None = None
                stream_iter = model.astream(list(messages))
                try:
                    try:
                        async with asyncio.timeout(timeout_sec):
                            async for chunk in stream_iter:
                                delta = _extract_chunk_text(getattr(chunk, "content", ""))
                                if not delta or (not chunks and not delta.strip()):
                                    continue
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                chunks.append(delta)
                                if on_delta is not None:
                                    await on_delta(delta)
                    finally:
                        await close_async_stream(stream_iter)

                    full_text = "".join(chunks).strip()
                    if not full_text:
                        raise ValueError("LLM stream finished with empty response")
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return LLMStreamResult(
                        text=full_text,
                        provider_used=spec.name,
                        ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
                        total_ms=total_ms,
                        failovers=failovers,
                    )
                except Exception as exc:
                    reason = _format_exc_reason(exc)
                    errors.append(f"{spec.name}[try={try_idx}]: {reason}")
                    is_transient = _is_transient_overload_error(exc)
                    # Never silently replay a second provider or persist truncated output once
                    # partial tokens have already reached SSE clients.
                    if chunks:
                        partial = "".join(chunks).strip()
                        if has_next and _is_fast_failover_error(exc):
                            self._mark_cooldown(spec.name, transient=is_transient)
                        logger.warning(
                            "llm_stream_mid_interrupted_aborting",
                            provider=spec.name,
                            chars=len(partial),
                            reason=reason,
                        )
                        raise MidStreamInterruptedError(
                            provider=spec.name,
                            partial_chars=len(partial),
                            reason=reason,
                        ) from exc

                    fast_fail = _is_fast_failover_error(exc)
                    if fast_fail:
                        self._mark_cooldown(spec.name, transient=is_transient)
                        if has_next:
                            failovers.append(spec.name)
                            logger.warning(
                                "llm_stream_fast_failover_triggered",
                                from_provider=spec.name,
                                reason=reason,
                            )
                            break
                    if try_idx < (max_tries - 1):
                        await asyncio.sleep(0.15)
                    elif has_next:
                        self._mark_cooldown(spec.name, transient=is_transient)
                        failovers.append(spec.name)
                        logger.warning(
                            "llm_stream_provider_exhausted_failover",
                            from_provider=spec.name,
                            reason=reason,
                        )

        raise AllLLMProvidersFailedError(
            f"All LLM providers failed during streaming: {' | '.join(errors)}"
        )


@runtime_checkable
class _AsyncClosable(Protocol):
    def aclose(self) -> Awaitable[Any]: ...


async def close_async_stream(stream_iter: object) -> None:
    """Deterministically close upstream async generators on early abort or timeout."""
    if isinstance(stream_iter, _AsyncClosable):
        with suppress(Exception):
            await asyncio.wait_for(stream_iter.aclose(), timeout=1.0)


_close_async_stream = close_async_stream


extract_message_text = _extract_chunk_text


def parse_json_fallback(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from raw model output if needed by callers."""
    match = _JSON_FENCE_RE.search(raw_text)
    cleaned = match.group(1) if match else raw_text.strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed
