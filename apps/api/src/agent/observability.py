"""LangSmith tracing & structured run telemetry helpers for OmniNewsGraph (Step P5.3)."""

import os
import time
from typing import Any, Literal
from uuid import UUID

import structlog
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import RunnableConfig

from src.agent.state import ValidationReport
from src.core.config import Settings
from src.ingestion.sanitizer import detect_article_lang
from src.prompts import PROMPT_VERSION
from src.retrieval.schemas import RetrievalMode

logger = structlog.get_logger(__name__)


def configure_langsmith_tracing(settings: Settings) -> bool:
    """Activate LangSmith tracing env vars strictly when LANGSMITH_API_KEY is configured."""
    api_key = settings.langsmith_api_key.strip()
    if not api_key:
        return False

    project = settings.langsmith_project.strip() or "omninews-ai"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGCHAIN_PROJECT"] = project
    return True


def detect_query_lang(question: str) -> Literal["vi", "en"]:
    """Fast deterministic detection of query language ('vi' or 'en') for telemetry tagging."""
    return detect_article_lang(question, fallback_lang="vi")


def _try_attach_langsmith_run_metadata(extra_metadata: dict[str, Any]) -> bool:
    """Attach post-run dynamic fields to the current LangSmith RunTree if tracing is active."""
    try:
        from langsmith.run_helpers import get_current_run_tree

        run_tree = get_current_run_tree()
        if run_tree is None:
            return False
        run_tree.add_metadata(extra_metadata)
        return True
    except Exception:  # noqa: S110
        return False


class OmniNewsTelemetryCallback(AsyncCallbackHandler):
    """Capture root-level OmniNewsGraph telemetry (`loop_count`, `fallback_triggered`, latency)."""

    def __init__(self, *, base_metadata: dict[str, Any]) -> None:
        super().__init__()
        self.base_metadata: dict[str, Any] = dict(base_metadata)
        self._root_run_id: UUID | None = None
        self._started_perf: float | None = None
        self.final_metadata: dict[str, Any] = {}

    async def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, inputs, tags, metadata, kwargs
        if parent_run_id is None and self._root_run_id is None:
            self._root_run_id = run_id
            self._started_perf = time.perf_counter()

    async def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if parent_run_id is not None and run_id != self._root_run_id:
            return
        if self._root_run_id is not None and run_id != self._root_run_id:
            return

        elapsed_ms = (
            round((time.perf_counter() - self._started_perf) * 1000.0, 2)
            if self._started_perf is not None
            else 0.0
        )
        out_dict = outputs if isinstance(outputs, dict) else {}
        val_report = out_dict.get("validation_report")
        valid_citation_rate = (
            float(val_report.valid_citation_rate)
            if isinstance(val_report, ValidationReport)
            else None
        )
        sources = out_dict.get("retrieved_sources")
        sources_count = len(sources) if isinstance(sources, list) else 0

        dynamic_meta: dict[str, Any] = {
            **self.base_metadata,
            "loop_count": int(out_dict.get("loop_count", 0)),
            "fallback_triggered": bool(out_dict.get("web_fallback_used", False)),
            "latency_ms": elapsed_ms,
            "llm_provider_used": str(out_dict.get("llm_provider_used") or "none"),
            "verification_passed": bool(out_dict.get("verification_passed", False)),
            "valid_citation_rate": valid_citation_rate,
            "sources_count": sources_count,
        }
        self.final_metadata = dynamic_meta
        _try_attach_langsmith_run_metadata(dynamic_meta)
        logger.info("omninews_graph_turn_telemetry", **dynamic_meta)


def build_langgraph_run_config(
    *,
    settings: Settings,
    user_question: str,
    thread_id: str | None,
    retrieval_mode: RetrievalMode,
    enable_corrective_loop: bool,
    forced_cluster_id: str | None = None,
    run_name: str = "omninews.chat.turn",
    extra_tags: list[str] | None = None,
    persist_thread: bool = True,
) -> tuple[RunnableConfig, OmniNewsTelemetryCallback]:
    """Build LangGraph RunnableConfig carrying Spec-mandated LangSmith metadata & tags."""
    query_lang = detect_query_lang(user_question)
    base_metadata: dict[str, Any] = {
        "env": settings.app_env,
        "query_lang": query_lang,
        "retrieval_mode": retrieval_mode,
        "enable_corrective_loop": enable_corrective_loop,
        "prompt_version": PROMPT_VERSION,
        "forced_cluster_id": forced_cluster_id,
        "thread_id": thread_id,
    }
    tags = [
        f"env:{settings.app_env}",
        f"lang:{query_lang}",
        f"mode:{retrieval_mode}",
        f"prompt:{PROMPT_VERSION}",
        "corrective:on" if enable_corrective_loop else "corrective:off",
    ]
    if extra_tags:
        for tag in extra_tags:
            clean = tag.strip()
            if clean and clean not in tags:
                tags.append(clean)

    telemetry_cb = OmniNewsTelemetryCallback(base_metadata=base_metadata)
    config: RunnableConfig = {
        "run_name": run_name,
        "tags": tags,
        "metadata": base_metadata,
        "callbacks": [telemetry_cb],
    }
    if persist_thread and thread_id:
        config["configurable"] = {"thread_id": thread_id}
    return config, telemetry_cb
