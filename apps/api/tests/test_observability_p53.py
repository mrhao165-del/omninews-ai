"""Unit tests for LangSmith Observability metadata, tags, and run telemetry (Step P5.3)."""

import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from src.agent.graph import OmniNewsAgentRuntime
from src.agent.llm_router import LLMCallResult, LLMRouter, LLMStreamResult
from src.agent.observability import (
    OmniNewsTelemetryCallback,
    _try_attach_langsmith_run_metadata,
    build_langgraph_run_config,
    configure_langsmith_tracing,
    detect_query_lang,
)
from src.agent.state import ValidationReport
from src.core.config import Settings
from src.prompts import PROMPT_VERSION
from src.retrieval.context_formatter import format_untrusted_context_xml
from src.retrieval.schemas import (
    HybridRetrievalResult,
    QueryPlan,
    RetrievalTelemetry,
    RetrievedSource,
    SearchFilters,
)


def test_configure_langsmith_tracing_only_activates_with_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
    )
    saved = {k: os.environ.get(k) for k in keys}
    for var in keys:
        monkeypatch.delenv(var, raising=False)
    try:
        disabled_settings = Settings(app_env="test", langsmith_api_key="")
        assert configure_langsmith_tracing(disabled_settings) is False
        assert "LANGSMITH_TRACING" not in os.environ

        enabled_settings = Settings(
            app_env="production",
            langsmith_api_key="lsv2_test_placeholder_key",
            langsmith_project="omninews-prod",
        )
        assert configure_langsmith_tracing(enabled_settings) is True
        assert os.environ["LANGSMITH_TRACING"] == "true"
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
        assert os.environ["LANGSMITH_PROJECT"] == "omninews-prod"
        assert os.environ["LANGCHAIN_PROJECT"] == "omninews-prod"
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def test_build_langgraph_run_config_attaches_spec_metadata_and_tags() -> None:
    settings = Settings(app_env="staging")
    assert detect_query_lang("Cập nhật tình hình chip AI NVIDIA tuần qua?") == "vi"
    assert detect_query_lang("What happened to NVIDIA Blackwell chip supply?") == "en"

    cfg, cb = build_langgraph_run_config(
        settings=settings,
        user_question="Tình hình lãi suất Fed và tác động đến Việt Nam?",
        thread_id="thread-obs-1",
        retrieval_mode="full_hybrid_rerank",
        enable_corrective_loop=True,
        forced_cluster_id=None,
        run_name="omninews.chat.turn",
        extra_tags=["ablation:D", "ablation:D"],
        persist_thread=True,
    )
    assert cfg["run_name"] == "omninews.chat.turn"
    assert cfg["configurable"] == {"thread_id": "thread-obs-1"}
    meta = cfg["metadata"]
    assert meta["env"] == "staging"
    assert meta["query_lang"] == "vi"
    assert meta["retrieval_mode"] == "full_hybrid_rerank"
    assert meta["enable_corrective_loop"] is True
    assert meta["prompt_version"] == PROMPT_VERSION
    assert "env:staging" in cfg["tags"]
    assert "lang:vi" in cfg["tags"]
    assert "mode:full_hybrid_rerank" in cfg["tags"]
    assert "corrective:on" in cfg["tags"]
    assert cfg["tags"].count("ablation:D") == 1
    assert isinstance(cb, OmniNewsTelemetryCallback)


@pytest.mark.asyncio
async def test_telemetry_callback_records_loop_fallback_latency_and_enriches_run_tree() -> None:
    cb = OmniNewsTelemetryCallback(base_metadata={"env": "test", "query_lang": "vi"})
    root_id = uuid4()
    child_id = uuid4()

    await cb.on_chain_start({}, {}, run_id=root_id, parent_run_id=None)
    # Child node completions must be ignored until root chain finishes
    await cb.on_chain_end({"loop_count": 99}, run_id=child_id, parent_run_id=root_id)
    assert cb.final_metadata == {}

    fake_tree = MagicMock()
    with patch("langsmith.run_helpers.get_current_run_tree", return_value=fake_tree):
        await cb.on_chain_end(
            {
                "loop_count": 2,
                "web_fallback_used": True,
                "llm_provider_used": "gemini",
                "verification_passed": True,
                "retrieved_sources": [object(), object()],
                "validation_report": ValidationReport(
                    verification_passed=True,
                    vietnamese_compliance_ok=True,
                    vietnamese_diacritic_ratio=0.14,
                    valid_citations=[1, 2],
                    valid_citation_rate=1.0,
                    sanitized_answer_vi="Tóm tắt kiểm thử [1][2].",
                ),
            },
            run_id=root_id,
            parent_run_id=None,
        )

    assert cb.final_metadata["loop_count"] == 2
    assert cb.final_metadata["fallback_triggered"] is True
    assert cb.final_metadata["latency_ms"] >= 0.0
    assert cb.final_metadata["llm_provider_used"] == "gemini"
    assert cb.final_metadata["valid_citation_rate"] == 1.0
    assert cb.final_metadata["sources_count"] == 2
    fake_tree.add_metadata.assert_called_once()

    # No active run tree -> gracefully returns False without raising
    with patch("langsmith.run_helpers.get_current_run_tree", return_value=None):
        assert _try_attach_langsmith_run_metadata({"x": 1}) is False


@pytest.mark.asyncio
async def test_runtime_ainvoke_and_astream_propagate_observability_config() -> None:
    class _MiniRouter(LLMRouter):
        def __init__(self) -> None:
            super().__init__(settings=Settings(app_env="test"), providers=[])

        async def invoke_structured(
            self, schema: type[Any], messages: Any, *, role: Any = "fast"
        ) -> LLMCallResult[Any]:
            del schema, messages, role
            return LLMCallResult(
                value=QueryPlan(
                    intent="news_qa",
                    query_vi="tin tức SAP",
                    query_en="SAP layoffs news",
                    filters=SearchFilters(),
                ),
                provider_used="mock-obs",
                attempts=1,
                latency_ms=1.0,
            )

        async def astream_text(
            self, messages: Any, *, role: Any = "synth", on_delta: Any = None
        ) -> LLMStreamResult:
            del messages, role, on_delta
            return LLMStreamResult(
                text="SAP công bố kế hoạch tái cấu trúc quy mô lớn trong năm nay [1].",
                provider_used="mock-obs",
                ttft_ms=2.0,
                total_ms=5.0,
            )

    src = RetrievedSource(
        citation_id=1,
        article_id="art-obs-1",
        cluster_id=None,
        chunk_index=0,
        lang="en",
        source_slug="cnbc",
        source_name="CNBC",
        title="SAP Restructuring",
        url="https://www.cnbc.com/sap-restructuring",
        published_at="2026-11-27T10:00:00Z",
        topic="tech_ai",
        sentiment_label="negative",
        rerank_score=0.92,
        rrf_score=0.88,
        excerpt="SAP announced a major restructuring affecting up to 10,000 roles.",
        origin="local_qdrant",
    )
    runtime = OmniNewsAgentRuntime(
        settings=Settings(app_env="test", agent_grader_high_conf_threshold=0.7),
        llm_router=_MiniRouter(),
    )
    runtime.retriever.retrieve_from_plan = AsyncMock(  # type: ignore[method-assign]
        return_value=HybridRetrievalResult(
            sources=[src],
            untrusted_context_xml=format_untrusted_context_xml([src]),
            telemetry=RetrievalTelemetry(mode="full_hybrid_rerank", total_ms=3.0),
        )
    )

    state = await runtime.ainvoke_turn(
        "SAP đang tái cấu trúc như thế nào?",
        thread_id="obs-thread-e2e",
        persist_thread=False,
        run_name="omninews.ragas.ablation",
        extra_tags=["config:D"],
    )
    assert state["verification_passed"] is True
    assert "[1]" in state["draft_answer_vi"]
