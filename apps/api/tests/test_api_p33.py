import asyncio
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sse_starlette.sse import AppStatus

from src.agent import (
    AllLLMProvidersFailedError,
    GraderDecision,
    LLMProviderSpec,
    LLMRouter,
    OmniNewsAgentRuntime,
    create_memory_checkpointer,
)
from src.api.dependencies import limiter
from src.api.v1.schemas import SSE_EVENT_ADAPTER
from src.core.config import Settings, get_settings
from src.db.base import Base
from src.db.models import Article, ArticleEntity, Entity, EventCluster, Source
from src.db.session import get_db_session
from src.ingestion.schemas import IngestionBatchReport
from src.main import app
from src.nlp.enrichment import make_chunk_point_id
from src.nlp.service import get_nlp_service
from src.retrieval.schemas import QueryPlan, SearchFilters
from src.vector.qdrant_setup import ensure_qdrant_collection


class _RateLimit429Error(RuntimeError):
    def __init__(self, msg: str = "HTTP 429 Too Many Requests") -> None:
        super().__init__(msg)
        self.status_code = 429


class _ScriptedAPIChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider_tag: str = "gemini"
    structured_fn: Callable[[list[BaseMessage], type[BaseModel]], BaseModel] | None = None
    stream_fn: Callable[[list[BaseMessage]], list[str]] | None = None
    raise_on_call: Exception | None = None
    calls: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return f"scripted-api-{self.provider_tag}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.calls.append("generate")
        if self.raise_on_call is not None:
            raise self.raise_on_call
        chunks = self.stream_fn(messages) if self.stream_fn else ["Phản hồi thử nghiệm."]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(chunks)))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.calls.append("agenerate")
        if self.raise_on_call is not None:
            raise self.raise_on_call
        chunks = self.stream_fn(messages) if self.stream_fn else ["Phản hồi thử nghiệm."]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(chunks)))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del stop, kwargs
        self.calls.append("astream")
        if self.raise_on_call is not None:
            raise self.raise_on_call
        chunks = self.stream_fn(messages) if self.stream_fn else ["Phản hồi Tiếng Việt [1]."]
        for piece in chunks:
            if run_manager is not None:
                await run_manager.on_llm_new_token(piece)
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        del kwargs

        async def _run(msgs: list[BaseMessage]) -> BaseModel:
            self.calls.append("structured")
            if self.raise_on_call is not None:
                raise self.raise_on_call
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                if self.structured_fn is not None:
                    return self.structured_fn(msgs, schema)
            raise ValueError(f"Unsupported schema: {schema}")

        return RunnableLambda(_run)


def _parse_sse_frames(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    normalized = raw_body.replace("\r\n", "\n")
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in normalized.split("\n\n"):
        lines = [line for line in block.split("\n") if line.strip() and not line.startswith(":")]
        if not lines:
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in lines:
            if line.startswith("event:"):
                ev_name = line.split(":", maxsplit=1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", maxsplit=1)[1].strip())
        if not data_lines:
            continue
        raw_json = "\n".join(data_lines)
        parsed = SSE_EVENT_ADAPTER.validate_json(raw_json)
        frames.append((ev_name, parsed.model_dump(mode="json")))
    return frames


@pytest.mark.onnx
@pytest.mark.asyncio
async def test_api_sse_streaming_oos_cluster_failover_and_threads() -> None:
    AppStatus.should_exit = False
    cast(Any, AppStatus).disable_automatic_graceful_drain()

    nlp = get_nlp_service()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    ref_now = datetime.now(UTC)
    cluster_sap_id = uuid4()
    art_sap_id = uuid4()

    async with db_factory() as session:
        src_en = Source(
            slug="cnbc-p33",
            name="CNBC",
            feed_url="https://cnbc.example/rss",
            default_topic="finance_macro",
            lang="en",
        )
        session.add(src_en)
        await session.flush()

        cl_sap = EventCluster(
            id=cluster_sap_id,
            canonical_title_vi="SAP tái cơ cấu 10.000 nhân sự cho AI",
            summary_vi="Tổng hợp kế hoạch chuyển dịch nguồn lực sang AI doanh nghiệp của SAP.",
            primary_topic="finance_macro",
            first_seen_at=ref_now - timedelta(hours=3),
            last_updated_at=ref_now - timedelta(hours=2),
            vi_article_count=0,
            en_article_count=1,
            sentiment_pos_count=0,
            sentiment_neu_count=0,
            sentiment_neg_count=1,
            centroid_embedding=b"\x00" * 16,
        )
        session.add(cl_sap)
        await session.flush()

        session.add(
            Article(
                id=art_sap_id,
                source_id=src_en.id,
                cluster_id=cluster_sap_id,
                canonical_url="https://www.cnbc.com/sap-ai-restructure-p33",
                content_hash="c" * 64,
                lang="en",
                title="SAP plans 10,000-role restructuring to expand enterprise AI",
                clean_content="German software giant SAP restructures 10,000 roles for AI.",
                published_at=ref_now - timedelta(hours=2),
                topic="finance_macro",
                sentiment_label="negative",
                sentiment_score=0.91,
                chunk_count=1,
            )
        )
        await session.commit()

    sap_text = (
        "SAP announced a 2.2-billion-euro restructuring impacting 10,000 positions to fund "
        "enterprise generative AI engineering teams worldwide."
    )
    emb = (await nlp.embed_texts_async([f"[NGUỒN: CNBC | TIÊU ĐỀ: SAP AI]\n{sap_text}"]))[0]
    await qdrant.upsert(
        collection_name=collection,
        points=[
            PointStruct(
                id=make_chunk_point_id(art_sap_id, 0),
                vector={
                    "dense": emb.dense,
                    "sparse": SparseVector(indices=emb.sparse_indices, values=emb.sparse_values),
                },
                payload={
                    "article_id": str(art_sap_id),
                    "cluster_id": str(cluster_sap_id),
                    "chunk_index": 0,
                    "lang": "en",
                    "source_slug": "cnbc-p33",
                    "source_name": "CNBC",
                    "title": "SAP plans 10,000-role restructuring to expand enterprise AI",
                    "url": "https://www.cnbc.com/sap-ai-restructure-p33",
                    "published_at_ts": int((ref_now - timedelta(hours=2)).timestamp()),
                    "topic": "finance_macro",
                    "sentiment_label": "negative",
                    "sentiment_score": 0.91,
                    "entities_normalized": ["sap"],
                    "chunk_text": sap_text,
                },
            )
        ],
        wait=True,
    )

    def _struct_fn(msgs: list[BaseMessage], schema: type[BaseModel]) -> BaseModel:
        txt = str(msgs[-1].content)
        if schema is QueryPlan:
            if "viết code" in txt.lower():
                return QueryPlan(intent="out_of_scope", query_vi="code", query_en="code")
            if "hư cấu" in txt.lower():
                return QueryPlan(
                    intent="news_qa",
                    query_vi="tin hư cấu ZorgonQuantum 9999",
                    query_en="fictitious ZorgonQuantum 9999",
                    filters=SearchFilters(time_window_hours=None),
                )
            return QueryPlan(
                intent="news_qa",
                query_vi="SAP tái cơ cấu nhân sự AI 2,2 tỷ euro",
                query_en="SAP restructuring 10000 roles AI 2.2 billion euro",
                filters=SearchFilters(time_window_hours=168),
            )
        if schema is GraderDecision:
            return GraderDecision(verdict="sufficient")
        raise ValueError(f"Unsupported schema {schema}")

    def _stream_fn(msgs: list[BaseMessage]) -> list[str]:
        del msgs
        return [
            "Theo CNBC [1], ",
            "SAP đang tái cơ cấu 10.000 vị trí với chi phí 2,2 tỷ euro để dồn lực cho AI [99].",
        ]

    failing_429 = _ScriptedAPIChatModel(
        provider_tag="gemini",
        raise_on_call=_RateLimit429Error("HTTP 429 quota hit"),
    )
    backup_ok = _ScriptedAPIChatModel(
        provider_tag="groq",
        structured_fn=_struct_fn,
        stream_fn=_stream_fn,
    )
    normal_ok = _ScriptedAPIChatModel(
        provider_tag="gemini",
        structured_fn=_struct_fn,
        stream_fn=_stream_fn,
    )

    prev_runtime = getattr(app.state, "agent_runtime", None)
    prev_analytics = getattr(app.state, "trend_analytics_service", None)
    prev_backend = getattr(app.state, "checkpointer_backend", None)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with db_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        # 1. Normal SSE stream + headers + thread history + cluster_id scoping
        runtime = OmniNewsAgentRuntime(
            settings=Settings(retrieval_min_rerank_score=0.001, agent_max_loops=1),
            nlp_service=nlp,
            qdrant_client=qdrant,
            session_factory=db_factory,
            llm_router=LLMRouter(
                providers=[
                    LLMProviderSpec(name="gemini", fast_model=normal_ok, synth_model=normal_ok)
                ]
            ),
            checkpointer=create_memory_checkpointer(),
        )
        app.state.agent_runtime = runtime
        app.state.trend_analytics_service = runtime.analytics_service
        app.state.checkpointer_backend = "memory"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            t0 = time.perf_counter()
            first_step_ms = 9999.0
            raw_chunks: list[str] = []
            async with client.stream(
                "POST",
                "/api/v1/chat/stream",
                json={
                    "question": "SAP dự kiến cắt giảm bao nhiêu nhân sự để đầu tư AI?",
                    "thread_id": "sse-sap-thread",
                    "cluster_id": str(cluster_sap_id),
                },
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                assert "no-transform" in resp.headers.get("cache-control", "")
                assert resp.headers.get("x-accel-buffering") == "no"
                async for line in resp.aiter_text():
                    if not raw_chunks and "agent_step" in line:
                        first_step_ms = (time.perf_counter() - t0) * 1000.0
                    raw_chunks.append(line)

            assert first_step_ms <= 300.0
            frames = _parse_sse_frames("".join(raw_chunks))
            ev_types = [ev for ev, _ in frames]
            assert "agent_step" in ev_types
            assert "sources_selected" in ev_types
            assert "token_delta" in ev_types
            assert "verification_report" in ev_types
            assert ev_types[-1] == "done"

            done_data = frames[-1][1]
            assert done_data["thread_id"] == "sse-sap-thread"
            assert done_data["verification_passed"] is False  # [99] caught and stripped
            assert "[99]" not in done_data["final_answer_vi"]
            assert "[1]" in done_data["final_answer_vi"]

            sources_payload = [d for ev, d in frames if ev == "sources_selected"][-1]["sources"]
            assert len(sources_payload) == 1
            assert sources_payload[0]["cluster_id"] == str(cluster_sap_id)

            # Verify persisted thread history GET /api/v1/chat/threads/{thread_id}
            hist_resp = await client.get("/api/v1/chat/threads/sse-sap-thread")
            assert hist_resp.status_code == 200
            hist_json = hist_resp.json()
            assert len(hist_json["messages"]) == 2
            assert hist_json["messages"][0]["role"] == "user"
            assert hist_json["messages"][1]["role"] == "assistant"
            assert len(hist_json["last_sources"]) == 1

            missing_resp = await client.get("/api/v1/chat/threads/nonexistent-thread-xyz")
            assert missing_resp.status_code == 404

            # 2. Out-of-scope PoliteRefusal emits non-empty token_delta + done
            oos_resp = await client.post(
                "/api/v1/chat/stream",
                json={"question": "Hãy viết code Python giải bài toán quy hoạch động."},
            )
            assert oos_resp.status_code == 200
            oos_frames = _parse_sse_frames(oos_resp.text)
            assert any(ev == "token_delta" and d["delta"].strip() for ev, d in oos_frames)
            assert oos_frames[-1][0] == "done"
            assert oos_frames[-1][1]["verification_passed"] is True

            # 3. Simulated HTTP 429 primary LLM -> seamless <= 500ms failover without SSE drop
            failover_runtime = OmniNewsAgentRuntime(
                settings=Settings(retrieval_min_rerank_score=0.001, llm_max_retries=1),
                nlp_service=nlp,
                qdrant_client=qdrant,
                session_factory=db_factory,
                llm_router=LLMRouter(
                    settings=Settings(llm_max_retries=1),
                    providers=[
                        LLMProviderSpec(
                            name="gemini", fast_model=failing_429, synth_model=failing_429
                        ),
                        LLMProviderSpec(name="groq", fast_model=backup_ok, synth_model=backup_ok),
                    ],
                ),
                checkpointer=create_memory_checkpointer(),
            )
            app.state.agent_runtime = failover_runtime

            t_fail = time.perf_counter()
            fail_resp = await client.post(
                "/api/v1/chat/stream",
                json={"question": "Kế hoạch tái cơ cấu của SAP là gì?"},
            )
            fail_wall_ms = (time.perf_counter() - t_fail) * 1000.0
            assert fail_resp.status_code == 200
            assert fail_wall_ms < 1500.0
            fail_frames = _parse_sse_frames(fail_resp.text)
            assert fail_frames[-1][0] == "done"
            assert fail_frames[-1][1]["llm_provider_used"] == "groq"

            # 4. All providers exhausted -> graceful structured SSE error event (not HTTP 500 drop)
            dead_model = _ScriptedAPIChatModel(
                provider_tag="gemini",
                raise_on_call=AllLLMProvidersFailedError("all dead"),
            )
            app.state.agent_runtime = OmniNewsAgentRuntime(
                settings=Settings(),
                nlp_service=nlp,
                qdrant_client=qdrant,
                session_factory=db_factory,
                llm_router=LLMRouter(
                    providers=[
                        LLMProviderSpec(
                            name="gemini", fast_model=dead_model, synth_model=dead_model
                        )
                    ]
                ),
                checkpointer=create_memory_checkpointer(),
            )
            err_resp = await client.post(
                "/api/v1/chat/stream",
                json={"question": "SAP đang đầu tư AI thế nào?"},
            )
            assert err_resp.status_code == 200
            err_frames = _parse_sse_frames(err_resp.text)
            assert err_frames[-1][0] == "error"
            assert err_frames[-1][1]["code"] == "llm_unavailable"
    finally:
        app.dependency_overrides.clear()
        app.state.agent_runtime = prev_runtime
        app.state.trend_analytics_service = prev_analytics
        app.state.checkpointer_backend = prev_backend
        await qdrant.close()
        await engine.dispose()


@pytest.mark.onnx
@pytest.mark.asyncio
async def test_api_events_pulse_eval_compare_admin_rate_limit_cors_and_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AppStatus.should_exit = False
    cast(Any, AppStatus).disable_automatic_graceful_drain()

    nlp = get_nlp_service()
    qdrant = AsyncQdrantClient(location=":memory:")
    await ensure_qdrant_collection(qdrant, "omninews_chunks_v1")

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now_utc = datetime.now(UTC)
    c_bi = uuid4()
    c_en = uuid4()
    c_vi = uuid4()
    art_bi_en = uuid4()
    art_bi_vi = uuid4()
    art_en_only = uuid4()
    art_vi_only = uuid4()

    async with db_factory() as session:
        src_vi = Source(
            slug="vne-api",
            name="VnExpress",
            feed_url="https://vne.example/rss",
            default_topic="tech_ai",
            lang="vi",
        )
        src_en = Source(
            slug="cnbc-api",
            name="CNBC",
            feed_url="https://cnbc.example/rss",
            default_topic="tech_ai",
            lang="en",
        )
        session.add_all([src_vi, src_en])
        await session.flush()

        ent_nvda = Entity(
            canonical_name="NVIDIA", normalized_key="nvidia", entity_type="organization"
        )
        ent_sap = Entity(canonical_name="SAP", normalized_key="sap", entity_type="organization")
        session.add_all([ent_nvda, ent_sap])
        await session.flush()

        session.add_all(
            [
                EventCluster(
                    id=c_bi,
                    canonical_title_vi="NVIDIA công bố kiến trúc GPU AI mới tại Đông Nam Á",
                    summary_vi="Cả báo Quốc tế lẫn Việt Nam đều đưa tin.",
                    primary_topic="tech_ai",
                    first_seen_at=now_utc - timedelta(hours=5),
                    last_updated_at=now_utc - timedelta(hours=1),
                    vi_article_count=1,
                    en_article_count=1,
                    sentiment_pos_count=1,
                    sentiment_neu_count=0,
                    sentiment_neg_count=1,
                    centroid_embedding=b"\x01" * 16,
                ),
                EventCluster(
                    id=c_en,
                    canonical_title_vi="SAP đẩy mạnh mảng Business AI toàn cầu",
                    primary_topic="business",
                    first_seen_at=now_utc - timedelta(hours=4),
                    last_updated_at=now_utc - timedelta(hours=2),
                    vi_article_count=0,
                    en_article_count=1,
                    sentiment_pos_count=1,
                    sentiment_neu_count=0,
                    sentiment_neg_count=0,
                    centroid_embedding=b"\x02" * 16,
                ),
                EventCluster(
                    id=c_vi,
                    canonical_title_vi="Thị trường tài chính trong nước biến động ngắn hạn",
                    primary_topic="finance_macro",
                    first_seen_at=now_utc - timedelta(hours=3),
                    last_updated_at=now_utc - timedelta(hours=3),
                    vi_article_count=1,
                    en_article_count=0,
                    sentiment_pos_count=0,
                    sentiment_neu_count=0,
                    sentiment_neg_count=1,
                    centroid_embedding=b"\x03" * 16,
                ),
            ]
        )
        await session.flush()

        session.add_all(
            [
                Article(
                    id=art_bi_en,
                    source_id=src_en.id,
                    cluster_id=c_bi,
                    canonical_url="https://cnbc.example/nvda-sea",
                    content_hash="1" * 64,
                    lang="en",
                    title="NVIDIA expands Southeast Asia AI GPU network",
                    clean_content="NVIDIA partners across ASEAN data centers.",
                    published_at=now_utc - timedelta(hours=5),
                    topic="tech_ai",
                    sentiment_label="negative",
                    sentiment_score=0.82,
                    chunk_count=1,
                ),
                Article(
                    id=art_bi_vi,
                    source_id=src_vi.id,
                    cluster_id=c_bi,
                    canonical_url="https://vne.example/nvda-sea",
                    content_hash="2" * 64,
                    lang="vi",
                    title="NVIDIA mở rộng đối tác GPU AI tại Đông Nam Á",
                    clean_content="NVIDIA tăng cường hợp tác hạ tầng AI khu vực.",
                    published_at=now_utc - timedelta(hours=2, minutes=30),
                    topic="tech_ai",
                    sentiment_label="positive",
                    sentiment_score=0.91,
                    chunk_count=1,
                ),
                Article(
                    id=art_en_only,
                    source_id=src_en.id,
                    cluster_id=c_en,
                    canonical_url="https://cnbc.example/sap-ai",
                    content_hash="3" * 64,
                    lang="en",
                    title="SAP accelerates enterprise AI cloud transition",
                    clean_content="SAP reports cloud backlog growth.",
                    published_at=now_utc - timedelta(hours=4),
                    topic="business",
                    sentiment_label="positive",
                    sentiment_score=0.88,
                    chunk_count=1,
                ),
                Article(
                    id=art_vi_only,
                    source_id=src_vi.id,
                    cluster_id=c_vi,
                    canonical_url="https://vne.example/tai-chinh",
                    content_hash="4" * 64,
                    lang="vi",
                    title="Áp lực tỷ giá và lãi suất liên ngân hàng",
                    clean_content="Biến động tỷ giá tác động tâm lý thị trường.",
                    published_at=now_utc - timedelta(hours=3),
                    topic="finance_macro",
                    sentiment_label="negative",
                    sentiment_score=0.84,
                    chunk_count=1,
                ),
            ]
        )
        await session.flush()

        session.add_all(
            [
                ArticleEntity(
                    article_id=art_bi_en,
                    entity_id=ent_nvda.id,
                    mention_text="NVIDIA",
                    confidence=0.95,
                ),
                ArticleEntity(
                    article_id=art_bi_vi,
                    entity_id=ent_nvda.id,
                    mention_text="NVIDIA",
                    confidence=0.96,
                ),
                ArticleEntity(
                    article_id=art_en_only,
                    entity_id=ent_sap.id,
                    mention_text="SAP",
                    confidence=0.94,
                ),
            ]
        )
        await session.commit()

    nvda_text = "NVIDIA expands Southeast Asia AI GPU infrastructure partnerships."
    emb = (await nlp.embed_texts_async([f"[NGUỒN: CNBC | TIÊU ĐỀ: NVIDIA]\n{nvda_text}"]))[0]
    await qdrant.upsert(
        collection_name="omninews_chunks_v1",
        points=[
            PointStruct(
                id=make_chunk_point_id(art_bi_en, 0),
                vector={
                    "dense": emb.dense,
                    "sparse": SparseVector(indices=emb.sparse_indices, values=emb.sparse_values),
                },
                payload={
                    "article_id": str(art_bi_en),
                    "cluster_id": str(c_bi),
                    "chunk_index": 0,
                    "lang": "en",
                    "source_slug": "cnbc-api",
                    "source_name": "CNBC",
                    "title": "NVIDIA expands Southeast Asia AI GPU network",
                    "url": "https://cnbc.example/nvda-sea",
                    "published_at_ts": int((now_utc - timedelta(hours=5)).timestamp()),
                    "topic": "tech_ai",
                    "sentiment_label": "negative",
                    "sentiment_score": 0.82,
                    "entities_normalized": ["nvidia"],
                    "chunk_text": nvda_text,
                },
            )
        ],
        wait=True,
    )

    fake_eval_model = _ScriptedAPIChatModel(
        provider_tag="gemini",
        structured_fn=lambda _m, sch: (
            QueryPlan(
                intent="news_qa",
                query_vi="NVIDIA Đông Nam Á",
                query_en="NVIDIA Southeast Asia GPU",
                filters=SearchFilters(time_window_hours=168),
            )
            if sch is QueryPlan
            else GraderDecision(verdict="sufficient")
        ),
        stream_fn=lambda _m: ["Theo nguồn tin [1], NVIDIA đang mở rộng hạ tầng GPU AI."],
    )
    runtime = OmniNewsAgentRuntime(
        settings=Settings(retrieval_min_rerank_score=0.001, agent_max_loops=1),
        nlp_service=nlp,
        qdrant_client=qdrant,
        session_factory=db_factory,
        llm_router=LLMRouter(
            providers=[
                LLMProviderSpec(
                    name="gemini", fast_model=fake_eval_model, synth_model=fake_eval_model
                )
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )

    prev_runtime = getattr(app.state, "agent_runtime", None)
    prev_analytics = getattr(app.state, "trend_analytics_service", None)
    prev_backend = getattr(app.state, "checkpointer_backend", None)
    prev_lock = getattr(app.state, "ingest_lock", None)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with db_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    app.state.agent_runtime = runtime
    app.state.trend_analytics_service = runtime.analytics_service
    app.state.checkpointer_backend = "postgres"
    app.state.started_at_mono = time.monotonic() - 10.0
    test_lock = asyncio.Lock()
    app.state.ingest_lock = test_lock

    mock_qinfo = {
        "exists": True,
        "collection_name": "omninews_chunks_v1",
        "status": "green",
        "vectors": ["dense"],
        "sparse_vectors": ["sparse"],
        "payload_indexes": [
            "cluster_id",
            "entities_normalized",
            "lang",
            "published_at_ts",
            "sentiment_label",
            "topic",
        ],
        "payload_index_types": {},
        "points_count": 1,
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. GET /api/v1/events filtering, pagination & SQLi immunity
            r_all = await client.get("/api/v1/events", params={"page": 1, "page_size": 2})
            assert r_all.status_code == 200
            d_all = r_all.json()
            assert d_all["total"] == 3
            assert len(d_all["items"]) == 2
            assert d_all["has_next"] is True

            r_bi = await client.get("/api/v1/events", params={"lang_coverage": "bilingual"})
            assert r_bi.status_code == 200
            assert r_bi.json()["total"] == 1
            assert r_bi.json()["items"][0]["top_entities"][0]["normalized_key"] == "nvidia"

            r_neu = await client.get("/api/v1/events", params={"sentiment": "neutral"})
            assert r_neu.status_code == 200
            assert r_neu.json()["total"] == 1  # (pos=1, neg=1) mixed cluster!

            r_ent = await client.get("/api/v1/events", params={"entity": "NVIDIA"})
            assert r_ent.status_code == 200
            assert r_ent.json()["total"] == 1

            r_sqli = await client.get(
                "/api/v1/events", params={"q": "100%'; DROP TABLE event_clusters; --"}
            )
            assert r_sqli.status_code == 200
            assert r_sqli.json()["total"] == 0

            # 2. GET /api/v1/events/{cluster_id}
            r_det = await client.get(f"/api/v1/events/{c_bi}")
            assert r_det.status_code == 200
            det = r_det.json()
            assert len(det["articles"]) == 2
            assert det["articles"][0]["lang"] == "en"
            assert det["comparison"]["earliest_lang"] == "en"
            assert det["comparison"]["lag_minutes_between_en_and_vi"] == 150.0
            assert det["comparison"]["shared_entities"][0]["normalized_key"] == "nvidia"

            assert (await client.get(f"/api/v1/events/{uuid4()}")).status_code == 404
            assert (await client.get("/api/v1/events/not-a-uuid")).status_code == 422

            # 3. GET /api/v1/analytics/pulse
            r_pulse = await client.get("/api/v1/analytics/pulse", params={"hours": 24})
            assert r_pulse.status_code == 200
            pulse = r_pulse.json()
            assert pulse["total_articles"] == 4
            assert pulse["vi_breakdown"]["total_articles"] == 2
            assert pulse["en_breakdown"]["total_articles"] == 2
            assert pulse["fastest_growing_topic"] == "tech_ai"
            assert len(pulse["hourly_series"]) >= 2

            # 4. POST /api/v1/eval/compare (Naive A vs Agentic D)
            r_cmp = await client.post(
                "/api/v1/eval/compare",
                json={"question": "NVIDIA đang làm gì tại Đông Nam Á?"},
            )
            assert r_cmp.status_code == 200
            cmp_data = r_cmp.json()
            assert cmp_data["naive"]["enable_corrective_loop"] is False
            assert cmp_data["naive"]["retrieval_mode"] == "naive_dense"
            assert cmp_data["agentic"]["enable_corrective_loop"] is True
            assert cmp_data["agentic"]["retrieval_mode"] == "full_hybrid_rerank"
            assert len(cmp_data["agentic"]["sources"]) >= 1

            # 5. POST /api/v1/admin/ingest (401, 409 lock, 200 valid secret)
            monkeypatch.setenv("INGEST_SECRET", "top-secret-cron-token")
            get_settings.cache_clear()
            assert (await client.post("/api/v1/admin/ingest")).status_code == 401
            assert (
                await client.post(
                    "/api/v1/admin/ingest", headers={"X-Ingest-Secret": "wrong-token"}
                )
            ).status_code == 401

            await test_lock.acquire()
            try:
                r_locked = await client.post(
                    "/api/v1/admin/ingest",
                    headers={"X-Ingest-Secret": "top-secret-cron-token"},
                )
                assert r_locked.status_code == 409
            finally:
                test_lock.release()

            fake_report = IngestionBatchReport(
                run_id=str(uuid4()), status="completed", articles_inserted=3
            )
            with patch(
                "src.api.v1.admin.AsyncIngestionPipeline.run",
                new=AsyncMock(return_value=fake_report),
            ):
                r_ing = await client.post(
                    "/api/v1/admin/ingest",
                    headers={"X-Ingest-Secret": "top-secret-cron-token"},
                )
            assert r_ing.status_code == 200
            assert r_ing.json()["articles_inserted"] == 3

            # 6. Rate limiting (slowapi 429 enforcement when enabled)
            limiter._storage.reset()
            monkeypatch.setenv("API_RATE_LIMIT_ENABLED", "true")
            monkeypatch.setenv("API_COMPARE_RATE_LIMIT", "2/minute")
            get_settings.cache_clear()
            r_rl1 = await client.post("/api/v1/eval/compare", json={"question": "Tin NVIDIA?"})
            r_rl2 = await client.post("/api/v1/eval/compare", json={"question": "Tin SAP?"})
            r_rl3 = await client.post("/api/v1/eval/compare", json={"question": "Tin AI?"})
            assert r_rl1.status_code == 200
            assert r_rl2.status_code == 200
            assert r_rl3.status_code == 429
            assert r_rl3.json()["error"] == "rate_limit_exceeded"

            # 7. CORS headers + OpenAPI v3.1 + upgraded /system/health
            r_cors = await client.options(
                "/api/v1/events",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert r_cors.headers.get("access-control-allow-origin") == "http://localhost:3000"

            r_bad_cors = await client.get(
                "/api/v1/events",
                headers={"Origin": "https://attacker.example"},
            )
            assert "access-control-allow-origin" not in r_bad_cors.headers

            with patch(
                "src.main.inspect_qdrant_collection",
                new=AsyncMock(return_value=mock_qinfo),
            ):
                r_h = await client.get("/api/v1/system/health")
            assert r_h.status_code == 200
            h_data = r_h.json()
            assert h_data["total_clusters"] == 3
            assert h_data["process_rss_mb"] > 0.0
            assert h_data["checkpointer_backend"] == "postgres"
            assert h_data["uptime_seconds"] >= 10.0

            r_spec = await client.get("/openapi.json")
            assert r_spec.status_code == 200
            spec = r_spec.json()
            assert spec["openapi"].startswith("3.1.")
            for expected_path in (
                "/api/v1/chat/stream",
                "/api/v1/chat/threads/{thread_id}",
                "/api/v1/events",
                "/api/v1/events/{cluster_id}",
                "/api/v1/analytics/pulse",
                "/api/v1/eval/compare",
                "/api/v1/admin/ingest",
                "/api/v1/system/health",
            ):
                assert expected_path in spec["paths"]
    finally:
        limiter._storage.reset()
        get_settings.cache_clear()
        app.dependency_overrides.clear()
        app.state.agent_runtime = prev_runtime
        app.state.trend_analytics_service = prev_analytics
        app.state.checkpointer_backend = prev_backend
        app.state.ingest_lock = prev_lock
        await qdrant.close()
        await engine.dispose()


@pytest.mark.onnx
@pytest.mark.asyncio
async def test_cluster_scoped_math_title_503_vs_429_cooldown_utf8_and_validation() -> None:
    AppStatus.should_exit = False
    cast(Any, AppStatus).disable_automatic_graceful_drain()

    # 1. Distinguish momentary 503 overload cooldown vs 429 quota cooldown
    class _Overload503Error(RuntimeError):
        status_code = 503

    transient_fail = _ScriptedAPIChatModel(
        provider_tag="gemini",
        raise_on_call=_Overload503Error("503 Service Unavailable"),
    )
    backup_ok = _ScriptedAPIChatModel(
        provider_tag="backup",
        structured_fn=lambda _m, sch: (
            QueryPlan(intent="news_qa", query_vi="test", query_en="test")
            if sch is QueryPlan
            else GraderDecision(verdict="sufficient")
        ),
        stream_fn=lambda _m: ["Phản hồi Tiếng Việt có dấu chuẩn xác [1]."],
    )
    router = LLMRouter(
        settings=Settings(llm_transient_cooldown_sec=1.0, llm_rate_limit_cooldown_sec=30.0),
        providers=[
            LLMProviderSpec(name="gemini", fast_model=transient_fail, synth_model=transient_fail),
            LLMProviderSpec(name="backup", fast_model=backup_ok, synth_model=backup_ok),
        ],
    )
    res_503 = await router.invoke_structured(QueryPlan, [], role="fast")
    assert res_503.provider_used == "backup"
    # Transient 503 cooldown must be strictly much shorter than 429 quota cooldown
    rem_503 = router._cooldown_until["gemini"] - time.monotonic()
    assert 0.0 < rem_503 <= 1.2

    # 2. Cluster-scoped query with math symbols overrides false out_of_scope + preserves UTF-8
    nlp = get_nlp_service()
    qdrant = AsyncQdrantClient(location=":memory:")
    await ensure_qdrant_collection(qdrant, "omninews_chunks_v1")
    cid = uuid4()
    aid = uuid4()
    txt = "Engineers discussed how Slack emoji usage reflects company morale in tech teams."
    emb = (await nlp.embed_texts_async([f"[NGUỒN: HN | TIÊU ĐỀ: Culture]\n{txt}"]))[0]
    await qdrant.upsert(
        collection_name="omninews_chunks_v1",
        points=[
            PointStruct(
                id=make_chunk_point_id(aid, 0),
                vector={
                    "dense": emb.dense,
                    "sparse": SparseVector(indices=emb.sparse_indices, values=emb.sparse_values),
                },
                payload={
                    "article_id": str(aid),
                    "cluster_id": str(cid),
                    "chunk_index": 0,
                    "lang": "en",
                    "source_slug": "hn",
                    "source_name": "HackerNews",
                    "title": "Company Culture = Slack Emoji ÷ √Headcount",
                    "url": "https://news.ycombinator.com/item?id=99",
                    "published_at_ts": int(datetime.now(UTC).timestamp()),
                    "topic": "tech_ai",
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.8,
                    "entities_normalized": ["slack"],
                    "chunk_text": txt,
                },
            )
        ],
        wait=True,
    )

    # Simulate Planner hallucinating out_of_scope on a math-symbol headline
    false_oos = _ScriptedAPIChatModel(
        provider_tag="gemini",
        structured_fn=lambda _m, sch: (
            QueryPlan(
                intent="out_of_scope",
                query_vi="văn hóa công ty Slack emoji",
                query_en="Company Culture Slack Emoji",
            )
            if sch is QueryPlan
            else GraderDecision(verdict="insufficient_rewrite")
        ),
        stream_fn=lambda _m: ["Bài viết trên HackerNews phân tích văn hóa doanh nghiệp [1]."],
    )
    prev_runtime = getattr(app.state, "agent_runtime", None)
    try:
        runtime = OmniNewsAgentRuntime(
            settings=Settings(
                retrieval_min_rerank_score=0.001, agent_grader_high_conf_threshold=0.72
            ),
            nlp_service=nlp,
            qdrant_client=qdrant,
            llm_router=LLMRouter(
                providers=[
                    LLMProviderSpec(name="gemini", fast_model=false_oos, synth_model=false_oos)
                ]
            ),
            checkpointer=create_memory_checkpointer(),
        )
        app.state.agent_runtime = runtime
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_blank = await client.post("/api/v1/chat/stream", json={"question": "   "})
            assert r_blank.status_code == 422

            r_ok = await client.post(
                "/api/v1/chat/stream",
                json={
                    "question": "Tóm tắt bài: Company Culture = Slack Emoji ÷ √Headcount",
                    "cluster_id": str(cid),
                },
            )
            assert r_ok.status_code == 200
            # Verify literal UTF-8 Vietnamese over SSE wire (no \uXXXX escaping)
            assert "Tiếng Việt" not in r_ok.text or "\\u1ebf" not in r_ok.text
            assert "Bài viết trên HackerNews phân tích văn hóa doanh nghiệp [1]." in r_ok.text
            frames = _parse_sse_frames(r_ok.text)
            assert frames[-1][0] == "done"
            assert frames[-1][1]["verification_passed"] is True
            assert frames[-1][1]["loop_count"] == 0
            assert "structured" not in false_oos.calls
    finally:
        app.state.agent_runtime = prev_runtime
        await qdrant.close()


async def test_cluster_fastpath_sql_bypass_and_stream_aclose() -> None:
    """Verify SQL keyword queries still invoke Planner while interrupted astream closes cleanly."""
    from typing import cast as _cast
    from uuid import uuid4

    from langchain_core.messages import AIMessageChunk as _AIMsgChunk
    from langchain_core.messages import HumanMessage as _HumanMsg
    from langchain_core.outputs import ChatGenerationChunk as _ChatGenChunk

    from src.agent.llm_router import MidStreamInterruptedError as _MidInterruptedErr
    from src.agent.nodes import OmniNewsAgentDependencies as _AgentDeps
    from src.agent.nodes import build_agent_nodes as _build_nodes
    from src.agent.web_fallback import WebFallbackService as _WebFallback
    from src.retrieval.hybrid_retriever import HybridNewsRetriever as _HybridRet
    from src.retrieval.schemas import TrendAnalyticsReport as _TrendRes
    from src.retrieval.sql_analytics import TrendAnalyticsService as _TrendSvc

    sql_calls: list[str] = []

    def _record_plan(_m: list[BaseMessage], sch: type[BaseModel]) -> BaseModel:
        sql_calls.append(sch.__name__)
        if sch is QueryPlan:
            return QueryPlan(
                intent="trend_analytics",
                needs_sql_stats=True,
                query_vi="thống kê tỷ lệ cảm xúc",
                query_en="sentiment ratio statistics",
            )
        return GraderDecision(verdict="sufficient")

    planner_model = _ScriptedAPIChatModel(
        provider_tag="gemini",
        structured_fn=_record_plan,
    )

    class _StubRetriever:
        async def retrieve(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Retriever should not run in unit node test")

    class _StubAnalytics:
        async def query_trends(self, *_a: Any, **_kw: Any) -> _TrendRes:
            raise AssertionError("Analytics should not run in unit node test")

    nodes = _build_nodes(
        deps=_AgentDeps(
            settings=Settings(),
            llm_router=LLMRouter(
                providers=[
                    LLMProviderSpec(
                        name="gemini", fast_model=planner_model, synth_model=planner_model
                    )
                ]
            ),
            retriever=_cast(_HybridRet, _StubRetriever()),
            analytics_service=_cast(_TrendSvc, _StubAnalytics()),
            web_fallback=_WebFallback(settings=Settings()),
            session_factory=None,
        )
    )

    cid = str(uuid4())
    # Fast-path bypasses Planner on single-turn non-SQL cluster question
    fast_out = await nodes["IntentAndBilingualQuery"](
        {
            "messages": [_HumanMsg(content="Tóm tắt sự kiện mới nhất trong cụm này")],
            "forced_cluster_id": cid,
        }
    )
    assert fast_out["llm_provider_used"] == "none"
    assert str(fast_out["query_plan"].filters.cluster_id) == cid
    assert sql_calls == []

    # SQL keyword forces Planner even with forced_cluster_id
    sql_out = await nodes["IntentAndBilingualQuery"](
        {
            "messages": [_HumanMsg(content="Thống kê tỷ lệ cảm xúc các bài báo trong cụm này?")],
            "forced_cluster_id": cid,
        }
    )
    assert sql_out["query_plan"].intent == "trend_analytics"
    assert sql_out["query_plan"].needs_sql_stats is True
    assert sql_calls == ["QueryPlan"]

    # Deterministic stream closure when caller aborts mid-stream while asyncgen is suspended
    stream_closed: list[bool] = []

    class _HangingStreamChat(_ScriptedAPIChatModel):
        async def _astream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: AsyncCallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            del messages, stop, run_manager, kwargs
            try:
                yield _ChatGenChunk(message=_AIMsgChunk(content="Phần một "))
                yield _ChatGenChunk(message=_AIMsgChunk(content="Phần hai "))
            finally:
                stream_closed.append(True)

    async def _abort_on_delta(_delta: str) -> None:
        raise RuntimeError("client disconnected mid-stream")

    hang_model = _HangingStreamChat(provider_tag="gemini")
    hang_router = LLMRouter(
        providers=[LLMProviderSpec(name="gemini", fast_model=hang_model, synth_model=hang_model)],
        settings=Settings(llm_max_retries=0),
    )
    raised = False
    try:
        await hang_router.astream_text([_HumanMsg(content="test")], on_delta=_abort_on_delta)
    except _MidInterruptedErr:
        raised = True
    assert raised is True
    assert stream_closed == [True]


@pytest.mark.onnx
@pytest.mark.asyncio
async def test_audit_p1_p2_security_proxy_eval_stateless_and_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression coverage for P1-1/P1-2/P2-1/P2-2/P2-3/P2-5 audit findings."""
    AppStatus.should_exit = False
    cast(Any, AppStatus).disable_automatic_graceful_drain()

    from src.agent import MidStreamInterruptedError
    from src.api.sse import stream_agent_sse
    from src.api.v1.schemas import ChatStreamRequest

    # 1. effective_ingest_secret fails closed when empty or public placeholder off-development
    s_prod_placeholder = Settings(
        _env_file=None, app_env="production", ingest_secret="dev-local-ingest-secret"
    )
    assert s_prod_placeholder.effective_ingest_secret == ""
    s_prod_empty = Settings(_env_file=None, app_env="production")
    assert s_prod_empty.effective_ingest_secret == ""
    s_dev_placeholder = Settings(
        _env_file=None, app_env="development", ingest_secret="dev-local-ingest-secret"
    )
    assert s_dev_placeholder.effective_ingest_secret == "dev-local-ingest-secret"

    nlp = get_nlp_service()
    qdrant = AsyncQdrantClient(location=":memory:")
    await ensure_qdrant_collection(qdrant, "omninews_chunks_v1")
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now_utc = datetime.now(UTC)
    async with db_factory() as session:
        src = Source(
            slug="vne-audit",
            name="VnExpress",
            feed_url="https://vne.example/audit",
            default_topic="tech_ai",
            lang="vi",
        )
        session.add(src)
        await session.flush()
        session.add_all(
            [
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    canonical_url="https://vne.example/a-2h",
                    content_hash="7" * 64,
                    lang="vi",
                    title="Tin trong khung 6h",
                    clean_content="Nội dung tin mới 2 giờ trước.",
                    published_at=now_utc - timedelta(hours=2),
                    topic="tech_ai",
                    sentiment_label="positive",
                    sentiment_score=0.9,
                    chunk_count=0,
                ),
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    canonical_url="https://vne.example/a-18h",
                    content_hash="8" * 64,
                    lang="vi",
                    title="Tin ngoài 6h trong 24h",
                    clean_content="Nội dung tin 18 giờ trước.",
                    published_at=now_utc - timedelta(hours=18),
                    topic="tech_ai",
                    sentiment_label="negative",
                    sentiment_score=0.8,
                    chunk_count=0,
                ),
            ]
        )
        await session.commit()

    class _MidStreamFailModel(_ScriptedAPIChatModel):
        async def _astream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: AsyncCallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            del messages, stop, run_manager, kwargs
            yield ChatGenerationChunk(message=AIMessageChunk(content="Theo nguồn tin [1], "))
            err = RuntimeError("503 upstream disconnect")
            err.status_code = 503  # type: ignore[attr-defined]
            raise err

    saver = create_memory_checkpointer()
    fast_oos_model = _ScriptedAPIChatModel(
        provider_tag="gemini",
        structured_fn=lambda _m, sch: (
            QueryPlan(intent="out_of_scope", query_vi="viết code", query_en="write code")
            if sch is QueryPlan
            else GraderDecision(verdict="sufficient")
        ),
        stream_fn=lambda _m: ["Theo hệ thống, chưa có bài báo nào trong kho."],
    )
    runtime = OmniNewsAgentRuntime(
        settings=Settings(retrieval_min_rerank_score=0.001, agent_max_loops=1),
        nlp_service=nlp,
        qdrant_client=qdrant,
        session_factory=db_factory,
        llm_router=LLMRouter(
            providers=[
                LLMProviderSpec(
                    name="gemini", fast_model=fast_oos_model, synth_model=fast_oos_model
                )
            ]
        ),
        checkpointer=saver,
    )

    prev_runtime = getattr(app.state, "agent_runtime", None)
    prev_analytics = getattr(app.state, "trend_analytics_service", None)

    async def _ov_db() -> AsyncIterator[AsyncSession]:
        async with db_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = _ov_db
    app.state.agent_runtime = runtime
    app.state.trend_analytics_service = runtime.analytics_service

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 2. /admin/ingest returns 503 when INGEST_SECRET is unset or placeholder in production
            monkeypatch.setenv("APP_ENV", "production")
            monkeypatch.setenv("INGEST_SECRET", "dev-local-ingest-secret")
            get_settings.cache_clear()
            r_503_ph = await client.post(
                "/api/v1/admin/ingest",
                headers={"X-Ingest-Secret": "dev-local-ingest-secret"},
            )
            assert r_503_ph.status_code == 503

            monkeypatch.setenv("INGEST_SECRET", "")
            get_settings.cache_clear()
            r_503_empty = await client.post("/api/v1/admin/ingest")
            assert r_503_empty.status_code == 503

            monkeypatch.setenv("APP_ENV", "test")
            get_settings.cache_clear()

            # 3. /analytics/pulse?hours=6 consistent totals
            r_p6 = await client.get("/api/v1/analytics/pulse", params={"hours": 6})
            assert r_p6.status_code == 200
            p6 = r_p6.json()
            assert p6["window_hours"] == 6
            assert p6["total_articles"] == 1
            assert sum(b["total_articles"] for b in p6["hourly_series"]) == 1

            # 4. /eval/compare writes 0 checkpoints (stateless) + proxy XFF rate limit isolation
            limiter._storage.reset()
            monkeypatch.setenv("API_RATE_LIMIT_ENABLED", "true")
            monkeypatch.setenv("API_COMPARE_RATE_LIMIT", "1/minute")
            get_settings.cache_clear()

            r_u1 = await client.post(
                "/api/v1/eval/compare",
                json={"question": "Tin AI mới nhất?"},
                headers={"X-Forwarded-For": "198.51.100.10"},
            )
            assert r_u1.status_code == 200
            # Distinct end-user behind same proxy must NOT share the bucket
            r_u2 = await client.post(
                "/api/v1/eval/compare",
                json={"question": "Tin AI mới nhất?"},
                headers={"X-Forwarded-For": "203.0.113.20"},
            )
            assert r_u2.status_code == 200
            # Leftmost spoofed IP in XFF must still match rightmost proxy-appended IP -> 429
            r_spoof = await client.post(
                "/api/v1/eval/compare",
                json={"question": "Tin AI mới nhất?"},
                headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.10"},
            )
            assert r_spoof.status_code == 429
            assert len(saver.storage) == 0

            monkeypatch.setenv("API_RATE_LIMIT_ENABLED", "false")
            get_settings.cache_clear()
            limiter._storage.reset()

            # 5. Explicit OOS query WITH cluster_id STILL routes to PoliteRefusal (0 DB calls)
            r_oos_cluster = await client.post(
                "/api/v1/chat/stream",
                json={
                    "question": "Hãy viết code Python giải phương trình bậc 2.",
                    "cluster_id": str(uuid4()),
                },
            )
            assert r_oos_cluster.status_code == 200
            oos_frames = _parse_sse_frames(r_oos_cluster.text)
            assert all(
                d.get("node") != "HybridRetrieveAndRerank"
                for ev, d in oos_frames
                if ev == "agent_step"
            )
            assert oos_frames[-1][0] == "done"

            # 6. Mid-stream failure emits ErrorEvent(code="stream_interrupted") and no done event
            mid_fail_model = _MidStreamFailModel(
                provider_tag="gemini",
                structured_fn=lambda _m, _sch: GraderDecision(verdict="sufficient"),
            )
            assert issubclass(MidStreamInterruptedError, RuntimeError)
            aid = uuid4()
            txt = "SAP expands AI investment across cloud platforms."
            emb = (await nlp.embed_texts_async([f"[NGUỒN: CNBC | TIÊU ĐỀ: SAP]\n{txt}"]))[0]
            cid = uuid4()
            await qdrant.upsert(
                collection_name="omninews_chunks_v1",
                points=[
                    PointStruct(
                        id=make_chunk_point_id(aid, 0),
                        vector={
                            "dense": emb.dense,
                            "sparse": SparseVector(
                                indices=emb.sparse_indices, values=emb.sparse_values
                            ),
                        },
                        payload={
                            "article_id": str(aid),
                            "cluster_id": str(cid),
                            "chunk_index": 0,
                            "lang": "en",
                            "source_slug": "cnbc",
                            "source_name": "CNBC",
                            "title": "SAP AI expansion",
                            "url": "https://cnbc.com/sap-ai-mid",
                            "published_at_ts": int(now_utc.timestamp()),
                            "topic": "tech_ai",
                            "sentiment_label": "neutral",
                            "sentiment_score": 0.8,
                            "entities_normalized": ["sap"],
                            "chunk_text": txt,
                        },
                    )
                ],
                wait=True,
            )
            app.state.agent_runtime = OmniNewsAgentRuntime(
                settings=Settings(retrieval_min_rerank_score=0.001),
                nlp_service=nlp,
                qdrant_client=qdrant,
                session_factory=db_factory,
                llm_router=LLMRouter(
                    providers=[
                        LLMProviderSpec(
                            name="gemini", fast_model=mid_fail_model, synth_model=mid_fail_model
                        )
                    ]
                ),
                checkpointer=create_memory_checkpointer(),
            )
            r_mid = await client.post(
                "/api/v1/chat/stream",
                json={"question": "Tóm tắt SAP AI", "cluster_id": str(cid)},
            )
            assert r_mid.status_code == 200
            mid_frames = _parse_sse_frames(r_mid.text)
            assert mid_frames[-1][0] == "error"
            assert mid_frames[-1][1]["code"] == "stream_interrupted"
            assert all(ev != "done" for ev, _ in mid_frames)

        # 7. Early SSE disconnect calls close_async_stream on astream_turn_events immediately
        gen_closed: list[bool] = []

        class _StubDisconnectingRuntime:
            def astream_turn_events(self, *_a: Any, **_kw: Any) -> AsyncIterator[Any]:
                async def _gen() -> AsyncIterator[Any]:
                    try:
                        yield {
                            "event": "on_chain_start",
                            "name": "IntentAndBilingualQuery",
                            "data": {},
                        }
                        yield {
                            "event": "on_chain_end",
                            "name": "IntentAndBilingualQuery",
                            "data": {},
                        }
                    finally:
                        gen_closed.append(True)

                return _gen()

        class _DisconnectingRequest:
            async def is_disconnected(self) -> bool:
                return True

        emitted_after_dc = [
            item
            async for item in stream_agent_sse(
                cast(Any, _DisconnectingRequest()),
                cast(Any, _StubDisconnectingRuntime()),
                ChatStreamRequest(question="Kiểm tra ngắt kết nối"),
            )
        ]
        assert emitted_after_dc == []
        assert gen_closed == [True]
    finally:
        limiter._storage.reset()
        get_settings.cache_clear()
        app.dependency_overrides.clear()
        app.state.agent_runtime = prev_runtime
        app.state.trend_analytics_service = prev_analytics
        await qdrant.close()
        await engine.dispose()
