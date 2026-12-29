"""RET-06 end-to-end evidence scope with local Qdrant and relational state."""

from datetime import timedelta
from typing import cast
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import Response
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sqlalchemy import update

from src.agent import LLMProviderSpec, LLMRouter, OmniNewsAgentRuntime, create_memory_checkpointer
from src.agent.state import build_turn_input
from src.api.v1.articles import list_articles
from src.api.v1.chat import chat_scopes, get_thread_history
from src.api.v1.schemas import ChatStreamRequest
from src.core.config import Settings
from src.core.retention import override_utc_now
from src.db.models import Article, Source
from src.db.models import ArticleRetentionDecision as Decision
from src.nlp.service import NLPInferenceService
from src.retrieval.schemas import QueryPlan, SearchFilters
from src.vector.qdrant_setup import ensure_qdrant_collection
from tests.test_weekly_retention_acceptance import (
    _FIXED_NOW as NOW,
)
from tests.test_weekly_retention_acceptance import (
    _make_mem_db,
    _ScriptedChatDouble,
    _StubNLP,
    _unit_vec,
)


@pytest.mark.asyncio
async def test_r_t20_default_and_feature_gate() -> None:
    assert ChatStreamRequest(question="Tin mới").search_scope_days == 7
    assert build_turn_input("Tin mới")["search_scope_days"] == 7
    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate({"question": "Tin mới", "search_scope_days": 31})
    for enabled in (False, True):
        with patch(
            "src.api.v1.chat.get_settings",
            return_value=Settings(news_archive_search_enabled=enabled),
        ):
            assert await chat_scopes() == ([7, 14, 30] if enabled else [7])


@pytest.mark.asyncio
async def test_r_t18_t19_t25_feed_archive_and_follow_up() -> None:
    engine, factory = await _make_mem_db()
    db = AsyncQdrantClient(location=":memory:")
    settings = Settings(app_env="test", news_archive_search_enabled=True)
    vec = _unit_vec(19)
    ids = [uuid4() for _ in range(6)]
    try:
        await ensure_qdrant_collection(db, settings.qdrant_collection)
        async with factory() as session:
            session.add(
                Source(
                    id=1,
                    slug="news",
                    name="News",
                    lang="vi",
                    feed_url="https://news.test/rss",
                    default_topic="world",
                )
            )
            for i, age in enumerate((1, 20, 20, 20, 20, 20)):
                published = NOW - timedelta(days=age)
                url = f"https://news.test/{i}"
                session.add(
                    Article(
                        id=ids[i],
                        source_id=1,
                        canonical_url=url,
                        content_hash=f"{i:064d}",
                        lang="vi",
                        title=f"Tin {i}",
                        clean_content="Tin quốc tế",
                        published_at=published,
                        topic="world",
                    )
                )
                metadata: dict[str, object] = {}
                if i:
                    session.add(
                        Decision(
                            article_id=ids[i],
                            importance_score=95,
                            retention_tier="high_value",
                            score_breakdown={},
                            decision_reasons=[],
                            retain_until=NOW + timedelta(days=-1 if i == 2 else 3),
                            evaluated_at=NOW,
                            policy_version=settings.news_retention_policy_version,
                            is_cluster_representative=True,
                            sync_status="pending" if i == 3 else "completed",
                            finalized=True,
                        )
                    )
                    metadata = {
                        "policy_version": "stale"
                        if i == 4
                        else settings.news_retention_policy_version,
                        "retention_tier": "high_value",
                        "retain_until_ts": int(
                            (NOW + timedelta(days=-1 if i == 5 else 3)).timestamp()
                        ),
                    }
                await db.upsert(
                    collection_name=settings.qdrant_collection,
                    points=[
                        PointStruct(
                            id=str(ids[i]),
                            vector={
                                "dense": vec,
                                "sparse": SparseVector(indices=[1], values=[1.0]),
                            },
                            payload={
                                "article_id": str(ids[i]),
                                "published_at_ts": int(published.timestamp()),
                                "lang": "vi",
                                "title": f"Tin {i}",
                                "url": url,
                                "chunk_text": "Tin quốc tế",
                                "topic": "world",
                                **metadata,
                            },
                        )
                    ],
                )
            await session.commit()
            with (
                override_utc_now(NOW),
                patch("src.api.v1.articles.get_settings", return_value=settings),
            ):
                feed = await list_articles(
                    Response(),
                    page=1,
                    page_size=20,
                    hours=168,
                    lang=None,
                    entity=None,
                    q=None,
                    session=session,
                )
                assert feed.total == 1

        def planner(messages: list[BaseMessage], schema: type[BaseModel]) -> BaseModel:
            return QueryPlan(intent="news_qa", query_vi="Tin quốc tế", filters=SearchFilters())

        model = _ScriptedChatDouble(
            structured_fn=planner, stream_fn=lambda _: ["Tình hình quốc tế đã có thay đổi [1]."]
        )
        router = LLMRouter(
            settings=settings,
            providers=[LLMProviderSpec(name="stub", fast_model=model, synth_model=model)],
        )
        runtime = OmniNewsAgentRuntime(
            settings=settings,
            session_factory=factory,
            nlp_service=cast(NLPInferenceService, _StubNLP(vec)),
            qdrant_client=db,
            llm_router=router,
            checkpointer=create_memory_checkpointer(),
        )
        for scope in (7, 14, 30):
            result = await runtime.retriever.retrieve(
                user_question="Tin", search_scope_days=scope, reference_time=NOW
            )
            assert {s.article_id for s in result.sources} == {
                str(id_) for id_ in ids[: 2 if scope == 30 else 1]
            }
        with patch.object(runtime.retriever, "_session_factory", side_effect=ConnectionError):
            unavailable = await runtime.retriever.retrieve(
                user_question="Tin", search_scope_days=30, reference_time=NOW
            )
            assert [s.article_id for s in unavailable.sources] == [str(ids[0])]
        t1 = await runtime.ainvoke_turn(
            "Tin quốc tế",
            thread_id="research",
            enable_corrective_loop=False,
            reference_time=NOW,
            search_scope_days=30,
        )
        assert len(t1["retrieved_sources"]) == 2
        async with factory() as session:
            await session.execute(update(Decision).values(retain_until=NOW - timedelta(seconds=1)))
            await session.commit()
        t2 = await runtime.ainvoke_turn(
            "Thêm thông tin",
            thread_id="research",
            enable_corrective_loop=False,
            reference_time=NOW,
            search_scope_days=30,
        )
        assert [s.article_id for s in t2["retrieved_sources"]] == [str(ids[0])]
        history = await get_thread_history("research", runtime)
        assert len(history.messages) == 4
        assert history.last_sources == t2["retrieved_sources"]
    finally:
        await db.close()
        await engine.dispose()
