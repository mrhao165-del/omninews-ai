from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.llm_router import LLMRouter
from src.agent.nodes import (
    OmniNewsAgentDependencies,
    build_agent_nodes,
    make_grader_router,
    route_after_intent,
)
from src.agent.observability import build_langgraph_run_config
from src.agent.state import OmniNewsGraphState, build_turn_input
from src.agent.web_fallback import WebFallbackService
from src.core.config import Settings, get_settings
from src.db.session import get_session_factory
from src.nlp.service import NLPInferenceService, get_nlp_service
from src.retrieval.hybrid_retriever import HybridNewsRetriever
from src.retrieval.schemas import RetrievalMode, SearchScopeDays
from src.retrieval.sql_analytics import TrendAnalyticsService


def build_omninews_graph(
    deps: OmniNewsAgentDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[OmniNewsGraphState, Any, OmniNewsGraphState, OmniNewsGraphState]:
    """Assemble and compile the 6-node stateful OmniNewsGraph with circuit breaker edges."""
    builder: StateGraph[OmniNewsGraphState] = StateGraph(OmniNewsGraphState)
    nodes = build_agent_nodes(deps)

    for node_name, node_fn in nodes.items():
        builder.add_node(node_name, node_fn)

    builder.add_edge(START, "IntentAndBilingualQuery")
    builder.add_conditional_edges(
        "IntentAndBilingualQuery",
        route_after_intent,
        {
            "PoliteRefusal": "PoliteRefusal",
            "HybridRetrieveAndRerank": "HybridRetrieveAndRerank",
        },
    )
    builder.add_edge("HybridRetrieveAndRerank", "RelevanceGrader")
    builder.add_conditional_edges(
        "RelevanceGrader",
        make_grader_router(deps.settings.agent_max_loops),
        {
            "VietnameseSynthesizer": "VietnameseSynthesizer",
            "QueryRewriteAndWebFallback": "QueryRewriteAndWebFallback",
        },
    )
    builder.add_edge("QueryRewriteAndWebFallback", "HybridRetrieveAndRerank")
    builder.add_edge("VietnameseSynthesizer", "CitationAndLanguageValidator")
    builder.add_edge("CitationAndLanguageValidator", END)
    builder.add_edge("PoliteRefusal", END)

    return builder.compile(checkpointer=checkpointer)


class OmniNewsAgentRuntime:
    """Lifecycle-managed runtime compiling OmniNewsGraph and exposing invoke & stream helpers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        nlp_service: NLPInferenceService | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        llm_router: LLMRouter | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.nlp_service = nlp_service or get_nlp_service()
        self.retriever = HybridNewsRetriever(
            settings=self.settings,
            nlp_service=self.nlp_service,
            qdrant_client=qdrant_client,
            session_factory=session_factory,
        )
        self.analytics_service = TrendAnalyticsService(
            settings=self.settings,
            canonicalizer=self.nlp_service.canonicalizer,
        )
        self.web_fallback = WebFallbackService(
            settings=self.settings,
            nlp_service=self.nlp_service,
        )
        self.llm_router = llm_router or LLMRouter(settings=self.settings)
        self.session_factory = (
            session_factory if session_factory is not None else get_session_factory()
        )
        self.deps = OmniNewsAgentDependencies(
            settings=self.settings,
            llm_router=self.llm_router,
            retriever=self.retriever,
            analytics_service=self.analytics_service,
            web_fallback=self.web_fallback,
            session_factory=self.session_factory,
        )
        self.checkpointer = checkpointer
        self.graph = build_omninews_graph(self.deps, checkpointer=self.checkpointer)
        self.stateless_graph = (
            self.graph
            if self.checkpointer is None
            else build_omninews_graph(self.deps, checkpointer=None)
        )

    @staticmethod
    def _thread_config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    async def ainvoke_turn(
        self,
        user_question: str,
        *,
        thread_id: str,
        search_scope_days: SearchScopeDays = 7,
        retrieval_mode: RetrievalMode = "full_hybrid_rerank",
        enable_corrective_loop: bool = True,
        forced_cluster_id: str | None = None,
        reference_time: datetime | None = None,
        persist_thread: bool = True,
        run_name: str = "omninews.chat.turn",
        extra_tags: list[str] | None = None,
    ) -> OmniNewsGraphState:
        """Execute a complete conversation turn on the given checkpointed thread_id."""
        turn_input = build_turn_input(
            user_question,
            search_scope_days=search_scope_days if self.settings.news_archive_search_enabled else 7,
            retrieval_mode=retrieval_mode,
            enable_corrective_loop=enable_corrective_loop,
            forced_cluster_id=forced_cluster_id,
            reference_time=reference_time,
        )
        config, _ = build_langgraph_run_config(
            settings=self.settings,
            user_question=user_question,
            thread_id=thread_id,
            retrieval_mode=retrieval_mode,
            enable_corrective_loop=enable_corrective_loop,
            forced_cluster_id=forced_cluster_id,
            run_name=run_name,
            extra_tags=extra_tags,
            persist_thread=persist_thread,
        )
        if not persist_thread:
            result = await self.stateless_graph.ainvoke(turn_input, config=config)
            return cast(OmniNewsGraphState, result)
        result = await self.graph.ainvoke(turn_input, config=config)
        return cast(OmniNewsGraphState, result)

    def astream_turn_events(
        self,
        user_question: str,
        *,
        thread_id: str,
        search_scope_days: SearchScopeDays = 7,
        retrieval_mode: RetrievalMode = "full_hybrid_rerank",
        enable_corrective_loop: bool = True,
        forced_cluster_id: str | None = None,
        reference_time: datetime | None = None,
        run_name: str = "omninews.chat.stream",
        extra_tags: list[str] | None = None,
    ) -> AsyncIterator[Any]:
        """Yield LangGraph v2 stream events (node steps + synthesis token deltas) for SSE."""
        turn_input = build_turn_input(
            user_question,
            search_scope_days=search_scope_days if self.settings.news_archive_search_enabled else 7,
            retrieval_mode=retrieval_mode,
            enable_corrective_loop=enable_corrective_loop,
            forced_cluster_id=forced_cluster_id,
            reference_time=reference_time,
        )
        config, _ = build_langgraph_run_config(
            settings=self.settings,
            user_question=user_question,
            thread_id=thread_id,
            retrieval_mode=retrieval_mode,
            enable_corrective_loop=enable_corrective_loop,
            forced_cluster_id=forced_cluster_id,
            run_name=run_name,
            extra_tags=extra_tags,
            persist_thread=True,
        )
        return self.graph.astream_events(
            turn_input,
            config=config,
            version="v2",
        )

    async def aclose(self) -> None:
        """Release internal async Qdrant connection pool held by the retriever."""
        await self.retriever.aclose()
