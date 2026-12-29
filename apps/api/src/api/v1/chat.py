from fastapi import APIRouter, Depends, HTTPException, Request, status
from langchain_core.messages import AIMessage, HumanMessage
from sse_starlette.sse import EventSourceResponse

from src.agent.graph import OmniNewsAgentRuntime
from src.agent.llm_router import extract_message_text
from src.api.dependencies import get_agent_runtime, typed_rate_limit
from src.api.sse import stream_agent_sse
from src.api.v1.schemas import ChatStreamRequest, ThreadHistoryResponse, ThreadMessageItem
from src.core.config import get_settings
from src.retrieval.schemas import RetrievedSource, SearchScopeDays

router = APIRouter(prefix="/chat", tags=["Chat & Agent"])


def _chat_rate_limit_rule() -> str:
    return get_settings().api_chat_rate_limit


@router.get("/scopes")
async def chat_scopes() -> list[SearchScopeDays]:
    return [7, 14, 30] if get_settings().news_archive_search_enabled else [7]


@router.post(
    "/stream",
    summary="Stream cross-lingual agent reasoning and Vietnamese synthesis via SSE",
    response_class=EventSourceResponse,
)
@typed_rate_limit(_chat_rate_limit_rule)
async def stream_chat(
    request: Request,
    payload: ChatStreamRequest,
    runtime: OmniNewsAgentRuntime = Depends(get_agent_runtime),  # noqa: B008
) -> EventSourceResponse:
    """Execute OmniNewsGraph streaming typed SSE events (`agent_step`, `token_delta`, `done`)."""
    settings = get_settings()
    if payload.search_scope_days != 7 and not settings.news_archive_search_enabled:
        raise HTTPException(status_code=422, detail="Tìm kiếm tin lưu trữ chưa được bật.")
    return EventSourceResponse(
        stream_agent_sse(request, runtime, payload),
        ping=settings.api_sse_ping_seconds,
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/threads/{thread_id}",
    response_model=ThreadHistoryResponse,
    summary="Read persisted multi-turn conversation history for a thread",
)
async def get_thread_history(
    thread_id: str,
    runtime: OmniNewsAgentRuntime = Depends(get_agent_runtime),  # noqa: B008
) -> ThreadHistoryResponse:
    """Inspect AsyncPostgresSaver / MemorySaver state snapshot for a given thread_id."""
    clean_tid = thread_id.strip()
    if not clean_tid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="thread_id must not be empty.",
        )

    snapshot = await runtime.graph.aget_state({"configurable": {"thread_id": clean_tid}})
    values = getattr(snapshot, "values", None) or {}
    raw_messages = list(values.get("messages") or [])
    if not raw_messages:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread '{clean_tid}' not found.",
        )

    items: list[ThreadMessageItem] = []
    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            content = extract_message_text(msg.content).strip()
            if content:
                items.append(ThreadMessageItem(role="user", content=content))
        elif isinstance(msg, AIMessage):
            content = extract_message_text(msg.content).strip()
            if content:
                items.append(ThreadMessageItem(role="assistant", content=content))

    if not items:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread '{clean_tid}' contains no persisted messages.",
        )

    raw_sources = values.get("retrieved_sources") or []
    sources = [s for s in raw_sources if isinstance(s, RetrievedSource)]
    verif = values.get("verification_passed")
    last_verif = bool(verif) if verif is not None else None

    return ThreadHistoryResponse(
        thread_id=clean_tid,
        messages=items,
        last_sources=sources,
        last_verification_passed=last_verif,
    )
