from fastapi import APIRouter

from src.api.v1.admin import router as admin_router
from src.api.v1.analytics import router as analytics_router
from src.api.v1.articles import router as articles_router
from src.api.v1.chat import router as chat_router
from src.api.v1.eval_arena import router as eval_arena_router
from src.api.v1.events import router as events_router


def build_api_v1_router(*, include_eval: bool = True) -> APIRouter:
    """Build API v1 router, optionally excluding evaluation/benchmark endpoints for deploys."""
    router = APIRouter(prefix="/api/v1")
    router.include_router(chat_router)
    router.include_router(articles_router)
    router.include_router(events_router)
    router.include_router(analytics_router)
    if include_eval:
        router.include_router(eval_arena_router)
    router.include_router(admin_router)
    return router


api_v1_router = build_api_v1_router(include_eval=True)

__all__ = ["api_v1_router", "build_api_v1_router"]
