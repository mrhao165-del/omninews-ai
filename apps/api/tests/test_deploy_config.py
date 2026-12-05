import inspect

from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client.models import PayloadSchemaType

from src.agent.checkpointer import open_postgres_checkpointer
from src.api.v1 import build_api_v1_router
from src.api.v1.schemas import AdminIngestRequest
from src.core.config import MONOREPO_ROOT, Settings, _detect_monorepo_root
from src.vector.qdrant_setup import REQUIRED_PAYLOAD_INDEXES


def test_detect_monorepo_root_is_valid_directory() -> None:
    root = _detect_monorepo_root()
    assert root.is_dir()
    assert root == MONOREPO_ROOT


def test_should_disable_prepared_statements_for_supabase_pooler() -> None:
    local_cfg = Settings(database_url="postgresql+asyncpg://omninews:dev@127.0.0.1:5432/omninews")
    pooler_cfg = Settings(
        database_url="postgresql+asyncpg://user:pass@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"
    )
    override_cfg = Settings(
        database_url="postgresql+asyncpg://omninews:dev@127.0.0.1:5432/omninews",
        db_disable_prepared_statements=True,
    )

    assert local_cfg.should_disable_prepared_statements is False
    assert pooler_cfg.should_disable_prepared_statements is True
    assert override_cfg.should_disable_prepared_statements is True


def test_should_expose_eval_endpoints_disabled_in_production_by_default() -> None:
    dev_cfg = Settings(app_env="development", api_enable_eval_endpoints=None)
    test_cfg = Settings(app_env="test", api_enable_eval_endpoints=None)
    prod_cfg = Settings(app_env="production", api_enable_eval_endpoints=None)
    prod_forced_on = Settings(app_env="production", api_enable_eval_endpoints=True)
    dev_forced_off = Settings(app_env="development", api_enable_eval_endpoints=False)

    assert dev_cfg.should_expose_eval_endpoints is True
    assert test_cfg.should_expose_eval_endpoints is True
    assert prod_cfg.should_expose_eval_endpoints is False
    assert prod_forced_on.should_expose_eval_endpoints is True
    assert dev_forced_off.should_expose_eval_endpoints is False


def test_build_api_v1_router_excludes_eval_routes_when_disabled() -> None:
    deploy_app = FastAPI()
    deploy_app.include_router(build_api_v1_router(include_eval=False))
    deploy_paths = set(deploy_app.openapi()["paths"].keys())

    assert "/api/v1/events" in deploy_paths
    assert "/api/v1/chat/stream" in deploy_paths
    assert "/api/v1/eval/benchmark" not in deploy_paths
    assert "/api/v1/eval/compare" not in deploy_paths

    client = TestClient(deploy_app)
    assert client.get("/api/v1/eval/benchmark").status_code == 404
    assert client.post("/api/v1/eval/compare", json={"question": "test"}).status_code == 404

    dev_app = FastAPI()
    dev_app.include_router(build_api_v1_router(include_eval=True))
    dev_paths = set(dev_app.openapi()["paths"].keys())
    assert "/api/v1/eval/benchmark" in dev_paths
    assert "/api/v1/eval/compare" in dev_paths


def test_postgres_checkpointer_disables_prepared_statements() -> None:
    source = inspect.getsource(open_postgres_checkpointer)
    assert '"prepare_threshold": None' in source


def test_required_qdrant_payload_indexes_include_article_id() -> None:
    assert REQUIRED_PAYLOAD_INDEXES["article_id"] == PayloadSchemaType.UUID
    assert REQUIRED_PAYLOAD_INDEXES["cluster_id"] == PayloadSchemaType.UUID


def test_admin_ingest_request_supports_max_new_articles() -> None:
    req = AdminIngestRequest(max_per_source=6, max_new_articles=6, respect_schedule=False)
    assert req.max_per_source == 6
    assert req.max_new_articles == 6
    assert req.respect_schedule is False
    assert Settings().auto_ingest_max_new_articles == 10
