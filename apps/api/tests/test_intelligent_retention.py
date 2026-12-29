from src.core.config import Settings
from src.retention.policy import deletion_allowed


def test_r16_r22_no_legacy_fallback() -> None:
    assert not deletion_allowed(
        Settings(
            _env_file=None,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=False,
        )
    )
    assert not deletion_allowed(
        Settings(
            _env_file=None,
            news_retention_delete_enabled=False,
            news_intelligent_retention_enabled=True,
        )
    )
