"""One eligibility predicate shared by previews, actual deletes and audits."""

from datetime import datetime, timedelta

from sqlalchemy import and_, exists, select
from sqlalchemy.sql.elements import ColumnElement

from src.core.config import Settings
from src.db.models import Article
from src.db.models import ArticleRetentionDecision as Decision


def deletion_allowed(settings: Settings) -> bool:
    return (
        not settings.news_retention_shadow_mode
        and settings.news_retention_delete_enabled
        and settings.news_intelligent_retention_enabled
        and settings.news_importance_scoring_enabled
        and settings.news_retention_days == 7
        and settings.news_important_retention_days <= settings.news_high_value_retention_days
        and settings.news_important_score_threshold < settings.news_high_value_score_threshold
        and settings.news_single_source_important_threshold
        < settings.news_single_source_high_value_threshold
    )


def eligible(now: datetime, settings: Settings) -> ColumnElement[bool]:
    return and_(
        Article.published_at < now - timedelta(days=7),
        exists(
            select(Decision.article_id)
            .correlate(Article)
            .where(
                Decision.article_id == Article.id,
                Decision.finalized.is_(True),
                Decision.policy_version == settings.news_retention_policy_version,
                Decision.importance_score.is_not(None),
                (
                    (Decision.retention_tier == "standard")
                    | (
                        (Decision.retention_tier == "important")
                        & (
                            Article.published_at
                            < now - timedelta(days=settings.news_important_retention_days)
                        )
                    )
                    | (
                        (Decision.retention_tier == "high_value")
                        & (
                            Article.published_at
                            < now - timedelta(days=settings.news_high_value_retention_days)
                        )
                    )
                ),
                Decision.sync_status == "completed",
                Decision.retain_until < now,
            )
        ),
    )
