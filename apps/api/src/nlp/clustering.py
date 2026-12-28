import asyncio
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import numpy as np
import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings, get_settings
from src.db.models import Article, ArticleEntity, Entity, EventCluster
from src.nlp.enrichment import decode_embedding_bytes, encode_embedding_bytes
from src.nlp.schemas import ClusteringBatchStats, ExtractedEntity
from src.nlp.service import NLPInferenceProtocol, get_nlp_service
from src.nlp.title_translator import build_vietnamese_cluster_title
from src.vector.qdrant_setup import ensure_qdrant_collection

logger = structlog.get_logger(__name__)

# Broad country/region keys carry lower specificity weight than orgs/persons/products/cities
BROAD_LOCATION_KEYS: frozenset[str] = frozenset(
    {
        "hoa_ky",
        "viet_nam",
        "trung_quoc",
        "chau_a",
        "chau_au",
        "dong_nam_a",
        "trung_dong",
        "nga",
        "nhat_ban",
        "han_quoc",
        "vuong_quoc_anh",
        "duc",
        "phap",
        "an_do",
    }
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.all(np.isfinite(arr)):
        out = np.zeros(1024, dtype=np.float32)
        out[0] = 1.0
        return out
    return (arr / norm).astype(np.float32)


def _entity_specificity_weight(norm_key: str) -> float:
    return 0.35 if norm_key in BROAD_LOCATION_KEYS else 1.0


def compute_weighted_entity_overlap(entities_a: set[str], entities_b: set[str]) -> float | None:
    """Compute specificity-weighted overlap ratio, or None when either set is empty."""
    if not entities_a or not entities_b:
        return None
    sum_a = sum(_entity_specificity_weight(k) for k in entities_a)
    sum_b = sum(_entity_specificity_weight(k) for k in entities_b)
    denom = min(sum_a, sum_b)
    if denom <= 1e-6:
        return 0.0
    shared = entities_a & entities_b
    if not shared:
        return 0.0
    # Cap overlap at 0.35 when both sets only share broad countries
    numer = sum(_entity_specificity_weight(k) for k in shared)
    if all(k in BROAD_LOCATION_KEYS for k in shared) and denom < 1.0:
        return min(0.35, numer / max(1.0, denom))
    return min(1.0, numer / denom)


def compute_event_similarity(
    *,
    vec_a: np.ndarray,
    entities_a: set[str],
    time_a: datetime,
    centroid_k: np.ndarray,
    entities_k: set[str],
    time_k: datetime,
    core_entities_a: set[str] | None = None,
    core_entities_k: set[str] | None = None,
    first_seen_k: datetime | None = None,
    window_hours: float = 72.0,
    max_cluster_span_hours: float = 108.0,
    tau_hours: float = 36.0,
    min_cosine_floor: float = 0.68,
    zero_entity_min_cosine: float = 0.75,
) -> float:
    """Compute cross-lingual event similarity S(A, C_k) with entity-specificity & cosine guards."""
    t_a = time_a.astimezone(UTC) if time_a.tzinfo else time_a.replace(tzinfo=UTC)
    t_k = time_k.astimezone(UTC) if time_k.tzinfo else time_k.replace(tzinfo=UTC)
    delta_hours = abs((t_a - t_k).total_seconds()) / 3600.0
    if delta_hours > window_hours:
        return 0.0
    if first_seen_k is not None:
        t_first = (
            first_seen_k.astimezone(UTC)
            if first_seen_k.tzinfo
            else first_seen_k.replace(tzinfo=UTC)
        )
        if abs((t_a - t_first).total_seconds()) / 3600.0 > max_cluster_span_hours:
            return 0.0

    va = _l2_normalize(vec_a)
    ck = _l2_normalize(centroid_k)
    cosine = float(np.dot(va, ck))
    if not math.isfinite(cosine) or cosine < min_cosine_floor:
        return 0.0

    time_decay = math.exp(-delta_hours / max(1.0, tau_hours))
    ent_overlap = compute_weighted_entity_overlap(entities_a, entities_k)

    # Rescue headline-actor overlap diluted by body mentions when semantic/actor signal is strong
    if ent_overlap is not None and (core_entities_a or core_entities_k):
        specific_shared = (entities_a & entities_k) - BROAD_LOCATION_KEYS
        if cosine >= 0.74 or len(specific_shared) >= 2:
            candidates = [ent_overlap]
            if core_entities_a:
                c_all = compute_weighted_entity_overlap(core_entities_a, entities_k)
                if c_all is not None:
                    candidates.append(c_all)
            if core_entities_k:
                k_all = compute_weighted_entity_overlap(entities_a, core_entities_k)
                if k_all is not None:
                    candidates.append(k_all)
            if core_entities_a and core_entities_k:
                c_core = compute_weighted_entity_overlap(core_entities_a, core_entities_k)
                if c_core is not None:
                    candidates.append(c_core)
            ent_overlap = max(candidates)

    if ent_overlap is None:
        if cosine < zero_entity_min_cosine:
            return 0.0
        return round(0.88 * cosine + 0.12 * time_decay, 6)

    return round(0.70 * cosine + 0.20 * ent_overlap + 0.10 * time_decay, 6)


def evaluate_pairwise_clustering(
    gold_event_ids: list[str], pred_cluster_ids: list[str]
) -> tuple[float, float, float]:
    """Compute Pairwise (Precision, Recall, F1) over all N*(N-1)/2 article pairs."""
    n = len(gold_event_ids)
    if n != len(pred_cluster_ids) or n < 2:
        return 1.0, 1.0, 1.0

    tp = 0
    fp = 0
    fn = 0
    for i in range(n):
        gi = gold_event_ids[i]
        pi = pred_cluster_ids[i]
        for j in range(i + 1, n):
            same_gold = gi == gold_event_ids[j]
            same_pred = pi == pred_cluster_ids[j]
            if same_gold and same_pred:
                tp += 1
            elif not same_gold and same_pred:
                fp += 1
            elif same_gold and not same_pred:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


@dataclass
class _ActiveClusterState:
    id: UUID
    canonical_title_vi: str
    summary_vi: str | None
    primary_topic: str
    first_seen_at: datetime
    last_updated_at: datetime
    vi_article_count: int
    en_article_count: int
    sentiment_pos_count: int
    sentiment_neu_count: int
    sentiment_neg_count: int
    centroid: np.ndarray
    entity_keys: set[str] = field(default_factory=set)
    core_entity_keys: set[str] = field(default_factory=set)
    is_new: bool = False
    dirty: bool = False

    @property
    def total_articles(self) -> int:
        return self.vi_article_count + self.en_article_count


class EventClusteringService:
    """Online and batch cross-lingual 72h event clustering with Qdrant payload synchronization."""

    def __init__(
        self,
        settings: Settings | None = None,
        nlp_service: NLPInferenceProtocol | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._nlp_service = nlp_service
        self._external_qdrant = qdrant_client

    def _resolve_nlp(self) -> NLPInferenceProtocol:
        return self._nlp_service if self._nlp_service is not None else get_nlp_service()

    async def cluster_articles(
        self,
        session: AsyncSession,
        article_ids: list[UUID] | None = None,
        *,
        rebuild_all: bool = False,
        skip_qdrant: bool = False,
    ) -> ClusteringBatchStats:
        """Assign unclustered articles (or rebuild all chronologically) within 72h window."""
        stats = ClusteringBatchStats()

        if rebuild_all:
            # Explicit NULL reset works across both PostgreSQL and SQLite (even when FK pragma off)
            await session.execute(update(Article).values(cluster_id=None))
            await session.execute(delete(EventCluster))
            await session.flush()

        # Always process chronologically (published_at ASC, id ASC) for accurate timelines
        stmt = select(Article).order_by(Article.published_at.asc(), Article.id.asc())
        if article_ids is not None:
            if not article_ids:
                return stats
            stmt = stmt.where(Article.id.in_(article_ids))
        if not rebuild_all:
            stmt = stmt.where(Article.cluster_id.is_(None))

        target_articles = list((await session.scalars(stmt)).all())
        if not target_articles:
            if rebuild_all:
                await session.commit()
            return stats

        # Preload normalized entity keys & full entity objects for target articles in 1 SQL query
        t_ids = [a.id for a in target_articles]
        ent_rows = (
            await session.execute(
                select(
                    ArticleEntity.article_id,
                    ArticleEntity.mention_text,
                    ArticleEntity.confidence,
                    Entity.canonical_name,
                    Entity.normalized_key,
                    Entity.entity_type,
                )
                .join(Entity, Entity.id == ArticleEntity.entity_id)
                .where(ArticleEntity.article_id.in_(t_ids))
            )
        ).all()

        title_by_aid: dict[UUID, str] = {a.id: a.title.lower() for a in target_articles}
        art_entity_keys: dict[UUID, set[str]] = {aid: set() for aid in t_ids}
        art_core_keys: dict[UUID, set[str]] = {aid: set() for aid in t_ids}
        art_entity_objs: dict[UUID, list[ExtractedEntity]] = {aid: [] for aid in t_ids}
        for aid, mention, conf, cname, nkey, etype in ent_rows:
            nk_str = str(nkey)
            m_str = str(mention)
            c_str = str(cname)
            art_entity_keys[aid].add(nk_str)
            t_low = title_by_aid.get(aid, "")
            if m_str.lower() in t_low or c_str.lower() in t_low:
                art_core_keys[aid].add(nk_str)
            art_entity_objs[aid].append(
                ExtractedEntity(
                    mention_text=m_str,
                    canonical_name=c_str,
                    normalized_key=nk_str,
                    entity_type=etype,
                    confidence=float(conf),
                    is_curated=True,
                )
            )

        # Load existing active clusters overlapping the [min_t - 72h, max_t + 72h] window
        pub_times = [
            a.published_at.astimezone(UTC)
            if a.published_at.tzinfo
            else a.published_at.replace(tzinfo=UTC)
            for a in target_articles
        ]
        win_delta = timedelta(hours=self.settings.clustering_window_hours)
        min_window = min(pub_times) - win_delta
        max_window = max(pub_times) + win_delta

        existing_clusters = list(
            (
                await session.scalars(
                    select(EventCluster).where(
                        EventCluster.last_updated_at >= min_window,
                        EventCluster.first_seen_at <= max_window,
                    )
                )
            ).all()
        )

        existing_cids = [c.id for c in existing_clusters]
        cluster_ent_map: dict[UUID, set[str]] = {cid: set() for cid in existing_cids}
        cluster_core_map: dict[UUID, set[str]] = {cid: set() for cid in existing_cids}
        if existing_cids:
            c_ent_rows = (
                await session.execute(
                    select(
                        Article.cluster_id,
                        Article.title,
                        ArticleEntity.mention_text,
                        Entity.canonical_name,
                        Entity.normalized_key,
                    )
                    .join(ArticleEntity, ArticleEntity.article_id == Article.id)
                    .join(Entity, Entity.id == ArticleEntity.entity_id)
                    .where(Article.cluster_id.in_(existing_cids))
                )
            ).all()
            for cid, c_title, c_mention, c_cname, nkey in c_ent_rows:
                if cid is not None:
                    nk_s = str(nkey)
                    cluster_ent_map[cid].add(nk_s)
                    ct_low = str(c_title).lower()
                    if str(c_mention).lower() in ct_low or str(c_cname).lower() in ct_low:
                        cluster_core_map[cid].add(nk_s)

        active_pool: dict[UUID, _ActiveClusterState] = {}
        for c in existing_clusters:
            active_pool[c.id] = _ActiveClusterState(
                id=c.id,
                canonical_title_vi=c.canonical_title_vi,
                summary_vi=c.summary_vi,
                primary_topic=c.primary_topic,
                first_seen_at=c.first_seen_at.astimezone(UTC)
                if c.first_seen_at.tzinfo
                else c.first_seen_at.replace(tzinfo=UTC),
                last_updated_at=c.last_updated_at.astimezone(UTC)
                if c.last_updated_at.tzinfo
                else c.last_updated_at.replace(tzinfo=UTC),
                vi_article_count=c.vi_article_count,
                en_article_count=c.en_article_count,
                sentiment_pos_count=c.sentiment_pos_count,
                sentiment_neu_count=c.sentiment_neu_count,
                sentiment_neg_count=c.sentiment_neg_count,
                centroid=_l2_normalize(decode_embedding_bytes(c.centroid_embedding)),
                entity_keys=set(cluster_ent_map.get(c.id, set())),
                core_entity_keys=set(cluster_core_map.get(c.id, set())),
            )

        # Compute missing event_embeddings in batch if any legacy unenriched article lacks one
        missing_emb_arts = [
            a for a in target_articles if not a.event_embedding or len(a.event_embedding) != 4096
        ]
        if missing_emb_arts:
            nlp = self._resolve_nlp()
            rep_texts = [
                f"{a.title.strip()} — {(a.lead_excerpt or a.clean_content[:280]).strip()}".strip(
                    " —"
                )
                for a in missing_emb_arts
            ]
            embs = await asyncio.to_thread(nlp.embed_texts, rep_texts)
            for art_m, emb_m in zip(missing_emb_arts, embs, strict=True):
                art_m.event_embedding = encode_embedding_bytes(emb_m.dense)

        assignments: list[tuple[Article, UUID]] = []

        for article in target_articles:
            t_art = (
                article.published_at.astimezone(UTC)
                if article.published_at.tzinfo
                else article.published_at.replace(tzinfo=UTC)
            )
            if article.event_embedding is None:
                continue
            v_art = _l2_normalize(decode_embedding_bytes(article.event_embedding))
            e_art = art_entity_keys.get(article.id, set())
            c_art = art_core_keys.get(article.id, set())

            best_cid: UUID | None = None
            best_score = -1.0
            for cid, state in active_pool.items():
                score = compute_event_similarity(
                    vec_a=v_art,
                    entities_a=e_art,
                    time_a=t_art,
                    centroid_k=state.centroid,
                    entities_k=state.entity_keys,
                    time_k=state.last_updated_at,
                    core_entities_a=c_art,
                    core_entities_k=state.core_entity_keys,
                    first_seen_k=state.first_seen_at,
                    window_hours=self.settings.clustering_window_hours,
                    max_cluster_span_hours=self.settings.clustering_max_span_hours,
                    tau_hours=self.settings.clustering_time_decay_tau_hours,
                    min_cosine_floor=self.settings.clustering_min_cosine_floor,
                    zero_entity_min_cosine=self.settings.clustering_zero_entity_min_cosine,
                )
                if score > best_score:
                    best_score = score
                    best_cid = cid

            if best_cid is not None and best_score >= self.settings.clustering_score_threshold:
                st = active_pool[best_cid]
                prev_total = max(1, st.total_articles)
                st.centroid = _l2_normalize((prev_total * st.centroid + v_art) / (prev_total + 1))

                # Promote native Vietnamese headline when the first VI article joins an EN cluster
                if article.lang == "vi" and st.vi_article_count == 0:
                    st.canonical_title_vi = build_vietnamese_cluster_title(article.title, "vi")
                    stats.vi_titles_promoted += 1
                if article.lang == "vi" and not st.summary_vi and article.lead_excerpt:
                    st.summary_vi = article.lead_excerpt.strip()[:500]

                if article.lang == "vi":
                    st.vi_article_count += 1
                else:
                    st.en_article_count += 1

                if article.sentiment_label == "positive":
                    st.sentiment_pos_count += 1
                elif article.sentiment_label == "negative":
                    st.sentiment_neg_count += 1
                else:
                    st.sentiment_neu_count += 1

                if t_art < st.first_seen_at:
                    st.first_seen_at = t_art
                if t_art > st.last_updated_at:
                    st.last_updated_at = t_art
                st.entity_keys.update(e_art)
                st.core_entity_keys.update(c_art)
                st.dirty = True

                assignments.append((article, best_cid))
                stats.clusters_merged += 1
            else:
                new_cid = uuid4()
                canon_vi = build_vietnamese_cluster_title(
                    article.title, article.lang, art_entity_objs.get(article.id)
                )
                summary_vi = (
                    article.lead_excerpt.strip()[:500]
                    if (article.lang == "vi" and article.lead_excerpt)
                    else None
                )
                new_state = _ActiveClusterState(
                    id=new_cid,
                    canonical_title_vi=canon_vi,
                    summary_vi=summary_vi,
                    primary_topic=article.topic,
                    first_seen_at=t_art,
                    last_updated_at=t_art,
                    vi_article_count=1 if article.lang == "vi" else 0,
                    en_article_count=1 if article.lang == "en" else 0,
                    sentiment_pos_count=1 if article.sentiment_label == "positive" else 0,
                    sentiment_neu_count=1 if article.sentiment_label == "neutral" else 0,
                    sentiment_neg_count=1 if article.sentiment_label == "negative" else 0,
                    centroid=v_art,
                    entity_keys=set(e_art),
                    core_entity_keys=set(c_art),
                    is_new=True,
                    dirty=True,
                )
                active_pool[new_cid] = new_state
                assignments.append((article, new_cid))
                stats.clusters_created += 1

            stats.articles_processed += 1

        # Persist EventClusters FIRST inside SAVEPOINT so FK targets exist before Article UPDATEs.
        # Lock merged existing clusters in deterministic UUID order (FOR UPDATE on PostgreSQL) and
        # recompute counters from authoritative Article rows so concurrent retention cleanup (A-T16)
        # never produces lost updates, deadlocks, or FK errors on deleted clusters.
        dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
        final_assignments: list[tuple[Article, UUID]] = []

        async with session.begin_nested():
            merged_existing_cids = sorted(
                cid for cid, st in active_pool.items() if st.dirty and not st.is_new
            )
            locked_existing: dict[UUID, EventCluster] = {}
            if merged_existing_cids:
                cl_lock_stmt = (
                    select(EventCluster)
                    .where(EventCluster.id.in_(merged_existing_cids))
                    .order_by(EventCluster.id.asc())
                    .execution_options(populate_existing=True)
                )
                if dialect == "postgresql":
                    cl_lock_stmt = cl_lock_stmt.with_for_update()
                for cl_row in (await session.scalars(cl_lock_stmt)).all():
                    locked_existing[cl_row.id] = cl_row

            for cid, st in active_pool.items():
                if not st.dirty or not st.is_new:
                    continue
                session.add(
                    EventCluster(
                        id=cid,
                        canonical_title_vi=st.canonical_title_vi,
                        summary_vi=st.summary_vi,
                        primary_topic=st.primary_topic,
                        first_seen_at=st.first_seen_at,
                        last_updated_at=st.last_updated_at,
                        vi_article_count=st.vi_article_count,
                        en_article_count=st.en_article_count,
                        sentiment_pos_count=st.sentiment_pos_count,
                        sentiment_neu_count=st.sentiment_neu_count,
                        sentiment_neg_count=st.sentiment_neg_count,
                        centroid_embedding=encode_embedding_bytes(st.centroid.tolist()),
                    )
                )

            remapped_deleted: dict[UUID, UUID] = {}
            deleted_groups: dict[UUID, list[Article]] = {}
            for art_obj, assigned_cid in assignments:
                st = active_pool[assigned_cid]
                if not st.is_new and assigned_cid not in locked_existing:
                    deleted_groups.setdefault(assigned_cid, []).append(art_obj)

            for old_cid, grp_arts in deleted_groups.items():
                fresh_cid = uuid4()
                remapped_deleted[old_cid] = fresh_cid
                vi_grp = [a for a in grp_arts if a.lang == "vi"]
                en_grp = [a for a in grp_arts if a.lang == "en"]
                lead = vi_grp[0] if vi_grp else grp_arts[0]
                canon_vi = build_vietnamese_cluster_title(
                    lead.title, lead.lang, art_entity_objs.get(lead.id)
                )
                sum_vi = (
                    lead.lead_excerpt.strip()[:500]
                    if (lead.lang == "vi" and lead.lead_excerpt)
                    else None
                )
                pub_dts = [
                    a.published_at.astimezone(UTC)
                    if a.published_at.tzinfo
                    else a.published_at.replace(tzinfo=UTC)
                    for a in grp_arts
                ]
                vecs = [
                    _l2_normalize(decode_embedding_bytes(a.event_embedding))
                    for a in grp_arts
                    if a.event_embedding is not None and len(a.event_embedding) == 4096
                ]
                centroid_arr = (
                    _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
                    if vecs
                    else active_pool[old_cid].centroid
                )
                session.add(
                    EventCluster(
                        id=fresh_cid,
                        canonical_title_vi=canon_vi,
                        summary_vi=sum_vi,
                        primary_topic=lead.topic,
                        first_seen_at=min(pub_dts),
                        last_updated_at=max(pub_dts),
                        vi_article_count=len(vi_grp),
                        en_article_count=len(en_grp),
                        sentiment_pos_count=sum(
                            1 for a in grp_arts if a.sentiment_label == "positive"
                        ),
                        sentiment_neu_count=sum(
                            1 for a in grp_arts if a.sentiment_label == "neutral"
                        ),
                        sentiment_neg_count=sum(
                            1 for a in grp_arts if a.sentiment_label == "negative"
                        ),
                        centroid_embedding=encode_embedding_bytes(centroid_arr.tolist()),
                    )
                )
                stats.clusters_created += 1

            await session.flush()

            for art_obj, assigned_cid in assignments:
                target_cid = remapped_deleted.get(assigned_cid, assigned_cid)
                art_obj.cluster_id = target_cid
                final_assignments.append((art_obj, target_cid))
            await session.flush()

            if locked_existing:
                locked_cids = list(locked_existing.keys())
                all_cluster_arts = list(
                    (
                        await session.scalars(
                            select(Article)
                            .where(Article.cluster_id.in_(locked_cids))
                            .order_by(Article.published_at.asc(), Article.id.asc())
                        )
                    ).all()
                )
                arts_by_cid: dict[UUID, list[Article]] = {cid: [] for cid in locked_cids}
                for a_row in all_cluster_arts:
                    if a_row.cluster_id is not None and a_row.cluster_id in arts_by_cid:
                        arts_by_cid[a_row.cluster_id].append(a_row)

                for cid, row in locked_existing.items():
                    members = arts_by_cid.get(cid, [])
                    st = active_pool[cid]
                    if not members:
                        row.canonical_title_vi = st.canonical_title_vi
                        row.summary_vi = st.summary_vi
                        row.first_seen_at = st.first_seen_at
                        row.last_updated_at = st.last_updated_at
                        row.vi_article_count = st.vi_article_count
                        row.en_article_count = st.en_article_count
                        row.sentiment_pos_count = st.sentiment_pos_count
                        row.sentiment_neu_count = st.sentiment_neu_count
                        row.sentiment_neg_count = st.sentiment_neg_count
                        row.centroid_embedding = encode_embedding_bytes(st.centroid.tolist())
                        continue

                    vi_m = [a for a in members if a.lang == "vi"]
                    en_m = [a for a in members if a.lang == "en"]
                    row.vi_article_count = len(vi_m)
                    row.en_article_count = len(en_m)
                    row.sentiment_pos_count = sum(
                        1 for a in members if a.sentiment_label == "positive"
                    )
                    row.sentiment_neu_count = sum(
                        1 for a in members if a.sentiment_label == "neutral"
                    )
                    row.sentiment_neg_count = sum(
                        1 for a in members if a.sentiment_label == "negative"
                    )
                    pub_dts = [
                        a.published_at.astimezone(UTC)
                        if a.published_at.tzinfo
                        else a.published_at.replace(tzinfo=UTC)
                        for a in members
                    ]
                    row.first_seen_at = min(pub_dts)
                    row.last_updated_at = max(pub_dts)
                    if vi_m:
                        lead_vi = vi_m[0]
                        row.canonical_title_vi = build_vietnamese_cluster_title(lead_vi.title, "vi")
                        if lead_vi.lead_excerpt:
                            row.summary_vi = lead_vi.lead_excerpt.strip()[:500]
                    else:
                        row.canonical_title_vi = st.canonical_title_vi
                        row.summary_vi = st.summary_vi

                    vecs = [
                        _l2_normalize(decode_embedding_bytes(a.event_embedding))
                        for a in members
                        if a.event_embedding is not None and len(a.event_embedding) == 4096
                    ]
                    if vecs:
                        mean_c = _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
                        row.centroid_embedding = encode_embedding_bytes(mean_c.tolist())
                    else:
                        row.centroid_embedding = encode_embedding_bytes(st.centroid.tolist())

            await session.flush()

        await session.commit()

        # Synchronize cluster_id payload onto all corresponding Qdrant chunk points
        if not skip_qdrant and final_assignments:
            own_qdrant = False
            qdrant: AsyncQdrantClient
            if self._external_qdrant is not None:
                qdrant = self._external_qdrant
            else:
                qdrant = AsyncQdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key or None,
                    timeout=15,
                    check_compatibility=False,
                )
                own_qdrant = True

            try:
                await ensure_qdrant_collection(qdrant, self.settings.qdrant_collection)
                # Group articles by assigned cluster_id to minimize Qdrant set_payload round-trips!
                by_cluster: dict[str, list[str]] = {}
                for art_obj, assigned_cid in final_assignments:
                    by_cluster.setdefault(str(assigned_cid), []).append(str(art_obj.id))

                cluster_groups = list(by_cluster.items())
                total_groups = len(cluster_groups)
                for g_idx, (cid_str, aid_strs) in enumerate(cluster_groups):
                    try:
                        await qdrant.set_payload(
                            collection_name=self.settings.qdrant_collection,
                            payload={"cluster_id": cid_str},
                            points=Filter(
                                must=[
                                    FieldCondition(
                                        key="article_id",
                                        match=MatchAny(any=aid_strs),
                                    )
                                ]
                            ),
                            wait=(g_idx == total_groups - 1),
                        )
                        stats.qdrant_articles_synced += len(aid_strs)
                    except Exception as exc:
                        stats.errors[cid_str] = f"{type(exc).__name__}: {exc}"
                        logger.warning(
                            "qdrant_cluster_payload_sync_failed",
                            cluster_id=cid_str,
                            error=str(exc),
                        )
            finally:
                if own_qdrant:
                    await qdrant.close()

        return stats
