from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    SparseVectorParams,
    VectorParams,
)

REQUIRED_PAYLOAD_INDEXES: dict[str, PayloadSchemaType] = {
    "retain_until_ts": PayloadSchemaType.INTEGER,
    "retention_tier": PayloadSchemaType.KEYWORD,
    "article_id": PayloadSchemaType.UUID,
    "published_at_ts": PayloadSchemaType.INTEGER,
    "lang": PayloadSchemaType.KEYWORD,
    "topic": PayloadSchemaType.KEYWORD,
    "sentiment_label": PayloadSchemaType.KEYWORD,
    "entities_normalized": PayloadSchemaType.KEYWORD,
    "cluster_id": PayloadSchemaType.UUID,
}


def _schema_type_str(schema_type: Any) -> str:
    val = getattr(schema_type, "value", schema_type)
    return str(val).lower()


async def ensure_qdrant_collection(
    client: AsyncQdrantClient,
    collection_name: str,
) -> bool:
    """Ensure the hybrid dense+sparse Qdrant collection and payload indexes exist.

    Recreates any payload index whose data_type differs from REQUIRED_PAYLOAD_INDEXES.
    Returns True if the collection was newly created, False if it already existed.
    """
    created = False
    exists = await client.collection_exists(collection_name=collection_name)
    if not exists:
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=1024, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )
        created = True

    info = await client.get_collection(collection_name=collection_name)

    for field_name, field_schema in REQUIRED_PAYLOAD_INDEXES.items():
        existing_info = info.payload_schema.get(field_name)
        target_type = _schema_type_str(field_schema)
        if existing_info is None:
            await client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )
        elif _schema_type_str(existing_info.data_type) != target_type:
            await client.delete_payload_index(
                collection_name=collection_name,
                field_name=field_name,
            )
            await client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    return created


async def inspect_qdrant_collection(
    client: AsyncQdrantClient,
    collection_name: str,
) -> dict[str, Any]:
    """Return status, vector configuration, and payload index info for a Qdrant collection."""
    exists = await client.collection_exists(collection_name=collection_name)
    if not exists:
        return {
            "exists": False,
            "collection_name": collection_name,
            "status": "missing",
            "vectors": [],
            "sparse_vectors": [],
            "payload_indexes": [],
            "payload_index_types": {},
            "points_count": 0,
        }

    info = await client.get_collection(collection_name=collection_name)
    vectors_cfg = info.config.params.vectors
    vector_names = list(vectors_cfg.keys()) if isinstance(vectors_cfg, dict) else ["default"]
    sparse_cfg = info.config.params.sparse_vectors
    sparse_names = list(sparse_cfg.keys()) if isinstance(sparse_cfg, dict) else []
    index_types = {k: _schema_type_str(v.data_type) for k, v in sorted(info.payload_schema.items())}

    return {
        "exists": True,
        "collection_name": collection_name,
        "status": str(info.status),
        "vectors": sorted(vector_names),
        "sparse_vectors": sorted(sparse_names),
        "payload_indexes": sorted(info.payload_schema.keys()),
        "payload_index_types": index_types,
        "points_count": info.points_count or 0,
    }
