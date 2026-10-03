"""Qdrant implementation of the memory store."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import Settings

from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from storage.base import AbstractMemoryStore
from storage.models import MemoryFact, MemorySearchResult

logger = logging.getLogger(__name__)


def _build_speaker_condition(speaker: str | Sequence[str]) -> FieldCondition | None:
    if isinstance(speaker, str):
        return FieldCondition(key="metadata.speaker", match=MatchValue(value=speaker))
    if isinstance(speaker, (list, tuple, set)):
        spk_list = [str(s) for s in speaker if s]
        if len(spk_list) == 1:
            return FieldCondition(key="metadata.speaker", match=MatchValue(value=spk_list[0]))
        if len(spk_list) > 1:
            return FieldCondition(key="metadata.speaker", match=MatchAny(any=spk_list))
    return None


class QdrantMemoryStore(AbstractMemoryStore):
    """Memory store backed by a Qdrant vector database."""

    _initialized: bool = False

    def __init__(
        self,
        url: str,
        api_key: str | None = None,
        collection_name: str = "memories",
        embedding_dimension: int = 1536,
    ) -> None:
        self._client = AsyncQdrantClient(url=url, api_key=api_key, timeout=60)
        self._collection_name = collection_name
        self._embedding_dimension = embedding_dimension

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantMemoryStore:
        """Construct a QdrantMemoryStore from application settings."""
        return cls(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None,
            collection_name=settings.qdrant_collection_name,
            embedding_dimension=settings.embedding_dimension,
        )

    async def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""
        if QdrantMemoryStore._initialized:
            return
        collections = await self._client.get_collections()
        existing = {c.name for c in collections.collections}
        if self._collection_name not in existing:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="user_id",
                field_schema="keyword",
            )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="content",
                field_schema="text",
            )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="metadata.speaker",
                field_schema="keyword",
            )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="session_id",
                field_schema="keyword",
            )
            logger.info("Created Qdrant collection '%s'", self._collection_name)
        else:
            info = await self._client.get_collection(self._collection_name)
            existing_dim = None
            params = getattr(info.config, "params", None)
            vec_params = getattr(params, "vectors", None)
            if vec_params is not None:
                size_val = getattr(vec_params, "size", None)
                if isinstance(size_val, int):
                    existing_dim = size_val
                elif isinstance(vec_params, dict):
                    default_vec = vec_params.get("") or (next(iter(vec_params.values())) if vec_params else None)
                    if default_vec is not None:
                        size_val = getattr(default_vec, "size", None)
                        if isinstance(size_val, int):
                            existing_dim = size_val
            if existing_dim is not None and existing_dim != self._embedding_dimension:
                raise ValueError(
                    f"Qdrant collection '{self._collection_name}' has vector dimension {existing_dim}, "
                    f"but the configured embedding dimension is {self._embedding_dimension}. "
                    f"The collection must be recreated/re-ingested for the new embedding model rather than mixing vector spaces."
                )
        QdrantMemoryStore._initialized = True

    async def upsert(self, fact: MemoryFact) -> None:
        """Insert or update a memory fact in Qdrant."""
        if fact.embedding is None:
            raise ValueError("Cannot upsert a MemoryFact without an embedding.")

        await self._ensure_collection()
        point = PointStruct(
            id=fact.id,
            vector=fact.embedding,
            payload=fact.to_qdrant_payload(),
        )
        await self._client.upsert(
            collection_name=self._collection_name,
            points=[point],
        )

    async def search_scored(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        """Search for similar facts belonging to a user, returning facts with vector similarity scores."""
        await self._ensure_collection()
        must_conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        if speaker is not None:
            spk_cond = _build_speaker_condition(speaker)
            if spk_cond is not None:
                must_conditions.append(spk_cond)
        if session_id is not None:
            must_conditions.append(
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            )

        results = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            query_filter=Filter(must=must_conditions),
            limit=top_k,
        )
        return [
            MemorySearchResult(fact=MemoryFact(**point.payload), score=float(point.score))
            for point in results.points
        ]

    async def search(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Search for similar facts belonging to a user."""
        scored = await self.search_scored(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=top_k,
            speaker=speaker,
            session_id=session_id,
        )
        return [item.fact for item in scored]


    async def get(self, memory_id: str, user_id: str) -> MemoryFact | None:
        """Retrieve a single fact by id if it belongs to the given user."""
        await self._ensure_collection()
        points = await self._client.retrieve(
            collection_name=self._collection_name,
            ids=[memory_id],
        )
        if not points:
            return None
        payload = points[0].payload
        if payload.get("user_id") != user_id:
            return None
        return MemoryFact(**payload)

    async def delete(self, memory_id: str, user_id: str) -> None:
        """Delete a fact by id. No-op if the fact does not exist."""
        await self._ensure_collection()
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=[memory_id]),
        )

    async def list(
        self,
        user_id: str,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Retrieve payloads for user's memories without vector search, filtered by speaker/session_id."""
        await self._ensure_collection()
        must_conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        if speaker is not None:
            spk_cond = _build_speaker_condition(speaker)
            if spk_cond is not None:
                must_conditions.append(spk_cond)
        if session_id is not None:
            must_conditions.append(
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            )

        facts: list[MemoryFact] = []
        offset = None
        while True:
            results, next_offset = await self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=Filter(must=must_conditions),
                offset=offset,
                limit=100,
            )
            facts.extend(MemoryFact(**point.payload) for point in results)
            if next_offset is None:
                break
            offset = next_offset
        facts.sort(key=lambda f: f.created_at, reverse=True)
        return facts

    async def list_all(self, user_id: str) -> list[MemoryFact]:
        """Return all facts for a user, ordered by created_at descending."""
        return await self.list(user_id=user_id)

