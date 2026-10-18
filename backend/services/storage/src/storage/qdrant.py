"""Qdrant implementation of the memory store."""

from __future__ import annotations

import logging
import re
import warnings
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

_local_clients: dict[str, AsyncQdrantClient] = {}


def _get_local_async_client(path: str) -> AsyncQdrantClient:
    """Return a shared AsyncQdrantClient for a given local path to avoid file lock conflicts."""
    existing = _local_clients.get(path)
    if existing is not None:
        inner = getattr(existing, "_client", None)
        if getattr(inner, "closed", False):
            _local_clients.pop(path, None)
            existing = None
    if existing is None:
        _local_clients[path] = AsyncQdrantClient(path=path)
    return _local_clients[path]


def _build_user_id_condition(user_id: str) -> Filter | FieldCondition:
    """Build user_id condition supporting both exact match and speaker-suffixed user_id (e.g. locomo_eval_conv_26_caroline)."""
    match = re.match(r"^(locomo_eval_conv[_\d]+)_(.+)$", user_id, re.IGNORECASE)
    if match:
        base_user_id = match.group(1)
        spk_raw = match.group(2).replace("_", " ")
        spk_variants = list({spk_raw, spk_raw.capitalize(), spk_raw.title()})
        return Filter(
            should=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                Filter(
                    must=[
                        FieldCondition(key="user_id", match=MatchValue(value=base_user_id)),
                        Filter(
                            should=[
                                FieldCondition(key="metadata.speaker", match=MatchAny(any=spk_variants)),
                                FieldCondition(key="speaker", match=MatchAny(any=spk_variants)),
                            ]
                        ),
                    ]
                ),
            ]
        )
    return FieldCondition(key="user_id", match=MatchValue(value=user_id))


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

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        collection_name: str = "memories",
        embedding_dimension: int = 1536,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif path is not None:
            self._client = _get_local_async_client(path)
        elif url is not None:
            self._client = AsyncQdrantClient(url=url, api_key=api_key, timeout=60)
        else:
            raise ValueError("Either 'url', 'path', or 'client' must be provided for QdrantMemoryStore.")
        self._collection_name = collection_name
        self._embedding_dimension = embedding_dimension
        self._initialized: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantMemoryStore:
        """Construct a QdrantMemoryStore from application settings."""
        if settings.qdrant_mode == "local":
            client = _get_local_async_client(settings.qdrant_local_path)
            return cls(
                path=settings.qdrant_local_path,
                collection_name=settings.qdrant_collection_name,
                embedding_dimension=settings.embedding_dimension,
                client=client,
            )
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
        if self._initialized:
            return
        collections = await self._client.get_collections()
        existing = {c.name for c in collections.collections}

        # Fallback check: if collection is 'eidetic_memories' but 'locomo_eval' exists and has points, use 'locomo_eval'
        if self._collection_name == "eidetic_memories" and "locomo_eval" in existing:
            if "eidetic_memories" not in existing:
                self._collection_name = "locomo_eval"
            else:
                info_default = await self._client.get_collection("eidetic_memories")
                if getattr(info_default, "points_count", 0) == 0:
                    info_locomo = await self._client.get_collection("locomo_eval")
                    if getattr(info_locomo, "points_count", 0) > 0:
                        self._collection_name = "locomo_eval"

        if self._collection_name not in existing:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for field, schema in [
                    ("user_id", "keyword"),
                    ("content", "text"),
                    ("metadata.speaker", "keyword"),
                    ("session_id", "keyword"),
                ]:
                    try:
                        await self._client.create_payload_index(
                            collection_name=self._collection_name,
                            field_name=field,
                            field_schema=schema,
                        )
                    except Exception:
                        pass
            logger.info("Created Qdrant collection '%s'", self._collection_name)
        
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
        self._initialized = True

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
        user_cond = _build_user_id_condition(user_id)
        must_conditions: list = [user_cond] if isinstance(user_cond, FieldCondition) else [user_cond]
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
        payload_user_id = payload.get("user_id")
        if payload_user_id != user_id:
            # Check if user_id is a speaker-suffixed ID (e.g., locomo_eval_conv_26_caroline vs locomo_eval_conv_26)
            match = re.match(r"^(locomo_eval_conv[_\d]+)_(.+)$", user_id, re.IGNORECASE)
            if match:
                base_user_id = match.group(1)
                spk_raw = match.group(2).replace("_", " ").lower()
                payload_spk = str(payload.get("metadata", {}).get("speaker") or payload.get("speaker") or "").lower()
                if payload_user_id != base_user_id or payload_spk != spk_raw:
                    return None
            else:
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
        user_cond = _build_user_id_condition(user_id)
        must_conditions: list = [user_cond] if isinstance(user_cond, FieldCondition) else [user_cond]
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

