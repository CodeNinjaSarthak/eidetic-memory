"""Abstract base class defining the memory store contract."""

from __future__ import annotations

from abc import ABC, abstractmethod


from collections.abc import Sequence

from storage.models import MemoryFact, MemorySearchResult


class AbstractMemoryStore(ABC):
    """Interface for all memory storage backends.

    Implementations must provide async CRUD and search operations
    for MemoryFact instances, scoped by user_id.
    """

    @abstractmethod
    async def upsert(self, fact: MemoryFact) -> None:
        """Insert or update a memory fact.

        If a fact with the same id already exists, it is overwritten.
        """

    @abstractmethod
    async def search(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Return the top-k most similar facts for a user by embedding similarity, optionally filtered by speaker or session_id."""

    @abstractmethod
    async def search_scored(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        """Return the top-k most similar facts for a user by embedding similarity with similarity scores."""

    @abstractmethod
    async def get(self, memory_id: str, user_id: str) -> MemoryFact | None:
        """Retrieve a single fact by id, or None if not found or user_id doesn't match."""

    @abstractmethod
    async def delete(self, memory_id: str, user_id: str) -> None:
        """Delete a fact by id. No-op if the fact does not exist."""

    @abstractmethod
    async def list(
        self,
        user_id: str,
        speaker: str | Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[MemoryFact]:
        """Return facts for a user, optionally filtered by speaker or session_id."""

    @abstractmethod
    async def list_all(self, user_id: str) -> list[MemoryFact]:
        """Return all facts for a user, ordered by created_at descending."""

    async def list_speakers(self, user_id: str) -> list[str]:
        """Return distinct non-null speaker names for a given user."""
        facts = await self.list_all(user_id)
        speakers: set[str] = set()
        for fact in facts:
            if isinstance(fact.metadata, dict):
                spk = fact.metadata.get("speaker")
                if spk and isinstance(spk, str):
                    speakers.add(spk)
        return sorted(list(speakers))


