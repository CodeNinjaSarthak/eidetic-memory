"""Semantic memory retrieval with optional importance-based re-ranking."""

import asyncio
import logging
import time

import httpx

from llm.embeddings.base import AbstractEmbeddingService
from retrieval.bm25 import BM25Index
from storage.base import AbstractMemoryStore
from storage.models import MemoryFact

from typing import Literal

logger = logging.getLogger(__name__)

RetrievalMode = Literal["flat", "speaker"]


class JinaRateLimiter:
    """Dynamic adaptive rate limiter for Jina Reranker API calls.

    Starts at initial_rpm, backs off 20% per 429, and recovers 5% per 60s of clean success.
    Shared as a module-level singleton so all concurrent callers respect one limit.
    """

    _BACKOFF_FACTOR = 1.25
    _RECOVERY_FACTOR = 0.95
    _RECOVERY_WINDOW_SECS = 60.0
    _STATUS_INTERVAL = 50

    def __init__(self, initial_rpm: float = 60.0) -> None:
        self._initial_interval = 60.0 / initial_rpm
        self._current_interval = self._initial_interval
        self._lock = asyncio.Lock()
        self._last_call_time: float = 0.0
        self._total_429s: int = 0
        self._success_streak_start: float | None = None
        self._query_count: int = 0

    @property
    def effective_rpm(self) -> float:
        """Current effective requests-per-minute."""
        return 60.0 / self._current_interval

    async def throttle(self) -> None:
        """Block until the current inter-call interval has elapsed since the last call."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_time
            if elapsed < self._current_interval:
                await asyncio.sleep(self._current_interval - elapsed)
            self._last_call_time = time.monotonic()

    async def on_success(self) -> None:
        """Record a successful call; triggers gradual upward recovery after 60s of clean runs."""
        async with self._lock:
            self._query_count += 1
            now = time.monotonic()

            if self._success_streak_start is None:
                self._success_streak_start = now
            elif now - self._success_streak_start >= self._RECOVERY_WINDOW_SECS:
                new_interval = max(
                    self._initial_interval,
                    self._current_interval * self._RECOVERY_FACTOR,
                )
                if new_interval < self._current_interval:
                    self._current_interval = new_interval
                    logger.info(
                        "Jina rate limiter recovering: %.1f RPM effective (interval %.2fs)",
                        self.effective_rpm,
                        self._current_interval,
                    )
                self._success_streak_start = now

            if self._query_count % self._STATUS_INTERVAL == 0:
                logger.info(
                    "Rate limiter status: %.1f RPM effective, %d 429s total",
                    self.effective_rpm,
                    self._total_429s,
                )

    async def on_rate_limit(self) -> None:
        """Record a 429 hit; lowers the rate by 20% and resets the recovery streak."""
        async with self._lock:
            self._total_429s += 1
            self._current_interval *= self._BACKOFF_FACTOR
            self._success_streak_start = None
            logger.warning(
                "Jina 429 received — new rate: %.1f RPM effective (interval %.2fs), total 429s: %d",
                self.effective_rpm,
                self._current_interval,
                self._total_429s,
            )


_jina_rate_limiter = JinaRateLimiter(initial_rpm=60.0)


def _has_importance_scores(facts: list[MemoryFact]) -> bool:
    """Return True if every fact has a non-None importance_score."""
    return all(fact.importance_score is not None for fact in facts)


class MemoryRetriever:
    """Embeds a query, searches the vector store, and optionally re-ranks by importance."""

    def __init__(
        self,
        store: AbstractMemoryStore,
        embedding_service: AbstractEmbeddingService,
        top_k: int = 5,
        rerank_by_importance: bool = True,
        jina_api_key: str | None = None,
        reranker_fetch_multiplier: int = 3,
        mode: RetrievalMode = "flat",
    ) -> None:
        self._store = store
        self._embedding_service = embedding_service
        self._top_k = top_k
        self._rerank_by_importance = rerank_by_importance
        self._jina_api_key = jina_api_key
        self._reranker_fetch_multiplier = reranker_fetch_multiplier
        self._mode: RetrievalMode = mode

    async def _jina_rerank(
        self,
        query: str,
        facts: list[MemoryFact],
        top_k: int,
    ) -> list[MemoryFact]:
        """Rerank facts using Jina Reranker API, return top_k."""
        if not facts:
            return facts

        documents = [f.content for f in facts]
        max_retries = 5
        base_delay = 2.0

        for attempt in range(max_retries):
            try:
                await _jina_rate_limiter.throttle()
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        "https://api.jina.ai/v1/rerank",
                        headers={
                            "Authorization": f"Bearer {self._jina_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": "jina-reranker-v2-base-multilingual",
                            "query": query,
                            "documents": documents,
                            "top_n": top_k,
                        },
                    )
                    if response.status_code == 429:
                        await _jina_rate_limiter.on_rate_limit()
                        wait = base_delay * (2 ** attempt)
                        logger.warning(
                            "Jina rate limit hit, retrying in %.1fs (attempt %d/%d)",
                            wait, attempt + 1, max_retries,
                        )
                        await asyncio.sleep(wait)
                        continue
                    response.raise_for_status()
                    data = response.json()
                    reranked = []
                    for result in data["results"]:
                        reranked.append(facts[result["index"]])
                    await _jina_rate_limiter.on_success()
                    return reranked
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    logger.warning("Jina quota exhausted (403), falling back to vector order permanently")
                    self._jina_api_key = None
                    return facts[:top_k]
                if attempt == max_retries - 1:
                    logger.error("Jina reranker failed after %d attempts, falling back to vector order", max_retries)
                    return facts[:top_k]
                raise

        logger.error("Jina reranker exhausted retries, falling back to vector order")
        return facts[:top_k]

    async def _execute_retrieval(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | None = None,
    ) -> list[MemoryFact]:
        """Internal retrieval pipeline: embed query, search store (optionally speaker-filtered), and re-rank."""
        effective_top_k = top_k if top_k is not None else self._top_k
        fetch_k = (
            effective_top_k * self._reranker_fetch_multiplier
            if self._jina_api_key
            else effective_top_k
        )

        query_embedding = await self._embedding_service.embed(query)

        facts = await self._store.search(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=fetch_k,
            speaker=speaker,
        )

        if self._rerank_by_importance and _has_importance_scores(facts):
            facts.sort(key=lambda f: f.importance_score, reverse=True)  # type: ignore[arg-type]

        if self._jina_api_key:
            facts = await self._jina_rerank(query, facts, effective_top_k)

        return facts[:effective_top_k]

    async def retrieve_flat(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
    ) -> list[MemoryFact]:
        """Perform flat semantic retrieval over all user memories without speaker filtering."""
        return await self._execute_retrieval(
            query=query,
            user_id=user_id,
            top_k=top_k,
            speaker=None,
        )

    async def retrieve_for_speaker(
        self,
        query: str,
        user_id: str,
        speaker: str,
        top_k: int | None = None,
    ) -> list[MemoryFact]:
        """Perform speaker-filtered semantic retrieval."""
        return await self._execute_retrieval(
            query=query,
            user_id=user_id,
            top_k=top_k,
            speaker=speaker,
        )

    async def retrieve_bm25(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | None = None,
    ) -> list[MemoryFact]:
        """Perform BM25 lexical retrieval over user memories, optionally filtered by speaker."""
        effective_top_k = top_k if top_k is not None else self._top_k
        facts = await self._store.list(user_id=user_id, speaker=speaker)
        index = BM25Index(facts)
        return index.search(query=query, top_k=effective_top_k)

    async def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | None = None,
        mode: RetrievalMode | None = None,
    ) -> list[MemoryFact]:
        """Embed the query, search for similar facts, and optionally re-rank.

        Args:
            query: The natural-language query to search for.
            user_id: Scope the search to this user's memories.
            top_k: Override the instance default for number of results.
            speaker: Optional speaker filter.
            mode: Retrieval mode override ('flat' or 'speaker').

        Returns:
            A list of MemoryFact instances ordered by relevance.
        """
        effective_mode = mode or self._mode
        if effective_mode == "speaker" or speaker is not None:
            if speaker is None:
                raise ValueError("speaker must be provided when mode is 'speaker'")
            return await self.retrieve_for_speaker(
                query=query, user_id=user_id, speaker=speaker, top_k=top_k
            )
        return await self.retrieve_flat(query=query, user_id=user_id, top_k=top_k)
