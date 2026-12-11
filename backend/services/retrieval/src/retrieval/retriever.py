import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import httpx

from llm.embeddings.base import AbstractEmbeddingService
from retrieval.bm25 import BM25Index, BM25SearchResult
from retrieval.config import RetrievalConfig, RetrievalResult
from retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    AbstractReranker,
    CrossEncoderReranker,
)
from retrieval.speaker_router import (
    AdaptiveRetrievalResult,
    RoutingDecision,
    route_speaker_query,
)
from retrieval.temporal import (
    compute_session_temporal_score,
    normalize_datetime,
    parse_datetime_str,
)
from storage.base import AbstractMemoryStore
from storage.models import MemoryFact, MemorySearchResult

logger = logging.getLogger(__name__)

RetrievalMode = Literal["flat", "speaker"]

NEUTRAL_SPEAKER_SCORE: float = 0.5


from collections.abc import Sequence


def compute_speaker_score(
    candidate_speaker: str | None,
    target_speaker: str | Sequence[str] | set[str] | None,
) -> float:
    """Compute soft speaker relevance score (1.0 for match in target_speaker set, 0.0 for mismatch, 0.5 for neutral/missing)."""
    if target_speaker is None or candidate_speaker is None:
        return NEUTRAL_SPEAKER_SCORE

    if isinstance(target_speaker, str):
        target_set = {target_speaker}
    else:
        target_set = {str(s) for s in target_speaker if s}

    if not target_set:
        return NEUTRAL_SPEAKER_SCORE

    if candidate_speaker in target_set:
        return 1.0
    return 0.0


@dataclass
class _FusedCandidate:
    """Internal candidate structure holding branch and fused scores."""

    memory_id: str
    fact: MemoryFact
    semantic_score: float = 0.0
    bm25_score: float = 0.0
    temporal_score: float = 0.0
    speaker_score: float = 0.0
    normalized_semantic_score: float = 0.0
    normalized_bm25_score: float = 0.0
    fused_score: float = 0.0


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
    """Embeds a query, searches the vector store, and optionally re-ranks by importance or cross-encoder."""

    def __init__(
        self,
        store: AbstractMemoryStore,
        embedding_service: AbstractEmbeddingService,
        top_k: int = 5,
        rerank_by_importance: bool = True,
        jina_api_key: str | None = None,
        reranker_fetch_multiplier: int = 3,
        mode: RetrievalMode = "flat",
        reranker: AbstractReranker | None = None,
    ) -> None:
        self._store = store
        self._embedding_service = embedding_service
        self._top_k = top_k
        self._rerank_by_importance = rerank_by_importance
        self._jina_api_key = jina_api_key
        self._reranker_fetch_multiplier = reranker_fetch_multiplier
        self._mode: RetrievalMode = mode
        self._reranker = reranker
        self._reranker_cache: dict[str, AbstractReranker] = {}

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
                            wait,
                            attempt + 1,
                            max_retries,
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
                    logger.warning(
                        "Jina quota exhausted (403), falling back to vector order permanently"
                    )
                    self._jina_api_key = None
                    return facts[:top_k]
                if attempt == max_retries - 1:
                    logger.error(
                        "Jina reranker failed after %d attempts, falling back to vector order",
                        max_retries,
                    )
                    return facts[:top_k]
                raise

        logger.error("Jina reranker exhausted retries, falling back to vector order")
        return facts[:top_k]

    async def _execute_retrieval(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | Sequence[str] | None = None,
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
        speaker: str | Sequence[str],
        top_k: int | None = None,
    ) -> list[MemoryFact]:
        """Perform speaker-filtered semantic retrieval."""
        return await self._execute_retrieval(
            query=query,
            user_id=user_id,
            top_k=top_k,
            speaker=speaker,
        )

    async def retrieve_bm25_scored(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | Sequence[str] | None = None,
    ) -> list[BM25SearchResult]:
        """Perform BM25 lexical retrieval returning facts with scores."""
        effective_top_k = top_k if top_k is not None else self._top_k
        facts = await self._store.list(user_id=user_id, speaker=speaker)
        index = BM25Index(facts)
        return index.search_scored(query=query, top_k=effective_top_k)

    async def retrieve_bm25(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | Sequence[str] | None = None,
    ) -> list[MemoryFact]:
        """Perform BM25 lexical retrieval over user memories, optionally filtered by speaker."""
        results = await self.retrieve_bm25_scored(
            query=query, user_id=user_id, top_k=top_k, speaker=speaker
        )
        return [res.fact for res in results]

    async def _execute_semantic_scored(
        self,
        query: str,
        user_id: str,
        top_k: int,
        speaker: str | Sequence[str] | None = None,
    ) -> list[MemorySearchResult]:
        """Internal semantic retrieval path returning facts with vector similarity scores."""
        query_embedding = await self._embedding_service.embed(query)
        return await self._store.search_scored(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=top_k,
            speaker=speaker,
        )

    def _fuse_candidates(
        self,
        query: str,
        semantic_results: list[MemorySearchResult],
        bm25_results: list[BM25SearchResult],
        norm_sem_weight: float,
        norm_bm25_weight: float,
        norm_temporal_weight: float,
        norm_speaker_weight: float,
        target_speaker: str | Sequence[str] | set[str] | None = None,
        reference_time: datetime | str | None = None,
    ) -> list[_FusedCandidate]:
        """Normalize branch scores, fuse candidate scores, compute temporal and speaker relevance, and rank deterministically."""
        norm_sem_map: dict[str, float] = {}
        if semantic_results:
            sem_scores = [r.score for r in semantic_results]
            min_sem, max_sem = min(sem_scores), max(sem_scores)
            for r in semantic_results:
                if max_sem > min_sem:
                    norm_sem_map[r.fact.id] = (r.score - min_sem) / (max_sem - min_sem)
                else:
                    norm_sem_map[r.fact.id] = 1.0

        norm_bm25_map: dict[str, float] = {}
        if bm25_results:
            bm25_scores = [r.score for r in bm25_results]
            min_bm25, max_bm25 = min(bm25_scores), max(bm25_scores)
            for r in bm25_results:
                if max_bm25 > min_bm25:
                    norm_bm25_map[r.fact.id] = (r.score - min_bm25) / (max_bm25 - min_bm25)
                else:
                    norm_bm25_map[r.fact.id] = 1.0

        candidates: dict[str, _FusedCandidate] = {}

        for r in semantic_results:
            if r.fact.id not in candidates or r.score > candidates[r.fact.id].semantic_score:
                candidates[r.fact.id] = _FusedCandidate(
                    memory_id=r.fact.id,
                    fact=r.fact,
                    semantic_score=r.score,
                    normalized_semantic_score=norm_sem_map.get(r.fact.id, 0.0),
                )

        for r in bm25_results:
            if r.fact.id in candidates:
                cand = candidates[r.fact.id]
                cand.bm25_score = r.score
                cand.normalized_bm25_score = norm_bm25_map.get(r.fact.id, 0.0)
            else:
                candidates[r.fact.id] = _FusedCandidate(
                    memory_id=r.fact.id,
                    fact=r.fact,
                    bm25_score=r.score,
                    normalized_bm25_score=norm_bm25_map.get(r.fact.id, 0.0),
                )

        for cand in candidates.values():
            cand.temporal_score = compute_session_temporal_score(
                fact_or_timestamp=cand.fact,
                query_or_anchor=query,
                reference_time=reference_time,
            )

            cand_speaker = (
                cand.fact.metadata.get("speaker")
                if isinstance(cand.fact.metadata, dict)
                else None
            )
            cand.speaker_score = compute_speaker_score(
                candidate_speaker=cand_speaker,
                target_speaker=target_speaker,
            )

            cand.fused_score = (
                norm_sem_weight * cand.normalized_semantic_score
                + norm_bm25_weight * cand.normalized_bm25_score
                + norm_temporal_weight * cand.temporal_score
                + norm_speaker_weight * cand.speaker_score
            )

        sorted_candidates = sorted(
            candidates.values(),
            key=lambda c: (-c.fused_score, c.fact.id),
        )
        return sorted_candidates

    def _fuse_and_rank_candidates(
        self,
        query: str,
        semantic_results: list[MemorySearchResult],
        bm25_results: list[BM25SearchResult],
        effective_top_k: int,
        norm_sem_weight: float,
        norm_bm25_weight: float,
        norm_temporal_weight: float,
        norm_speaker_weight: float,
        target_speaker: str | Sequence[str] | set[str] | None = None,
        reference_time: datetime | str | None = None,
    ) -> list[MemoryFact]:
        """Normalize branch scores, fuse candidate scores, compute temporal and speaker relevance, and rank deterministically."""
        fused = self._fuse_candidates(
            query=query,
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            norm_sem_weight=norm_sem_weight,
            norm_bm25_weight=norm_bm25_weight,
            norm_temporal_weight=norm_temporal_weight,
            norm_speaker_weight=norm_speaker_weight,
            target_speaker=target_speaker,
            reference_time=reference_time,
        )
        return [c.fact for c in fused[:effective_top_k]]

    async def _retrieve_pipeline(
        self,
        query: str,
        user_id: str,
        top_k: int,
        semantic_k: int | None = None,
        bm25_k: int | None = None,
        candidate_k: int | None = None,
        evaluation_k: int | None = None,
        speaker: str | Sequence[str] | None = None,
        hard_speakers: list[str] | None = None,
        semantic_weight: float = 0.5,
        bm25_weight: float = 0.5,
        temporal_weight: float = 0.0,
        speaker_weight: float = 0.0,
        target_speaker: str | Sequence[str] | set[str] | None = None,
        soft_speakers: list[str] | None = None,
        reference_time: datetime | str | None = None,
        use_reranker: bool = False,
        reranker: AbstractReranker | None = None,
        available_speakers: list[str] | None = None,
        is_adaptive: bool = False,
        override_routing_decision: RoutingDecision | None = None,
        allowed_turn_ids: set[str] | None = None,
    ) -> tuple[
        list[MemoryFact],
        RoutingDecision | None,
        int,
        dict[str, float] | None,
        dict[str, float] | None,
        int,
    ]:
        """Unified internal pipeline executing candidate retrieval, fusion, and optional reranking."""
        if (
            semantic_weight < 0
            or bm25_weight < 0
            or temporal_weight < 0
            or speaker_weight < 0
        ):
            raise ValueError("Retrieval weights must be non-negative")
        total_weight = (
            semantic_weight + bm25_weight + temporal_weight + speaker_weight
        )
        if total_weight <= 0:
            raise ValueError("At least one retrieval weight must be positive")

        norm_sem_weight = semantic_weight / total_weight
        norm_bm25_weight = bm25_weight / total_weight
        norm_temporal_weight = temporal_weight / total_weight
        norm_speaker_weight = speaker_weight / total_weight

        effective_candidate_k = (
            candidate_k
            if candidate_k is not None
            else max(top_k, semantic_k or 0, bm25_k or 0)
        )
        effective_evaluation_k = (
            evaluation_k
            if evaluation_k is not None
            else max(effective_candidate_k, top_k)
        )

        effective_semantic_k = (
            0
            if (semantic_weight == 0 and bm25_weight > 0)
            else (
                semantic_k
                if semantic_k is not None
                else (effective_candidate_k if (use_reranker or evaluation_k) else top_k)
            )
        )
        effective_bm25_k = (
            0
            if (bm25_weight == 0 and semantic_weight > 0)
            else (
                bm25_k
                if bm25_k is not None
                else (effective_candidate_k if (use_reranker or evaluation_k) else top_k)
            )
        )

        spk_filter = hard_speakers or speaker
        target_spk = soft_speakers or target_speaker

        all_semantic_results: list[MemorySearchResult] = []
        all_bm25_results: list[BM25SearchResult] = []
        routing_decision: RoutingDecision | None = None

        if override_routing_decision is not None or is_adaptive:
            if override_routing_decision is not None:
                routing_decision = override_routing_decision
            else:
                if available_speakers is None:
                    available_speakers = await self._store.list_speakers(user_id=user_id)
                routing_decision = route_speaker_query(query, available_speakers)

            if routing_decision.mode == "global" or len(routing_decision.speakers) <= 1:
                spk = (
                    routing_decision.speakers[0]
                    if routing_decision.speakers
                    else None
                )
                if effective_semantic_k > 0:
                    all_semantic_results = await self._execute_semantic_scored(
                        query=query, user_id=user_id, top_k=effective_semantic_k, speaker=spk
                    )
                if effective_bm25_k > 0:
                    all_bm25_results = await self.retrieve_bm25_scored(
                        query=query, user_id=user_id, top_k=effective_bm25_k, speaker=spk
                    )
            else:
                num_speakers = len(routing_decision.speakers)
                base_sem_k = effective_semantic_k // num_speakers
                rem_sem_k = effective_semantic_k % num_speakers
                base_bm25_k = effective_bm25_k // num_speakers
                rem_bm25_k = effective_bm25_k % num_speakers

                for i, spk in enumerate(routing_decision.speakers):
                    spk_sem_k = base_sem_k + (1 if i < rem_sem_k else 0)
                    if spk_sem_k > 0:
                        sem_res = await self._execute_semantic_scored(
                            query=query, user_id=user_id, top_k=spk_sem_k, speaker=spk
                        )
                        all_semantic_results.extend(sem_res)

                    spk_bm25_k = base_bm25_k + (1 if i < rem_bm25_k else 0)
                    if spk_bm25_k > 0:
                        bm25_res = await self.retrieve_bm25_scored(
                            query=query, user_id=user_id, top_k=spk_bm25_k, speaker=spk
                        )
                        all_bm25_results.extend(bm25_res)
        else:
            if effective_semantic_k > 0:
                all_semantic_results = await self._execute_semantic_scored(
                    query=query, user_id=user_id, top_k=effective_semantic_k, speaker=spk_filter
                )
            if effective_bm25_k > 0:
                all_bm25_results = await self.retrieve_bm25_scored(
                    query=query, user_id=user_id, top_k=effective_bm25_k, speaker=spk_filter
                )

        if allowed_turn_ids is not None:
            all_semantic_results = [
                r for r in all_semantic_results
                if bool(set(r.fact.source_message_ids or []) & allowed_turn_ids)
            ]
            all_bm25_results = [
                r for r in all_bm25_results
                if bool(set(r.fact.source_message_ids or []) & allowed_turn_ids)
            ]

        all_fused = self._fuse_candidates(
            query=query,
            semantic_results=all_semantic_results,
            bm25_results=all_bm25_results,
            norm_sem_weight=norm_sem_weight,
            norm_bm25_weight=norm_bm25_weight,
            norm_temporal_weight=norm_temporal_weight,
            norm_speaker_weight=norm_speaker_weight,
            target_speaker=target_spk,
            reference_time=reference_time,
        )
        candidate_count = len(all_fused)

        fused_candidates = (
            all_fused[:effective_candidate_k] if use_reranker else all_fused[:effective_evaluation_k]
        )
        pre_rerank_scores = {c.fact.id: c.fused_score for c in fused_candidates}

        if use_reranker:
            active_reranker = reranker or self._reranker
            if active_reranker is None:
                active_reranker = CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL)

            candidate_facts = [c.fact for c in fused_candidates]
            scored_pairs = await active_reranker.rerank_scored(
                query=query, candidates=candidate_facts, top_k=effective_evaluation_k
            )
            memories = [fact for fact, _score in scored_pairs]
            reranker_scores = {fact.id: score for fact, score in scored_pairs}
            reranker_candidate_count = len(candidate_facts)
        else:
            memories = [c.fact for c in fused_candidates[:effective_evaluation_k]]
            reranker_scores = None
            reranker_candidate_count = 0

        semantic_scores = {c.fact.id: c.semantic_score for c in fused_candidates}
        bm25_scores = {c.fact.id: c.bm25_score for c in fused_candidates}

        return (
            memories,
            routing_decision,
            candidate_count,
            pre_rerank_scores,
            reranker_scores,
            reranker_candidate_count,
            semantic_scores,
            bm25_scores,
        )

    async def retrieve_hybrid(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        semantic_k: int | None = None,
        bm25_k: int | None = None,
        speaker: str | None = None,
        semantic_weight: float = 0.5,
        bm25_weight: float = 0.5,
        temporal_weight: float = 0.0,
        speaker_weight: float = 0.0,
        target_speaker: str | Sequence[str] | set[str] | None = None,
        reference_time: datetime | str | None = None,
        use_reranker: bool = False,
        reranker: AbstractReranker | None = None,
        candidate_k: int | None = None,
    ) -> list[MemoryFact]:
        """Perform hybrid (semantic + BM25 + temporal + soft speaker) retrieval with optional reranking."""
        effective_top_k = top_k if top_k is not None else self._top_k
        memories, _, _, _, _, _, _, _ = await self._retrieve_pipeline(
            query=query,
            user_id=user_id,
            top_k=effective_top_k,
            semantic_k=semantic_k,
            bm25_k=bm25_k,
            candidate_k=candidate_k,
            speaker=speaker,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            temporal_weight=temporal_weight,
            speaker_weight=speaker_weight,
            target_speaker=target_speaker,
            reference_time=reference_time,
            use_reranker=use_reranker,
            reranker=reranker,
            is_adaptive=False,
        )
        return memories[:effective_top_k]

    async def retrieve_adaptive(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        semantic_k: int | None = None,
        bm25_k: int | None = None,
        semantic_weight: float = 0.5,
        bm25_weight: float = 0.5,
        temporal_weight: float = 0.0,
        speaker_weight: float = 0.0,
        target_speaker: str | Sequence[str] | set[str] | None = None,
        reference_time: datetime | str | None = None,
        available_speakers: list[str] | None = None,
        use_reranker: bool = False,
        reranker: AbstractReranker | None = None,
        candidate_k: int | None = None,
    ) -> AdaptiveRetrievalResult:
        """Perform adaptive speaker-routed hybrid retrieval with optional reranking."""
        effective_top_k = top_k if top_k is not None else self._top_k
        memories, routing_decision, _, _, _, _, _, _ = await self._retrieve_pipeline(
            query=query,
            user_id=user_id,
            top_k=effective_top_k,
            semantic_k=semantic_k,
            bm25_k=bm25_k,
            candidate_k=candidate_k,
            speaker=None,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            temporal_weight=temporal_weight,
            speaker_weight=speaker_weight,
            target_speaker=target_speaker,
            reference_time=reference_time,
            use_reranker=use_reranker,
            reranker=reranker,
            available_speakers=available_speakers,
            is_adaptive=True,
        )
        return AdaptiveRetrievalResult(
            memories=memories[:effective_top_k],
            routing_decision=routing_decision or RoutingDecision(mode="global", speakers=[]),
        )

    async def retrieve_with_config(
        self,
        query: str,
        user_id: str,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        """Execute retrieval using unified RetrievalConfig and return detailed RetrievalResult."""
        if config is None:
            config = RetrievalConfig()

        start_time = time.monotonic()
        top_k = config.top_k
        candidate_k = config.candidate_k
        evaluation_k = config.evaluation_k
        use_reranker = config.use_reranker
        reranker = config.reranker

        if use_reranker and reranker is None:
            if self._reranker is not None:
                reranker = self._reranker
            else:
                model_name = config.reranker_model_name or DEFAULT_RERANKER_MODEL
                if model_name not in self._reranker_cache:
                    self._reranker_cache[model_name] = CrossEncoderReranker(model_name=model_name)
                reranker = self._reranker_cache[model_name]

        if config.mode == "flat":
            res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=config.semantic_k,
                    bm25_k=config.bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=None,
                    hard_speakers=None,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=config.target_speaker,
                    soft_speakers=config.soft_speakers,
                    reference_time=config.reference_time,
                    use_reranker=use_reranker,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=False,
                )
            )
        elif config.mode == "hard":
            hard_spks = config.hard_speakers if config.hard_speakers is not None else ([config.speaker] if config.speaker is not None else None)
            if not hard_spks and config.allowed_turn_ids is None:
                raise ValueError("speaker or hard_speakers must be specified in config for 'hard' retrieval mode")
            res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=config.semantic_k,
                    bm25_k=config.bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=hard_spks,
                    hard_speakers=hard_spks,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=config.target_speaker,
                    soft_speakers=config.soft_speakers,
                    reference_time=config.reference_time,
                    use_reranker=use_reranker,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=False,
                )
            )
        elif config.mode == "soft":
            soft_spks = config.soft_speakers or ([config.target_speaker] if config.target_speaker is not None else ([config.speaker] if config.speaker is not None else None))
            res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=config.semantic_k,
                    bm25_k=config.bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=None,
                    hard_speakers=None,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=soft_spks,
                    soft_speakers=soft_spks,
                    reference_time=config.reference_time,
                    use_reranker=use_reranker,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=False,
                )
            )
        elif config.mode == "adaptive":
            res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=config.semantic_k,
                    bm25_k=config.bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=None,
                    hard_speakers=None,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=config.target_speaker,
                    soft_speakers=config.soft_speakers,
                    reference_time=config.reference_time,
                    use_reranker=use_reranker,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=True,
                )
            )
        elif config.mode == "oracle":
            oracle_spks = config.oracle_speakers or []
            if oracle_spks:
                oracle_decision = RoutingDecision(mode="speaker", speakers=oracle_spks)
            else:
                oracle_decision = RoutingDecision(mode="global", speakers=[])
            res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=config.semantic_k,
                    bm25_k=config.bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=None,
                    hard_speakers=None,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=config.target_speaker,
                    soft_speakers=config.soft_speakers,
                    reference_time=config.reference_time,
                    use_reranker=use_reranker,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    override_routing_decision=oracle_decision,
                )
            )
        elif config.mode == "adaptive_mixed":
            available_speakers = await self._store.list_speakers(user_id=user_id)
            routing_decision = route_speaker_query(query, available_speakers)

            if routing_decision.mode != "speaker" or not routing_decision.speakers:
                # No speaker name identified: fall back to flat (or soft if soft_speakers provided)
                soft_spks = config.soft_speakers or ([config.target_speaker] if config.target_speaker is not None else None)
                res_memories, decision, cand_count, pre_scores, r_scores, r_cand_count, sem_scores, b25_scores = (
                    await self._retrieve_pipeline(
                        query=query,
                        user_id=user_id,
                        top_k=top_k,
                        semantic_k=config.semantic_k,
                        bm25_k=config.bm25_k,
                        candidate_k=candidate_k,
                        evaluation_k=evaluation_k,
                        speaker=None,
                        hard_speakers=None,
                        semantic_weight=config.semantic_weight,
                        bm25_weight=config.bm25_weight,
                        temporal_weight=config.temporal_weight,
                        speaker_weight=config.speaker_weight,
                        target_speaker=soft_spks,
                        soft_speakers=soft_spks,
                        reference_time=config.reference_time,
                        use_reranker=use_reranker,
                        reranker=reranker,
                        allowed_turn_ids=config.allowed_turn_ids,
                        override_routing_decision=routing_decision,
                        is_adaptive=False,
                    )
                )
            else:
                # Speaker identified: allocate candidate budget and top_k by alpha
                alpha = config.mixed_alpha if config.mixed_alpha is not None else 0.7
                if config.mixed_strategy == "cat5_hedged":
                    # Query-only heuristic for adversarial attribution markers (no gold labels used)
                    import re
                    if re.search(r"\b(why|how come|claim|realize|plans?|think|thought|suppose|believe)\b", query, re.I):
                        alpha = min(alpha, 0.5)

                effective_cand_k = (
                    candidate_k
                    if candidate_k is not None
                    else max(top_k, config.semantic_k or 0, config.bm25_k or 0)
                )
                effective_eval_k = (
                    evaluation_k
                    if evaluation_k is not None
                    else max(effective_cand_k, top_k)
                )
                base_sem_k = (
                    config.semantic_k
                    if config.semantic_k is not None
                    else (effective_cand_k if (use_reranker or evaluation_k) else top_k)
                )
                base_bm25_k = (
                    config.bm25_k
                    if config.bm25_k is not None
                    else (effective_cand_k if (use_reranker or evaluation_k) else top_k)
                )

                spk_sem_k = round(alpha * base_sem_k)
                flat_sem_k = base_sem_k - spk_sem_k
                spk_bm25_k = round(alpha * base_bm25_k)
                flat_bm25_k = base_bm25_k - spk_bm25_k

                k_spk = max(1, round(alpha * top_k)) if top_k > 1 and alpha > 0 else 0
                k_flat = top_k - k_spk

                # Candidate budget splits
                cand_k_spk = round(alpha * effective_cand_k) if candidate_k is not None else None
                cand_k_flat = (effective_cand_k - cand_k_spk) if (candidate_k is not None and cand_k_spk is not None) else None

                eval_k_spk = round(alpha * effective_eval_k) if evaluation_k is not None else None
                eval_k_flat = (effective_eval_k - eval_k_spk) if (evaluation_k is not None and eval_k_spk is not None) else None

                # 1. Speaker-filtered branch (budget: spk_sem_k, spk_bm25_k)
                spk_mems, _, spk_cc, _, _, _, spk_sem_sc, spk_b25_sc = await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=spk_sem_k,
                    bm25_k=spk_bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=routing_decision.speakers,
                    hard_speakers=routing_decision.speakers,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=None,
                    soft_speakers=None,
                    reference_time=config.reference_time,
                    use_reranker=False,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=False,
                )

                # 2. Flat branch (budget: flat_sem_k, flat_bm25_k)
                flat_mems, _, flat_cc, _, _, _, flat_sem_sc, flat_b25_sc = await self._retrieve_pipeline(
                    query=query,
                    user_id=user_id,
                    top_k=top_k,
                    semantic_k=flat_sem_k,
                    bm25_k=flat_bm25_k,
                    candidate_k=candidate_k,
                    evaluation_k=evaluation_k,
                    speaker=None,
                    hard_speakers=None,
                    semantic_weight=config.semantic_weight,
                    bm25_weight=config.bm25_weight,
                    temporal_weight=config.temporal_weight,
                    speaker_weight=config.speaker_weight,
                    target_speaker=None,
                    soft_speakers=None,
                    reference_time=config.reference_time,
                    use_reranker=False,
                    reranker=reranker,
                    allowed_turn_ids=config.allowed_turn_ids,
                    is_adaptive=False,
                )

                # Combine top candidates respecting alpha allocation, then deduplicate
                combined_top: list[MemoryFact] = []
                seen_ids: set[str] = set()

                for m in spk_mems[:k_spk]:
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        combined_top.append(m)

                for m in flat_mems[:k_flat]:
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        combined_top.append(m)

                # Fill remaining slots up to top_k if either branch had fewer items
                for m in spk_mems[k_spk:]:
                    if len(combined_top) >= top_k:
                        break
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        combined_top.append(m)

                for m in flat_mems[k_flat:]:
                    if len(combined_top) >= top_k:
                        break
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        combined_top.append(m)

                # Combine remaining evaluation horizon items
                combined_all = list(combined_top)
                for m in spk_mems[k_spk:] + flat_mems[k_flat:]:
                    if m.id not in seen_ids:
                        seen_ids.add(m.id)
                        combined_all.append(m)

                decision = routing_decision
                cand_count = len(seen_ids)
                pre_scores = None
                r_scores = None
                r_cand_count = 0
                sem_scores = {**(flat_sem_sc or {}), **(spk_sem_sc or {})}
                b25_scores = {**(flat_b25_sc or {}), **(spk_b25_sc or {})}

                if use_reranker:
                    active_reranker = reranker or self._reranker
                    if active_reranker is None:
                        active_reranker = CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL)
                    candidate_facts = combined_all[:effective_cand_k]
                    scored_pairs = await active_reranker.rerank_scored(
                        query=query, candidates=candidate_facts, top_k=effective_eval_k
                    )
                    res_memories = [fact for fact, _ in scored_pairs]
                    r_scores = {fact.id: sc for fact, sc in scored_pairs}
                    r_cand_count = len(candidate_facts)
                else:
                    res_memories = combined_all[:effective_eval_k]
        elif config.mode == "recency":
            all_facts = await self._store.list(user_id=user_id)
            if config.allowed_turn_ids is not None:
                all_facts = [
                    f
                    for f in all_facts
                    if bool(set(f.source_message_ids or []) & config.allowed_turn_ids)
                ]

            def _get_recency_key(f: MemoryFact):
                raw_ts = (
                    f.metadata.get("source_timestamp")
                    or f.metadata.get("session_datetime")
                )
                dt = parse_datetime_str(raw_ts) if raw_ts else None
                if dt is None:
                    if isinstance(f.created_at, datetime):
                        dt = normalize_datetime(f.created_at)
                    else:
                        dt = datetime.min.replace(tzinfo=UTC)
                dia_id = f.metadata.get("dia_id") or (f.source_message_ids[0] if f.source_message_ids else "")
                return (dt, dia_id, f.id)

            sorted_facts = sorted(all_facts, key=_get_recency_key, reverse=True)
            effective_k = evaluation_k or candidate_k or top_k
            res_memories = sorted_facts[:effective_k]
            decision = None
            cand_count = len(all_facts)
            pre_scores = None
            r_scores = None
            r_cand_count = 0
            sem_scores = None
            b25_scores = None
        else:
            raise ValueError(f"Unsupported retrieval mode: {config.mode}")

        elapsed_ms = (time.monotonic() - start_time) * 1000.0

        return RetrievalResult(
            memories=res_memories,
            retrieval_mode=config.mode,
            routing_decision=decision,
            candidate_count=cand_count,
            reranked=use_reranker,
            reranker_candidate_count=r_cand_count,
            pre_rerank_scores=pre_scores,
            reranker_scores=r_scores,
            latency_ms=elapsed_ms,
            top_k=top_k,
            semantic_scores=sem_scores,
            bm25_scores=b25_scores,
            fused_scores=pre_scores,
        )

    async def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        speaker: str | Sequence[str] | None = None,
        mode: RetrievalMode | None = None,
        config: RetrievalConfig | None = None,
    ) -> list[MemoryFact]:
        """Embed the query, search for similar facts, and optionally re-rank."""
        if config is not None:
            res = await self.retrieve_with_config(query=query, user_id=user_id, config=config)
            return res.final_memories

        effective_mode = mode or self._mode
        if effective_mode == "speaker" or speaker is not None:
            if speaker is None:
                raise ValueError("speaker must be provided when mode is 'speaker'")
            return await self.retrieve_for_speaker(
                query=query, user_id=user_id, speaker=speaker, top_k=top_k
            )
        return await self.retrieve_flat(query=query, user_id=user_id, top_k=top_k)
