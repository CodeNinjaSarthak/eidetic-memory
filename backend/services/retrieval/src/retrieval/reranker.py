"""Standalone Cross-Encoder reranking module for retrieval candidates."""

from abc import ABC, abstractmethod
import asyncio
import logging
import os
from typing import Any

from storage.models import MemoryFact

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ONNX_MODEL_PATH = "/tmp/reranker-onnx-int8/model.onnx"

_CROSS_ENCODER_MODEL = DEFAULT_RERANKER_MODEL
_local_cross_encoder: Any = None
_ort_session: Any = None
_ort_tokenizer: Any = None
_reranker_loaded = False
_CROSS_ENCODER_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}


class AbstractReranker(ABC):
    """Abstract interface for memory candidate rerankers."""

    @abstractmethod
    async def rerank_scored(
        self,
        query: str,
        candidates: list[MemoryFact],
        top_k: int | None = None,
    ) -> list[tuple[MemoryFact, float]]:
        """Rerank candidate facts for a query and return (fact, reranker_score) pairs up to top_k, sorted by score descending."""
        ...

    async def rerank(
        self,
        query: str,
        candidates: list[MemoryFact],
        top_k: int | None = None,
    ) -> list[MemoryFact]:
        """Rerank candidate facts for a query and return top_k MemoryFact instances."""
        scored = await self.rerank_scored(query=query, candidates=candidates, top_k=top_k)
        return [fact for fact, _score in scored]


class CrossEncoderReranker(AbstractReranker):
    """Concrete cross-encoder reranker using sentence-transformers CrossEncoder.

    Lazily initializes the underlying cross-encoder model on first prediction.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Return True if model has been lazily loaded."""
        return self._is_loaded

    def _load_model(self) -> None:
        """Lazily load the sentence-transformers CrossEncoder model."""
        if self._is_loaded and self._model is not None:
            return

        cache_key = (self.model_name, self.device)
        if cache_key in _CROSS_ENCODER_MODEL_CACHE:
            self._model = _CROSS_ENCODER_MODEL_CACHE[cache_key]
            self._is_loaded = True
            return

        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import]

            logger.info("Lazily loading CrossEncoder model: %s", self.model_name)
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            loaded_model = CrossEncoder(self.model_name, **kwargs)
            _CROSS_ENCODER_MODEL_CACHE[cache_key] = loaded_model
            self._model = loaded_model
            self._is_loaded = True
            logger.info("CrossEncoder model %s loaded successfully.", self.model_name)
        except ImportError as exc:
            logger.error("sentence-transformers not installed: %s", exc)
            raise ImportError(
                "sentence-transformers package is required for CrossEncoderReranker. "
                "Install it with: uv add sentence-transformers"
            ) from exc

    async def rerank_scored(
        self,
        query: str,
        candidates: list[MemoryFact],
        top_k: int | None = None,
    ) -> list[tuple[MemoryFact, float]]:
        """Score (query, candidate.content) pairs and return top_k (MemoryFact, float) pairs sorted descending."""
        if not candidates:
            return []

        def _predict() -> list[tuple[MemoryFact, float]]:
            self._load_model()
            documents = [c.content for c in candidates]
            pairs = [[query, doc] for doc in documents]
            raw_scores = self._model.predict(pairs, batch_size=self.batch_size)
            if hasattr(raw_scores, "tolist"):
                raw_scores = raw_scores.tolist()
            if isinstance(raw_scores, float):
                raw_scores = [raw_scores]

            scored_pairs = list(
                zip(
                    candidates,
                    [float(s) for s in raw_scores],
                    strict=False,
                )
            )
            # Deterministic tie handling: sort by cross-encoder score descending, fact.id ascending
            scored_pairs.sort(key=lambda x: (-x[1], x[0].id))
            if top_k is not None:
                return scored_pairs[:top_k]
            return scored_pairs

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _predict)


def load_reranker() -> None:
    """Load the reranker at app startup (legacy helper)."""
    global _local_cross_encoder, _ort_session, _ort_tokenizer, _reranker_loaded

    if os.path.exists(ONNX_MODEL_PATH):
        try:
            import onnxruntime as ort  # type: ignore[import]
            from transformers import AutoTokenizer  # type: ignore[import]

            logger.info("Loading ONNX INT8 reranker from %s", ONNX_MODEL_PATH)
            _ort_tokenizer = AutoTokenizer.from_pretrained(os.path.dirname(ONNX_MODEL_PATH))
            _ort_session = ort.InferenceSession(
                ONNX_MODEL_PATH, providers=["CPUExecutionProvider"]
            )
            _reranker_loaded = True
            logger.info("ONNX INT8 reranker loaded.")
            return
        except Exception as exc:
            logger.warning("ONNX reranker load failed (%s), falling back to CrossEncoder", exc)

    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import]
    except ImportError:
        logger.warning(
            "sentence-transformers not installed — reranking disabled."
        )
        return

    logger.info("Loading local cross-encoder (%s)...", _CROSS_ENCODER_MODEL)
    _local_cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)
    _reranker_loaded = True
    logger.info("Local cross-encoder loaded.")


async def rerank(query: str, facts: list[MemoryFact], top_k: int) -> list[MemoryFact]:
    """Legacy rerank function returning facts top_k by score descending."""
    if not _reranker_loaded or not facts:
        return facts[:top_k]

    documents = [f.content for f in facts]

    def _predict() -> list[float]:
        if _ort_session is not None:
            enc = _ort_tokenizer(
                [query] * len(documents),
                documents,
                return_tensors="np",
                padding=True,
                truncation=True,
                max_length=512,
            )
            logits = _ort_session.run(None, dict(enc))[0]
            return logits[:, 0].tolist()
        pairs = [[query, doc] for doc in documents]
        return _local_cross_encoder.predict(pairs, batch_size=32).tolist()

    loop = asyncio.get_running_loop()
    scores: list[float] = await loop.run_in_executor(None, _predict)

    sorted_pairs = sorted(zip(facts, scores, strict=False), key=lambda x: (-x[1], x[0].id))
    return [fact for fact, _ in sorted_pairs[:top_k]]
