"""Local SentenceTransformers-backed embedding service implementation."""

import asyncio
import logging
import threading
from typing import Any

from llm.embeddings.base import AbstractEmbeddingService, EmbeddingError

logger = logging.getLogger(__name__)

# Process-level model cache keyed by f"{model_name}:{device}"
_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def get_default_device(requested_device: str | None = None) -> str:
    """Determine the target execution device (mps, cuda, or cpu)."""
    if requested_device:
        return requested_device
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class LocalEmbeddingService(AbstractEmbeddingService):
    """Embedding service backed by local SentenceTransformers models."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        device: str | None = None,
    ) -> None:
        """Initialize local embedding service without loading the model immediately.

        Args:
            model_name: HuggingFace model name or local path (default: BAAI/bge-base-en-v1.5).
            device: Target device ('mps', 'cuda', 'cpu'). If None, auto-detected.
        """
        self.model_name = model_name
        self.device = get_default_device(device)
        self._model: Any = None

    def _load_model(self) -> Any:
        cache_key = f"{self.model_name}:{self.device}"
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        with _MODEL_LOCK:
            if cache_key in _MODEL_CACHE:
                return _MODEL_CACHE[cache_key]

            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading local SentenceTransformer model '%s' on device '%s'...",
                    self.model_name,
                    self.device,
                )
                model = SentenceTransformer(self.model_name, device=self.device)
                _MODEL_CACHE[cache_key] = model
                return model
            except Exception as e:
                raise EmbeddingError(
                    f"Failed to load local SentenceTransformer model '{self.model_name}': {e}"
                ) from e

    @property
    def model(self) -> Any:
        """Lazy-load and return the underlying SentenceTransformer model instance."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    @property
    def dimension(self) -> int:
        """Return the vector dimension of the loaded embedding model."""
        m = self.model
        if hasattr(m, "get_sentence_embedding_dimension"):
            dim = m.get_sentence_embedding_dimension()
            if isinstance(dim, int):
                return dim
        encoded = m.encode("test", normalize_embeddings=True)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        return len(encoded)

    async def embed(self, text: str) -> list[float]:
        """Embed a single text string into an L2-normalized vector.

        Args:
            text: Input string to embed.

        Returns:
            L2-normalized float embedding vector.
        """
        if not text:
            # Handle empty string cleanly
            return [0.0] * self.dimension

        def _encode() -> list[float]:
            try:
                m = self.model
                vector = m.encode(text, normalize_embeddings=True)
                if hasattr(vector, "tolist"):
                    return vector.tolist()
                return list(vector)
            except Exception as e:
                raise EmbeddingError(f"Failed to embed text locally: {e}") from e

        return await asyncio.to_thread(_encode)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in a single batch call.

        Args:
            texts: List of input strings.

        Returns:
            List of L2-normalized float embedding vectors in input order.
        """
        if not texts:
            return []

        def _encode_batch() -> list[list[float]]:
            try:
                m = self.model
                vectors = m.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                results: list[list[float]] = []
                for vec in vectors:
                    if hasattr(vec, "tolist"):
                        results.append(vec.tolist())
                    else:
                        results.append(list(vec))
                return results
            except Exception as e:
                raise EmbeddingError(f"Failed to embed batch locally: {e}") from e

        return await asyncio.to_thread(_encode_batch)
