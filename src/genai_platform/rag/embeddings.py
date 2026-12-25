"""Embedding provider abstraction supporting local hashing, SentenceTransformers, and Bedrock."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from genai_platform.config import Settings, get_settings


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized embeddings with shape (N, dim)."""
        ...


class HashingEmbeddingProvider:
    """Zero-dependency local feature-hashing embedder for fast offline development."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vectors[row_idx, bucket] += sign
            norm = np.linalg.norm(vectors[row_idx])
            if norm > 0:
                vectors[row_idx] /= norm
        return vectors


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Factory returning the configured embedding provider."""
    cfg = settings or get_settings()
    return HashingEmbeddingProvider(dim=cfg.embedding_dim)
