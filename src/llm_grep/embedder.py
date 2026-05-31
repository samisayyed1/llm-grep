"""Embedding backends.

The :class:`Embedder` ABC defines a uniform interface so that callers do not need
to know whether vectors come from a local hashing trick, OpenAI, or a sentence
transformer. The default backend, :class:`HashingEmbedder`, has zero network
dependencies and is fully deterministic — which makes it cheap to use in CI and
ideal as a fallback when no API key is configured.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")


class Embedder(ABC):
    """Abstract base class for text-to-vector backends."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of vectors produced by :meth:`embed`."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return an ``(N, dimension)`` float32 array of L2-normalised vectors."""

    def embed_one(self, text: str) -> NDArray[np.float32]:
        """Convenience wrapper that returns a single ``(dimension,)`` vector."""
        vec: NDArray[np.float32] = self.embed([text])[0]
        return vec


def _l2_normalise(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms: NDArray[np.float32] = np.where(norms == 0, 1.0, norms).astype(np.float32)
    result: NDArray[np.float32] = (matrix / safe_norms).astype(np.float32)
    return result


@dataclass
class HashingEmbedder(Embedder):
    """A deterministic hashing-trick embedder.

    Tokens are hashed into ``dim`` buckets and their TF-IDF-ish counts form the
    final vector. No model weights, no network — perfect for tests, offline
    machines, and quick demos. Quality is obviously not on par with a real
    transformer, but it gives sensible relative rankings on small corpora.
    """

    dim: int = 256
    ngram_min: int = 1
    ngram_max: int = 2

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.ngram_min < 1 or self.ngram_max < self.ngram_min:
            raise ValueError("invalid n-gram range")

    @property
    def dimension(self) -> int:
        return self.dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
            if not tokens:
                continue
            for n in range(self.ngram_min, self.ngram_max + 1):
                if len(tokens) < n:
                    continue
                for i in range(len(tokens) - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    bucket = self._hash(gram) % self.dim
                    out[row, bucket] += 1.0
        return _l2_normalise(out)

    @staticmethod
    def _hash(text: str) -> int:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big", signed=False)


@dataclass
class OpenAIEmbedder(Embedder):
    """An :class:`Embedder` backed by the OpenAI embeddings API.

    Requires the ``openai`` extra (``pip install llm-grep[openai]``) and an
    ``OPENAI_API_KEY`` in the environment. Batching keeps requests under the API
    payload limit.
    """

    model: str = "text-embedding-3-small"
    batch_size: int = 64
    _client: Any = None

    @property
    def dimension(self) -> int:
        return 1536 if self.model.endswith("-small") else 3072

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai extra not installed — run `pip install llm-grep[openai]`"
            ) from exc
        self._client = OpenAI()
        return self._client

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        client = self._ensure_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            resp = client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        matrix = np.asarray(vectors, dtype=np.float32)
        return _l2_normalise(matrix)
