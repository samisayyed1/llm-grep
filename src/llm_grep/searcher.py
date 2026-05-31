"""Indexing and ranking.

:class:`Searcher` glues a :class:`~llm_grep.loader.FileLoader` and an
:class:`~llm_grep.embedder.Embedder` together: it walks a directory, embeds the
chunks, and answers natural-language queries by cosine similarity.

The index can be persisted to disk via :meth:`Searcher.save` and reloaded with
:meth:`Searcher.load` — this keeps repeated queries near-instant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from llm_grep.embedder import Embedder, HashingEmbedder
from llm_grep.loader import Chunk, FileLoader, TextFileLoader

INDEX_FILENAME = "vectors.npy"
META_FILENAME = "meta.json"


@dataclass(frozen=True)
class SearchResult:
    """A single ranked match returned by :meth:`Searcher.search`."""

    path: Path
    start_line: int
    end_line: int
    score: float
    preview: str


class Searcher:
    """Build and query a semantic index over a directory tree."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        loader: FileLoader | None = None,
    ) -> None:
        self.embedder: Embedder = embedder if embedder is not None else HashingEmbedder()
        self.loader: FileLoader = loader if loader is not None else TextFileLoader()
        self._vectors: NDArray[np.float32] = np.zeros(
            (0, self.embedder.dimension), dtype=np.float32
        )
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    def index(self, root: Path) -> int:
        """Walk ``root``, embed every chunk, and store the result in memory.

        Returns the number of chunks indexed.
        """
        chunks = list(self.loader.load(root))
        if not chunks:
            self._chunks = []
            self._vectors = np.zeros((0, self.embedder.dimension), dtype=np.float32)
            return 0
        texts = [c.text for c in chunks]
        self._vectors = self.embedder.embed(texts)
        self._chunks = chunks
        return len(chunks)

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Return the ``top_k`` chunks most similar to ``query``."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.size == 0:
            return []
        query_vec = self.embedder.embed_one(query)
        scores = self._vectors @ query_vec
        k = min(top_k, self.size)
        # argpartition is O(n) vs argsort's O(n log n); only sort the top-k.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        results: list[SearchResult] = []
        for idx in top_idx:
            chunk = self._chunks[int(idx)]
            results.append(
                SearchResult(
                    path=chunk.path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    score=float(scores[int(idx)]),
                    preview=_preview(chunk.text),
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Persist the index under ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / INDEX_FILENAME, self._vectors)
        meta = {
            "dimension": self.embedder.dimension,
            "chunks": [
                {
                    "path": str(c.path),
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "text": c.text,
                }
                for c in self._chunks
            ],
        }
        (directory / META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")

    def load(self, directory: Path) -> None:
        """Restore an index previously written with :meth:`save`."""
        vectors_path = directory / INDEX_FILENAME
        meta_path = directory / META_FILENAME
        if not vectors_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"No index found in {directory}")
        loaded = np.load(vectors_path)
        self._vectors = loaded.astype(np.float32)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["dimension"] != self.embedder.dimension:
            raise ValueError(
                f"Index dimension {meta['dimension']} does not match embedder "
                f"dimension {self.embedder.dimension}"
            )
        self._chunks = [
            Chunk(
                path=Path(c["path"]),
                start_line=int(c["start_line"]),
                end_line=int(c["end_line"]),
                text=c["text"],
            )
            for c in meta["chunks"]
        ]


def _preview(text: str, max_lines: int = 3, max_chars: int = 240) -> str:
    lines = text.splitlines()[:max_lines]
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[: max_chars - 1] + "…"
    return preview
