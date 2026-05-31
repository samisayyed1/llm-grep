"""File loading abstractions.

The loader is responsible for walking a path, filtering by extension and gitignore-style
rules, and yielding ``(path, chunk_text)`` pairs that the embedder can consume.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".rb",
    ".md",
    ".txt",
    ".rst",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
    ".cfg",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".sh",
    ".bash",
    ".zsh",
)

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
        ".idea",
        ".vscode",
        "target",
        ".next",
    }
)


@dataclass(frozen=True)
class Chunk:
    """A single chunk of text extracted from a file."""

    path: Path
    start_line: int
    end_line: int
    text: str

    def __post_init__(self) -> None:
        if self.start_line < 1:
            raise ValueError(f"start_line must be >= 1, got {self.start_line}")
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) must be >= start_line ({self.start_line})"
            )


class FileLoader(ABC):
    """Abstract base for loaders that yield :class:`Chunk` objects from a path."""

    @abstractmethod
    def load(self, root: Path) -> Iterator[Chunk]:
        """Yield chunks discovered under ``root``."""


@dataclass
class TextFileLoader(FileLoader):
    """A text-file loader that chunks files by line count.

    Walks ``root`` recursively, skipping ignored directories and binary files,
    and emits fixed-size line chunks suitable for embedding.
    """

    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    ignore_dirs: frozenset[str] = field(default_factory=lambda: DEFAULT_IGNORE_DIRS)
    chunk_lines: int = 40
    chunk_overlap: int = 5
    max_file_bytes: int = 1_000_000

    def __post_init__(self) -> None:
        if self.chunk_lines <= 0:
            raise ValueError("chunk_lines must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_lines:
            raise ValueError("chunk_overlap must be in [0, chunk_lines)")

    def load(self, root: Path) -> Iterator[Chunk]:
        root = root.resolve()
        if root.is_file():
            yield from self._load_file(root)
            return
        for path in self._iter_files(root):
            yield from self._load_file(path)

    def _iter_files(self, root: Path) -> Iterable[Path]:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in self.ignore_dirs for part in path.parts):
                continue
            if path.suffix.lower() not in self.extensions:
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
            except OSError:
                continue
            yield path

    def _load_file(self, path: Path) -> Iterator[Chunk]:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            return
        lines = text.splitlines()
        if not lines:
            return
        step = self.chunk_lines - self.chunk_overlap
        for start in range(0, len(lines), step):
            end = min(start + self.chunk_lines, len(lines))
            chunk_text = "\n".join(lines[start:end]).strip()
            if not chunk_text:
                continue
            yield Chunk(
                path=path,
                start_line=start + 1,
                end_line=end,
                text=chunk_text,
            )
            if end == len(lines):
                break
