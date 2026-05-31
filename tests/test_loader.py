"""Tests for the file loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_grep.loader import DEFAULT_EXTENSIONS, Chunk, TextFileLoader


def test_loads_only_text_extensions(sample_repo: Path) -> None:
    loader = TextFileLoader()
    chunks = list(loader.load(sample_repo))
    paths = {c.path.name for c in chunks}
    assert "auth.py" in paths
    assert "billing.py" in paths
    assert "search.py" in paths
    assert "logo.bin" not in paths


def test_ignores_node_modules(sample_repo: Path) -> None:
    loader = TextFileLoader()
    chunks = list(loader.load(sample_repo))
    assert all("node_modules" not in c.path.parts for c in chunks)


def test_chunk_validation() -> None:
    with pytest.raises(ValueError):
        Chunk(path=Path("/tmp/x.py"), start_line=0, end_line=5, text="x")
    with pytest.raises(ValueError):
        Chunk(path=Path("/tmp/x.py"), start_line=5, end_line=3, text="x")


def test_loader_init_validation() -> None:
    with pytest.raises(ValueError):
        TextFileLoader(chunk_lines=0)
    with pytest.raises(ValueError):
        TextFileLoader(chunk_lines=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        TextFileLoader(chunk_lines=10, chunk_overlap=-1)


def test_single_file_load(sample_repo: Path) -> None:
    loader = TextFileLoader()
    target = sample_repo / "auth.py"
    chunks = list(loader.load(target))
    assert chunks, "expected at least one chunk"
    assert all(c.path == target.resolve() for c in chunks)


def test_chunks_respect_line_window(tmp_path: Path) -> None:
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"x = {i}" for i in range(200)) + "\n")
    loader = TextFileLoader(chunk_lines=50, chunk_overlap=10)
    chunks = list(loader.load(big))
    assert len(chunks) >= 3
    for c in chunks:
        assert c.end_line - c.start_line + 1 <= 50


def test_max_file_bytes_skips_huge_files(tmp_path: Path) -> None:
    huge = tmp_path / "huge.txt"
    huge.write_text("x" * 2000)
    loader = TextFileLoader(max_file_bytes=100)
    assert list(loader.load(tmp_path)) == []


def test_default_extensions_are_lowercase() -> None:
    assert all(ext == ext.lower() for ext in DEFAULT_EXTENSIONS)
    assert all(ext.startswith(".") for ext in DEFAULT_EXTENSIONS)
