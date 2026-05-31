"""Tests for the Searcher orchestrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_grep.embedder import HashingEmbedder
from llm_grep.searcher import Searcher


def test_index_then_search_returns_relevant_file(sample_repo: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=512))
    n = s.index(sample_repo)
    assert n >= 3
    results = s.search("user password authentication hashing", top_k=3)
    assert results, "expected at least one match"
    top_paths = [r.path.name for r in results]
    assert top_paths[0] == "auth.py"


def test_search_on_empty_index_returns_nothing() -> None:
    s = Searcher()
    assert s.search("anything") == []


def test_invalid_top_k_raises(sample_repo: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=64))
    s.index(sample_repo)
    with pytest.raises(ValueError):
        s.search("foo", top_k=0)


def test_save_and_load_roundtrip(tmp_path: Path, sample_repo: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=256))
    s.index(sample_repo)
    out_dir = tmp_path / "idx"
    s.save(out_dir)

    s2 = Searcher(embedder=HashingEmbedder(dim=256))
    s2.load(out_dir)
    assert s2.size == s.size
    r1 = s.search("invoice payment stripe", top_k=2)
    r2 = s2.search("invoice payment stripe", top_k=2)
    assert [x.path for x in r1] == [x.path for x in r2]


def test_load_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Searcher().load(tmp_path / "nope")


def test_load_dimension_mismatch(tmp_path: Path, sample_repo: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=128))
    s.index(sample_repo)
    s.save(tmp_path / "idx")
    s2 = Searcher(embedder=HashingEmbedder(dim=64))
    with pytest.raises(ValueError):
        s2.load(tmp_path / "idx")


def test_search_preview_is_truncated(sample_repo: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=128))
    s.index(sample_repo)
    results = s.search("password", top_k=1)
    assert results
    assert len(results[0].preview.splitlines()) <= 3


def test_index_returns_zero_for_empty_dir(tmp_path: Path) -> None:
    s = Searcher(embedder=HashingEmbedder(dim=64))
    assert s.index(tmp_path) == 0
    assert s.size == 0
