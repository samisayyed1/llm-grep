"""Tests for the embedder backends."""

from __future__ import annotations

import numpy as np
import pytest

from llm_grep.embedder import HashingEmbedder


def test_embed_shape_and_dtype() -> None:
    emb = HashingEmbedder(dim=64)
    vecs = emb.embed(["hello world", "goodbye world"])
    assert vecs.shape == (2, 64)
    assert vecs.dtype == np.float32


def test_embed_is_l2_normalised() -> None:
    emb = HashingEmbedder(dim=64)
    vecs = emb.embed(["the quick brown fox", "lorem ipsum dolor sit amet"])
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)


def test_embed_deterministic() -> None:
    a = HashingEmbedder(dim=128).embed_one("password hashing with bcrypt")
    b = HashingEmbedder(dim=128).embed_one("password hashing with bcrypt")
    np.testing.assert_array_equal(a, b)


def test_token_overlap_increases_similarity() -> None:
    """Vectors for token-overlapping strings should rank above unrelated strings.

    The hashing-trick embedder is bag-of-tokens, so similarity tracks token
    overlap rather than true semantics — but on text where overlap *and* meaning
    move together, the same ordering holds. This is the property our ranking
    depends on in practice.
    """
    emb = HashingEmbedder(dim=512, ngram_max=2)
    auth_a = emb.embed_one("hash user password bcrypt salt secure")
    auth_b = emb.embed_one("hash user password bcrypt salt verify")
    pay = emb.embed_one("stripe webhook charge invoice billing api")
    sim_auth = float(auth_a @ auth_b)
    sim_cross = float(auth_a @ pay)
    assert sim_auth > sim_cross


def test_empty_input_returns_zero_vector() -> None:
    emb = HashingEmbedder(dim=32)
    vec = emb.embed_one("")
    assert vec.shape == (32,)
    assert float(np.linalg.norm(vec)) == 0.0


def test_dim_validation() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
    with pytest.raises(ValueError):
        HashingEmbedder(ngram_min=0)
    with pytest.raises(ValueError):
        HashingEmbedder(ngram_min=3, ngram_max=2)


def test_dimension_property_matches_dim() -> None:
    assert HashingEmbedder(dim=42).dimension == 42
