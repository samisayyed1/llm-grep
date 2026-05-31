"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest


@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    """A tiny synthetic repo with three Python files of distinct topics."""
    (tmp_path / "auth.py").write_text(
        dedent(
            '''
            """User authentication and password hashing."""

            def hash_password(password: str) -> str:
                """Return a bcrypt-style hash of the given password."""
                return f"hashed::{password}"


            def verify_password(password: str, hashed: str) -> bool:
                """Check whether the password matches the stored hash."""
                return hashed == f"hashed::{password}"
            '''
        ).strip()
        + "\n"
    )
    (tmp_path / "billing.py").write_text(
        dedent(
            '''
            """Invoices, subscriptions, and payment processing."""

            def create_invoice(customer_id: str, amount_cents: int) -> dict[str, int | str]:
                """Build a Stripe-style invoice payload."""
                return {"customer": customer_id, "amount": amount_cents}


            def charge_card(token: str, amount_cents: int) -> bool:
                """Send a charge request to the payment processor."""
                return amount_cents > 0 and bool(token)
            '''
        ).strip()
        + "\n"
    )
    (tmp_path / "search.py").write_text(
        dedent(
            '''
            """Tiny inverted-index search over documents."""

            from collections import defaultdict


            def build_index(docs: list[str]) -> dict[str, list[int]]:
                """Return a token->doc-ids inverted index."""
                index: dict[str, list[int]] = defaultdict(list)
                for i, doc in enumerate(docs):
                    for token in doc.lower().split():
                        index[token].append(i)
                return dict(index)
            '''
        ).strip()
        + "\n"
    )
    # Junk directory that must be ignored.
    junk = tmp_path / "node_modules" / "leftpad"
    junk.mkdir(parents=True)
    (junk / "index.js").write_text("module.exports = function (s) { return ' ' + s; };\n")
    # Binary-ish file with unsupported extension.
    (tmp_path / "logo.bin").write_bytes(b"\x00\x01\x02binary")
    return tmp_path
