"""Tests for the CLI."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from llm_grep.cli import main


def test_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "llm-grep" in result.output


def test_index_then_search_cli(tmp_path: Path, sample_repo: Path) -> None:
    runner = CliRunner()
    idx = tmp_path / "idx"
    r1 = runner.invoke(main, ["index", str(sample_repo), "--index-dir", str(idx)])
    assert r1.exit_code == 0, r1.output
    assert "Indexed" in r1.output

    r2 = runner.invoke(
        main,
        [
            "search",
            "password hash user verify",
            "--index-dir",
            str(idx),
            "--no-show-code",
            "-k",
            "3",
        ],
        env={"COLUMNS": "240"},
    )
    assert r2.exit_code == 0, r2.output
    assert "auth.py" in r2.output or "hash_password" in r2.output


def test_search_without_index_exits_nonzero(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["search", "anything", "--index-dir", str(tmp_path / "missing")])
    assert result.exit_code == 2
    assert "No index" in result.output


def test_index_empty_dir_exits_nonzero(tmp_path: Path) -> None:
    runner = CliRunner()
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(main, ["index", str(empty), "--index-dir", str(tmp_path / "idx")])
    assert result.exit_code == 1
    assert "No indexable files" in result.output
