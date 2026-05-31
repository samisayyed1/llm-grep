"""Command-line interface for llm-grep."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from llm_grep import __version__
from llm_grep.embedder import Embedder, HashingEmbedder, OpenAIEmbedder
from llm_grep.searcher import Searcher

DEFAULT_INDEX_DIR = Path(".llm-grep")


def _build_embedder(backend: str) -> Embedder:
    if backend == "hash":
        return HashingEmbedder()
    if backend == "openai":
        return OpenAIEmbedder()
    raise click.BadParameter(f"unknown embedder backend: {backend}")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="llm-grep")
def main() -> None:
    """llm-grep — semantic file search powered by embeddings."""


@main.command("index")
@click.argument("path", type=click.Path(exists=True, file_okay=True, dir_okay=True, path_type=Path))
@click.option(
    "--backend",
    type=click.Choice(["hash", "openai"]),
    default="hash",
    show_default=True,
    help="Embedding backend to use.",
)
@click.option(
    "--index-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_INDEX_DIR,
    show_default=True,
    help="Where to store the persisted index.",
)
def index_cmd(path: Path, backend: str, index_dir: Path) -> None:
    """Walk PATH, embed every chunk, and save the index."""
    console = Console()
    embedder = _build_embedder(backend)
    searcher = Searcher(embedder=embedder)
    with console.status(f"[bold cyan]Indexing[/] {path} with {backend} backend…"):
        count = searcher.index(path)
    if count == 0:
        console.print(f"[yellow]No indexable files found under {path}[/]")
        sys.exit(1)
    searcher.save(index_dir)
    console.print(
        f"[bold green]Indexed[/] {count} chunks → [cyan]{index_dir}[/] (dim={embedder.dimension})"
    )


@main.command("search")
@click.argument("query")
@click.option(
    "--backend",
    type=click.Choice(["hash", "openai"]),
    default="hash",
    show_default=True,
    help="Embedding backend used at index time.",
)
@click.option(
    "--index-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_INDEX_DIR,
    show_default=True,
    help="Where the persisted index lives.",
)
@click.option("-k", "--top-k", type=int, default=10, show_default=True, help="Max results.")
@click.option(
    "--show-code/--no-show-code", default=True, help="Render syntax-highlighted previews."
)
def search_cmd(query: str, backend: str, index_dir: Path, top_k: int, show_code: bool) -> None:
    """Search the index for QUERY using semantic similarity."""
    console = Console()
    embedder = _build_embedder(backend)
    searcher = Searcher(embedder=embedder)
    try:
        searcher.load(index_dir)
    except FileNotFoundError:
        console.print(f"[red]No index at {index_dir}.[/] Run [bold]llm-grep index <path>[/] first.")
        sys.exit(2)
    results = searcher.search(query, top_k=top_k)
    if not results:
        console.print("[yellow]No results.[/]")
        return
    table = Table(title=f"Top {len(results)} matches for: {query!r}", show_lines=show_code)
    table.add_column("Score", style="cyan", justify="right")
    table.add_column("Location", style="magenta")
    table.add_column("Preview", overflow="fold")
    for r in results:
        location = f"{_display_path(r.path)}:{r.start_line}-{r.end_line}"
        preview: str | Syntax
        if show_code:
            preview = Syntax(
                r.preview,
                _guess_lang(r.path),
                line_numbers=False,
                background_color="default",
            )
        else:
            preview = r.preview
        table.add_row(f"{r.score:.3f}", location, preview)
    console.print(table)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _guess_lang(path: Path) -> str:
    return {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".rb": "ruby",
        ".md": "markdown",
        ".sh": "bash",
        ".bash": "bash",
        ".zsh": "bash",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".json": "json",
        ".toml": "toml",
    }.get(path.suffix.lower(), "text")


# Re-export so ``python -m llm_grep`` works as expected.
__all__ = ["main"]


def _entrypoint() -> None:  # pragma: no cover - thin wrapper
    # Silence Click's locale check noise on minimal CI images.
    os.environ.setdefault("LC_ALL", "C.UTF-8")
    main()


if __name__ == "__main__":  # pragma: no cover
    _entrypoint()
