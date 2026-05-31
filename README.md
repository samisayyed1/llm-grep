# llm-grep

> **Semantic file search powered by embeddings — grep, but it understands meaning.**

[![CI](https://github.com/samisayyed1/llm-grep/actions/workflows/ci.yml/badge.svg)](https://github.com/samisayyed1/llm-grep/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-2A6DB2.svg)](https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-strict)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

`grep` finds the strings you typed. `llm-grep` finds the **idea** you described.

Ask *"where do we hash user passwords?"* and get the auth module — even if
nobody used the word *"hash"* in the code. Ask *"the part that talks to
Stripe"* and get the billing layer, even if Stripe is never spelled out near
the relevant function.

![demo](docs/demo.svg)

---

## Why semantic search?

Every codebase eventually outgrows `grep` and `rg`. Once a project has more
than a handful of contributors, the vocabulary in the code drifts away from
the vocabulary in your head:

- *"the retry logic"* is actually a function called `_attempt_again_after`.
- *"the part that pages oncall"* is buried inside `notifier/sinks/escalation.py`.
- *"the password thing"* is a class called `CredentialEnvelope`.

Lexical search has no opinion on any of this. It will gleefully return
zero results for `password` and miss the file *named* `passwords.py` because
the implementation uses `secret_material` everywhere.

`llm-grep` closes that gap. It indexes your codebase into a vector space
where chunks that *mean* similar things end up near each other — and a
natural-language query becomes another point in that same space. Ranking by
cosine similarity gives you a leaderboard of *"things that are about this."*
The result is a tool that feels like a junior engineer who has actually read
the repo, not a regex you have to bargain with.

---

## Highlights

- **Zero-dependency default backend.** A deterministic hashing-trick
  embedder ships in the wheel — no model downloads, no API keys, no GPU,
  works on a $5 VPS. Good enough for small-to-medium repos and great for
  trying the tool in 30 seconds.
- **Pluggable embedders.** Want OpenAI quality? `pip install
  llm-grep[openai]` and pass `--backend openai`. Want a local
  sentence-transformer? `pip install llm-grep[sbert]`. All three implement
  the same three-method `Embedder` ABC; you can drop in your own with ~40
  lines of code.
- **Strict typing end-to-end.** `mypy --strict` passes on the entire
  package *and* the test suite. Public symbols have type-annotated
  signatures, and the wheel ships a `py.typed` marker so downstream
  projects get the benefit too.
- **Modern Python toolchain.** [`uv`](https://github.com/astral-sh/uv) for
  resolution, [`ruff`](https://github.com/astral-sh/ruff) for linting and
  formatting, [`mypy`](https://mypy.readthedocs.io/) for typing,
  [`pytest`](https://docs.pytest.org/) for testing,
  [`pre-commit`](https://pre-commit.com/) for local gates, and GitHub
  Actions for CI across Python 3.10 / 3.11 / 3.12.
- **OOP that you can actually subclass.** Three small abstract base
  classes — `FileLoader`, `Embedder`, `Searcher` — and concrete
  implementations that compose cleanly. No god-objects, no global state,
  no side effects at import time.
- **Persistent indexes.** Build once, query forever. The index lives in a
  single directory (`.llm-grep/` by default) and is portable across
  machines as long as the embedder dimension matches.

---

## Install

`llm-grep` requires Python 3.10 or newer.

```bash
# Default (zero-dep hashing backend):
pip install llm-grep

# With OpenAI embeddings (requires OPENAI_API_KEY):
pip install "llm-grep[openai]"

# With sentence-transformers (downloads ~90MB on first use):
pip install "llm-grep[sbert]"
```

For local development, use [`uv`](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/samisayyed1/llm-grep.git
cd llm-grep
uv sync --extra dev
uv run llm-grep --help
```

---

## Quickstart

```bash
# 1. Index a directory (recursive, skips node_modules / .git / venvs).
llm-grep index ./my-project

# 2. Ask in plain English.
llm-grep search "where do we hash user passwords?"

# 3. Switch to OpenAI for higher-fidelity matches.
export OPENAI_API_KEY=sk-...
llm-grep index ./my-project --backend openai
llm-grep search "stripe webhook handler" --backend openai -k 5
```

Output is a Rich-rendered table with relevance scores, syntax-highlighted
previews, and clickable file:line locations.

---

## Python API

The CLI is a thin layer over a clean Python API. Drop the same components
into a notebook, a web service, or your own tool:

```python
from pathlib import Path
from llm_grep import Searcher, HashingEmbedder

searcher = Searcher(embedder=HashingEmbedder(dim=512))
searcher.index(Path("./my-project"))

for hit in searcher.search("the part that retries failed requests", top_k=5):
    print(f"{hit.score:.3f}  {hit.path}:{hit.start_line}-{hit.end_line}")
    print(hit.preview, "\n")
```

`Searcher.save(dir)` and `Searcher.load(dir)` persist the embedded corpus so
that subsequent queries skip the indexing step entirely.

---

## Architecture

```
┌──────────────┐    ┌──────────────┐    ┌────────────────┐
│  FileLoader  │───▶│   Embedder   │───▶│    Searcher    │
│ (text→chunks)│    │ (texts→vecs) │    │ (query→rankings)│
└──────────────┘    └──────────────┘    └────────────────┘
       ▲                   ▲                    ▲
       │                   │                    │
  TextFileLoader     HashingEmbedder         (composed)
                     OpenAIEmbedder
                     (your subclass)
```

Three responsibilities, three abstractions, three classes that you can
swap independently:

### `FileLoader`

Walks a directory tree, filters by extension and ignore-rules, and yields
`Chunk` objects (path + line range + text). The default
`TextFileLoader` splits files into overlapping line windows that fit
comfortably into typical embedding context limits, and skips the usual
suspects (`.git`, `node_modules`, virtualenvs, build artefacts, files over
1 MB).

### `Embedder`

Turns a sequence of strings into an `(N, dim)` float32 matrix of
L2-normalised vectors. The default `HashingEmbedder` uses the hashing
trick over n-grams: deterministic, dependency-free, and completely offline.
`OpenAIEmbedder` uses `text-embedding-3-small` (or `-large`) and batches
requests to stay under the API payload limit. Bring your own by
implementing two methods — `dimension` and `embed` — and you're done.

### `Searcher`

The orchestrator. Given a loader and an embedder, it builds an in-memory
index, ranks queries by cosine similarity (using `argpartition` for
linear-time top-k), and serialises everything to disk on demand. Loading
an index validates dimension compatibility so you can't accidentally mix
backends.

---

## Development

```bash
uv sync --extra dev          # install everything, including mypy / pytest / ruff
uv run pytest                # tests + coverage gate (60% minimum, currently >80%)
uv run mypy --strict src tests
uv run ruff check .          # lint
uv run pre-commit install    # set up the git hook
```

### Layout

```
llm-grep/
├── src/llm_grep/
│   ├── __init__.py     # public re-exports
│   ├── cli.py          # Click + Rich entrypoint
│   ├── embedder.py     # Embedder ABC + Hashing / OpenAI backends
│   ├── loader.py       # FileLoader ABC + TextFileLoader
│   └── searcher.py     # Searcher (index, search, save, load)
├── tests/              # pytest suite, runs without network
├── .github/workflows/  # CI matrix across Python 3.10 / 3.11 / 3.12
├── .pre-commit-config.yaml
└── pyproject.toml      # mypy-strict, pytest+cov, ruff, hatch
```

### Quality bars

- **`mypy --strict` passes** on `src/` *and* `tests/`. No `Any`-shaped
  escape hatches in the public API.
- **Tests are hermetic.** Nothing in the suite needs the network, an API
  key, or a real model. The default `HashingEmbedder` is deterministic,
  so similarity assertions are stable across machines.
- **Coverage gate ≥ 60%**, enforced in `pytest.ini` via
  `--cov-fail-under=60`. The current suite exercises every public method
  on every class plus the CLI happy path and three failure modes.

---

## Roadmap

- [ ] Approximate-nearest-neighbour backend (HNSW via `hnswlib`) for
      multi-million-chunk indexes.
- [ ] Incremental re-indexing — only re-embed files whose mtime / hash
      changed since the last run.
- [ ] First-class IDE integrations (Neovim / VS Code / Cursor) that pipe
      results into the file picker.
- [ ] `llm-grep ask "…"` mode that feeds the top-k chunks into an LLM and
      returns a natural-language answer with citations.
- [ ] Cross-encoder reranking for the OpenAI / SBERT backends.

---

## FAQ

**Why not just use ripgrep with `rg -i`?** Because ripgrep is excellent at
finding *exact* strings, and useless at finding *concepts*. The two tools
are complements, not competitors — keep `rg` for `TODO` and `FIXME`, and
reach for `llm-grep` when you're trying to *find the right module* before
you know what to grep for.

**Is the default hashing backend any good?** Surprisingly, yes — for
repos under a few thousand files. It does well on "the embedding-space
geometry roughly reflects token overlap", which is a low bar that still
beats lexical search on lots of queries. For larger codebases or fuzzier
queries, switch to `--backend openai`.

**Does it send my code to OpenAI?** Only if you explicitly pass
`--backend openai`. The default backend never makes a network call.

**Why Python and not Rust?** Because the audience writes ML pipelines,
not search engines, and the surface area that benefits from being in Rust
(the vector math) is already in `numpy`. A native rewrite is on the
roadmap if the index size ever stops fitting in memory.

---

## Contributing

Issues and pull requests are welcome. The bar to merge is:

1. `uv run ruff check . && uv run mypy --strict src tests && uv run pytest`
   all pass locally.
2. New behaviour comes with a test.
3. Public API changes update the README.

If you're adding a new embedder backend, ship it as an optional extra
(`pip install llm-grep[your-backend]`) so the default install stays lean.

---

## License

MIT — see [LICENSE](LICENSE).
