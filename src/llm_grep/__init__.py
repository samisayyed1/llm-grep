"""llm-grep — semantic file search powered by embeddings."""

from llm_grep.embedder import Embedder, HashingEmbedder, OpenAIEmbedder
from llm_grep.loader import FileLoader, TextFileLoader
from llm_grep.searcher import Searcher, SearchResult

__all__ = [
    "Embedder",
    "FileLoader",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "SearchResult",
    "Searcher",
    "TextFileLoader",
]

__version__ = "0.1.0"
