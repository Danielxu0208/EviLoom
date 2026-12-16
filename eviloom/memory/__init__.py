"""Query-agnostic memory: item records, text index and visual index."""

from .records import Corpus, load_corpus

__all__ = ["Corpus", "load_corpus"]
