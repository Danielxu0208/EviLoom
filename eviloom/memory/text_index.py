"""Dense text index over the rendered item records.

The index is an ``[N, d]`` float32 matrix of unit vectors in corpus order plus a
manifest that binds it to the model and to the exact rendered texts, so an
index built from different records can never be used by accident.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ..llm import TextEmbedder
from ..utils import atomic_write_bytes, file_sha256, read_json, write_json
from .records import Corpus

SCHEMA_VERSION = 1
log = logging.getLogger(__name__)


def build_text_index(corpus: Corpus, embedder: TextEmbedder, out_dir: Path) -> Path:
    log.info("Embedding %d records with %s", len(corpus), embedder.model)

    def progress(done: int, total: int) -> None:
        if done == total or done % 1024 < 32:
            log.info("  %d/%d", done, total)

    vectors = embedder.embed_corpus(corpus.texts, batch_size=32, progress=progress)
    check_vectors(vectors, len(corpus), embedder.dim)
    out_dir.mkdir(parents=True, exist_ok=True)
    vector_path = out_dir / "corpus.npy"
    temporary = out_dir / ".corpus.npy.tmp"
    with temporary.open("wb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    temporary.replace(vector_path)
    write_json(out_dir / "manifest.json", {
        "schema_version": SCHEMA_VERSION,
        "model": embedder.model,
        "dim": embedder.dim,
        "n": len(corpus),
        "base_size": corpus.base_size,
        "order_fingerprint": corpus.fingerprint,
        "corpus_text_sha256": corpus.text_sha256,
        "vector_sha256": file_sha256(vector_path),
    })
    log.info("Text index written to %s", vector_path)
    return vector_path


def load_text_index(index_dir: Path, corpus: Corpus, *, model: str, dim: int) -> np.ndarray:
    """Load and validate the text index against ``corpus``."""
    manifest = read_json(index_dir / "manifest.json")
    expected = {"schema_version": SCHEMA_VERSION, "model": model, "dim": dim, "n": len(corpus),
                "order_fingerprint": corpus.fingerprint, "corpus_text_sha256": corpus.text_sha256}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Text index {key} mismatch ({manifest.get(key)!r} != {value!r}); "
                             f"rebuild it with `eviloom build-index`.")
    vectors = np.load(index_dir / "corpus.npy", allow_pickle=False)
    check_vectors(vectors, len(corpus), dim)
    return vectors


def check_vectors(vectors: np.ndarray, n: int, dim: Optional[int]) -> None:
    if dim is not None and vectors.shape != (n, dim):
        raise ValueError(f"Index shape {vectors.shape} != ({n}, {dim})")
    if vectors.dtype != np.float32:
        raise ValueError("Index must contain float32 vectors")
    if not np.isfinite(vectors).all():
        raise ValueError("Index contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0) or not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-6):
        raise ValueError("Index rows must be L2-normalised and non-zero")
