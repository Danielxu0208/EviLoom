"""Pixel-only visual index aligned with the corpus order.

Row ``i`` holds the Qwen3-VL-Embedding vector of the source image (or a video's
first frame) of item ``i``. Emails and cards get zero rows, so they never score
in the visual channel.
"""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..media import extract_first_frame
from ..retrieval.embedders import VisualEmbedder
from ..utils import read_json, write_json
from .records import Corpus

log = logging.getLogger(__name__)


def media_paths(image_records: Path, video_records: Path, image_dir: Path,
                video_dir: Path) -> Dict[str, Tuple[str, Path]]:
    """Item ID -> (modality, source file) for every image and video record."""
    paths: Dict[str, Tuple[str, Path]] = {}
    for entry in read_json(image_records):
        raw = entry.get("image_path")
        if raw:
            paths[Path(str(raw)).stem] = ("image", image_dir / Path(str(raw)).name)
    for entry in read_json(video_records):
        raw = entry.get("video_path") or entry.get("image_path")
        if raw:
            paths[Path(str(raw)).stem] = ("video", video_dir / Path(str(raw)).name)
    return paths


def build_visual_index(corpus: Corpus, paths: Dict[str, Tuple[str, Path]], embedder: VisualEmbedder,
                       out_dir: Path, *, request_batch: int = 64,
                       frame_dir: Optional[Path] = None) -> Path:
    embedder.check()
    rows: List[Tuple[int, str, Path]] = [(i, *paths[item_id]) for i, item_id in enumerate(corpus.ids)
                                         if item_id in paths]
    log.info("Embedding %d media items (%d corpus rows) with %s", len(rows), len(corpus), embedder.model)
    matrix = np.zeros((len(corpus), embedder.dim), dtype=np.float32)
    failed: List[str] = []
    with tempfile.TemporaryDirectory() as temporary:
        frames = Path(frame_dir) if frame_dir else Path(temporary)
        started = time.time()
        for start in range(0, len(rows), request_batch):
            batch, ok_rows = [], []
            for row, modality, path in rows[start:start + request_batch]:
                source = _embeddable_path(modality, path, frames)
                if source is None:
                    failed.append(corpus.ids[row])
                    log.warning("Missing or undecodable media for %s (%s)", corpus.ids[row], path)
                    continue
                batch.append(str(source))
                ok_rows.append(row)
            if not batch:
                continue
            try:
                matrix[ok_rows] = embedder.embed_images(batch)
            except Exception as exc:  # fall back to one request per item
                log.warning("Batch at %d failed (%s); retrying items one by one", start, exc)
                for row, source in zip(ok_rows, batch):
                    try:
                        matrix[row] = embedder.embed_images([source])[0]
                    except Exception as item_exc:
                        failed.append(corpus.ids[row])
                        log.warning("Embedding failed for %s: %s", corpus.ids[row], item_exc)
            done = min(start + request_batch, len(rows))
            log.info("  %d/%d media (%.1f/s)", done, len(rows), done / max(1e-6, time.time() - started))
    if failed:
        raise RuntimeError(f"{len(failed)} media items could not be embedded (first: {failed[:10]})")
    out_dir.mkdir(parents=True, exist_ok=True)
    vector_path = out_dir / "corpus.npy"
    np.save(vector_path, matrix)
    counts = {modality: sum(1 for _, m, _ in rows if m == modality) for modality in ("image", "video")}
    write_json(out_dir / "manifest.json", {
        "n": len(corpus), "dim": embedder.dim, "model": embedder.model,
        "order_fingerprint": corpus.fingerprint, "video_mode": "first_frame",
        "counts": {**counts, "zero_rows": len(corpus) - len(rows)},
    })
    log.info("Visual index written to %s", vector_path)
    return vector_path


def _embeddable_path(modality: str, path: Path, frame_dir: Path) -> Optional[Path]:
    if not path.exists():
        return None
    if modality == "video":
        return extract_first_frame(path, frame_dir)
    return path


def load_visual_index(index_dir: Path, corpus: Corpus, *, dim: int) -> np.ndarray:
    manifest = read_json(index_dir / "manifest.json")
    if manifest.get("order_fingerprint") != corpus.fingerprint or manifest.get("n") != len(corpus):
        raise ValueError("Visual index was built over a different corpus order; "
                         "rebuild it with `eviloom build-visual-index`.")
    vectors = np.load(index_dir / "corpus.npy", allow_pickle=False)
    if vectors.shape != (len(corpus), dim):
        raise ValueError(f"Visual index shape {vectors.shape} != ({len(corpus)}, {dim})")
    return vectors
