"""Client for the local Qwen3-VL-Embedding server (see ``tools/serve_visual_embedding.py``)."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, List

import numpy as np


class VisualEmbedder:
    """Embeds query text and media into the shared Qwen3-VL-Embedding space."""

    def __init__(self, endpoint: str, model: str, dim: int, query_instruction: str = ""):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.dim = dim
        self.query_instruction = query_instruction

    def health(self) -> Dict:
        with urllib.request.urlopen(self.endpoint + "/health", timeout=30) as response:
            return json.loads(response.read().decode())

    def check(self) -> None:
        """Fail early if the server is down or serves a checkpoint of another size."""
        try:
            dim = int(self.health().get("dim", -1))
        except Exception as exc:
            raise RuntimeError(f"Visual embedding server {self.endpoint} is not reachable: {exc}") from exc
        if dim != self.dim:
            raise RuntimeError(f"Visual embedding server dim={dim}, expected {self.dim}")

    def _post(self, items: List[Dict[str, str]], timeout: float) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": items}).encode()
        request = urllib.request.Request(self.endpoint + "/v1/embeddings/multimodal", data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode())
        vectors = np.asarray([row["embedding"] for row in data["data"]], dtype=np.float32)
        if vectors.shape != (len(items), self.dim):
            raise ValueError(f"Visual embedding shape {vectors.shape} != ({len(items)}, {self.dim})")
        return vectors

    def embed_query(self, query: str, *, retries: int = 5) -> np.ndarray:
        """L2-normalised embedding of ``query`` prefixed with the retrieval instruction."""
        text = f"{self.query_instruction} {query}".strip() if self.query_instruction else query
        attempt = 0
        while True:
            try:
                vector = self._post([{"text": text}], timeout=60)[0]
                norm = np.linalg.norm(vector)
                return vector / (norm if norm else 1.0)
            except Exception as exc:
                attempt += 1
                if attempt > retries:
                    raise RuntimeError(f"Visual query embedding failed after {retries} retries: "
                                       f"{type(exc).__name__}: {exc}") from exc
                time.sleep(2 ** (attempt - 1))

    def embed_images(self, image_paths: List[str], *, retries: int = 4) -> np.ndarray:
        """Embeddings (already unit length) of local images, in order."""
        items = [{"image_path": path} for path in image_paths]
        attempt = 0
        while True:
            try:
                return self._post(items, timeout=600)
            except Exception as exc:
                attempt += 1
                if attempt > retries:
                    raise RuntimeError(f"Visual embedding of {len(items)} images failed: "
                                       f"{type(exc).__name__}: {exc}") from exc
                time.sleep(2 ** attempt)
