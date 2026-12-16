#!/usr/bin/env python3
"""Local server for Qwen3-VL-Embedding (text, image and text+image inputs).

EviLoom embeds both the corpus media (``eviloom build-visual-index``) and every
retrieval query through this one server, so queries and media share a space.

Endpoints:
  GET  /health                     -> {"dim": ..., "served_name": ...}
  POST /v1/embeddings/multimodal   {"model": NAME, "input": [{"text": ...} | {"image_path": ...}]}
  POST /v1/embeddings              OpenAI-style text embeddings

Example:
  python tools/serve_visual_embedding.py --model Qwen/Qwen3-VL-Embedding-8B \\
      --served-name Qwen3-VL-Embedding-8B --port 8005 --expected-dim 4096 \\
      --allowed-image-root data/raw_memory --allowed-image-root /tmp

Requires ``pip install -e ".[visual-server]"`` and a GPU. The service binds to
127.0.0.1 by default because requests reference local file paths.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import List, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("visual-embedding")


class EmbedRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    encoding_format: str = "float"


class MultimodalItem(BaseModel):
    text: Optional[str] = None
    image_path: Optional[str] = None


class MultimodalRequest(BaseModel):
    model: str
    input: List[MultimodalItem]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-Embedding-8B", help="Hugging Face ID or local path")
    parser.add_argument("--served-name", default="Qwen3-VL-Embedding-8B",
                        help="Model name clients must send (must match visual.model in the config)")
    parser.add_argument("--expected-dim", type=int, default=4096,
                        help="Refuse to start unless the checkpoint has this dimension")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=None, help="Sets CUDA_VISIBLE_DEVICES")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--allowed-image-root", type=Path, action="append", default=[],
                        help="Only serve images under this directory (repeatable)")
    args = parser.parse_args()

    candidate = Path(args.model).expanduser()
    if (candidate.is_absolute() or args.model.startswith(".")) and not candidate.exists():
        parser.error(f"local model path does not exist: {candidate}")
    model_path = str(candidate.resolve()) if candidate.exists() else args.model
    roots = [root.expanduser().resolve() for root in args.allowed_image_root]
    for root in roots:
        if not root.is_dir():
            parser.error(f"allowed image root is not a directory: {root}")
    if not roots:
        log.warning("No --allowed-image-root given; any image readable by this process can be requested")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Imported here so CUDA_VISIBLE_DEVICES takes effect.
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    log.info("Loading %s on %s", model_path, args.device)
    model = SentenceTransformer(model_path, device=args.device, trust_remote_code=True)
    dim = model.get_sentence_embedding_dimension()
    if args.expected_dim is not None and dim != args.expected_dim:
        raise RuntimeError(f"Embedding dimension {dim} != expected {args.expected_dim}")
    log.info("%s ready (dim=%d)", args.served_name, dim)

    def check_model(name: str) -> None:
        if name != args.served_name:
            raise HTTPException(400, f"model {name!r} is not served; expected {args.served_name!r}")

    def open_image(path_text: str):
        path = Path(path_text).expanduser().resolve()
        if roots and not any(path.is_relative_to(root) for root in roots):
            raise HTTPException(403, "image path is outside the allowed roots")
        if not path.is_file():
            raise HTTPException(404, "image not found")
        return Image.open(path).convert("RGB")

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_path, "served_name": args.served_name, "dim": dim,
                "multimodal": True}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": args.served_name, "object": "model"}]}

    @app.post("/v1/embeddings")
    def embed(request: EmbedRequest):
        check_model(request.model)
        texts = [request.input] if isinstance(request.input, str) else list(request.input)
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                               batch_size=args.batch_size, show_progress_bar=False)
        tokens = sum(len(text) for text in texts)
        return {"object": "list", "model": args.served_name,
                "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)],
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    @app.post("/v1/embeddings/multimodal")
    def embed_multimodal(request: MultimodalRequest):
        check_model(request.model)
        items = []
        for item in request.input:
            if item.image_path and item.text:
                items.append({"text": item.text, "image": open_image(item.image_path)})
            elif item.image_path:
                items.append(open_image(item.image_path))
            elif item.text:
                items.append(item.text)
            else:
                raise HTTPException(400, "each input needs text and/or image_path")
        vectors = model.encode(items, convert_to_numpy=True, normalize_embeddings=True,
                               batch_size=max(1, args.batch_size // 4), show_progress_bar=False)
        return {"object": "list", "model": args.served_name,
                "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)],
                "usage": {"prompt_tokens": -1, "total_tokens": -1}}

    log.info("Serving on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
