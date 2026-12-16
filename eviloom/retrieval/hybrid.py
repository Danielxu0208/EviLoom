"""One retrieval round: dense text scores fused with a gated visual channel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, List, Optional

import numpy as np

from ..config import RetrievalConfig
from ..llm import TextEmbedder, UsageMeter
from .embedders import VisualEmbedder
from .fusion import gate_visual_ranking, rrf_fuse
from .temporal import TemporalPrior


@dataclass
class RoundResult:
    picks: List[int]          # corpus rows retrieved this round, best first
    scores: np.ndarray        # temporally biased dense score of every row


class HybridRetriever:
    """Retrieves ``items_per_round`` items not seen before for a query.

    The dense ranking covers the whole corpus. The visual channel contributes
    at most ``visual_rank_cap`` unseen media items whose raw cosine exceeds
    ``visual_min_similarity``; both are fused with weighted RRF. The temporal
    prior adds the same bonus to both channels.
    """

    def __init__(self, text_vectors: np.ndarray, visual_vectors: np.ndarray, text_embedder: TextEmbedder,
                 visual_embedder: VisualEmbedder, config: RetrievalConfig):
        if text_vectors.shape[0] != visual_vectors.shape[0]:
            raise ValueError("Text and visual indexes must have the same number of rows")
        self.text_vectors = text_vectors
        self.visual_vectors = visual_vectors
        self.text_embedder = text_embedder
        self.visual_embedder = visual_embedder
        self.config = config

    def retrieve(self, query: str, prior: TemporalPrior, exclude: AbstractSet[int],
                 meter: Optional[UsageMeter] = None) -> RoundResult:
        cfg = self.config
        scores = prior.apply(self.text_vectors @ self.text_embedder.embed_query(query, meter=meter))
        dense = [int(i) for i in np.argsort(-scores)]
        raw = self.visual_vectors @ self.visual_embedder.embed_query(query)
        visual = gate_visual_ranking(np.argsort(-prior.apply(raw.copy())), raw,
                                     min_similarity=cfg.visual_min_similarity,
                                     rank_cap=cfg.visual_rank_cap, exclude=exclude)
        fused = rrf_fuse([dense, visual], k=cfg.rrf_k, weights=[1.0, cfg.visual_rrf_weight])
        picks: List[int] = []
        for index in fused:
            if index in exclude:
                continue
            picks.append(index)
            if len(picks) >= cfg.items_per_round:
                break
        return RoundResult(picks=picks, scores=scores)
