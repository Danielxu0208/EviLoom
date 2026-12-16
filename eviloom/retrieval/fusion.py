"""Rank fusion and the visual-channel gate."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def rrf_fuse(rankings: Sequence[Sequence[int]], *, k: int = 60,
             weights: Optional[Sequence[float]] = None) -> List[int]:
    """Weighted reciprocal-rank fusion of index rankings.

    Ties keep first-seen order (the first ranking dominates), which makes the
    result deterministic.
    """
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    scores: Dict[int, float] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + weight / (k + rank + 1)
    return [index for index, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def gate_visual_ranking(order: Iterable[int], raw: np.ndarray, *, min_similarity: float,
                        rank_cap: int, exclude: Iterable[int]) -> List[int]:
    """Visual candidates allowed into fusion this round.

    ``order`` ranks the corpus by (temporally biased) visual score. Zero rows
    (emails, cards) and already retrieved items are dropped, an item must have a
    raw cosine above ``min_similarity``, and at most ``rank_cap`` survive.
    """
    excluded = {int(i) for i in exclude}
    gated: List[int] = []
    for raw_index in order:
        index = int(raw_index)
        if raw[index] == 0.0 or index in excluded:
            continue
        if raw[index] <= min_similarity:
            continue
        gated.append(index)
        if len(gated) >= rank_cap:
            break
    return gated


def bm25_tokenize(text: str) -> List[str]:
    """NLTK word tokens when NLTK (with its tokenizer data) is available, else whitespace tokens."""
    try:
        from nltk.tokenize import word_tokenize

        return word_tokenize(text.lower())
    except Exception:
        return text.lower().split()
