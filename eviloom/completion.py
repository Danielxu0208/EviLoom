"""Local evidence completion.

A referenced image (an anchor) often shows only part of an event: the dish
photos next to a restaurant photo, for example, may never surface in retrieval
because their records do not mention what the question asks about. For every
referenced image that is already a candidate, completion adds the nearest
images taken in the same city within a short time window. It is deterministic,
issues no model call, and only appends candidates; the Consolidator still
decides what reaches the Answerer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from .memory.records import ImageCatalog
from .utils import ordered_unique


@dataclass
class CompletionPlan:
    anchors: List[str] = field(default_factory=list)
    added: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def added_ids(self) -> List[str]:
        return [row["id"] for row in self.added]


def complete_local_evidence(referenced_ids: Sequence[str], candidate_ids: Sequence[str],
                            catalog: ImageCatalog, *, window_minutes: float = 15.0,
                            per_anchor: int = 3, max_added: int = 6) -> CompletionPlan:
    """Return the images to append around the referenced images.

    Anchors are referenced IDs that are both candidates and images. A neighbour
    must be outside the candidate pool, share the anchor's city and lie within
    ``window_minutes`` of it. Each anchor proposes its ``per_anchor`` nearest
    neighbours (ties by ID); the union is ordered by time distance, then anchor
    order, then ID, and truncated to ``max_added``.
    """
    if not math.isfinite(float(window_minutes)) or window_minutes < 0:
        raise ValueError("window_minutes must be finite and non-negative")
    if per_anchor < 0 or max_added < 0:
        raise ValueError("per_anchor and max_added must be non-negative")

    candidates = set(ordered_unique(candidate_ids))
    anchors = [item_id for item_id in ordered_unique(referenced_ids)
               if item_id in candidates and item_id in catalog]
    window = float(window_minutes) * 60.0

    proposals: Dict[str, List[Tuple[float, int, str]]] = {}
    for anchor_order, anchor in enumerate(anchors):
        anchor_time, anchor_city = catalog[anchor]
        nearby: List[Tuple[float, str]] = []
        for item_id, (moment, city) in catalog.items():
            if item_id in candidates or city != anchor_city:
                continue
            delta = abs((moment - anchor_time).total_seconds())
            if delta <= window:
                nearby.append((float(delta), item_id))
        nearby.sort(key=lambda item: (item[0], item[1]))
        for delta, item_id in nearby[:per_anchor]:
            proposals.setdefault(item_id, []).append((delta, anchor_order, anchor))

    rows: List[Dict[str, Any]] = []
    for item_id, matches in proposals.items():
        first = min(matches, key=lambda m: (m[1], m[0], m[2]))      # earliest anchor
        rows.append({
            "id": item_id,
            "min_abs_delta_seconds": min(m[0] for m in matches),
            "first_anchor_id": first[2],
            "first_anchor_order": first[1],
        })
    rows.sort(key=lambda row: (row["min_abs_delta_seconds"], row["first_anchor_order"], row["id"]))
    added = rows[:max_added]
    for order, row in enumerate(added, start=1):
        row["append_order"] = order
    return CompletionPlan(anchors=anchors, added=added)
