"""Bounded evidence consolidation.

The Consolidator turns the candidate pool (retrieved items plus completed
neighbours) into the answer context of at most ``K`` items. Referenced items
that are candidates are protected, up to ``floor(K / divisor)`` of them; a
language model then selects the remaining items from their text records,
guided by the question, the query trace and the Router's evidence.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .config import ChatModelConfig, ConsolidationConfig
from .llm import ChatClient, UsageMeter
from .retrieval.router import format_evidence


class EmptySelectionError(RuntimeError):
    """The selector returned no valid candidate ID."""


@dataclass
class AnswerContext:
    evidence_ids: List[str]
    protected_ids: List[str]
    selection_mode: str               # "llm" or "score_fallback"
    candidate_count: int
    details: Dict[str, Any] = field(default_factory=dict)


class Consolidator:
    def __init__(self, chat: ChatClient, model: ChatModelConfig, config: ConsolidationConfig):
        self.chat, self.model, self.config = chat, model, config

    def build_context(self, *, question: str, evidence: Any, queries: Sequence[str],
                      referenced_ids: Sequence[str], retrieved: Sequence[Tuple[str, float]],
                      added_ids: Sequence[str], text_of, meter: Optional[UsageMeter] = None) -> AnswerContext:
        """Assemble the answer context.

        ``retrieved`` lists ``(id, score)`` in retrieval order and ``added_ids``
        the completed neighbours; together they form the candidate pool.
        """
        k = self.config.max_items
        candidate_ids = [item_id for item_id, _ in retrieved] + list(added_ids)
        candidate_set = set(candidate_ids)
        eligible = [item_id for item_id in referenced_ids if item_id in candidate_set]
        protected = eligible[:min(len(eligible), max(0, k // self.config.reference_divisor))]
        protected_set = set(protected)
        if not candidate_ids:
            return AnswerContext([], [], "score_fallback", 0)
        pool = [(item_id, text_of(item_id)) for item_id in candidate_ids if item_id not in protected_set]
        try:
            selected = self.select(question, evidence, queries, protected, pool,
                                   top_k=max(1, k - len(protected)), meter=meter)
            chosen = (protected + [item_id for item_id in selected if item_id not in protected_set])[:k]
            return AnswerContext(chosen, protected, "llm", len(candidate_ids))
        except EmptySelectionError as exc:
            # Rare: keep the best-scored retrieved items, then the completed neighbours.
            ranked = [item_id for item_id, _ in sorted(retrieved, key=lambda row: -row[1])]
            chosen = []
            for item_id in ranked + list(added_ids):
                if item_id not in chosen:
                    chosen.append(item_id)
                if len(chosen) >= k:
                    break
            return AnswerContext(chosen, protected, "score_fallback", len(candidate_ids),
                                 {"fallback_reason": str(exc)[:500]})

    def select(self, question: str, evidence: Any, queries: Sequence[str], protected: Sequence[str],
               candidates: Sequence[Tuple[str, str]], *, top_k: int,
               meter: Optional[UsageMeter] = None) -> List[str]:
        """Ask the model for up to ``top_k`` candidate IDs, best first."""
        user = prompts.CONSOLIDATOR_USER_PROMPT.format(
            question=question,
            trace_block=("\n".join(f"  {i + 1}. {q}" for i, q in enumerate(queries))
                         if queries else "  (no sub-queries issued)"),
            evidence_block=format_evidence(evidence),
            pinned_block=", ".join(protected) if protected else "(none)",
            n_candidates=len(candidates),
            candidates_block="\n---\n".join(f"[{i + 1}] ID: {item_id}\n{text}"
                                            for i, (item_id, text) in enumerate(candidates)),
            top_k=top_k,
        )
        messages = [{"role": "system", "content": prompts.CONSOLIDATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user}]
        valid = {item_id for item_id, _ in candidates}
        attempt = 0
        while True:
            try:
                content = self.chat.complete(self.model, messages, meter=meter).text
                if not content:
                    raise ValueError("Empty Consolidator response")
                return _parse_selection(content, candidates, valid, top_k)
            except Exception as exc:
                attempt += 1
                if attempt > self.model.max_retries:
                    if isinstance(exc, EmptySelectionError):
                        raise
                    raise RuntimeError(f"Consolidator failed after {self.model.max_retries} retries: "
                                       f"{type(exc).__name__}: {exc}") from exc
                time.sleep(min(2 ** attempt, 15))


def _parse_selection(content: str, candidates: Sequence[Tuple[str, str]], valid: set,
                     top_k: int) -> List[str]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end == -1:
            raise
        data = json.loads(content[start:end + 1])
    picked = data.get("keep_ids") or []
    if not isinstance(picked, list):
        raise ValueError(f"keep_ids is not a list: {picked!r}")
    chosen: List[str] = []
    for value in picked:
        value = str(value).strip()
        if value in valid:
            if value not in chosen:
                chosen.append(value)
        elif value.isdigit() and 1 <= int(value) <= len(candidates):
            # Candidates are listed as "[n] ID: ...", so a bare in-range integer is a
            # position; real IDs (timestamps, "email...", "tier__...") never look like one.
            item_id = candidates[int(value) - 1][0]
            if item_id not in chosen:
                chosen.append(item_id)
        if len(chosen) >= top_k:
            break
    if not chosen:
        raise EmptySelectionError(f"No valid ID among {len(candidates)} candidates: {content[:300]!r}")
    return chosen
