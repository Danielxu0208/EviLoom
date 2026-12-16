"""Query-guided retrieval: the Router loop.

Each round retrieves fresh items for the current query and shows them to the
Router, which updates its evidence and gaps, cites the items its reasoning
depends on (the referenced items), and decides to retrieve again with a new
query, reflect, or stop. The last round always stops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .. import prompts
from ..config import ChatModelConfig, RetrievalConfig
from ..llm import ChatClient, UsageMeter, retry
from ..memory.records import Corpus
from ..utils import ordered_unique
from .hybrid import HybridRetriever
from .temporal import TemporalPrior

DECISIONS = {"answer", "retrieve", "reflect"}


def parse_router_reply(content: str) -> Dict[str, Any]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise
        data = json.loads(content[start:end + 1])
    decision = (data.get("decision") or "reflect").lower()
    if decision not in DECISIONS:
        decision = "reflect"
    return {
        "evidence": data.get("evidence") or [],
        "gaps": data.get("gaps"),
        "decision": decision,
        "retrieval_query": data.get("retrieval_query"),
        "reasoning": data.get("reasoning"),
        "cited_ids": [str(x).strip() for x in (data.get("cited_ids") or []) if x],
    }


def format_evidence(evidence: Any) -> str:
    if not evidence:
        return "No evidence yet."
    if isinstance(evidence, list):
        return "\n".join(f"- {str(x).strip()}" for x in evidence if str(x).strip())
    return f"- {str(evidence).strip()}"


@dataclass
class RouterOutcome:
    question: str
    evidence: Any = field(default_factory=list)
    gaps: Any = None
    queries: List[str] = field(default_factory=list)            # as shown to the Router
    executed_queries: List[str] = field(default_factory=list)   # actually sent to the retriever
    retrieved: List[Tuple[int, int, float]] = field(default_factory=list)  # (round, row, score)
    referenced_ids: List[str] = field(default_factory=list)
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    early_stop: bool = False

    @property
    def candidate_rows(self) -> List[int]:
        return [row for _, row, _ in self.retrieved]


class Router:
    def __init__(self, chat: ChatClient, model: ChatModelConfig, retriever: HybridRetriever,
                 corpus: Corpus, date_index: Mapping[str, date], config: RetrievalConfig):
        self.chat, self.model, self.retriever = chat, model, retriever
        self.corpus, self.date_index, self.config = corpus, date_index, config

    def run(self, question: str, prior: TemporalPrior, meter: Optional[UsageMeter] = None) -> RouterOutcome:
        cfg = self.config
        out = RouterOutcome(question=question, queries=[question])
        seen: set = set()
        reasoning: List[str] = []
        query = question
        for round_index in range(cfg.max_rounds):
            out.executed_queries.append(query)
            result = self.retriever.retrieve(query, prior, seen, meter)
            for row in result.picks:
                seen.add(row)
                out.retrieved.append((round_index, row, float(result.scores[row])))

            is_last = round_index == cfg.max_rounds - 1
            reply = self._ask(question, out, result, prior, reasoning, is_last, meter)
            out.evidence, out.gaps = reply["evidence"], reply["gaps"]
            out.referenced_ids = ordered_unique([*out.referenced_ids, *reply["cited_ids"]])
            out.rounds.append({
                "round": round_index + 1, "query": query, "decision": reply["decision"],
                "evidence": reply["evidence"], "gaps": reply["gaps"],
                "retrieval_query": reply["retrieval_query"], "reasoning": reply["reasoning"],
                "cited_ids": reply["cited_ids"],
                "retrieved_ids": [self.corpus.ids[row] for row in result.picks],
            })
            if reply["reasoning"]:
                reasoning.append(reply["reasoning"])

            decision = reply["decision"]
            if is_last or decision == "answer":
                out.early_stop = decision == "answer" and not is_last
                break
            if decision == "reflect":
                recent = sum(1 for entry in out.rounds[-cfg.max_reflect_streak:]
                             if entry["decision"] == "reflect")
                if recent >= cfg.max_reflect_streak and reply["retrieval_query"]:
                    query = reply["retrieval_query"]
                    out.queries.append(query)
                continue
            # decision == "retrieve": a repeated query is made distinct so new items surface
            new_query = reply["retrieval_query"] or question
            if new_query in out.queries:
                new_query = f"{new_query} additional"
            query = new_query
            out.queries.append(query)
        return out

    def _ask(self, question: str, out: RouterOutcome, result, prior: TemporalPrior,
             reasoning: List[str], is_last: bool, meter: Optional[UsageMeter]) -> Dict[str, Any]:
        snippets = [f"[chunk_{row} score={result.scores[row]:.3f}]\n{self.corpus.texts[row]}"
                    for row in result.picks]
        seen_dates = [self.date_index[self.corpus.ids[row]] for _, row, _ in out.retrieved
                      if self.corpus.ids[row] in self.date_index]
        system = prompts.ROUTER_SYSTEM_PROMPT.format(
            decision_directive=prompts.ROUTER_DECISION_LAST_ROUND if is_last else prompts.ROUTER_DECISION_DEFAULT,
            terminal_directive=prompts.ROUTER_TERMINAL_DIRECTIVE)
        user = prompts.ROUTER_USER_PROMPT.format(
            question=question,
            evidence_block=format_evidence(out.evidence),
            gap_block=out.gaps or "No gaps noted yet.",
            raw_block="\n---\n".join(snippets) if snippets else "No new snippets retrieved.",
            temporal_block=prior.context_block(seen_dates),
            reasoning_block=reasoning[-1] if reasoning else "No prior reasoning.",
            prior_queries="\n".join(f"- {q}" for q in out.queries),
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        def call() -> Dict[str, Any]:
            content = self.chat.complete(self.model, messages, meter=meter).text
            if not content:
                raise ValueError("Empty Router response")
            return parse_router_reply(content)

        return retry(call, retries=self.model.max_retries, label="Router")
