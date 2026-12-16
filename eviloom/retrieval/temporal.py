"""Temporal scoping: a corpus-grounded date window and city for each question.

A language model only names the temporal anchor of a question ("my Porto
trip", "NeurIPS 2023"); it never outputs a date. The window comes from the
timestamps of the corpus items that best match the anchor (their densest
cluster, optionally widened by explicit date ranges in their text), and the
city from the majority city inside that window. During retrieval the window
and city add a small score bonus; they never filter items out.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import prompts
from ..config import ChatModelConfig, TemporalConfig
from ..llm import ChatClient, TextEmbedder
from ..memory.records import parse_iso_date
from .fusion import bm25_tokenize, rrf_fuse

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Applying a scope during retrieval
# --------------------------------------------------------------------------- #
@dataclass
class TemporalPrior:
    """Soft bonuses for items inside a question's window and city."""

    in_window: Optional[np.ndarray] = None
    in_city: Optional[np.ndarray] = None
    date_lo: Optional[date] = None
    date_hi: Optional[date] = None
    anchor: Optional[str] = None
    relation: Optional[str] = None
    city: Optional[str] = None
    temporal_bonus: float = 0.05
    city_bonus: float = 0.03

    @property
    def active(self) -> bool:
        return self.in_window is not None

    @classmethod
    def inactive(cls) -> "TemporalPrior":
        return cls()

    @classmethod
    def from_scope(cls, scope: Optional[Mapping[str, Any]], corpus_ids: Sequence[str],
                   date_index: Mapping[str, date], city_index: Mapping[str, str], *,
                   temporal_bonus: float, city_bonus: float) -> "TemporalPrior":
        if not scope or not scope.get("has_temporal"):
            return cls.inactive()
        lo = parse_iso_date(scope.get("date_lo", "") or "")
        hi = parse_iso_date(scope.get("date_hi", "") or "")
        if not (lo and hi):
            return cls.inactive()
        city = (scope.get("city") or "").split(",")[0].strip().lower() or None
        in_window = window_mask(corpus_ids, date_index, lo, hi)
        if not bool(in_window.any()):
            return cls.inactive()  # a window that excludes everything is ignored
        in_city = None
        if city:
            in_city = np.array([city in city_index.get(item_id, "") for item_id in corpus_ids], dtype=bool)
        return cls(in_window=in_window, in_city=in_city, date_lo=lo, date_hi=hi,
                   anchor=scope.get("anchor"), relation=scope.get("relation"), city=city,
                   temporal_bonus=temporal_bonus, city_bonus=city_bonus)

    def apply(self, scores: np.ndarray) -> np.ndarray:
        if self.in_window is None:
            return scores
        scores = scores + self.temporal_bonus * self.in_window.astype(np.float32)
        if self.in_city is not None:
            scores = scores + self.city_bonus * self.in_city.astype(np.float32)
        return scores

    def context_block(self, seen_dates: Sequence[date]) -> str:
        """Router prompt section describing the window (empty when inactive)."""
        if not self.active:
            return ""
        lo = min(seen_dates).isoformat() if seen_dates else "n/a"
        hi = max(seen_dates).isoformat() if seen_dates else "n/a"
        return ("\n# Temporal context\n"
                f"Event: {self.anchor or '?'} (relation: {self.relation or 'during'})   "
                f"Window: {self.date_lo.isoformat()}..{self.date_hi.isoformat()}"
                f"{('   City: ' + self.city) if self.city else ''}\n"
                f"Evidence timestamps retrieved so far: {lo}..{hi}")


def window_mask(corpus_ids: Sequence[str], date_index: Mapping[str, date],
                lo: date, hi: date) -> np.ndarray:
    """True for items dated inside [lo, hi]; undated items are kept (True)."""
    keep = np.ones(len(corpus_ids), dtype=bool)
    for i, item_id in enumerate(corpus_ids):
        day = date_index.get(item_id)
        if day is not None and (day < lo or day > hi):
            keep[i] = False
    return keep


def load_scopes(path, question_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    scopes = {str(row["qa_id"]): row.get("scope") for row in rows}
    missing = [qid for qid in question_ids if qid not in scopes]
    if missing:
        raise ValueError(f"{len(missing)} questions have no temporal scope (first: {missing[:5]}); "
                         f"run `eviloom build-scopes` for this question file.")
    return scopes


# --------------------------------------------------------------------------- #
# Building scopes (one LLM call per question)
# --------------------------------------------------------------------------- #
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
        r"|sep(?:t)?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_RANGE_TWO_MONTHS = re.compile(
    rf"\b({_MON})\s+(\d{{1,2}})\s*[-–to]+\s*({_MON})\s*(\d{{1,2}}),?\s*(\d{{4}})\b", re.I)
_RANGE_ONE_MONTH = re.compile(rf"\b({_MON})\s+(\d{{1,2}})\s*[-–]\s*(\d{{1,2}}),?\s*(\d{{4}})\b", re.I)
_SINGLE_DATE = re.compile(rf"\b({_MON})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I)
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _safe_date(year: int, month: int, day: int) -> Optional[date]:
    try:
        return date(year, month, day)
    except Exception:
        return None


def extract_text_dates(text: str) -> List[date]:
    """Day-level dates in free text; both endpoints of a range are returned."""
    if not text:
        return []
    found: List[date] = []
    for m in _RANGE_TWO_MONTHS.finditer(text):
        mo1, d1, mo2, d2, yr = m.groups()
        for value in (_safe_date(int(yr), _MONTHS.get(mo1.lower(), 0), int(d1)),
                      _safe_date(int(yr), _MONTHS.get(mo2.lower(), 0), int(d2))):
            if value:
                found.append(value)
    for m in _RANGE_ONE_MONTH.finditer(text):
        mo, d1, d2, yr = m.groups()
        for value in (_safe_date(int(yr), _MONTHS.get(mo.lower(), 0), int(d1)),
                      _safe_date(int(yr), _MONTHS.get(mo.lower(), 0), int(d2))):
            if value:
                found.append(value)
    for m in _SINGLE_DATE.finditer(text):
        mo, d1, yr = m.groups()
        value = _safe_date(int(yr), _MONTHS.get(mo.lower(), 0), int(d1))
        if value:
            found.append(value)
    for m in _ISO_DATE.finditer(text):
        y, mo, d1 = m.groups()
        value = _safe_date(int(y), int(mo), int(d1))
        if value:
            found.append(value)
    return found


def _anchor_tokens(anchor: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (anchor or "").lower()))


@dataclass
class ResolvedScope:
    has_temporal: bool = False
    anchor: Optional[str] = None
    relation: str = "none"
    date_lo: Optional[str] = None
    date_hi: Optional[str] = None
    city: Optional[str] = None
    confidence: float = 0.0
    method: str = "unresolved"
    n_seed: int = 0
    n_cluster: int = 0
    seed_ids: List[str] = field(default_factory=list)

    def to_scope(self) -> Dict[str, Any]:
        scope: Dict[str, Any] = {"model_used": "corpus_grounded", "has_temporal": self.has_temporal}
        if self.has_temporal:
            scope.update(date_lo=self.date_lo, date_hi=self.date_hi, city=self.city,
                         anchor=self.anchor, relation=self.relation,
                         confidence=round(self.confidence, 3), method=self.method,
                         n_seed=self.n_seed, n_cluster=self.n_cluster)
        else:
            scope.update(anchor=self.anchor, relation=self.relation,
                         confidence=round(self.confidence, 3), method=self.method)
        return scope


class TemporalScoper:
    """Resolves the temporal scope of questions against the base corpus."""

    def __init__(self, *, chat: ChatClient, model: ChatModelConfig, embedder: TextEmbedder,
                 ids: Sequence[str], texts: Sequence[str], vectors: np.ndarray,
                 datetime_index: Mapping[str, datetime], city_index: Mapping[str, str],
                 config: TemporalConfig):
        from rank_bm25 import BM25Okapi

        if vectors.shape[0] != len(ids):
            raise ValueError("Scope vectors and corpus IDs differ in length")
        self.chat, self.model, self.embedder = chat, model, embedder
        self.ids, self.vectors = list(ids), vectors
        self.text_of = dict(zip(ids, texts))
        self.datetime_index, self.city_index = datetime_index, city_index
        self.config = config
        self.bm25 = BM25Okapi([bm25_tokenize(text) for text in texts])

    # ---- steps -----------------------------------------------------------------
    def extract_anchor(self, question: str) -> Dict[str, Any]:
        attempt = 0
        while True:
            try:
                content = self.chat.complete(self.model, [
                    {"role": "system", "content": prompts.TEMPORAL_ANCHOR_PROMPT},
                    {"role": "user", "content": f"Question: {question}"},
                ]).text
                if not content:
                    raise ValueError("empty anchor response")
                data = _loads_object(content)
                anchor = data.get("anchor")
                anchor = str(anchor).strip() if anchor else None
                if anchor and anchor.lower() in ("null", "none", ""):
                    anchor = None
                relation = str(data.get("relation") or "none").lower()
                if relation not in ("during", "before", "after", "none"):
                    relation = "during" if anchor else "none"
                return {"anchor": anchor, "relation": relation}
            except Exception as exc:
                attempt += 1
                if attempt > self.model.max_retries:
                    log.warning("Anchor extraction failed (%s); treating question as unanchored", exc)
                    return {"anchor": None, "relation": "none"}
                time.sleep(min(2 ** attempt, 8))

    def seed(self, anchor: str) -> List[str]:
        """Top corpus items for the anchor phrase (dense + BM25, fused with RRF)."""
        top_n = self.config.seed_items
        scores = self.vectors @ self.embedder.embed_query(anchor)
        dense = [int(i) for i in np.argsort(-scores)[: top_n * 4]]
        rankings = [dense]
        tokens = bm25_tokenize(anchor)
        if tokens:
            lexical = self.bm25.get_scores(tokens)
            # An anchor absent from the corpus vocabulary scores 0 everywhere; such a
            # ranking is arbitrary, so BM25 joins only when some item matches.
            if float(np.max(lexical)) > 0.0:
                rankings.append([int(i) for i in np.argsort(-lexical)[: top_n * 4]])
        fused = rrf_fuse(rankings, k=60) if len(rankings) > 1 else dense
        return [self.ids[i] for i in fused[:top_n]]

    def derive_window(self, seed_ids: List[str], anchor: str):
        """Densest cluster of seed dates, widened by in-text dates next to it."""
        gap, pad = self.config.cluster_gap_days, self.config.pad_days
        dated = sorted((self.datetime_index[i].date(), i) for i in seed_ids if i in self.datetime_index)
        if not dated:
            return None, None, "no_dates", 0
        runs: List[List[Tuple[date, str]]] = [[dated[0]]]
        for day, item_id in dated[1:]:
            if (day - runs[-1][-1][0]).days > gap:
                runs.append([(day, item_id)])
            else:
                runs[-1].append((day, item_id))
        tokens = _anchor_tokens(anchor)

        def run_key(run):
            mentions = sum(1 for _, i in run
                           if tokens and any(t in (self.text_of.get(i, "") or "").lower() for t in tokens))
            return len(run), mentions, run[-1][0]

        best = max(runs, key=run_key)
        lo, hi, method = best[0][0], best[-1][0], "seed_cluster"
        for item_id in seed_ids:
            for day in extract_text_dates(self.text_of.get(item_id, "") or ""):
                if lo - timedelta(days=gap) <= day <= hi + timedelta(days=gap):
                    if day < lo:
                        lo, method = day, "text_range"
                    if day > hi:
                        hi, method = day, "text_range"
        return lo - timedelta(days=pad), hi + timedelta(days=pad), method, len(best)

    def derive_city(self, seed_ids: List[str], lo: date, hi: date) -> Optional[str]:
        keys = []
        for item_id in seed_ids:
            moment = self.datetime_index.get(item_id)
            if moment is None or not (lo <= moment.date() <= hi):
                continue
            key = (self.city_index.get(item_id, "") or "").split(",")[0].strip().lower()
            if key:
                keys.append(key)
        if not keys:
            return None
        key, count = Counter(keys).most_common(1)[0]
        return key if count / len(keys) >= self.config.city_majority else None

    def resolve(self, question: str) -> ResolvedScope:
        extracted = self.extract_anchor(question)
        anchor, relation = extracted["anchor"], extracted["relation"]
        if not anchor:
            return ResolvedScope(has_temporal=False, anchor=None, relation="none", method="no_anchor")
        seeds = self.seed(anchor)
        lo, hi, method, n_cluster = self.derive_window(seeds, anchor)
        if lo is None or hi is None:
            return ResolvedScope(has_temporal=False, anchor=anchor, relation=relation, method="no_dates",
                                 n_seed=len(seeds), seed_ids=seeds[:10])
        span = (hi - lo).days
        city = self.derive_city(seeds, lo, hi)
        tokens = _anchor_tokens(anchor)
        mention = any(tokens and any(t in (self.text_of.get(i, "") or "").lower() for t in tokens)
                      for i in seeds if i in self.datetime_index and lo <= self.datetime_index[i].date() <= hi)
        confidence = (0.4 * (n_cluster >= self.config.min_cluster)
                      + 0.3 * (span <= self.config.max_span_days)
                      + 0.3 * (mention or method == "text_range"))
        has_temporal = confidence >= self.config.min_confidence and n_cluster >= self.config.min_cluster
        return ResolvedScope(
            has_temporal=has_temporal, anchor=anchor, relation=relation,
            date_lo=lo.isoformat() if has_temporal else None, date_hi=hi.isoformat() if has_temporal else None,
            city=city if has_temporal else None, confidence=confidence,
            method=method if has_temporal else "fallback_off",
            n_seed=len(seeds), n_cluster=n_cluster, seed_ids=seeds[:10])

    def resolve_all(self, qas: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Optional[Dict[str, Any]]] = [None] * len(qas)

        def work(qa):
            question = str(qa.get("question") or "")
            return {"qa_id": str(qa.get("id") or qa.get("qa_id")), "question": question,
                    "scope": self.resolve(question).to_scope()}

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            futures = {pool.submit(work, qa): i for i, qa in enumerate(qas)}
            for done, future in enumerate(as_completed(futures), start=1):
                i = futures[future]
                try:
                    out[i] = future.result()
                except Exception as exc:  # one question never stops the build
                    qa = qas[i]
                    log.warning("Scope resolution failed for %s: %s", qa.get("id"), exc)
                    out[i] = {"qa_id": str(qa.get("id") or qa.get("qa_id")),
                              "question": str(qa.get("question") or ""),
                              "scope": {"model_used": "corpus_grounded", "has_temporal": False,
                                        "method": "error"}}
                if done % max(1, len(qas) // 10) == 0 or done == len(qas):
                    log.info("  %d/%d scopes resolved", done, len(qas))
        active = sum(1 for row in out if row["scope"].get("has_temporal"))
        log.info("%d/%d questions have a temporal window", active, len(out))
        return out  # type: ignore[return-value]


def _loads_object(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end == -1:
            raise
        return json.loads(content[start:end + 1])
