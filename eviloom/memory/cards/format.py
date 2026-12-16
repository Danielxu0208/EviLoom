"""Render aggregate memory cards as retrievable records.

Cards summarise many items at once (spending per merchant or per trip, visits
per place or venue, trips, and durable persona facts). They are built once,
offline and without the questions, and are indexed next to the item records.
Card IDs have the form ``tier__<type>__<slug>``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...utils import read_json, write_json
from ..records import CARD_PREFIX

log = logging.getLogger(__name__)


def slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(value).lower().strip())
    return re.sub(r"_+", "_", value).strip("_")


def card_id(card_type: str, key: str) -> str:
    return f"{CARD_PREFIX}{card_type}__{slug(key)}"


def format_merchant_card(c: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    merchant = c.get("merchant") or "unknown"
    item_id = card_id("merchant", merchant)
    txn_ids = c.get("txn_ids") or []
    sample = ", ".join(txn_ids[:8]) + ("..." if len(txn_ids) > 8 else "")
    text = (f"ID: {item_id}\n"
            f"Type: merchant_card\n"
            f"Merchant: {merchant}\n"
            f"Total: {c.get('currency', '')} {c.get('total', '?'):.2f} ({c.get('n', '?')} transactions, "
            f"{c.get('date_lo', '?')} to {c.get('date_hi', '?')})\n"
            f"Transaction emails: {sample}\n"
            f"Summary: {c.get('card') or ''}")
    meta = {"merchant": merchant, "total": c.get("total"), "currency": c.get("currency"), "n": c.get("n"),
            "date_lo": c.get("date_lo"), "date_hi": c.get("date_hi"), "txn_ids": txn_ids}
    return item_id, text, meta


def format_place_card(c: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    place = c.get("place") or "unknown_place"
    item_id = card_id("place", place)
    visits = c.get("visits") or []
    summary = "; ".join(f"{v[0]}..{v[1]} ({v[2]} items)" for v in visits[:5]) + ("..." if len(visits) > 5 else "")
    text = (f"ID: {item_id}\n"
            f"Type: place_card\n"
            f"Place: {place} (tag={c.get('tag', 'VISITED')})\n"
            f"Total items: {c.get('n', '?')}\n"
            f"Visits: {summary}")
    meta = {"place": place, "tag": c.get("tag"), "n": c.get("n"), "visits": visits}
    return item_id, text, meta


def format_trip_card(c: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    trip = c.get("trip_id") or f"trip_{c.get('city', '?')}_{c.get('date_lo', '?')}"
    item_id = card_id("trip", trip)
    text = (f"ID: {item_id}\n"
            f"Type: trip_card\n"
            f"Trip: {c.get('city', '?')} {c.get('date_lo', '?')} to {c.get('date_hi', '?')}\n"
            f"Items: {c.get('n_items', '?')}\n"
            f"Summary: {c.get('card') or ''}")
    meta = {"trip_id": trip, "city": c.get("city"), "date_lo": c.get("date_lo"),
            "date_hi": c.get("date_hi"), "n_items": c.get("n_items")}
    return item_id, text, meta


def format_persona_block(block: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    label = block.get("label") or "persona"
    item_id = card_id("persona", label)
    text = (f"ID: {item_id}\n"
            f"Type: persona_card\n"
            f"Label: {label}\n"
            f"Description: {block.get('description', '')}\n"
            f"Value: {block.get('value', '')}")
    return item_id, text, {"label": label, "description": block.get("description")}


def assemble_cards(*, merchant: Optional[Path] = None, place: Optional[Path] = None,
                   trip: Optional[Path] = None, persona: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Cards in a fixed order (merchant, trip spend, place, venue, trip, persona), unique by ID."""
    cards: List[Dict[str, Any]] = []
    seen = set()

    def add(item_id: str, text: str, meta: Dict[str, Any], card_type: str, prose: str) -> None:
        if item_id not in seen:
            seen.add(item_id)
            cards.append({"id": item_id, "text": text, "type": card_type, "card": prose, "metadata": meta})

    if merchant and Path(merchant).exists():
        data = read_json(merchant)
        for kind, key in (("merchant", "merchant_cards"), ("trip_spend", "trip_spend_cards")):
            for c in data.get(key, []):
                item_id, text, meta = format_merchant_card(c)
                add(item_id, text, meta, kind, c.get("card") or text)
    if place and Path(place).exists():
        data = read_json(place)
        for kind, key in (("place", "place_cards"), ("venue", "venue_cards")):
            for c in data.get(key, []):
                item_id, text, meta = format_place_card(c)
                add(item_id, text, meta, kind, text)
    if trip and Path(trip).exists():
        for c in read_json(trip):
            item_id, text, meta = format_trip_card(c)
            add(item_id, text, meta, "trip", c.get("card") or text)
    if persona and Path(persona).exists():
        for block in read_json(persona).get("blocks", []):
            item_id, text, meta = format_persona_block(block)
            add(item_id, text, meta, "persona", block.get("value") or text)
    log.info("Assembled %d cards", len(cards))
    return cards


def write_cards(cards: List[Dict[str, Any]], items_file: Path, index_file: Path) -> None:
    """``items_file`` is indexed for retrieval; ``index_file`` gives the Answerer each card's prose."""
    write_json(items_file, [{"id": c["id"], "modality": "tier", "text": c["text"]} for c in cards])
    write_json(index_file, {c["id"]: {"type": c["type"], "card": c["card"], "metadata": c["metadata"]}
                            for c in cards})
    empty = [c["id"] for c in cards if not (c.get("card") or "").strip()]
    if empty:
        log.warning("%d cards have empty prose (first: %s)", len(empty), empty[:5])
