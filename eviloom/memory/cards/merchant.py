"""Merchant and trip-spend cards.

Spending questions ("how much did I spend at X?", "what did the trip cost?") need a sum
over many receipts, more than retrieval can return. A local VLM reads candidate e-mails
(chosen by a keyword and a currency amount) and extracts one transaction per e-mail;
the cards are then plain deterministic sums per merchant and per trip.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ... import prompts
from ...utils import read_json, write_json

log = logging.getLogger(__name__)

MONEY = re.compile(r'[£$€]\s?\d[\d,]*(?:\.\d{2})?')
TRANSACTION_KEYWORDS = re.compile(
    r'\border|receipt|payment|invoice|paid|total|purchase|booking|reservation|'
    r'confirm|ticket|checkout|charged|refund|subscription\b', re.I)


# --------------------------------------------------------------------------- #
# Transaction extraction (one VLM call per candidate e-mail)
# --------------------------------------------------------------------------- #
def transaction_candidates(emails: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """E-mails that mention a transaction keyword and contain a currency amount."""
    return [e for e in emails
            if TRANSACTION_KEYWORDS.search(e.get("short_summary", "") + " " + str(e.get("detail", "")))
            and MONEY.search(str(e.get("detail", "")))]


def _parse_object(text: str) -> Optional[Dict[str, Any]]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def _extract_one(sdk_client: Any, model: str, email: Mapping[str, Any], attempts: int = 4) -> Dict[str, Any]:
    text = f"Date: {str(email.get('timestamp'))[:10]}\n{email.get('detail') or email.get('short_summary', '')}"
    messages = [{"role": "user", "content": prompts.TRANSACTION_PROMPT + "\n\nEMAIL:\n" + text[:2000]}]
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            response = sdk_client.chat.completions.create(model=model, messages=messages, max_tokens=300,
                                                          temperature=0.0)
            raw = response.choices[0].message.content
            break
        except Exception as exc:
            last = exc
            time.sleep(min(2 ** attempt, 8))
    else:
        raise RuntimeError(f"transaction extraction failed: {type(last).__name__}: {last}")
    record = _parse_object(raw)
    if record is None:
        raise ValueError(f"unparseable reply: {raw[:80]}")
    record["email_id"] = email["id"]
    record["ts"] = str(email.get("timestamp"))[:10]
    return record


def extract_transactions(emails: Sequence[Mapping[str, Any]], sdk_client: Any, model: str, out_path: Path,
                         *, workers: int = 12) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """Extract transactions into ``out_path`` (e-mail ID -> record), resuming earlier progress.

    Returns the records and the number of e-mails that failed; rerunning retries those.
    """
    candidates = transaction_candidates(emails)
    done: Dict[str, Dict[str, Any]] = read_json(out_path) if out_path.exists() else {}
    todo = [e for e in candidates if e["id"] not in done]
    log.info("Transactions: %d candidate e-mails, %d already extracted, %d to do", len(candidates), len(done), len(todo))
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_extract_one, sdk_client, model, e): e for e in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            email = futures[future]
            try:
                done[email["id"]] = future.result()
            except Exception as exc:
                failed += 1
                log.warning("Transaction extraction failed for %s: %s", email["id"], exc)
            if n % 50 == 0 or n == len(todo):
                write_json(out_path, done, indent=0)
                log.info("  %d/%d e-mails", n, len(todo))
    write_json(out_path, done, indent=0)
    if failed:
        log.warning("%d e-mails failed; run build-cards again to retry them", failed)
    return done, failed


# --------------------------------------------------------------------------- #
# Cards (deterministic)
# --------------------------------------------------------------------------- #
def normalise_merchant(name: Any) -> Optional[str]:
    if not name:
        return None
    name = re.sub(r'\.(co\.uk|com|org|net)\b', '', str(name), flags=re.I).strip()
    return name.split('/')[0].strip().title() or None


def _date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def build_merchant_cards(transactions: Mapping[str, Mapping[str, Any]],
                         trips: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Per-merchant spend cards and per-trip spend cards (trips from the trip cards)."""
    txns = [dict(r) for r in transactions.values()
            if r.get("is_transaction") and isinstance(r.get("total"), (int, float))]
    for r in txns:
        r["_merchant"] = normalise_merchant(r.get("merchant"))
        r["_date"] = _date(r.get("ts") or r.get("date"))

    by_merchant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in txns:
        if r["_merchant"]:
            by_merchant[r["_merchant"]].append(r)
    merchant_cards = []
    for merchant, rows in sorted(by_merchant.items(), key=lambda x: -sum(float(t["total"]) for t in x[1])):
        rows.sort(key=lambda t: t.get("ts", ""))
        total = round(sum(float(t["total"]) for t in rows), 2)
        currency = next((t.get("currency") for t in rows if t.get("currency")), "GBP")
        lines = [f"{t['ts']}: {currency} {t['total']} — {(t.get('items') or t.get('category') or '')[:50]}"
                 for t in rows]
        card = (f"Merchant: {merchant}. {len(rows)} transactions, {currency} {total} total spend, "
                f"{rows[0]['ts']}..{rows[-1]['ts']}. Categories: "
                f"{', '.join(sorted(set(t.get('category', 'other') for t in rows)))}.\n" + "\n".join(lines))
        merchant_cards.append({"type": "merchant", "merchant": merchant, "n": len(rows), "total": total,
                               "currency": currency, "date_lo": rows[0]["ts"], "date_hi": rows[-1]["ts"],
                               "txn_ids": [t["email_id"] for t in rows], "card": card})

    trip_cards = []
    for trip in trips or []:
        lo, hi = _date(trip["date_lo"]), _date(trip["date_hi"])
        if not lo or not hi:
            continue
        in_trip = [r for r in txns if r["_date"] and lo <= r["_date"] <= hi]
        if not in_trip:
            continue
        total = round(sum(float(t["total"]) for t in in_trip), 2)
        by_category: Dict[str, float] = defaultdict(float)
        for t in in_trip:
            by_category[t.get("category", "other")] += float(t["total"])
        card = (f"Trip to {trip['city'].title()} {trip['date_lo']}..{trip['date_hi']}: "
                f"GBP {total} spend across {len(in_trip)} transactions "
                f"({', '.join(f'{k} £{round(v)}' for k, v in sorted(by_category.items(), key=lambda x: -x[1]))}).")
        trip_cards.append({"type": "trip_spend", "trip_id": trip.get("trip_id"), "city": trip["city"],
                           "date_lo": trip["date_lo"], "date_hi": trip["date_hi"], "total": total,
                           "n": len(in_trip), "card": card})

    return {"merchant_cards": merchant_cards, "trip_spend_cards": trip_cards,
            "grand_total": round(sum(float(t["total"]) for t in txns), 2), "n_txns": len(txns)}
