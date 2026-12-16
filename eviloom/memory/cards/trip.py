"""Trip cards: one summary per stay in a city other than home.

Trips are found deterministically (contiguous runs of dated media in a non-home
city); a local VLM served behind an OpenAI-compatible API only writes the 2-3
sentence summary from a sample of item records and same-day e-mail summaries.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ... import prompts
from ...config import CardsConfig
from ...utils import read_json

log = logging.getLogger(__name__)


def _date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def _city_key(value: Any) -> str:
    return (value or "").split(",")[0].strip().lower()


def detect_home_cities(media: Iterable[Mapping[str, Any]]) -> Set[str]:
    """The most frequent city among the media records."""
    counts = Counter(_city_key(entry.get("city", "")) for entry in media if entry.get("city"))
    counts.pop("", None)
    return {counts.most_common(1)[0][0]} if counts else set()


def cluster_trips(media: Sequence[Mapping[str, Any]], home: Set[str], gap_days: int = 3,
                  min_items: int = 5) -> List[Tuple[str, List[Tuple[date, str, Mapping[str, Any]]]]]:
    by_city: Dict[str, List[Tuple[date, str, Mapping[str, Any]]]] = defaultdict(list)
    for entry in media:
        day, city = _date(entry.get("timestamp", "")), _city_key(entry.get("city"))
        stem = Path(entry.get("image_path") or entry.get("video_path", "")).stem
        if day and city and city not in home:
            by_city[city].append((day, stem, entry))
    trips = []
    for city, items in by_city.items():
        items.sort(key=lambda item: (item[0], item[1]))
        run = [items[0]]
        for item in items[1:]:
            if (item[0] - run[-1][0]).days <= gap_days:
                run.append(item)
            else:
                if len(run) >= min_items:
                    trips.append((city, run))
                run = [item]
        if len(run) >= min_items:
            trips.append((city, run))
    trips.sort(key=lambda trip: trip[1][0][0])
    return trips


def trip_prompt(city: str, run: Sequence[Tuple[date, str, Mapping[str, Any]]],
                emails_by_day: Mapping[str, List[str]]) -> str:
    lo, hi = run[0][0], run[-1][0]
    step = max(1, len(run) // 20)
    lines = [f"- {day} {stem}: {(entry.get('short_caption') or (entry.get('caption') or '')[:90])[:90]}"
             for day, stem, entry in run[::step][:20]]
    mails = []
    day = lo
    while day <= hi:
        mails.extend(f"- email {day}: {summary[:90]}" for summary in emails_by_day.get(day.isoformat(), []))
        day += timedelta(days=1)
    return prompts.TRIP_CARD_PROMPT.format(city=city.title(), date_lo=lo.isoformat(), date_hi=hi.isoformat(),
                                           n_items=len(run), lines="\n".join(lines + mails[:5]))


def build_trip_cards(image_records: Path, video_records: Path, emails: Path, sdk_client: Any, model: str,
                     config: CardsConfig) -> List[Dict[str, Any]]:
    media = list(read_json(image_records)) + list(read_json(video_records))
    emails_by_day: Dict[str, List[str]] = defaultdict(list)
    for entry in read_json(emails):
        day = str(entry.get("timestamp", ""))[:10]
        if day:
            emails_by_day[day].append(entry.get("short_summary", ""))
    home = {city.lower() for city in config.home_cities} or detect_home_cities(media)
    trips = cluster_trips(media, home, config.trip_gap_days, config.trip_min_items)
    log.info("Home city: %s; %d trips found", ", ".join(sorted(home)) or "-", len(trips))
    cards = []
    for i, (city, run) in enumerate(trips, start=1):
        lo, hi = run[0][0], run[-1][0]
        try:
            card = _summarise(sdk_client, model, config, trip_prompt(city, run, emails_by_day))
        except Exception as exc:
            log.warning("Trip %s %s..%s: summary failed (%s)", city, lo, hi, exc)
            card = f"({city}, {lo}..{hi}, {len(run)} items — summary failed)"
        cards.append({"trip_id": f"trip__{lo.isoformat()}__{city.replace(' ', '_')}", "city": city,
                      "date_lo": lo.isoformat(), "date_hi": hi.isoformat(), "n_items": len(run), "card": card})
        log.info("[%d/%d] %s %s..%s (%d items)", i, len(trips), city.title(), lo, hi, len(run))
    return cards


def _summarise(sdk_client: Any, model: str, config: CardsConfig, prompt: str, retries: int = 4) -> str:
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            response = sdk_client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=config.trip_max_tokens, temperature=config.trip_temperature)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            last = exc
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Trip summary failed: {type(last).__name__}: {last}")
