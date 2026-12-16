"""Place and venue cards, derived deterministically from the media records.

A place card summarises every city in the memory (item count, date span, visit
windows) and marks the most frequent city as home; venue cards cover recurring named
venues taken from the start of ``location_name``.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

VENUE_PATTERN = re.compile(r"^([A-Z][\w&'.-]+(?: [A-Z][\w&'.-]+){0,3})")


def _date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def visit_windows(dates: Sequence[date], gap: int = 5) -> List[Tuple[str, str, int]]:
    """Runs of dates no more than ``gap`` days apart that contain at least two items."""
    ordered = sorted(dates)
    runs = [[ordered[0]]]
    for day in ordered[1:]:
        if (day - runs[-1][-1]).days <= gap:
            runs[-1].append(day)
        else:
            runs.append([day])
    return [(r[0].isoformat(), r[-1].isoformat(), len(r)) for r in runs if len(r) >= 2]


def build_place_cards(media: Sequence[Mapping[str, Any]], *, gap_days: int = 5, top_venues: int = 40,
                      min_venue_items: int = 5) -> Dict[str, Any]:
    city_dates: Dict[str, List[date]] = defaultdict(list)
    venue_city: Dict[str, Counter] = defaultdict(Counter)
    venue_count: Counter = Counter()
    for item in media:
        city = (item.get("city") or "").split(",")[0].strip()
        day = _date(item.get("timestamp"))
        if city and day:
            city_dates[city].append(day)
        match = VENUE_PATTERN.match(item.get("location_name") or "")
        if match and not match.group(1)[0].isdigit() and len(match.group(1)) > 3:
            venue_count[match.group(1)] += 1
            if city:
                venue_city[match.group(1)][city] += 1

    home = max(city_dates, key=lambda c: len(city_dates[c])) if city_dates else ""
    place_cards = []
    for city, dates in sorted(city_dates.items(), key=lambda x: -len(x[1])):
        visits = visit_windows(dates, gap=gap_days)
        tag = "HOME" if city == home else ("frequent" if len(dates) >= 50 else "visited")
        card = (f"Place: {city} ({tag}). {len(dates)} media items, "
                f"{dates and min(dates).isoformat()}..{dates and max(dates).isoformat()}. "
                f"{len(visits)} visit-windows"
                + (f"; e.g. {visits[0][0]}..{visits[0][1]}" if visits else "") + ".")
        place_cards.append({"type": "place", "place": city, "tag": tag, "n": len(dates), "visits": visits,
                            "card": card})

    venue_cards = []
    for venue, count in venue_count.most_common(top_venues):
        if count < min_venue_items:
            continue
        city = venue_city[venue].most_common(1)[0][0] if venue_city[venue] else None
        venue_cards.append({"type": "venue", "venue": venue, "city": city, "n": count,
                            "card": f"Venue: {venue} in {city}. Appears in {count} media items."})

    return {"home": home, "place_cards": place_cards, "venue_cards": venue_cards}
