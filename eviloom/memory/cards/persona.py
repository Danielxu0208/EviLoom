"""Persona cards: a few durable facts about the user, derived deterministically.

Three blocks, each becoming one card:

* ``home``: the primary residence (the most frequent city) and a secondary one,
  grounded in items whose captions describe activities at home;
* ``timeline``: trips away from home as absolute date ranges;
* ``home_config``: e-mails that mention personal technical settings (Wi-Fi, home
  server, router, compute quota), listed as candidates.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

HOME_ACTIVITY = re.compile(r"\b(at home|my flat|my apartment|my kitchen|home kitchen|cooking at home|"
                           r"living room|my desk|my room|my place|home-cooked|homemade)\b", re.I)
CONFIG_KEYWORDS = re.compile(r"\b(wifi|wi-fi|password|passphrase|ssid|ip address|media server|"
                             r"nas|home server|quota|csd3|directory limit|router|static ip)\b", re.I)


def _city_key(value: Any) -> str:
    return (value or "").split(",")[0].strip().lower()


def _date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def home_block(media: Sequence[Mapping[str, Any]], *, min_secondary_items: int = 3) -> Dict[str, Any]:
    """Primary home = most frequent city; secondary = most frequent other city among home-activity items.

    Raw frequency alone would pick a city the user often visits for the day, so the
    secondary home has to be supported by captions such as "cooking at home".
    """
    counts = Counter(_city_key(item.get("city", "")) for item in media if item.get("city"))
    counts.pop("", None)
    if not counts:
        raise ValueError("Persona cards need at least one media record with a city.")
    total = sum(counts.values())
    primary = counts.most_common(1)[0]
    at_home = Counter(_city_key(item.get("city", "")) for item in media
                      if HOME_ACTIVITY.search((item.get("caption") or "") + " " + (item.get("short_caption") or ""))
                      and _city_key(item.get("city", "")))
    others = [city for city, _ in at_home.most_common() if city != primary[0]]
    secondary = ((others[0], at_home[others[0]])
                 if others and at_home[others[0]] >= min_secondary_items else None)
    value = f"Primary home: {primary[0].title()} ({primary[1]} items, {primary[1] / total * 100:.0f}% of geotagged corpus)."
    if secondary:
        value += f"\nSecondary home: {secondary[0].title()} ({secondary[1]} home-activity items)."
    return {
        "label": "home",
        "description": "The user's primary (and secondary) residence city. Primary = dominant "
                       "non-travel city; secondary = grounded from home-activity captions. Used to "
                       "resolve 'at home / my flat / my place' anchors to a city.",
        "value": value,
        "provenance": {"primary": primary, "secondary": secondary, "home_signal": at_home.most_common(4)},
    }


def timeline_block(media: Sequence[Mapping[str, Any]], home: Set[str], *, gap_days: int = 3,
                   min_items: int = 3) -> Dict[str, Any]:
    """Trips = runs of dates in one non-home city, at most ``gap_days`` apart."""
    by_city: Dict[str, List[date]] = defaultdict(list)
    for item in media:
        day, city = _date(item.get("timestamp", "")), _city_key(item.get("city", ""))
        if day and city and city not in home:
            by_city[city].append(day)
    trips = []
    for city, days in by_city.items():
        days.sort()
        runs = [[days[0]]]
        for day in days[1:]:
            if (day - runs[-1][-1]).days <= gap_days:
                runs[-1].append(day)
            else:
                runs.append([day])
        trips.extend((run[0], run[-1], city.title(), len(run)) for run in runs if len(run) >= min_items)
    trips.sort()
    lines = [f"- {lo.isoformat()}..{hi.isoformat()}  {city} ({n} items)" for lo, hi, city, n in trips]
    return {
        "label": "timeline",
        "description": "Chronological list of the user's trips away from home (contiguous "
                       "date-runs in non-home cities). Anchors named-event/relative-time queries.",
        "value": "Trips (absolute dates):\n" + "\n".join(lines),
        "provenance": {"n_trips": len(trips)},
    }


def home_config_block(emails: Sequence[Mapping[str, Any]], *, max_candidates: int = 8) -> Dict[str, Any]:
    """E-mails about personal technical settings, one line each (date, ID and summary)."""
    hits = [(e["id"], str(e.get("timestamp", ""))[:10], e.get("short_summary", ""))
            for e in emails if CONFIG_KEYWORDS.search(e.get("short_summary", "") + " " + e.get("detail", ""))]
    value = "\n".join(f"- candidate [{item_id} {day}]: {summary[:80]}"
                      for item_id, day, summary in hits[:max_candidates])
    return {
        "label": "home_config",
        "description": "Durable personal/home technical config facts (wifi password, home-server IP, "
                       "HPC quota, etc.). Fact-serving: the value directly answers 'what is my X' questions.",
        "value": value or "(none found)",
        "provenance": {"n_email_hits": len(hits), "n_facts": 0},
    }


def build_persona(media: Sequence[Mapping[str, Any]], emails: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The persona blocks; trips in the timeline exclude both the primary and the secondary home."""
    home = home_block(media)
    home_keys = {home["provenance"]["primary"][0]}
    if home["provenance"]["secondary"]:
        home_keys.add(home["provenance"]["secondary"][0])
    return {"blocks": [home, timeline_block(media, home_keys), home_config_block(emails)],
            "home_keys": sorted(home_keys)}
