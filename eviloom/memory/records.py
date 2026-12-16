"""Query-agnostic item records: rendering, corpus order and metadata indexes.

Every memory item (image, video, email, card) becomes one text record. The
corpus order defined here is the row order of both retrieval indexes, so it
must never change between building an index and using it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..utils import read_json

CARD_PREFIX = "tier__"


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def media_id(entry: Mapping[str, Any], modality: str) -> Optional[str]:
    """The item ID of a media record: the file stem of its source path."""
    if modality == "image":
        raw = entry.get("image_path")
    else:
        raw = entry.get("video_path") or entry.get("image_path")
    return Path(str(raw)).stem if raw else None


def render_media_record(entry: Mapping[str, Any], item_id: str, modality: str) -> str:
    tags = entry.get("tags", []) or []
    tags_text = ", ".join(tags) if isinstance(tags, list) else str(tags)
    return "\n".join([
        f"ID: {item_id}",
        f"Type: {modality}",
        f"Timestamp: {entry.get('timestamp', '') or ''}",
        f"Location: {entry.get('location_name', '') or ''}",
        f"Short Caption: {entry.get('short_caption', '') or ''}",
        f"Caption: {entry.get('caption', '') or ''}",
        f"OCR: {entry.get('ocr_text', '') or ''}",
        f"Tags: {tags_text}",
    ])


def render_email_record(entry: Mapping[str, Any]) -> str:
    return "\n".join([
        f"ID: {entry.get('id', '') or ''}",
        f"Timestamp: {entry.get('timestamp', '') or ''}",
        f"Summary: {entry.get('short_summary', '') or ''}",
        f"Detail: {entry.get('detail', '') or ''}",
    ])


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
@dataclass
class Corpus:
    """Ordered memory items. Row ``i`` of every index belongs to ``ids[i]``."""

    ids: List[str]
    texts: List[str]
    modalities: List[str]
    base_size: int  # images + videos + emails; cards follow
    index_of: Dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index_of = {item_id: i for i, item_id in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def fingerprint(self) -> str:
        """MD5 of the newline-joined IDs; binds an index to this exact order."""
        return order_fingerprint(self.ids)

    @property
    def text_sha256(self) -> str:
        payload = json.dumps([[i, t] for i, t in zip(self.ids, self.texts)],
                             ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def modality(self, item_id: str) -> Optional[str]:
        index = self.index_of.get(item_id)
        return self.modalities[index] if index is not None else None


def order_fingerprint(ids: Sequence[str]) -> str:
    return hashlib.md5("\n".join(ids).encode()).hexdigest()


def load_corpus(image_records: Path | str, video_records: Path | str, emails: Path | str,
                cards: Optional[Path | str] = None) -> Corpus:
    """Images, then videos, then emails, then cards (first occurrence of an ID wins)."""
    ids: List[str] = []
    texts: List[str] = []
    modalities: List[str] = []
    for modality, path in (("image", image_records), ("video", video_records)):
        for entry in read_json(path):
            item_id = media_id(entry, modality)
            if not item_id:
                continue
            ids.append(item_id)
            texts.append(render_media_record(entry, item_id, modality))
            modalities.append(modality)
    for entry in read_json(emails):
        if not entry.get("id"):
            continue
        ids.append(entry["id"])
        texts.append(render_email_record(entry))
        modalities.append("email")
    base_size = len(ids)
    if cards is not None:
        seen = set(ids)
        for item in read_json(cards):
            item_id = item.get("id")
            if item_id and item_id not in seen:
                seen.add(item_id)
                ids.append(item_id)
                texts.append(item["text"])
                modalities.append(item.get("modality") or "card")
    if not ids:
        raise ValueError("The memory corpus is empty")
    return Corpus(ids=ids, texts=texts, modalities=modalities, base_size=base_size)


# --------------------------------------------------------------------------- #
# Metadata indexes
# --------------------------------------------------------------------------- #
def parse_iso_date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def _iter_media(image_records: Path | str, video_records: Path | str) -> Iterable[Tuple[str, Mapping[str, Any]]]:
    for entry in read_json(image_records):
        raw = entry.get("image_path", "")
        if raw:
            yield Path(str(raw)).stem, entry
    for entry in read_json(video_records):
        raw = entry.get("video_path", "") or entry.get("image_path", "")
        if raw:
            yield Path(str(raw)).stem, entry


def build_date_index(image_records: Path | str, video_records: Path | str,
                     emails: Path | str) -> Dict[str, date]:
    """Item ID -> calendar date of its stored timestamp."""
    index: Dict[str, date] = {}
    for item_id, entry in _iter_media(image_records, video_records):
        day = parse_iso_date(entry.get("timestamp", "") or "")
        if day:
            index[item_id] = day
    for entry in read_json(emails):
        day = parse_iso_date(entry.get("timestamp", "") or "")
        if entry.get("id") and day:
            index[entry["id"]] = day
    return index


def build_city_index(image_records: Path | str, video_records: Path | str,
                     emails: Path | str) -> Dict[str, str]:
    """Item ID -> lower-cased ``city`` field (emails carry no location)."""
    index: Dict[str, str] = {}
    for item_id, entry in _iter_media(image_records, video_records):
        index[item_id] = str(entry.get("city", "") or "").lower()
    for entry in read_json(emails):
        if entry.get("id"):
            index[entry["id"]] = ""
    return index


def build_datetime_index(image_records: Path | str, video_records: Path | str,
                         emails: Path | str) -> Dict[str, datetime]:
    """Item ID -> full timestamp (used by temporal scoping)."""
    index: Dict[str, datetime] = {}
    for item_id, entry in _iter_media(image_records, video_records):
        moment = parse_datetime(entry.get("timestamp", ""))
        if moment:
            index[item_id] = moment
    for entry in read_json(emails):
        moment = parse_datetime(entry.get("timestamp", ""))
        if entry.get("id") and moment:
            index[entry["id"]] = moment
    return index


def parse_datetime(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:19], fmt)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(text[:19])
    except Exception:
        return None


ImageCatalog = Dict[str, Tuple[datetime, str]]


def build_image_catalog(image_records: Path | str) -> ImageCatalog:
    """Image ID -> (local capture time, normalised city), validated strictly.

    Local evidence completion needs an exact local timestamp and a city for every
    image, so malformed records raise instead of being skipped.
    """
    payload = read_json(image_records)
    if not isinstance(payload, list):
        raise ValueError("image records must be a JSON list")
    catalog: ImageCatalog = {}
    for row, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"image record {row} must be an object")
        raw = entry.get("image_path")
        if not raw:
            raise ValueError(f"image record {row} is missing image_path")
        item_id = Path(str(raw)).stem
        if not item_id:
            raise ValueError(f"image record {row} has an empty file stem")
        if item_id in catalog:
            raise ValueError(f"duplicate image id {item_id!r}")
        text = str(entry.get("timestamp") or "").strip()
        moment = None
        if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", text):
            try:
                moment = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                moment = None
        if moment is None:
            raise ValueError(f"image record {row} ({item_id!r}) needs a timestamp YYYY-MM-DD HH:MM:SS")
        city = str(entry.get("city") or "").strip().lower()
        if not city:
            raise ValueError(f"image record {row} ({item_id!r}) needs a non-empty city")
        catalog[item_id] = (moment, city)
    return catalog
