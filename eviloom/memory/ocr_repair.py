"""OCR repair of the media records shown to the Answerer.

Two problems in VLM-generated OCR text are repaired after record generation:

1. Runaway repetition. Greedy decoding sometimes loops ("Rail Rail Rail Rail ...").
   Items whose OCR repeats a token three or more times in a row are re-read with the
   same OCR instruction at escalating sampling temperatures (0.6, 0.9, 1.2; two samples
   each). The first non-degenerate reply is kept; if none is, the original text is
   collapsed deterministically.
2. "No visible text" disclaimers. Replies such as "(No text is visible in the image.)"
   are emptied so that thousands of items do not share the same spurious OCR text.

Finally the records are put in the order of the retrieval records.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import prompts
from ..media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, find_media_file

log = logging.getLogger(__name__)

TEMPERATURES = (0.6, 0.9, 1.2)
SAMPLES_PER_TEMPERATURE = 2


# --------------------------------------------------------------------------- #
# Runaway repetition
# --------------------------------------------------------------------------- #
def max_run(text: Optional[str]) -> int:
    """Length of the longest run of identical consecutive whitespace tokens."""
    tokens = (text or "").split()
    best = run = 1
    for i in range(1, len(tokens)):
        run = run + 1 if tokens[i] == tokens[i - 1] else 1
        best = max(best, run)
    return best if tokens else 0


def degenerate(text: Optional[str]) -> bool:
    return max_run(text) >= 3


def collapse_repetition(text: Optional[str], max_run_keep: int = 2, max_len: int = 1500) -> Optional[str]:
    """Deterministic fallback: cap token runs and repeated 2-4-grams, then truncate."""
    if not text:
        return text
    kept: List[str] = []
    run = 1
    for token in text.split():
        if kept and token == kept[-1]:
            run += 1
            if run <= max_run_keep:
                kept.append(token)
        else:
            run = 1
            kept.append(token)
    collapsed = " ".join(kept)
    for n in (4, 3, 2):
        collapsed = re.sub(r'(\b(?:\S+\s+){%d}\S+\b)(?:\s+\1){2,}' % (n - 1), r'\1', collapsed)
    return collapsed[:max_len]


def _image_payload(item_id: str, image_dir: Path) -> Optional[str]:
    path = find_media_file(image_dir, item_id, IMAGE_EXTENSIONS)
    return base64.b64encode(path.read_bytes()).decode() if path else None


def _video_payload(item_id: str, video_dir: Path, frame_dir: Path) -> Optional[str]:
    """The frame one second into the video."""
    frame = frame_dir / f"{item_id}.jpg"
    frame_dir.mkdir(parents=True, exist_ok=True)
    if not frame.exists():
        source = find_media_file(video_dir, item_id, VIDEO_EXTENSIONS)
        if source is None:
            return None
        subprocess.run(["ffmpeg", "-y", "-ss", "1", "-i", str(source), "-vframes", "1", str(frame)],
                       capture_output=True)
    return base64.b64encode(frame.read_bytes()).decode() if frame.exists() else None


def _read_text(sdk_client: Any, model: str, image_b64: str, temperature: float) -> Optional[str]:
    try:
        response = sdk_client.chat.completions.create(model=model, messages=[{"role": "user", "content": [
            {"type": "text", "text": prompts.OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}],
            max_tokens=320, temperature=temperature)
        return (response.choices[0].message.content or "").strip()
    except Exception:
        return None


def _repair_one(item_id: str, modality: str, original: str, sdk_client: Any, model: str, image_dir: Path,
                video_dir: Path, frame_dir: Path) -> Tuple[str, Optional[str], str]:
    payload = (_image_payload(item_id, image_dir) if modality == "image"
               else _video_payload(item_id, video_dir, frame_dir))
    if payload is None:
        return item_id, collapse_repetition(original), "no-media"
    for temperature in TEMPERATURES:
        for _ in range(SAMPLES_PER_TEMPERATURE):
            text = _read_text(sdk_client, model, payload, temperature)
            if text is not None and not degenerate(text):
                return item_id, text, f"fixed@t{temperature}"
    return item_id, collapse_repetition(original), "sanitized-fallback"


def repair_repetition(records: Sequence[Dict[str, Any]], modality: str, sdk_client: Any, model: str, *,
                      image_dir: Path, video_dir: Path, frame_dir: Path,
                      workers: int = 16) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Re-read every record whose OCR text is degenerate; returns the records (one per ID) and stats."""
    key = "image_path" if modality == "image" else "video_path"
    by_id = {os.path.basename(entry[key]).split(".")[0]: entry for entry in records}
    targets = [(item_id, entry) for item_id, entry in by_id.items() if degenerate(entry.get("ocr_text") or "")]
    log.info("OCR repair (%s): %d records with runaway repetition", modality, len(targets))
    stats: Dict[str, int] = {"fixed": 0, "sanitized-fallback": 0, "no-media": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_repair_one, item_id, modality, entry.get("ocr_text") or "", sdk_client, model,
                               image_dir, video_dir, frame_dir) for item_id, entry in targets]
        for future in as_completed(futures):
            item_id, text, status = future.result()
            by_id[item_id]["ocr_text"] = text
            by_id[item_id]["ocr_fixed"] = status
            stats["fixed" if status.startswith("fixed") else status] += 1
    residual = sum(1 for entry in by_id.values() if degenerate(entry.get("ocr_text") or ""))
    log.info("OCR repair (%s): %s, %d still degenerate", modality, stats, residual)
    return list(by_id.values()), stats


# --------------------------------------------------------------------------- #
# "No visible text" disclaimers
# --------------------------------------------------------------------------- #
NO_TEXT_DISCLAIMER = re.compile(
    r"^\s*\(?\s*(?:"
    r"none|"
    r"there\s+(?:is|are)\s+no\s+(?:visible|readable|discernible)\s+text\b.*|"
    r"no\s+(?:visible|readable|discernible)\s+text\b.*|"
    r"no\s+text\s+(?:is\s+)?visible\b.*|"
    r"the\s+(?:image|video|frames?)\s+(?:contains?|has|have)\s+no\s+(?:visible|readable|discernible)\s+text\b.*"
    r")\s*\)?\s*$",
    re.I | re.S,
)


def is_no_text_disclaimer(text: Optional[str], max_len: int = 200) -> bool:
    return bool(text) and len(text) <= max_len and bool(NO_TEXT_DISCLAIMER.match(text))


def clean_ocr_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return "" if is_no_text_disclaimer(text) else text


def clean_and_reorder(records: Sequence[Mapping[str, Any]], path_key: str,
                      reference: Optional[Sequence[Mapping[str, Any]]] = None) -> Tuple[List[Dict[str, Any]], int]:
    """Empty disclaimers; if ``reference`` is given, keep its order (and only its IDs)."""
    def stem(value: Any) -> str:
        return os.path.basename(str(value)).split(".")[0]

    emptied = 0
    by_id: Dict[str, Dict[str, Any]] = {}
    cleaned: List[Dict[str, Any]] = []
    for record in records:
        item = dict(record)
        original = item.get("ocr_text") or ""
        item["ocr_text"] = clean_ocr_text(original)
        emptied += item["ocr_text"] != original
        by_id[stem(item[path_key])] = item
        cleaned.append(item)
    if reference is None:
        return cleaned, emptied
    return [by_id[s] for s in (stem(e[path_key]) for e in reference) if s in by_id], emptied
