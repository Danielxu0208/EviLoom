"""Answering from source media.

The Answerer receives the answer context: for every media item its record
text and its source pixels (images, or uniformly sampled video frames), plus
the text of e-mails and cards. It decides which visual details to inspect.

Evidence collection and message layout are adapted from the Oracle answerer
of ATM-Bench (``memqa/qa_agent_baselines/oracle/oracle_baseline.py``,
https://github.com/JingbiaoMei/ATM-Bench, MIT License).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import prompts
from .config import AnsweringConfig, ChatModelConfig
from .llm import ChatClient, UsageMeter, retry
from .media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, encode_image, encode_video_frames, resolve_media
from .memory.records import CARD_PREFIX
from .utils import ordered_unique, read_json

log = logging.getLogger(__name__)

RECORD_FIELDS = ("type", "timestamp", "location", "short_caption", "caption", "ocr", "tags")


def evidence_kind(item_id: str) -> str:
    lowered = item_id.lower()
    if lowered.startswith("email"):
        return "email"
    if lowered.startswith(CARD_PREFIX):
        return "card"
    if lowered.endswith(VIDEO_EXTENSIONS):
        return "video"
    if lowered.endswith(IMAGE_EXTENSIONS):
        return "image"
    return "unknown"


def format_media_evidence(entry: Mapping[str, Any], item_id: str, modality: str, fields: Sequence[str]) -> str:
    tags = entry.get("tags", [])
    tags_text = ", ".join(tags) if isinstance(tags, list) else str(tags)
    values = {
        "type": f"Type: {modality}",
        "timestamp": f"Timestamp: {entry.get('timestamp', '')}",
        "location": f"Location: {entry.get('location_name', '')}",
        "short_caption": f"Short Caption: {entry.get('short_caption', '')}",
        "caption": f"Caption: {entry.get('caption', '')}",
        "ocr": f"OCR: {entry.get('ocr_text', '')}",
        "tags": f"Tags: {tags_text}",
    }
    active = set(fields)
    lines = [f"ID: {item_id}"] + [values[name] for name in RECORD_FIELDS if name in active]
    return "\n".join(lines) + "\n"


def format_email_evidence(entry: Mapping[str, Any], item_id: str) -> str:
    return (f"ID: {item_id}\n"
            f"Timestamp: {entry.get('timestamp', '')}\n"
            f"Summary: {entry.get('short_summary', '')}\n"
            f"Detail: {entry.get('detail', '')}\n")


def format_card_evidence(card: Mapping[str, Any], item_id: str) -> str:
    return f"[{item_id}] {card.get('type', 'tier_card')}\n{card.get('card', '')}"


def _index_records(path: Path, key: str) -> Dict[str, Dict[str, Any]]:
    records = read_json(path)
    if not isinstance(records, list):
        raise ValueError(f"Records must be a JSON list: {path}")
    return {Path(entry[key]).stem: entry for entry in records if entry.get(key)}


@dataclass
class VisualItem:
    modality: str
    item_id: str
    images: List[str]
    metadata: Dict[str, str]


class Answerer:
    def __init__(self, chat: ChatClient, model: ChatModelConfig, config: AnsweringConfig, *,
                 image_records: Path, video_records: Path, emails: Path, card_index: Optional[Path],
                 image_dir: Path, video_dir: Path):
        self.chat, self.model, self.config = chat, model, config
        self.images = _index_records(image_records, "image_path")
        self.videos = _index_records(video_records, "video_path")
        self.emails = {entry["id"]: entry for entry in read_json(emails) if entry.get("id")}
        self.cards = read_json(card_index) if card_index and Path(card_index).exists() else {}
        self.image_dir, self.video_dir = Path(image_dir), Path(video_dir)

    # ---- evidence ----------------------------------------------------------------
    def collect(self, evidence_ids: Sequence[str]) -> Tuple[List[VisualItem], List[str]]:
        cfg = self.config
        visual: List[VisualItem] = []
        texts: List[str] = []
        n_videos = sum(1 for item_id in evidence_ids if evidence_kind(item_id) != "email"
                       and resolve_media(item_id, self.image_dir, self.video_dir)[0] == "video")
        per_video = max(1, cfg.max_frames // n_videos) if n_videos else None
        frames_used = images_used = 0

        for item_id in evidence_ids:
            kind = evidence_kind(item_id)
            if kind == "card":
                card = self.cards.get(item_id)
                if card:
                    texts.append(format_card_evidence(card, item_id))
                else:
                    log.warning("Card not found: %s", item_id)
                continue
            if kind == "email":
                entry = self.emails.get(item_id)
                if entry:
                    texts.append(format_email_evidence(entry, item_id))
                else:
                    log.warning("E-mail not found: %s", item_id)
                continue

            modality, path = resolve_media(item_id, self.image_dir, self.video_dir)
            if not path:
                log.warning("Media file not found for %s", item_id)
                continue
            stem = Path(item_id).stem
            record, record_type = self.images.get(stem), "image"
            if record is None:
                record, record_type = self.videos.get(stem), "video"
            if record is None:
                log.warning("No record for %s; pixels only", item_id)
            else:
                texts.append(format_media_evidence(record, stem, record_type, cfg.record_fields))

            source = self.images if modality == "image" else self.videos
            metadata: Dict[str, str] = {}
            if stem in source:
                metadata = {"location": source[stem].get("location_name", ""),
                            "timestamp": source[stem].get("timestamp", "")}
            if modality == "image":
                if images_used >= cfg.max_images:
                    log.warning("Image limit %d reached; skipping %s", cfg.max_images, item_id)
                    continue
                visual.append(VisualItem("image", stem, [encode_image(path, cfg.image_long_edge,
                                                                       cfg.jpeg_quality)], metadata))
                images_used += 1
                continue
            budget = min(cfg.frames_per_video, per_video) if per_video is not None else cfg.frames_per_video
            remaining = cfg.max_frames - frames_used
            if remaining <= 0:
                log.warning("Frame budget exhausted; skipping %s", item_id)
                continue
            budget = min(budget, remaining)
            if cfg.max_images - images_used <= 0:
                log.warning("Image limit %d reached; skipping %s", cfg.max_images, item_id)
                continue
            budget = min(budget, cfg.max_images - images_used)
            frames = encode_video_frames(path, budget, cfg.frame_strategy, cfg.image_long_edge, cfg.jpeg_quality)
            if not frames:
                log.warning("No frames extracted for %s", item_id)
                continue
            frames_used += len(frames)
            images_used += len(frames)
            visual.append(VisualItem("video", stem, frames, metadata))
        return visual, texts

    def build_messages(self, question: str, evidence_ids: Sequence[str]) -> List[Dict[str, Any]]:
        visual, texts = self.collect(ordered_unique(evidence_ids))
        text_block = "\n".join(f"Evidence {i}:\n{chunk}" for i, chunk in enumerate(texts, start=1))
        system = {"role": "system", "content": prompts.ANSWERER_SYSTEM_PROMPT}
        if not visual:
            return [system, {"role": "user", "content": prompts.ANSWERER_USER_TEXT.format(
                question=question, evidence=text_block)}]
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": prompts.ANSWERER_USER_MULTIMODAL.format(question=question)}]
        if texts:
            content.append({"type": "text", "text": text_block})
        for i, item in enumerate(visual, start=1):
            parts = []
            if item.metadata.get("location"):
                parts.append(f"Location: {item.metadata['location']}")
            if item.metadata.get("timestamp"):
                parts.append(f"Timestamp: {item.metadata['timestamp']}")
            suffix = f" [{', '.join(parts)}]" if parts else ""
            content.append({"type": "text", "text": f"Evidence {i} ({item.modality} id={item.item_id}{suffix})"})
            for image in item.images:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})
        return [system, {"role": "user", "content": content}]

    # ---- answering ---------------------------------------------------------------
    def answer(self, question: str, evidence_ids: Sequence[str]) -> Dict[str, Any]:
        messages = self.build_messages(question, evidence_ids)
        meter = UsageMeter()

        def call(budget: Optional[int]) -> str:
            return retry(lambda: self.chat.complete(self.model, messages, max_completion_tokens=budget,
                                                    meter=meter).text,
                         retries=self.model.max_retries, label="Answerer")

        answer = call(None)
        if not answer:
            # An empty reply means hidden reasoning used the whole budget; retry once with more room.
            log.warning("Empty answer; retrying with max_completion_tokens=%d",
                        self.config.empty_retry_max_completion_tokens)
            answer = call(self.config.empty_retry_max_completion_tokens)
        if not answer:
            raise RuntimeError("The Answerer returned an empty answer twice")
        return {"answer": answer, "usage": meter.to_dict(),
                "image_parts": sum(1 for part in messages[-1]["content"]
                                   if isinstance(part, dict) and part.get("type") == "image_url")
                if isinstance(messages[-1]["content"], list) else 0}
