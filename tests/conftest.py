"""Shared fixtures: a tiny synthetic memory and scripted stand-ins for the model APIs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TEXT_DIM = 8
VISUAL_DIM = 4


def _vector(text: str, dim: int) -> np.ndarray:
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


class ScriptedCompletions:
    """Answers by prompt type; records every request."""

    def __init__(self, router_rounds: int = 2):
        self.requests = []
        self.router_rounds = router_rounds

    def create(self, **kwargs):
        self.requests.append(kwargs)
        messages = kwargs["messages"]
        if len(messages) == 1:  # local-VLM prompts: trip card, transaction extraction or OCR repair
            content = messages[0]["content"]
            if isinstance(content, list):
                reply = "Rail Station Platform 2"
            elif content.startswith("Extract transaction"):
                reply = json.dumps({"is_transaction": True, "merchant": "porto-grill.com", "total": 42.0,
                                    "currency": "EUR", "category": "dining", "items": "dinner"})
            else:
                reply = "A trip."
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))], usage=None)
        system = messages[0]["content"]
        user = messages[1]["content"]
        if system.startswith("You are a memory agent"):
            ids = re.findall(r"\]\nID: (\S+)", user)
            n_prior = len(re.findall(r"^- ", user.split("# Prior queries")[1], re.M))
            decision = "answer" if n_prior >= self.router_rounds else "retrieve"
            content = json.dumps({"evidence": ["a fact"], "gaps": "None", "decision": decision,
                                  "cited_ids": ids[:2], "retrieval_query": f"next query {n_prior}"})
        elif system.startswith("You are an evidence selector"):
            content = json.dumps({"keep_ids": re.findall(r"^\[\d+\] ID: (\S+)$", user, re.M)})
        elif system.startswith("You extract the temporal ANCHOR"):
            content = json.dumps({"anchor": None, "relation": "none"})
        else:
            content = "42"
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12,
                                completion_tokens_details=None, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage)


class ScriptedEmbeddings:
    def __init__(self, dim: int = TEXT_DIM):
        self.dim = dim

    def create(self, model, input, **kwargs):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=_vector(t, self.dim).tolist())
                                     for i, t in enumerate(input)], usage=None)


class ScriptedJudge:
    def create(self, **kwargs):
        return SimpleNamespace(output_text=json.dumps({"explanation": "ok", "accuracy": "true"}))


class ScriptedSDK:
    def __init__(self, router_rounds: int = 2):
        self.chat = SimpleNamespace(completions=ScriptedCompletions(router_rounds))
        self.embeddings = ScriptedEmbeddings()
        self.responses = ScriptedJudge()


class FakeVisualEmbedder:
    def __init__(self, *args, **kwargs):
        self.dim, self.model, self.query_instruction = VISUAL_DIM, "fake-visual", ""

    def check(self):
        pass

    def embed_query(self, query, **kwargs):
        vector = _vector("v" + query, VISUAL_DIM)
        return vector / np.linalg.norm(vector)

    def embed_images(self, paths, **kwargs):
        vectors = np.stack([_vector("img" + Path(p).name, VISUAL_DIM) for p in paths])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def memory(tmp_path):
    """Eight images (one burst of five), two videos, three e-mails, two cards and three questions."""
    from PIL import Image

    data = tmp_path / "data"
    images = []
    for i, (stamp, city) in enumerate([
        ("2024-05-01 12:00:00", "Porto, Portugal"), ("2024-05-01 12:03:00", "Porto, Portugal"),
        ("2024-05-01 12:05:00", "Porto, Portugal"), ("2024-05-01 12:09:00", "Porto, Portugal"),
        ("2024-05-01 12:40:00", "Porto, Portugal"), ("2024-05-01 12:04:00", "Lisbon, Portugal"),
        ("2023-01-10 09:00:00", "Cambridge, United Kingdom"), ("2023-01-11 09:00:00", "Cambridge, United Kingdom"),
    ]):
        item_id = stamp.replace("-", "").replace(":", "").replace(" ", "_")
        images.append({"image_path": f"data/raw_memory/image/{item_id}.jpg", "timestamp": stamp, "city": city,
                       "location_name": f"Street {i}, {city}", "short_caption": f"photo {i}",
                       "caption": f"A photo number {i}", "ocr_text": "" if i % 2 else "MENU", "tags": ["food", "city"]})
        (data / "raw_memory/image").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640 if i % 2 else 120, 480), (i * 30, 90, 120)).save(data / f"raw_memory/image/{item_id}.jpg")
    videos = [{"video_path": f"data/raw_memory/video/2024050{d}_100000.mp4", "timestamp": f"2024-05-0{d} 09:00:00+00:00",
               "city": "Porto, Portugal", "location_name": "Riverside", "short_caption": f"clip {d}",
               "caption": "A boat", "ocr_text": "", "tags": ["river"]} for d in (1, 2)]
    emails = [{"id": f"email{i}", "timestamp": f"2024-04-2{i} 08:00:00", "short_summary": f"Booking {i}",
               "detail": f"Subject: Reservation {i}" + ("\nTotal paid: €42.00" if i == 0 else "")} for i in range(3)]
    cards = [{"id": "tier__trip__porto", "modality": "tier", "text": "ID: tier__trip__porto\nType: trip_card"},
             {"id": "tier__persona__home", "modality": "tier", "text": "ID: tier__persona__home\nType: persona_card"}]
    card_index = {"tier__trip__porto": {"type": "trip", "card": "Porto, May 2024.", "metadata": {}},
                  "tier__persona__home": {"type": "persona", "card": "Home: Cambridge", "metadata": {}}}
    qas = [{"id": f"q{i}", "question": f"What did I eat in Porto, question {i}?", "answer": "fish",
            "qtype": "open_end", "evidence_ids": []} for i in range(3)]
    paths = SimpleNamespace(
        root=tmp_path, data=data,
        images=_write(data / "processed/image.json", images), videos=_write(data / "processed/video.json", videos),
        emails=_write(data / "emails.json", emails), qa=_write(data / "qa.json", qas),
        image_dir=data / "raw_memory/image", video_dir=data / "raw_memory/video",
    )
    paths.video_dir.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "run"
    _write(work / "cards/cards.json", cards)
    _write(work / "cards/card_index.json", card_index)
    paths.work = work
    return paths


@pytest.fixture
def config(memory):
    from eviloom.config import load_config

    m = memory
    return load_config(None, [
        f"work_dir={m.work}", f"data.qa_file={m.qa}", f"data.image_dir={m.image_dir}",
        f"data.video_dir={m.video_dir}", f"data.emails={m.emails}",
        f"data.retrieval_records.image={m.images}", f"data.retrieval_records.video={m.videos}",
        f"data.answer_records.image={m.images}", f"data.answer_records.video={m.videos}",
        f"models.text_embedding_dim={TEXT_DIM}", f"visual.dim={VISUAL_DIM}",
        "retrieval.items_per_round=4", "retrieval.max_workers=1", "consolidation.max_items=6",
    ])


@pytest.fixture
def has_ffmpeg():
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
