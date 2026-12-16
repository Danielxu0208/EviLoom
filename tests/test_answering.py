import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from eviloom.answering import Answerer
from eviloom.config import AnsweringConfig, ChatModelConfig
from eviloom.llm import ChatClient


class Replies:
    def __init__(self, *contents):
        self.contents, self.requests = list(contents), []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.contents.pop(0)))],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1, total_tokens=6))


def _answerer(memory, completions=None, **overrides):
    chat = ChatClient(None, sdk_client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    return Answerer(chat, ChatModelConfig("sol", "xhigh", 18000, 0), AnsweringConfig(**overrides),
                    image_records=memory.images, video_records=memory.videos, emails=memory.emails,
                    card_index=memory.work / "cards/card_index.json", image_dir=memory.image_dir,
                    video_dir=memory.video_dir)


def test_multimodal_message_layout(memory):
    answerer = _answerer(memory)
    ids = ["tier__trip__porto", "20240501_120300", "email1", "20240501_120000", "missing_id", "email1"]
    system, user = answerer.build_messages("What did I eat?", ids)
    assert system["content"].startswith("You are a QA assistant.")
    parts = user["content"]
    assert parts[0]["text"].startswith("Question: What did I eat?\nYou will be given evidence items")
    assert parts[1]["text"].startswith("Evidence 1:\n[tier__trip__porto] trip\nPorto, May 2024.\n"
                                       "Evidence 2:\nID: 20240501_120300\nType: image\n")
    assert "Evidence 3:\nID: email1\n" in parts[1]["text"]
    assert parts[2]["text"] == ("Evidence 1 (image id=20240501_120300 "
                                "[Location: Street 1, Porto, Portugal, Timestamp: 2024-05-01 12:03:00])")
    image = Image.open(io.BytesIO(base64.b64decode(parts[3]["image_url"]["url"].split(",", 1)[1])))
    assert max(image.size) == 256                                    # 640x480 source, long edge capped
    second = Image.open(io.BytesIO(base64.b64decode(parts[5]["image_url"]["url"].split(",", 1)[1])))
    assert second.size == (64, 256)                                  # 120x480 source keeps its aspect ratio


def test_text_only_context_and_image_cap(memory):
    answerer = _answerer(memory, max_images=1)
    messages = answerer.build_messages("Q", ["email0", "tier__persona__home"])
    assert isinstance(messages[1]["content"], str) and messages[1]["content"].startswith("Question: Q\n\nEvidence:\n")
    capped = answerer.build_messages("Q", ["20240501_120000", "20240501_120300"])[1]["content"]
    assert sum(part["type"] == "image_url" for part in capped) == 1


def test_empty_answer_is_retried_with_a_larger_budget(memory):
    completions = Replies("", "fish")
    result = _answerer(memory, completions).answer("Q", ["email0"])
    assert result["answer"] == "fish"
    assert [r["max_completion_tokens"] for r in completions.requests] == [18000, 36000]
    assert completions.requests[0]["reasoning_effort"] == "xhigh" and result["usage"]["calls"] == 2


def test_video_frames_respect_the_budget(memory, has_ffmpeg, tmp_path):
    if not has_ffmpeg:
        pytest.skip("ffmpeg/ffprobe not installed")
    import subprocess

    for name in ("20240501_100000", "20240502_100000"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=duration=3:size=320x240:rate=10", "-pix_fmt", "yuv420p",
                        str(memory.video_dir / f"{name}.mp4")], check=True)
    answerer = _answerer(memory, frames_per_video=8, max_frames=10)
    parts = answerer.build_messages("Q", ["20240501_100000", "20240502_100000"])[1]["content"]
    assert sum(part["type"] == "image_url" for part in parts) == 10  # 10 // 2 videos = 5 frames each
