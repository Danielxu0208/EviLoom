"""Every CLI command, in pipeline order, on the tiny memory with scripted services."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from eviloom import cli
from eviloom.utils import read_json, read_jsonl

from conftest import TEXT_DIM, VISUAL_DIM, FakeVisualEmbedder, ScriptedSDK


def test_all_commands(memory, monkeypatch, has_ffmpeg, tmp_path):
    if not has_ffmpeg:
        pytest.skip("ffmpeg/ffprobe not installed")
    for name in ("20240501_100000", "20240502_100000"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=duration=3:size=320x240:rate=10", "-pix_fmt", "yuv420p",
                        str(memory.video_dir / f"{name}.mp4")], check=True)
    sdk = ScriptedSDK()
    monkeypatch.setattr("eviloom.llm.make_sdk_client", lambda client_config: sdk)
    monkeypatch.setattr("eviloom.pipeline.make_sdk_client", lambda client_config: sdk)
    monkeypatch.setattr("eviloom.retrieval.embedders.VisualEmbedder", FakeVisualEmbedder)
    monkeypatch.setattr("eviloom.pipeline.VisualEmbedder", FakeVisualEmbedder)

    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({
        "work_dir": str(memory.work),
        "data": {"qa_file": str(memory.qa), "image_dir": str(memory.image_dir), "video_dir": str(memory.video_dir),
                 "emails": str(memory.emails),
                 "retrieval_records": {"image": str(memory.images), "video": str(memory.videos)},
                 "answer_records": {"image": str(memory.images), "video": str(memory.videos)}},
        "models": {"text_embedding_dim": TEXT_DIM},
        "visual": {"dim": VISUAL_DIM},
        "cards": {"home_cities": ["cambridge"]},
        "retrieval": {"items_per_round": 4, "max_workers": 2},
        "consolidation": {"max_items": 6},
    }))
    for command in ("build-cards", "build-index", "build-visual-index", "build-scopes", "retrieve", "answer",
                    "evaluate"):
        assert cli.main([command, "--config", str(config_file)]) == 0, command

    # merchant, then place (Porto is home: most media), the single venue record, the trip, then persona.
    cards = read_json(memory.work / "cards/cards.json")
    assert [c["id"] for c in cards] == ["tier__merchant__porto_grill", "tier__place__porto",
                                        "tier__place__cambridge", "tier__place__lisbon",
                                        "tier__place__unknown_place", "tier__trip__trip_2024_05_01_porto",
                                        "tier__persona__home", "tier__persona__timeline",
                                        "tier__persona__home_config"]
    assert len(read_json(memory.work / "temporal_scopes.json")) == 3
    assert len(read_jsonl(memory.work / "answers/predictions.jsonl")) == 3
    summary = json.loads((memory.work / "eval/atm_gpt-5-mini_summary.json").read_text())
    assert summary["count"] == 3


def test_build_records_generates_then_repairs_answer_records(memory, monkeypatch, tmp_path):
    images = json.loads(memory.images.read_text())
    images[0]["ocr_text"] = "Rail Rail Rail Rail Station"              # runaway repetition
    images[1]["ocr_text"] = "(No text is visible in the image.)"       # disclaimer
    raw = {"image": list(reversed(images)), "video": json.loads(memory.videos.read_text())}
    calls = []

    def fake_generator(command, check):
        calls.append(command)
        out = Path(command[command.index("--output_dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "batch_results.json").write_text(json.dumps(raw[command[2].split(".")[2]]))

    monkeypatch.setattr(subprocess, "run", fake_generator)
    monkeypatch.setattr("eviloom.llm.make_sdk_client", lambda client_config: ScriptedSDK())
    work = tmp_path / "w"
    sets = [f"--set=work_dir={work}", f"--set=data.image_dir={memory.image_dir}",
            f"--set=data.video_dir={memory.video_dir}", f"--set=records.geocoding_cache={tmp_path / 'none'}",
            f"--set=data.retrieval_records.image={memory.images}", f"--set=data.retrieval_records.video={memory.videos}"]
    assert cli.main(["build-records", "answer", *sets]) == 0
    assert [c[2] for c in calls] == ["atm_bench.records.image.batch_processor",
                                     "atm_bench.records.video.batch_processor"]
    assert calls[0][calls[0].index("--model") + 1] == "Qwen/Qwen3-VL-8B-Instruct-FP8"
    final = read_json(work / "records/qwen3vl8b/image/batch_results_ocrclean.json")
    assert [r["image_path"] for r in final] == [r["image_path"] for r in images]   # retrieval-record order
    assert final[0]["ocr_text"] == "Rail Station Platform 2" and final[0]["ocr_fixed"] == "fixed@t0.6"
    assert final[1]["ocr_text"] == ""
    with pytest.raises(SystemExit, match="batch_results.json"):
        cli.main(["build-records", "retrieval", *sets[:4]])   # default retrieval paths are dataset files
