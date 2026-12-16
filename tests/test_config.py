from pathlib import Path

import pytest

from eviloom.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_config_matches_defaults():
    assert load_config(ROOT / "configs/eviloom.yaml").to_dict() == Config().to_dict()


def test_overrides_and_interpolation(monkeypatch):
    monkeypatch.setenv("EVILOOM_TEST_ENDPOINT", "https://example.invalid")
    config = load_config(None, ["work_dir=/tmp/x", "retrieval.max_rounds=5",
                                "clients.chat.azure_endpoint=${env:EVILOOM_TEST_ENDPOINT}",
                                "answering.record_fields=[caption, ocr]"])
    assert config.retrieval.max_rounds == 5
    assert config.clients.chat.azure_endpoint == "https://example.invalid"
    assert config.answering.record_fields == ["caption", "ocr"]
    assert config.path(config.data.answer_records.image) == Path("/tmp/x/records/qwen3vl8b/image/batch_results_ocrclean.json")


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(None, ["retrieval.max_round=5"])


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        load_config(None, ["retrieval.items_per_round=0"])
    with pytest.raises(ValueError):
        load_config(None, ["clients.chat.provider=anthropic"])
