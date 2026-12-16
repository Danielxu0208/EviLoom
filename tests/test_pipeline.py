"""End-to-end retrieval and answering on the tiny memory with scripted model APIs."""

import json

import pytest

from eviloom import pipeline
from eviloom.llm import TextEmbedder
from eviloom.memory.text_index import build_text_index
from eviloom.memory.visual_index import build_visual_index, media_paths
from eviloom.utils import read_json, read_jsonl, write_json

from conftest import TEXT_DIM, FakeVisualEmbedder, ScriptedSDK


@pytest.fixture
def prepared(config, memory, monkeypatch):
    sdk = ScriptedSDK(router_rounds=2)
    monkeypatch.setattr("eviloom.llm.make_sdk_client", lambda client_config: sdk)
    monkeypatch.setattr(pipeline, "VisualEmbedder", FakeVisualEmbedder)
    corpus = pipeline.load_memory_corpus(config)
    build_text_index(corpus, TextEmbedder(config.clients.embedding, config.models.text_embedding, TEXT_DIM),
                     config.text_index_dir)
    paths = {k: v for k, v in media_paths(memory.images, memory.videos, memory.image_dir,
                                          memory.video_dir).items() if v[0] == "image"}
    build_visual_index(corpus, paths, FakeVisualEmbedder(), config.visual_index_dir)
    # Videos are absent from the visual index fixture, which leaves them as zero rows.
    write_json(config.scopes_file, [
        {"qa_id": "q0", "question": "", "scope": {"has_temporal": True, "date_lo": "2024-04-30",
                                                   "date_hi": "2024-05-02", "city": "porto"}},
        {"qa_id": "q1", "question": "", "scope": {"has_temporal": False}},
        {"qa_id": "q2", "question": "", "scope": {"has_temporal": False}},
    ])
    return sdk


def test_retrieve_then_answer(config, prepared):
    pipeline.run_retrieval(config)
    contexts = read_json(config.evidence_file)
    assert [c["id"] for c in contexts] == ["q0", "q1", "q2"]
    traces = {row["id"]: row for row in read_jsonl(config.retrieval_dir / "trace.jsonl")}
    for context in contexts:
        trace = traces[context["id"]]
        assert 0 < len(context["context_ids"]) <= config.consolidation.max_items
        assert trace["selection_mode"] == "llm" and trace["early_stop"]
        assert set(trace["protected_ids"]) <= set(trace["referenced_ids"])
        assert context["context_ids"][:len(trace["protected_ids"])] == trace["protected_ids"]
        assert trace["usage"]["calls"] > 0
    assert traces["q0"]["temporal_window"] == ["2024-04-30", "2024-05-02"]

    pipeline.run_answering(config)
    predictions = read_jsonl(config.predictions_file)
    assert [p["id"] for p in predictions] == ["q0", "q1", "q2"] and {p["answer"] for p in predictions} == {"42"}


def test_resume_skips_finished_questions(config, prepared, monkeypatch):
    original = pipeline.EvidenceAssembler.assemble
    calls = []

    def flaky(self, qa):
        calls.append(qa["id"])
        if qa["id"] == "q1" and calls.count("q1") == 1:
            raise RuntimeError("transient failure")
        return original(self, qa)

    monkeypatch.setattr(pipeline.EvidenceAssembler, "assemble", flaky)
    with pytest.raises(pipeline.StageFailed, match="q1"):
        pipeline.run_retrieval(config)
    assert not config.evidence_file.exists()
    with pytest.raises(FileExistsError):
        pipeline.run_retrieval(config)
    pipeline.run_retrieval(config, resume=True)
    assert calls == ["q0", "q1", "q2", "q1"]
    assert len(read_json(config.evidence_file)) == 3


def test_checkpoint_rejects_changed_settings(config, prepared):
    import dataclasses

    pipeline.run_retrieval(config, limit=1)
    changed = dataclasses.replace(config, retrieval=dataclasses.replace(config.retrieval, max_rounds=2))
    with pytest.raises(ValueError, match="different inputs or settings"):
        pipeline.run_retrieval(changed, resume=True, limit=1)


def test_missing_scope_is_reported(config, prepared):
    write_json(config.scopes_file, [{"qa_id": "q0", "scope": {"has_temporal": False}}])
    with pytest.raises(ValueError, match="no temporal scope"):
        pipeline.run_retrieval(config)
