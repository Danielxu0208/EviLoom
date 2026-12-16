import json

import numpy as np
import pytest

from eviloom.llm import TextEmbedder
from eviloom.memory.records import load_corpus
from eviloom.memory.text_index import build_text_index, load_text_index
from eviloom.memory.visual_index import build_visual_index, load_visual_index, media_paths

from conftest import TEXT_DIM, VISUAL_DIM, FakeVisualEmbedder, ScriptedSDK


@pytest.fixture
def corpus(memory):
    return load_corpus(memory.images, memory.videos, memory.emails, cards=memory.work / "cards/cards.json")


def test_text_index_round_trip_and_staleness(memory, corpus, tmp_path, config):
    embedder = TextEmbedder(config.clients.embedding, "m", TEXT_DIM, sdk_client=ScriptedSDK())
    build_text_index(corpus, embedder, tmp_path / "text")
    vectors = load_text_index(tmp_path / "text", corpus, model="m", dim=TEXT_DIM)
    assert vectors.shape == (len(corpus), TEXT_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    corpus.texts[0] += " (edited)"
    with pytest.raises(ValueError, match="corpus_text_sha256"):
        load_text_index(tmp_path / "text", corpus, model="m", dim=TEXT_DIM)


def test_visual_index_has_zero_rows_for_text_items(memory, corpus, tmp_path):
    paths = media_paths(memory.images, memory.videos, memory.image_dir, memory.video_dir)
    paths = {k: v for k, v in paths.items() if v[0] == "image"}       # no ffmpeg needed
    build_visual_index(corpus, paths, FakeVisualEmbedder(), tmp_path / "visual")
    vectors = load_visual_index(tmp_path / "visual", corpus, dim=VISUAL_DIM)
    norms = np.linalg.norm(vectors, axis=1)
    assert (norms[:8] > 0.99).all() and (norms[8:] == 0).all()
    manifest = json.loads((tmp_path / "visual/manifest.json").read_text())
    assert manifest["order_fingerprint"] == corpus.fingerprint


def test_missing_media_aborts_the_visual_index(memory, corpus, tmp_path):
    paths = media_paths(memory.images, memory.videos, memory.image_dir, memory.video_dir)
    paths = {k: v for k, v in paths.items() if v[0] == "image"}
    next(iter(paths.values()))[1].unlink()
    with pytest.raises(RuntimeError, match="could not be embedded"):
        build_visual_index(corpus, paths, FakeVisualEmbedder(), tmp_path / "visual")
