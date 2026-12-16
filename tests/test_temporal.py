from datetime import date, datetime

import numpy as np

from eviloom.config import ChatModelConfig, TemporalConfig, load_config
from eviloom.llm import ChatClient, TextEmbedder
from eviloom.retrieval.temporal import TemporalPrior, TemporalScoper, extract_text_dates

from conftest import TEXT_DIM, ScriptedSDK


def test_text_dates_cover_ranges_and_iso():
    found = extract_text_dates("Held April 26 - May 2, 2025; arrive 2025-04-25. Dinner Mar 3, 2024.")
    assert date(2025, 4, 26) in found and date(2025, 5, 2) in found
    assert date(2025, 4, 25) in found and date(2024, 3, 3) in found
    assert extract_text_dates("February 30, 2024") == []


def test_prior_bonus_and_inactive_cases():
    ids = ["a", "b", "c", "d"]
    dates = {"a": date(2024, 5, 1), "b": date(2023, 1, 1), "d": date(2024, 5, 2)}
    cities = {"a": "porto, portugal", "b": "porto, portugal", "c": "", "d": "lisbon, portugal"}
    scope = {"has_temporal": True, "date_lo": "2024-04-30", "date_hi": "2024-05-03", "city": "porto",
             "anchor": "Porto trip", "relation": "during"}
    prior = TemporalPrior.from_scope(scope, ids, dates, cities, temporal_bonus=0.05, city_bonus=0.03)
    assert prior.in_window.tolist() == [True, False, True, True]      # undated items stay in the window
    scores = prior.apply(np.zeros(4, dtype=np.float32))
    assert np.allclose(scores, [0.08, 0.03, 0.05, 0.05])
    assert "Window: 2024-04-30..2024-05-03   City: porto" in prior.context_block([date(2024, 5, 1)])
    far = dict(scope, date_lo="2099-01-01", date_hi="2099-01-02")
    assert not TemporalPrior.from_scope(far, ["a", "b"], dates, cities, temporal_bonus=0.05, city_bonus=0.03).active
    assert TemporalPrior.from_scope({"has_temporal": False}, ids, dates, cities,
                                    temporal_bonus=0.05, city_bonus=0.03).context_block([]) == ""


def _scoper(texts, moments, cities, sdk):
    config = load_config(None, [])
    ids = [f"i{n}" for n in range(len(texts))]
    embedder = TextEmbedder(config.clients.embedding, "m", TEXT_DIM, sdk_client=sdk)
    vectors = embedder.embed_corpus(texts)
    return TemporalScoper(chat=ChatClient(config.clients.chat, sdk_client=sdk),
                          model=ChatModelConfig("m", None, 100, 0), embedder=embedder, ids=ids, texts=texts,
                          vectors=vectors, datetime_index=dict(zip(ids, moments)),
                          city_index=dict(zip(ids, cities)), config=TemporalConfig(seed_items=5))


def test_window_from_densest_cluster_widened_by_text_dates():
    texts = ["WWW2025 badge", "WWW2025 talk", "WWW2025 dinner", "Reservation for WWW2025", "Held April 26 - May 2, 2025"]
    moments = [datetime(2025, 4, 28, 9), datetime(2025, 4, 29, 9), datetime(2025, 4, 30, 20),
               datetime(2025, 2, 21, 8), datetime(2025, 4, 28, 10)]
    scoper = _scoper(texts, moments, ["sydney"] * 3 + ["", "sydney"], ScriptedSDK())
    lo, hi, method, n_cluster = scoper.derive_window([f"i{n}" for n in range(5)], "WWW2025")
    assert (lo, hi, method, n_cluster) == (date(2025, 4, 25), date(2025, 5, 3), "text_range", 4)
    assert scoper.derive_city([f"i{n}" for n in range(5)], lo, hi) == "sydney"


def test_unanchored_question_has_no_scope():
    scoper = _scoper(["a", "b"], [datetime(2024, 1, 1), datetime(2024, 1, 2)], ["x", "x"], ScriptedSDK())
    scope = scoper.resolve("How many photos did I take?").to_scope()
    assert scope == {"model_used": "corpus_grounded", "has_temporal": False, "anchor": None, "relation": "none",
                     "confidence": 0.0, "method": "no_anchor"}
