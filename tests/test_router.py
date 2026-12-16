import json
from types import SimpleNamespace

import numpy as np
import pytest

from eviloom.config import ChatModelConfig, RetrievalConfig
from eviloom.llm import ChatClient
from eviloom.memory.records import Corpus
from eviloom.retrieval.hybrid import RoundResult
from eviloom.retrieval.temporal import TemporalPrior
from eviloom.retrieval.router import Router, parse_router_reply


def test_parse_router_reply():
    reply = parse_router_reply('Here: {"decision": "RETRIEVE", "cited_ids": ["a", " b ", null], "evidence": []} ok')
    assert reply["decision"] == "retrieve" and reply["cited_ids"] == ["a", "b"]
    assert parse_router_reply('{"decision": "maybe"}')["decision"] == "reflect"
    with pytest.raises(json.JSONDecodeError):
        parse_router_reply("no json here")


class ListRetriever:
    """Returns the next unseen rows in index order."""

    def __init__(self, n):
        self.n, self.queries = n, []

    def retrieve(self, query, prior, exclude, meter=None):
        self.queries.append(query)
        picks = [i for i in range(self.n) if i not in exclude][:2]
        return RoundResult(picks=picks, scores=np.linspace(1, 0, self.n).astype(np.float32))


class Replies:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        content = json.dumps(self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)


def _router(replies, rounds=3):
    corpus = Corpus(ids=[f"id{i}" for i in range(8)], texts=[f"ID: id{i}" for i in range(8)],
                    modalities=["image"] * 8, base_size=8)
    completions = Replies(replies)
    chat = ChatClient(None, sdk_client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    retriever = ListRetriever(8)
    router = Router(chat, ChatModelConfig("m", "medium", 8000, 0), retriever, corpus, {},
                    RetrievalConfig(max_rounds=rounds))
    return router, retriever, completions


def test_loop_rewrites_repeated_queries_and_forces_the_last_round():
    router, retriever, completions = _router([
        {"decision": "retrieve", "retrieval_query": "Q", "cited_ids": ["id0", "id0"], "evidence": ["e1"]},
        {"decision": "retrieve", "retrieval_query": "Q", "cited_ids": ["id3", "id0"], "evidence": ["e2"]},
        {"decision": "retrieve", "retrieval_query": "ignored", "cited_ids": [], "evidence": ["e3"]},
    ])
    out = router.run("Q", TemporalPrior.inactive())
    # A repeated query is made distinct once (a second repeat is not rewritten again).
    assert retriever.queries == ["Q", "Q additional", "Q additional"]
    assert out.queries == ["Q", "Q additional", "Q additional"]
    assert out.referenced_ids == ["id0", "id3"]
    assert out.candidate_rows == [0, 1, 2, 3, 4, 5]
    assert not out.early_stop and out.evidence == ["e3"]
    last_system = completions.requests[-1]["messages"][0]["content"]
    assert '"answer" since this is the last allowed iteration' in last_system
    assert completions.requests[0]["reasoning_effort"] == "medium"
    assert completions.requests[0]["max_completion_tokens"] == 8000


def test_reflect_adopts_a_suggested_query_and_answer_stops_early():
    router, retriever, completions = _router([
        {"decision": "reflect", "retrieval_query": "R", "reasoning": "think", "cited_ids": []},
        {"decision": "answer", "cited_ids": ["id2"]},
    ])
    out = router.run("Q", TemporalPrior.inactive())
    assert retriever.queries == ["Q", "R"] and out.early_stop
    second_user = completions.requests[1]["messages"][1]["content"]
    assert "# Reasoning so far\nthink" in second_user and "- Q\n- R" in second_user
