import json
from types import SimpleNamespace

from eviloom.config import ChatModelConfig, ConsolidationConfig
from eviloom.consolidation import Consolidator
from eviloom.llm import ChatClient


class Fixed:
    def __init__(self, content):
        self.content, self.requests = content, []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))], usage=None)


def _consolidator(content, k=6, retries=0):
    completions = Fixed(content)
    chat = ChatClient(None, sdk_client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    return Consolidator(chat, ChatModelConfig("m", "medium", 4000, retries), ConsolidationConfig(max_items=k)), completions


RETRIEVED = [("a", 0.5), ("b", 0.9), ("c", 0.7), ("d", 0.1)]


def _build(consolidator, referenced=("c", "zz", "e", "a")):
    return consolidator.build_context(question="Q?", evidence=["x"], queries=["Q?", "q2"], referenced_ids=list(referenced),
                                      retrieved=RETRIEVED, added_ids=["e", "f"], text_of=lambda i: f"text {i}")


def test_protected_references_then_selection():
    # K=6 protects floor(6/3)=2 referenced candidates (c, e); "zz" is not a candidate.
    consolidator, completions = _consolidator(json.dumps({"keep_ids": ["2", "ghost", "f", "f", "a", "d"]}))
    context = _build(consolidator)
    assert context.protected_ids == ["c", "e"] and context.selection_mode == "llm"
    assert context.evidence_ids == ["c", "e", "b", "f", "a", "d"]   # "2" is the 2nd candidate (b)
    user = completions.requests[0]["messages"][1]["content"]
    assert "# Already-pinned load-bearing items (NOT in the candidate list; already included in pool)\nc, e" in user
    assert "Select up to 4 candidate IDs" in user and "[1] ID: a\ntext a" in user
    assert "  1. Q?\n  2. q2" in user


def test_selection_is_capped_at_the_remaining_budget():
    consolidator, _ = _consolidator(json.dumps({"keep_ids": ["a", "b", "d", "f", "c"]}), k=3)
    context = _build(consolidator, referenced=[])
    assert context.evidence_ids == ["a", "b", "d"]


def test_empty_selection_falls_back_to_scores_then_neighbours(monkeypatch):
    monkeypatch.setattr("eviloom.consolidation.time.sleep", lambda seconds: None)
    consolidator, completions = _consolidator(json.dumps({"keep_ids": ["nope"]}), k=5, retries=1)
    context = _build(consolidator, referenced=[])
    assert len(completions.requests) == 2 and context.selection_mode == "score_fallback"
    assert context.evidence_ids == ["b", "c", "a", "d", "e"]
