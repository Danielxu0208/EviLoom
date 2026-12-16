import json
from types import SimpleNamespace

from eviloom import pipeline
from eviloom.utils import write_jsonl


class Judge:
    def __init__(self):
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        verdict = "true" if "Prediction: fish" in kwargs["input"] else "false"
        return SimpleNamespace(output_text=json.dumps({"explanation": "x", "accuracy": verdict}))


def test_atm_scores_numbers_lists_and_open_answers(config, memory, monkeypatch):
    qas = [{"id": "n", "question": "How much?", "answer": "12", "qtype": "number"},
           {"id": "l", "question": "Which photos?", "answer": "20240501_120000, 20240501_120300", "qtype": "list_recall"},
           {"id": "o1", "question": "What?", "answer": "fish", "qtype": "open_end"},
           {"id": "o2", "question": "What?", "answer": "fish", "qtype": "open_end"}]
    memory.qa.write_text(json.dumps(qas))
    write_jsonl(config.predictions_file, [{"id": "n", "answer": "12"}, {"id": "l", "answer": "20240501_120000"},
                                          {"id": "o1", "answer": "fish"}, {"id": "o2", "answer": "meat"}])
    judge = Judge()
    monkeypatch.setattr("eviloom.pipeline.make_sdk_client",
                        lambda client_config: SimpleNamespace(responses=judge))
    summary = pipeline.run_evaluation(config)
    rows = {row["id"]: row for row in json.loads((config.eval_dir / "atm_gpt-5-mini.json").read_text())}
    assert rows["n"]["accuracy"] is True and rows["l"]["accuracy"] == 0.5
    assert rows["o1"]["accuracy"] is True and rows["o2"]["accuracy"] is False
    assert len(judge.requests) == 2 and judge.requests[0]["model"] == "gpt-5-mini"
    assert judge.requests[0]["max_output_tokens"] == 4000
    assert "atm" in summary and "deterministic" in summary
