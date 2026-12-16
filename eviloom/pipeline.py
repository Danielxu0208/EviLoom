"""End-to-end orchestration with per-question checkpoints."""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .answering import Answerer
from .completion import complete_local_evidence
from .config import Config
from .consolidation import Consolidator
from .llm import ChatClient, TextEmbedder, UsageMeter, make_sdk_client
from .memory.records import (Corpus, build_city_index, build_date_index, build_image_catalog, load_corpus)
from .memory.text_index import load_text_index
from .memory.visual_index import load_visual_index
from .retrieval.embedders import VisualEmbedder
from .retrieval.hybrid import HybridRetriever
from .retrieval.temporal import TemporalPrior, load_scopes
from .retrieval.router import Router
from .utils import (append_jsonl, file_sha256, json_sha256, question_id, read_json, read_jsonl,
                    write_json, write_jsonl)

log = logging.getLogger(__name__)


class StageFailed(RuntimeError):
    """Some questions failed; completed ones are kept in the checkpoint."""


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def load_questions(config: Config, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    data = read_json(config.path(config.data.qa_file))
    qas = data["qas"] if isinstance(data, dict) and "qas" in data else data
    if not isinstance(qas, list):
        raise ValueError("The question file must be a list (or a dict with a 'qas' list)")
    ids = [question_id(qa) for qa in qas]
    if len(set(ids)) != len(ids) or any(i in ("", "None") for i in ids):
        raise ValueError("Question IDs must be present and unique")
    return qas[:limit] if limit else qas


def load_memory_corpus(config: Config) -> Corpus:
    records = config.data.retrieval_records
    cards = config.card_items_file if config.card_items_file.exists() else None
    if cards is None:
        log.warning("No cards found at %s; the corpus contains item records only", config.card_items_file)
    return load_corpus(config.path(records.image), config.path(records.video), config.path(config.data.emails),
                       cards=cards)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
class Checkpoint:
    """Append-only JSONL: a header binding the stage inputs, then one row per finished question."""

    def __init__(self, path: Path, header: Mapping[str, Any], resume: bool):
        self.path, self.header = path, dict(header)
        self.done: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        if path.exists():
            if not resume:
                raise FileExistsError(f"{path} exists; pass --resume to continue it or delete it to start over")
            rows = read_jsonl(path)
            if not rows or rows[0].get("header") != self.header:
                raise ValueError(f"{path} was written with different inputs or settings; delete it to start over")
            for row in rows[1:]:
                self.done[int(row["index"])] = row["result"]
            log.info("Resuming: %d questions already done", len(self.done))
        else:
            append_jsonl(path, {"header": self.header})

    def add(self, index: int, result: Mapping[str, Any]) -> None:
        with self._lock:
            append_jsonl(self.path, {"index": index, "result": result})
            self.done[index] = dict(result)


def _run_parallel(items: Sequence[Any], worker: Callable[[Any], Dict[str, Any]], checkpoint: Checkpoint,
                  max_workers: int, label: str) -> List[Dict[str, Any]]:
    pending = [i for i in range(len(items)) if i not in checkpoint.done]
    failures: Dict[str, str] = {}

    def finish(index: int, future_result: Callable[[], Dict[str, Any]]) -> None:
        qid = question_id(items[index])
        try:
            checkpoint.add(index, future_result())
        except Exception as exc:
            failures[qid] = f"{type(exc).__name__}: {exc}"
            log.error("%s failed for %s: %s", label, qid, failures[qid][:300])
        done = len(checkpoint.done) + len(failures)
        if done == len(items) or done % max(1, len(items) // 20) == 0:
            log.info("%s: %d/%d questions", label, done, len(items))

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(worker, items[i]): i for i in pending}
            for future in as_completed(futures):
                finish(futures[future], future.result)
    else:
        for i in pending:
            finish(i, lambda i=i: worker(items[i]))
    if failures:
        raise StageFailed(f"{label}: {len(failures)} questions failed (first: {list(failures)[:5]}); "
                          f"rerun the same command with --resume to retry them")
    return [checkpoint.done[i] for i in range(len(items))]


# --------------------------------------------------------------------------- #
# Retrieval: Router -> local evidence completion -> consolidation
# --------------------------------------------------------------------------- #
class EvidenceAssembler:
    """Builds the answer context of one question."""

    def __init__(self, config: Config, corpus: Corpus, router: Router, consolidator: Consolidator,
                 date_index, city_index, catalog, scopes: Mapping[str, Any]):
        self.config, self.corpus, self.router, self.consolidator = config, corpus, router, consolidator
        self.date_index, self.city_index, self.catalog, self.scopes = date_index, city_index, catalog, scopes

    @classmethod
    def from_config(cls, config: Config, qas: Sequence[Mapping[str, Any]]) -> "EvidenceAssembler":
        records = config.data.retrieval_records
        image_records, video_records = config.path(records.image), config.path(records.video)
        emails = config.path(config.data.emails)
        corpus = load_memory_corpus(config)
        models = config.models
        text_vectors = load_text_index(config.text_index_dir, corpus, model=models.text_embedding,
                                       dim=models.text_embedding_dim)
        visual_vectors = load_visual_index(config.visual_index_dir, corpus, dim=config.visual.dim)
        text_embedder = TextEmbedder(config.clients.embedding, models.text_embedding, models.text_embedding_dim)
        visual_embedder = VisualEmbedder(config.visual.endpoint, config.visual.model, config.visual.dim,
                                         config.visual.query_instruction)
        visual_embedder.check()
        retriever = HybridRetriever(text_vectors, visual_vectors, text_embedder, visual_embedder, config.retrieval)
        date_index = build_date_index(image_records, video_records, emails)
        chat = ChatClient(config.clients.chat)
        router = Router(chat, models.router, retriever, corpus, date_index, config.retrieval)
        consolidator = Consolidator(chat, models.consolidator, config.consolidation)
        scopes = load_scopes(config.scopes_file, [question_id(qa) for qa in qas])
        return cls(config, corpus, router, consolidator, date_index,
                   build_city_index(image_records, video_records, emails),
                   build_image_catalog(image_records), scopes)

    def assemble(self, qa: Mapping[str, Any]) -> Dict[str, Any]:
        cfg, corpus = self.config, self.corpus
        qid, question = question_id(qa), str(qa.get("question") or "")
        meter = UsageMeter()
        prior = TemporalPrior.from_scope(self.scopes.get(qid), corpus.ids, self.date_index, self.city_index,
                                         temporal_bonus=cfg.retrieval.temporal_bonus,
                                         city_bonus=cfg.retrieval.city_bonus)
        outcome = self.router.run(question, prior, meter)
        retrieved = [(corpus.ids[row], score) for _, row, score in outcome.retrieved]
        plan = complete_local_evidence(outcome.referenced_ids, [item_id for item_id, _ in retrieved], self.catalog,
                                       window_minutes=cfg.completion.window_minutes,
                                       per_anchor=cfg.completion.per_anchor, max_added=cfg.completion.max_added)
        missing = [item_id for item_id in plan.added_ids if item_id not in corpus.index_of]
        if missing:
            raise ValueError(f"Completed items missing from the corpus: {missing}")
        context = self.consolidator.build_context(
            question=question, evidence=outcome.evidence, queries=outcome.queries,
            referenced_ids=outcome.referenced_ids, retrieved=retrieved, added_ids=plan.added_ids,
            text_of=lambda item_id: corpus.texts[corpus.index_of[item_id]], meter=meter)
        if context.selection_mode != "llm":
            log.warning("%s: Consolidator returned no valid ID; used the score fallback", qid)
        return {
            "id": qid,
            "question": question,
            "context_ids": context.evidence_ids,
            "trace": {
                "rounds": outcome.rounds,
                "executed_queries": outcome.executed_queries,
                "early_stop": outcome.early_stop,
                "temporal_window": ([prior.date_lo.isoformat(), prior.date_hi.isoformat()]
                                    if prior.active else None),
                "retrieved_ids": [item_id for item_id, _ in retrieved],
                "referenced_ids": outcome.referenced_ids,
                "completion": {"anchors": plan.anchors, "added": plan.added},
                "protected_ids": context.protected_ids,
                "selection_mode": context.selection_mode,
                "candidate_count": context.candidate_count,
                "usage": meter.to_dict(),
                **context.details,
            },
        }


def _stage_inputs(config: Config, qas: Sequence[Mapping[str, Any]], files: Sequence[Path],
                  sections: Mapping[str, Any]) -> Dict[str, Any]:
    return {"questions": json_sha256([[question_id(qa), qa.get("question")] for qa in qas]),
            "settings": json_sha256(sections),
            "files": {str(path): file_sha256(path) for path in files if Path(path).exists()}}


def run_retrieval(config: Config, *, resume: bool = False, limit: Optional[int] = None) -> Path:
    qas = load_questions(config, limit)
    d = config.to_dict()
    header = _stage_inputs(config, qas, [
        config.text_index_dir / "manifest.json", config.visual_index_dir / "manifest.json",
        config.scopes_file, config.card_items_file], {
        "router": d["models"]["router"], "consolidator": d["models"]["consolidator"],
        "visual": d["visual"], "retrieval": d["retrieval"], "completion": d["completion"],
        "consolidation": d["consolidation"]})
    assembler = EvidenceAssembler.from_config(config, qas)
    checkpoint = Checkpoint(config.retrieval_dir / "checkpoint.jsonl", {"stage": "retrieval", **header}, resume)
    results = _run_parallel(qas, assembler.assemble, checkpoint, config.retrieval.max_workers, "Retrieval")
    write_jsonl(config.retrieval_dir / "trace.jsonl", [{"id": r["id"], **r["trace"]} for r in results])
    write_json(config.evidence_file, [{"id": r["id"], "question": r["question"], "context_ids": r["context_ids"]}
                                      for r in results])
    fallbacks = sum(1 for r in results if r["trace"]["selection_mode"] != "llm")
    early = sum(1 for r in results if r["trace"]["early_stop"])
    log.info("Answer contexts written to %s (%d questions, %d stopped early, %d score fallbacks)",
             config.evidence_file, len(results), early, fallbacks)
    return config.evidence_file


# --------------------------------------------------------------------------- #
# Answering
# --------------------------------------------------------------------------- #
def run_answering(config: Config, *, resume: bool = False) -> Path:
    contexts = read_json(config.evidence_file)
    d = config.to_dict()
    answer_records = config.data.answer_records
    header = _stage_inputs(config, contexts, [config.evidence_file, config.card_index_file], {
        "answerer": d["models"]["answerer"], "answering": d["answering"]})
    answerer = Answerer(ChatClient(config.clients.chat), config.models.answerer, config.answering,
                        image_records=config.path(answer_records.image),
                        video_records=config.path(answer_records.video),
                        emails=config.path(config.data.emails), card_index=config.card_index_file,
                        image_dir=config.path(config.data.image_dir), video_dir=config.path(config.data.video_dir))
    checkpoint = Checkpoint(config.answers_dir / "checkpoint.jsonl", {"stage": "answering", **header}, resume)

    def work(item: Mapping[str, Any]) -> Dict[str, Any]:
        return {"id": item["id"], **answerer.answer(item["question"], item["context_ids"])}

    results = _run_parallel(contexts, work, checkpoint, config.answering.max_workers, "Answering")
    write_jsonl(config.predictions_file, results)
    log.info("Predictions written to %s", config.predictions_file)
    return config.predictions_file


# --------------------------------------------------------------------------- #
# Evaluation with the ATM-Bench evaluator (third_party/atm_bench)
# --------------------------------------------------------------------------- #
def run_evaluation(config: Config) -> Dict[str, Any]:
    from atm_bench.evaluation import evaluate_qa as ev

    predictions = ev.build_prediction_map(ev.load_jsonl(config.predictions_file))
    qas = [qa for qa in ev.load_qa_list(ev.load_json(config.path(config.data.qa_file)))
           if str(qa.get("id")) in predictions]
    out = config.eval_dir
    out.mkdir(parents=True, exist_ok=True)
    judge = config.models.judge
    judge_config = dict(ev.EVALUATOR_CONFIG["llm_judge"])
    judge_config.update(provider="openai", model=judge.model, max_tokens=judge.max_output_tokens,
                        fallback_model="", fallback_after_retries=3,
                        client=make_sdk_client(config.clients.judge))
    if judge.reasoning_effort:
        judge_config["reasoning_effort"] = judge.reasoning_effort
    summary: Dict[str, Any] = {}
    metrics = {metric.lower() for metric in config.evaluation.metrics}
    if "em" in metrics:
        rows, deterministic = ev.run_deterministic(qas, predictions)
        ev.write_json_list(out / "deterministic_accuracy.json", rows)
        ev.write_json(out / "deterministic_accuracy_summary.json", deterministic)
        summary["deterministic"] = deterministic
    if "atm" in metrics:
        tag = ev.safe_filename(judge.model)
        atm_path = out / f"atm_{tag}.json"
        rows, atm = ev.run_atm(qas, predictions, provider="openai", config=judge_config,
                               max_workers=config.evaluation.max_workers,
                               request_delay=config.evaluation.request_delay, output_path=atm_path,
                               llm_cache_path=out / f"llm_judge_{tag}.json",
                               max_retries=config.evaluation.max_retries)
        ev.write_json_list(atm_path, rows)
        ev.write_json(out / f"atm_{tag}_summary.json", atm)
        summary["atm"] = atm
    log.info("Evaluation summary:\n%s", json.dumps(summary.get("atm", summary), indent=2))
    return summary
