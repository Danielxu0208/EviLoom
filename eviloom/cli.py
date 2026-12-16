"""Command-line interface: ``eviloom <command> [--config configs/eviloom.yaml]``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .config import Config, load_config

log = logging.getLogger("eviloom")


def cmd_build_records(config: Config, args: argparse.Namespace) -> None:
    """Generate item records; Answerer records additionally get their OCR text repaired."""
    import subprocess

    from atm_bench.records.copy_gps_cache import copy_gps_cache_files

    rc = config.records
    answer = args.which == "answer"
    model = rc.answer_model if answer else rc.retrieval_model
    targets = config.data.answer_records if answer else config.data.retrieval_records
    jobs = (("image", config.data.image_dir, targets.image, rc.image_concurrency, rc.image_chunk_size),
            ("video", config.data.video_dir, targets.video, rc.video_concurrency, rc.video_chunk_size))
    for modality, source_dir, target, concurrency, chunk_size in jobs:
        target = config.path(target)
        raw = target.parent / "batch_results.json"          # where the record generator writes
        if answer and target.name in ("batch_results.json", "batch_results_ocrfix.json"):
            raise SystemExit(f"data.answer_records.{modality} must name the repaired file "
                             f"(e.g. batch_results_ocrclean.json), not {target.name}.")
        if not answer and target != raw:
            raise SystemExit(f"data.retrieval_records.{modality} is {target}; the record generator writes "
                             f"<dir>/batch_results.json, so point the config at such a path first.")
        cache = Path(rc.geocoding_cache) / modality
        if cache.is_dir():  # reuse reverse-geocoding results instead of rate-limited lookups
            copy_gps_cache_files(str(cache), str(target.parent / "cache"))
        log.info("Generating %s records with %s -> %s", modality, model, raw)
        subprocess.run([sys.executable, "-m", f"atm_bench.records.{modality}.batch_processor",
                        str(config.path(source_dir)), "--output_dir", str(raw.parent), "--provider", "vllm",
                        "--vllm-endpoint", rc.endpoint, "--model", model, "--max-concurrent", str(concurrency),
                        "--chunk-size", str(chunk_size), "--timeout", str(rc.timeout)], check=True)
        if answer:
            _repair_answer_records(config, modality, raw, target)


def _repair_answer_records(config: Config, modality: str, raw: Path, target: Path) -> None:
    import tempfile

    from .llm import make_sdk_client
    from .memory.ocr_repair import clean_and_reorder, repair_repetition
    from .utils import read_json, write_json

    with tempfile.TemporaryDirectory() as frames:
        repaired, _ = repair_repetition(
            read_json(raw), modality, make_sdk_client(config.clients.local_vlm), config.models.local_vlm,
            image_dir=config.path(config.data.image_dir), video_dir=config.path(config.data.video_dir),
            frame_dir=Path(frames), workers=config.records.ocr_repair_workers)
    write_json(raw.parent / "batch_results_ocrfix.json", repaired, indent=None)
    reference = read_json(config.path(getattr(config.data.retrieval_records, modality)))
    key = "image_path" if modality == "image" else "video_path"
    cleaned, emptied = clean_and_reorder(repaired, key, reference)
    write_json(target, cleaned, indent=None)
    log.info("%s Answerer records: %d disclaimers emptied, %d records -> %s", modality, emptied, len(cleaned), target)


def cmd_build_cards(config: Config, args: argparse.Namespace) -> None:
    """Trip, merchant / trip-spend, place / venue and persona cards, then the retrievable card records."""
    from .llm import make_sdk_client
    from .memory.cards import (assemble_cards, build_merchant_cards, build_persona, build_place_cards,
                               build_trip_cards, extract_transactions, write_cards)
    from .utils import read_json, write_json

    sources = config.cards_dir / "sources"
    records = config.data.retrieval_records
    image, video, emails = config.path(records.image), config.path(records.video), config.path(config.data.emails)
    vlm = make_sdk_client(config.clients.local_vlm)

    trip_file = sources / "trip_cards.json"
    if args.rebuild or not trip_file.exists():
        write_json(trip_file, build_trip_cards(image, video, emails, vlm, config.models.local_vlm, config.cards),
                   indent=1)
    trips = read_json(trip_file)

    mails = read_json(emails)
    transactions, _ = extract_transactions(mails, vlm, config.models.local_vlm,
                                           sources / "transactions.json", workers=config.cards.extraction_workers)
    write_json(sources / "merchant_cards.json", build_merchant_cards(transactions, trips=trips), indent=1)
    media = list(read_json(image)) + list(read_json(video))
    write_json(sources / "place_cards.json", build_place_cards(media), indent=1)
    write_json(sources / "persona.json", build_persona(media, mails))

    cards = assemble_cards(merchant=sources / "merchant_cards.json", place=sources / "place_cards.json",
                           trip=trip_file, persona=sources / "persona.json")
    write_cards(cards, config.card_items_file, config.card_index_file)
    log.info("%d cards written to %s and %s", len(cards), config.card_items_file, config.card_index_file)


def cmd_build_index(config: Config, args: argparse.Namespace) -> None:
    from .llm import TextEmbedder
    from .memory.text_index import build_text_index
    from .pipeline import load_memory_corpus

    corpus = load_memory_corpus(config)
    embedder = TextEmbedder(config.clients.embedding, config.models.text_embedding, config.models.text_embedding_dim)
    build_text_index(corpus, embedder, config.text_index_dir)


def cmd_build_visual_index(config: Config, args: argparse.Namespace) -> None:
    from .memory.visual_index import build_visual_index, media_paths
    from .pipeline import load_memory_corpus
    from .retrieval.embedders import VisualEmbedder

    corpus = load_memory_corpus(config)
    records = config.data.retrieval_records
    paths = media_paths(config.path(records.image), config.path(records.video),
                        config.path(config.data.image_dir), config.path(config.data.video_dir))
    embedder = VisualEmbedder(config.visual.endpoint, config.visual.model, config.visual.dim,
                              config.visual.query_instruction)
    build_visual_index(corpus, paths, embedder, config.visual_index_dir, request_batch=config.visual.request_batch)


def cmd_build_scopes(config: Config, args: argparse.Namespace) -> None:
    from .llm import ChatClient, TextEmbedder
    from .memory.records import build_city_index, build_datetime_index
    from .memory.text_index import load_text_index
    from .pipeline import load_memory_corpus, load_questions
    from .retrieval.temporal import TemporalScoper
    from .utils import write_json

    corpus = load_memory_corpus(config)
    models = config.models
    vectors = load_text_index(config.text_index_dir, corpus, model=models.text_embedding,
                              dim=models.text_embedding_dim)
    records = config.data.retrieval_records
    image, video, emails = config.path(records.image), config.path(records.video), config.path(config.data.emails)
    base = corpus.base_size  # scopes are grounded in the item records only (no cards)
    scoper = TemporalScoper(
        chat=ChatClient(config.clients.chat), model=models.temporal_anchor,
        embedder=TextEmbedder(config.clients.embedding, models.text_embedding, models.text_embedding_dim),
        ids=corpus.ids[:base], texts=corpus.texts[:base], vectors=vectors[:base],
        datetime_index=build_datetime_index(image, video, emails),
        city_index=build_city_index(image, video, emails), config=config.temporal)
    scopes = scoper.resolve_all(load_questions(config, args.limit))
    write_json(config.scopes_file, scopes)
    log.info("Temporal scopes written to %s", config.scopes_file)


def cmd_retrieve(config: Config, args: argparse.Namespace) -> None:
    from .pipeline import run_retrieval

    run_retrieval(config, resume=args.resume, limit=args.limit)


def cmd_answer(config: Config, args: argparse.Namespace) -> None:
    from .pipeline import run_answering

    run_answering(config, resume=args.resume)


def cmd_evaluate(config: Config, args: argparse.Namespace) -> None:
    from .pipeline import run_evaluation

    run_evaluation(config)


def cmd_run(config: Config, args: argparse.Namespace) -> None:
    cmd_retrieve(config, args)
    cmd_answer(config, args)
    cmd_evaluate(config, args)


COMMANDS = {
    "build-records": (cmd_build_records, "Generate item records for images and videos with a VLM (vLLM)."),
    "build-cards": (cmd_build_cards, "Build the aggregate memory cards (trip cards use the local VLM)."),
    "build-index": (cmd_build_index, "Embed item records and cards into the text index."),
    "build-visual-index": (cmd_build_visual_index, "Embed source images and video first frames."),
    "build-scopes": (cmd_build_scopes, "Resolve the temporal scope of every question."),
    "retrieve": (cmd_retrieve, "Router, local evidence completion and consolidation."),
    "answer": (cmd_answer, "Answer every question from its answer context."),
    "evaluate": (cmd_evaluate, "Score the predictions with the ATM-Bench evaluator."),
    "run": (cmd_run, "retrieve + answer + evaluate."),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eviloom", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--config", type=Path, default=Path("configs/eviloom.yaml"),
                       help="YAML configuration (default: configs/eviloom.yaml)")
        p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="Override a config value, e.g. --set retrieval.max_workers=4 (repeatable)")
        p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
        if name in ("retrieve", "answer", "run"):
            p.add_argument("--resume", action="store_true", help="Continue from the stage checkpoint")
        if name in ("retrieve", "build-scopes", "run"):
            p.add_argument("--limit", type=int, default=None, help="Only use the first N questions")
        if name == "build-records":
            p.add_argument("which", choices=["answer", "retrieval"],
                           help="answer: records shown to the Answerer; retrieval: records used for indexing")
        if name == "build-cards":
            p.add_argument("--rebuild", action="store_true", help="Regenerate trip cards even if present")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    config = load_config(args.config, args.overrides)
    handler, _ = COMMANDS[args.command]
    try:
        handler(config, args)
    except Exception as exc:
        from .pipeline import StageFailed

        if isinstance(exc, (StageFailed, FileExistsError)):
            log.error("%s", exc)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
