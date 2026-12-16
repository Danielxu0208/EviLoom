"""Typed configuration for every EviLoom stage.

A YAML file (see ``configs/eviloom.yaml``) is mapped onto the dataclasses
below. Unknown keys are rejected so a typo cannot silently fall back to a
default. String values may reference ``${work_dir}`` and ``${env:NAME}``.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union, get_args, get_origin, get_type_hints

import yaml


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass
class ClientConfig:
    """How to reach an OpenAI-compatible API.

    ``provider: openai`` uses ``openai.OpenAI`` (optionally with ``base_url`` for
    any OpenAI-compatible server, e.g. vLLM). ``provider: azure`` uses
    ``openai.AzureOpenAI``, authenticated with an API key or, when
    ``use_entra_id`` is true, with an Azure CLI / Entra ID token.
    """

    provider: str = "openai"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    azure_endpoint: Optional[str] = None
    api_version: str = "2025-03-01-preview"
    use_entra_id: bool = False
    max_retries: int = 2
    timeout: Optional[float] = None


@dataclass
class ClientsConfig:
    chat: ClientConfig = field(default_factory=ClientConfig)
    embedding: ClientConfig = field(default_factory=ClientConfig)
    judge: ClientConfig = field(default_factory=ClientConfig)
    # OpenAI-compatible server hosting a local VLM (e.g. vLLM); used to write trip cards.
    local_vlm: ClientConfig = field(default_factory=lambda: ClientConfig(
        base_url="http://127.0.0.1:8000/v1", api_key_env="VLLM_API_KEY"))


@dataclass
class ChatModelConfig:
    model: str
    reasoning_effort: Optional[str] = None
    max_completion_tokens: Optional[int] = None
    # Method-level attempts after the first one (each re-samples the model).
    max_retries: int = 4


@dataclass
class JudgeModelConfig:
    model: str = "gpt-5-mini"
    max_output_tokens: int = 4000
    reasoning_effort: Optional[str] = None


@dataclass
class ModelsConfig:
    router: ChatModelConfig = field(default_factory=lambda: ChatModelConfig(
        "gpt-5.6-luna", "medium", 8000, 8))
    consolidator: ChatModelConfig = field(default_factory=lambda: ChatModelConfig(
        "gpt-5.6-luna", "medium", 4000, 4))
    answerer: ChatModelConfig = field(default_factory=lambda: ChatModelConfig(
        "gpt-5.6-sol", "xhigh", 18000, 12))
    temporal_anchor: ChatModelConfig = field(default_factory=lambda: ChatModelConfig(
        "gpt-5.5", "low", 2000, 4))
    text_embedding: str = "text-embedding-3-large"
    text_embedding_dim: int = 3072
    # Served by vLLM (clients.local_vlm): writes trip cards, extracts transactions, repairs OCR.
    local_vlm: str = "Qwen3-VL-8B-Instruct-FP8"
    judge: JudgeModelConfig = field(default_factory=JudgeModelConfig)


@dataclass
class RecordPair:
    image: str = ""
    video: str = ""


@dataclass
class DataConfig:
    qa_file: str = "data/atm-bench/atm-bench.json"
    image_dir: str = "data/raw_memory/image"
    video_dir: str = "data/raw_memory/video"
    emails: str = "data/raw_memory/email/emails.json"
    # Item records used for indexing, routing and consolidation.
    retrieval_records: RecordPair = field(default_factory=lambda: RecordPair(
        "data/processed_memory/image_batch_results.json",
        "data/processed_memory/video_batch_results.json"))
    # Media records shown to the Answerer next to the source media.
    answer_records: RecordPair = field(default_factory=lambda: RecordPair(
        "${work_dir}/records/qwen3vl8b/image/batch_results_ocrclean.json",
        "${work_dir}/records/qwen3vl8b/video/batch_results_ocrclean.json"))


@dataclass
class RecordsConfig:
    """Item-record generation with a VLM served by vLLM (``eviloom build-records``).

    Concurrency, chunk size and timeout only affect throughput.
    """

    endpoint: str = "http://127.0.0.1:8000/v1/chat/completions"
    retrieval_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    answer_model: str = "Qwen/Qwen3-VL-8B-Instruct-FP8"
    geocoding_cache: str = "data/raw_memory/geocoding_cache"
    image_concurrency: int = 500
    image_chunk_size: int = 1000
    video_concurrency: int = 2
    video_chunk_size: int = 50
    timeout: int = 1000
    ocr_repair_workers: int = 16


@dataclass
class VisualConfig:
    endpoint: str = "http://127.0.0.1:8005"
    model: str = "Qwen3-VL-Embedding-8B"
    dim: int = 4096
    query_instruction: str = "Retrieve the image or video whose visual content matches this description."
    request_batch: int = 64


@dataclass
class CardsConfig:
    # Cities treated as home; empty means "the most frequent city in the records".
    home_cities: List[str] = field(default_factory=list)
    trip_gap_days: int = 3
    trip_min_items: int = 5
    trip_max_tokens: int = 200
    trip_temperature: float = 0.1
    extraction_workers: int = 12


@dataclass
class TemporalConfig:
    seed_items: int = 40
    min_confidence: float = 0.5
    min_cluster: int = 3
    max_span_days: int = 10
    cluster_gap_days: int = 3
    pad_days: int = 1
    city_majority: float = 0.6
    max_workers: int = 8


@dataclass
class RetrievalConfig:
    max_rounds: int = 3
    items_per_round: int = 20
    max_reflect_streak: int = 1
    temporal_bonus: float = 0.05
    city_bonus: float = 0.03
    visual_min_similarity: float = 0.30
    visual_rank_cap: int = 5
    visual_rrf_weight: float = 0.75
    rrf_k: int = 60
    max_workers: int = 8


@dataclass
class CompletionConfig:
    window_minutes: float = 15.0
    per_anchor: int = 3
    max_added: int = 6


@dataclass
class ConsolidationConfig:
    max_items: int = 40
    # Referenced items protected from the selector: floor(max_items / divisor).
    reference_divisor: int = 3


@dataclass
class AnsweringConfig:
    record_fields: List[str] = field(default_factory=lambda: [
        "type", "timestamp", "location", "short_caption", "caption", "ocr", "tags"])
    image_long_edge: int = 256
    jpeg_quality: int = 88
    frames_per_video: int = 8
    max_frames: int = 32
    max_images: int = 48
    frame_strategy: str = "uniform"
    empty_retry_max_completion_tokens: int = 36000
    max_workers: int = 1


@dataclass
class EvaluationConfig:
    metrics: List[str] = field(default_factory=lambda: ["em", "atm"])
    max_workers: int = 16
    request_delay: float = 0.0
    max_retries: int = 10


@dataclass
class Config:
    work_dir: str = "runs/atmbench"
    data: DataConfig = field(default_factory=DataConfig)
    clients: ClientsConfig = field(default_factory=ClientsConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    records: RecordsConfig = field(default_factory=RecordsConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    cards: CardsConfig = field(default_factory=CardsConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    completion: CompletionConfig = field(default_factory=CompletionConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    answering: AnsweringConfig = field(default_factory=AnsweringConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # ---- resolved paths ------------------------------------------------------
    def path(self, value: str) -> Path:
        return Path(value.replace("${work_dir}", self.work_dir)).expanduser()

    @property
    def root(self) -> Path:
        return Path(self.work_dir).expanduser()

    @property
    def cards_dir(self) -> Path:
        return self.root / "cards"

    @property
    def card_items_file(self) -> Path:
        return self.cards_dir / "cards.json"

    @property
    def card_index_file(self) -> Path:
        return self.cards_dir / "card_index.json"

    @property
    def text_index_dir(self) -> Path:
        return self.root / "index" / "text"

    @property
    def visual_index_dir(self) -> Path:
        return self.root / "index" / "visual"

    @property
    def scopes_file(self) -> Path:
        return self.root / "temporal_scopes.json"

    @property
    def retrieval_dir(self) -> Path:
        return self.root / "retrieval"

    @property
    def evidence_file(self) -> Path:
        return self.retrieval_dir / "evidence.json"

    @property
    def answers_dir(self) -> Path:
        return self.root / "answers"

    @property
    def predictions_file(self) -> Path:
        return self.answers_dir / "predictions.jsonl"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def _build(cls: type, data: Mapping[str, Any], where: str) -> Any:
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"Unknown config key(s) under '{where}': {unknown}")
    kwargs = {}
    for name, value in data.items():
        kwargs[name] = _coerce(hints[name], value, f"{where}.{name}" if where else name)
    if cls is ChatModelConfig and "model" not in kwargs:
        raise ValueError(f"'{where}.model' is required")
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ValueError(f"Invalid config section '{where}': {exc}") from exc


def _coerce(annotation: Any, value: Any, where: str) -> Any:
    origin = get_origin(annotation)
    if origin is Union:
        options = [arg for arg in get_args(annotation) if arg is not type(None)]
        if value is None:
            return None
        return _coerce(options[0], value, where)
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise ValueError(f"'{where}' must be a mapping")
        return _build(annotation, value, where)
    if origin in (list, List, Sequence):
        if not isinstance(value, list):
            raise ValueError(f"'{where}' must be a list")
        return list(value)
    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _merge_section(base: Any, data: Mapping[str, Any], where: str) -> Any:
    """Return a copy of dataclass ``base`` updated with ``data`` (deep merge)."""
    hints = get_type_hints(type(base))
    names = {f.name for f in dataclasses.fields(base)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"Unknown config key(s) under '{where or 'root'}': {unknown}")
    updates = {}
    for name, value in data.items():
        current = getattr(base, name)
        label = f"{where}.{name}" if where else name
        if dataclasses.is_dataclass(current) and isinstance(value, Mapping):
            updates[name] = _merge_section(current, value, label)
        else:
            updates[name] = _coerce(hints[name], value, label)
    return dataclasses.replace(base, **updates)


def _parse_override(item: str) -> Dict[str, Any]:
    if "=" not in item:
        raise ValueError(f"Override must look like key.path=value, got {item!r}")
    key, raw = item.split("=", 1)
    value = yaml.safe_load(raw)
    nested: Dict[str, Any] = {}
    cursor = nested
    parts = key.strip().split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return nested


def load_config(path: Optional[Path | str] = None, overrides: Sequence[str] = ()) -> Config:
    """Load ``path`` (YAML) on top of the defaults, then apply ``key=value`` overrides."""
    config = Config()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, Mapping):
            raise ValueError(f"Config file must contain a mapping: {path}")
        config = _merge_section(config, _expand_env(data), "")
    for item in overrides:
        config = _merge_section(config, _expand_env(_parse_override(item)), "")
    _validate(config)
    return config


def _validate(config: Config) -> None:
    r, c, k = config.retrieval, config.completion, config.consolidation
    for name, value in (("retrieval.max_rounds", r.max_rounds), ("retrieval.items_per_round", r.items_per_round),
                        ("retrieval.visual_rank_cap", r.visual_rank_cap), ("consolidation.max_items", k.max_items),
                        ("consolidation.reference_divisor", k.reference_divisor)):
        if value < 1:
            raise ValueError(f"{name} must be >= 1")
    if c.window_minutes < 0 or c.per_anchor < 0 or c.max_added < 0:
        raise ValueError("completion settings must be non-negative")
    for name in ("chat", "embedding", "judge", "local_vlm"):
        provider = getattr(config.clients, name).provider
        if provider not in {"openai", "azure"}:
            raise ValueError(f"clients.{name}.provider must be 'openai' or 'azure'")
