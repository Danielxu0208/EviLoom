"""OpenAI / Azure OpenAI clients with explicit per-role models and usage capture."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar

import numpy as np

from .config import ChatModelConfig, ClientConfig

T = TypeVar("T")

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "cached_tokens")


def _field(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def extract_usage(response: Any) -> Dict[str, Optional[int]]:
    """Normalise Chat Completions / Responses token usage into one dictionary."""
    usage = _field(response, "usage")
    prompt = _field(usage, "prompt_tokens")
    if prompt is None:
        prompt = _field(usage, "input_tokens")
    completion = _field(usage, "completion_tokens")
    if completion is None:
        completion = _field(usage, "output_tokens")
    total = _field(usage, "total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    details = _field(usage, "completion_tokens_details") or _field(usage, "output_tokens_details")
    prompt_details = _field(usage, "prompt_tokens_details") or _field(usage, "input_tokens_details")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "reasoning_tokens": _field(details, "reasoning_tokens"),
        "cached_tokens": _field(prompt_details, "cached_tokens"),
    }


@dataclass
class UsageMeter:
    """Thread-safe accumulator of API calls and tokens for one question or stage."""

    calls: int = 0
    tokens: Dict[str, int] = field(default_factory=lambda: dict.fromkeys(USAGE_FIELDS, 0))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, usage: Mapping[str, Optional[int]]) -> None:
        with self._lock:
            self.calls += 1
            for name in USAGE_FIELDS:
                self.tokens[name] += int(usage.get(name) or 0)

    def to_dict(self) -> Dict[str, Any]:
        return {"calls": self.calls, **self.tokens}


def make_sdk_client(config: ClientConfig) -> Any:
    """Build an ``openai`` SDK client from a :class:`ClientConfig`."""
    from openai import AzureOpenAI, OpenAI

    common: Dict[str, Any] = {"max_retries": config.max_retries}
    if config.timeout is not None:
        common["timeout"] = config.timeout
    if config.provider == "azure":
        if not config.azure_endpoint:
            raise ValueError("Azure clients require 'azure_endpoint'")
        endpoint = config.azure_endpoint.split("/openai")[0].rstrip("/")
        if config.use_entra_id:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            token_provider = get_bearer_token_provider(
                DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
            return AzureOpenAI(azure_endpoint=endpoint, api_version=config.api_version,
                               azure_ad_token_provider=token_provider, **common)
        return AzureOpenAI(azure_endpoint=endpoint, api_version=config.api_version,
                           api_key=_api_key(config), **common)
    return OpenAI(api_key=_api_key(config), base_url=config.base_url or None, **common)


def _api_key(config: ClientConfig) -> str:
    key = config.api_key or os.environ.get(config.api_key_env or "", "")
    if not key:
        if config.base_url:  # local OpenAI-compatible servers usually ignore the key
            return "EMPTY"
        raise RuntimeError(f"Set {config.api_key_env} (or api_key in the config) to call the API")
    return key


def retry(fn: Callable[[], T], *, retries: int, label: str, max_sleep: float = 15.0) -> T:
    """Call ``fn`` up to ``retries + 1`` times with exponential backoff."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            attempt += 1
            if attempt > retries:
                raise RuntimeError(f"{label} failed after {retries} retries: "
                                   f"{type(exc).__name__}: {exc}") from exc
            time.sleep(min(2 ** attempt, max_sleep))


@dataclass
class ChatResult:
    text: str
    usage: Dict[str, Optional[int]]


class ChatClient:
    """Chat Completions wrapper bound to one API client."""

    def __init__(self, config: ClientConfig, sdk_client: Any = None):
        self.config = config
        self._sdk = sdk_client
        self._lock = threading.Lock()

    @property
    def sdk(self) -> Any:
        if self._sdk is None:
            with self._lock:
                if self._sdk is None:
                    self._sdk = make_sdk_client(self.config)
        return self._sdk

    def complete(self, model: ChatModelConfig, messages: List[Dict[str, Any]], *,
                 max_completion_tokens: Optional[int] = None,
                 meter: Optional[UsageMeter] = None) -> ChatResult:
        kwargs: Dict[str, Any] = {"model": model.model, "messages": messages}
        budget = max_completion_tokens if max_completion_tokens is not None else model.max_completion_tokens
        if budget is not None:
            kwargs["max_completion_tokens"] = budget
        if model.reasoning_effort:
            kwargs["reasoning_effort"] = model.reasoning_effort
        response = self.sdk.chat.completions.create(**kwargs)
        usage = extract_usage(response)
        if meter is not None:
            meter.add(usage)
        content = response.choices[0].message.content or ""
        return ChatResult(text=content.strip(), usage=usage)


class TextEmbedder:
    """L2-normalised text embeddings (e.g. ``text-embedding-3-large``)."""

    def __init__(self, config: ClientConfig, model: str, dim: int, sdk_client: Any = None):
        self.chat = ChatClient(config, sdk_client)
        self.model = model
        self.dim = dim

    def embed_query(self, text: str, *, retries: int = 5, meter: Optional[UsageMeter] = None) -> np.ndarray:
        def call() -> np.ndarray:
            response = self.chat.sdk.embeddings.create(model=self.model, input=[text])
            if meter is not None:
                meter.add(extract_usage(response))
            vector = np.asarray(response.data[0].embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            return vector / (norm if norm else 1.0)

        attempt = 0
        while True:
            try:
                return call()
            except Exception as exc:
                attempt += 1
                if attempt > retries:
                    raise RuntimeError(f"Query embedding failed after {retries} retries: "
                                       f"{type(exc).__name__}: {exc}") from exc
                time.sleep(2 ** (attempt - 1))

    def embed_corpus(self, texts: Sequence[str], *, batch_size: int = 32,
                     progress: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
        """Embed ``texts`` in order and return an ``[N, dim]`` float32 matrix of unit rows."""
        if any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings")
        size = max(1, min(int(batch_size), 32))
        blocks = []
        for start in range(0, len(texts), size):
            chunk = list(texts[start:start + size])
            response = retry(lambda: self.chat.sdk.embeddings.create(
                model=self.model, input=chunk, encoding_format="float"),
                retries=5, label="Corpus embedding")
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(chunk))):
                raise ValueError("Embedding response indices do not match the input rows")
            block = np.asarray([row.embedding for row in rows], dtype=np.float32)
            if block.shape != (len(chunk), self.dim):
                raise ValueError(f"Embedding dimension {block.shape} != ({len(chunk)}, {self.dim})")
            if not np.isfinite(block).all() or np.any(np.linalg.norm(block, axis=1) == 0):
                raise ValueError("Embedding response contains non-finite or zero vectors")
            blocks.append(block)
            if progress is not None:
                progress(start + len(chunk), len(texts))
        matrix = np.concatenate(blocks, axis=0) if blocks else np.empty((0, self.dim), dtype=np.float32)
        if len(matrix):
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix
