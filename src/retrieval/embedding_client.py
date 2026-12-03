"""OpenAI-compatible embedding client.

The retrieval layer must stay usable without any heavyweight local model, so
dense encoding is delegated to an OpenAI-compatible ``/embeddings`` endpoint
(DeepSeek gateway, Qwen/DashScope compatible mode, vLLM, etc.).  When no key is
configured the pipeline degrades to BM25-only instead of failing.

Long builds (thousands of chunks) are the normal case, so the client owns three
protections that callers should not have to re-implement:

* internal batching (``batch_size``) so no request exceeds the endpoint limit;
* retry with exponential backoff + jitter on 429/5xx/timeouts, honouring
  ``Retry-After`` when the gateway sends it;
* an optional minimum interval between requests (``min_interval``) as a simple
  client-side rate limiter.

Non-retryable failures (401/403/404/400) are raised immediately with the batch
offset attached, because silently retrying a bad key wastes minutes.
"""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Iterable, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # dotenv is optional; plain env vars still work
        return
    load_dotenv(override=False)


def _status_of(exc: BaseException) -> Optional[int]:
    """Best-effort HTTP status extraction across openai/httpx/requests errors."""
    for attr in ("status_code", "http_status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _retry_after(exc: BaseException) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class EmbeddingClient:
    """Minimal batch embedding client for OpenAI-compatible endpoints."""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, batch_size: int = 32,
                 timeout: float = 60.0, max_retries: int = 4,
                 retry_base_delay: float = 1.0, retry_max_delay: float = 20.0,
                 min_interval: float = 0.0, retry_sleep=None):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self.retry_max_delay = max(self.retry_base_delay, float(retry_max_delay))
        self.min_interval = max(0.0, float(min_interval))
        self._client = None
        self._last_request_at = 0.0
        # Injectable so tests never actually sleep.
        self._sleep = retry_sleep or time.sleep
        self.request_count = 0
        self.retry_count = 0

    @classmethod
    def from_env(cls, batch_size: int = 32) -> "EmbeddingClient":
        _load_dotenv()

        def _number(name: str, default: float) -> float:
            raw = os.getenv(name)
            try:
                return float(raw) if raw not in (None, "") else default
            except ValueError:
                return default

        return cls(
            api_key=os.getenv("EMBEDDING_API_KEY") or None,
            base_url=os.getenv("EMBEDDING_BASE_URL") or None,
            model=os.getenv("EMBEDDING_MODEL") or None,
            batch_size=batch_size,
            timeout=_number("EMBEDDING_TIMEOUT", 60.0),
            max_retries=int(_number("EMBEDDING_MAX_RETRIES", 4)),
            min_interval=_number("EMBEDDING_MIN_INTERVAL", 0.0),
        )

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model)

    def describe(self) -> dict:
        return {
            "available": self.available,
            "model": self.model,
            "base_url": self.base_url,
            "batch_size": self.batch_size,
            "max_retries": self.max_retries,
        }

    def _ensure_client(self):
        if self._client is None:
            if not self.available:
                raise RuntimeError("Embedding API is not configured (EMBEDDING_API_KEY / EMBEDDING_MODEL).")
            from openai import OpenAI  # imported lazily so BM25-only runs need no openai
            kwargs = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    # ------------------------------------------------------------------ helpers
    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        wait = self.min_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            self._sleep(wait)
        self._last_request_at = time.monotonic()

    def _is_retryable(self, exc: BaseException) -> bool:
        status = _status_of(exc)
        if status is not None:
            return status in _RETRYABLE_STATUS
        name = type(exc).__name__
        if name in {"APIConnectionError", "APITimeoutError", "RateLimitError",
                    "InternalServerError", "ServiceUnavailableError",
                    "ConnectError", "ReadTimeout", "ConnectTimeout", "Timeout"}:
            return True
        message = str(exc).lower()
        return any(token in message for token in
                   ("rate limit", "timeout", "timed out", "connection", "temporarily unavailable",
                    "overloaded", "429", "502", "503", "504"))

    def _request(self, batch: Sequence[str]):
        attempt = 0
        while True:
            self._throttle()
            try:
                self.request_count += 1
                return self._ensure_client().embeddings.create(model=self.model, input=list(batch))
            except Exception as exc:  # noqa: BLE001 - classified below
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    raise
                delay = min(self.retry_max_delay,
                            self.retry_base_delay * (2 ** attempt))
                delay *= 0.5 + random.random() * 0.5  # jitter, avoid lockstep retries
                hinted = _retry_after(exc)
                if hinted is not None:
                    delay = max(delay, min(hinted, self.retry_max_delay))
                self.retry_count += 1
                logger.warning("embedding request failed (%s); retry %d/%d in %.1fs",
                               exc, attempt + 1, self.max_retries, delay)
                self._sleep(delay)
                attempt += 1

    # -------------------------------------------------------------------- embed
    def embed(self, texts: Sequence[str], normalize: bool = True) -> np.ndarray:
        """Embed ``texts`` and return a ``(n, dim)`` float32 matrix."""
        texts = [("" if t is None else str(t)) for t in texts]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = self._request(batch)
            # The API may not preserve order for exotic gateways; sort by index.
            data = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            if len(data) != len(batch):
                raise RuntimeError(
                    f"embedding endpoint returned {len(data)} vectors for {len(batch)} inputs "
                    f"at offset {start}")
            vectors.extend(item.embedding for item in data)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise RuntimeError(f"unexpected embedding shape {matrix.shape}")
        if normalize and matrix.size:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.clip(norms, 1e-12, None)
        return matrix


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def embed_texts(client: Optional[EmbeddingClient], texts: Iterable[str]) -> Optional[np.ndarray]:
    """Best-effort helper: return ``None`` when dense encoding is unavailable."""
    if client is None or not getattr(client, "available", False):
        return None
    return client.embed(list(texts))
