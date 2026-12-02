"""OpenAI-compatible multimodal LLM client using HTTPX."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.config import LLMConfig
from app.metrics import MetricsRegistry
from app.tls import mounted_ca_context

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class LLMClientError(RuntimeError):
    """Raised when an LLM request fails without exposing credentials."""


class LLMRequestSuperseded(Exception):
    """A newer view arrived before the first send or before a retry."""

    def __init__(self, *, attempted: bool) -> None:
        super().__init__("superseded")
        self.attempted = attempted


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    latency_ms: float
    model: str
    first_upload_completed_mono: float | None = None
    response_completed_mono: float | None = None


@dataclass(frozen=True, slots=True)
class ChatView:
    image_bytes: bytes
    media_type: str
    answer_text: str | None


class _UploadTimingStream(httpx.AsyncByteStream):
    """Wraps an AsyncByteStream to timestamp transport-layer upload completion."""

    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        on_complete: Callable[[float], None],
    ) -> None:
        self._inner = inner
        self._on_complete = on_complete
        self._recorded = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk
        if not self._recorded:
            self._recorded = True
            self._on_complete(time.perf_counter())

    async def aclose(self) -> None:
        await self._inner.aclose()


def _infer_media_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(_PNG_SIGNATURE):
        return "image/png"
    return "image/jpeg"


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    try:
        if value.isascii() and value.isdecimal():
            seconds = float(value)
            return seconds if math.isfinite(seconds) else None
        expiry = parsedate_to_datetime(value)
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return max(0.0, expiry.timestamp() - time.time())
    except (ValueError, OverflowError, TypeError, OSError):
        return None


async def _wait_for_retry(delay: float, superseded: asyncio.Event | None) -> None:
    if superseded is None:
        await asyncio.sleep(delay)
        return
    try:
        await asyncio.wait_for(superseded.wait(), timeout=delay)
    except TimeoutError:
        pass


def _image_part(image_bytes: bytes, media_type: str) -> dict[str, Any]:
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{media_type};base64,{encoded_image}"},
    }


def build_chat_payload(
    *,
    jpeg_bytes: bytes,
    model: str,
    system_prompt: str,
    temperature: float = 0.0,
    stream: bool = False,
    max_tokens: int | None = None,
    image_media_type: str | None = None,
    prior_views: tuple[ChatView, ...] = (),
) -> dict[str, Any]:
    """Construct the OpenAI-compatible multimodal Chat Completions payload."""
    media_type = image_media_type or _infer_media_type(jpeg_bytes)
    if prior_views:
        system_prompt += (
            "\n\nThe screenshots in this conversation show successive views of the same "
            "question. Use earlier views for context and the newest view for any newly visible "
            "text or choices. Only revise the earlier answer if newly visible information "
            "requires it; otherwise keep the same answer using the required output format."
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    image_parts = []
    for view in prior_views:
        image_parts.append(_image_part(view.image_bytes, view.media_type))
        if view.answer_text:
            messages.append({"role": "user", "content": image_parts})
            messages.append({"role": "assistant", "content": view.answer_text[:4096]})
            image_parts = []
    image_parts.append(_image_part(jpeg_bytes, media_type))
    messages.append({"role": "user", "content": image_parts})
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "stream": stream,
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def extract_response_text(data: dict[str, Any]) -> str:
    """Extract generated text from choices[0].message.content."""
    try:
        choices = data["choices"]
        if not isinstance(choices, list) or not choices:
            raise KeyError("choices is empty")
        message = choices[0]["message"]
        content = message["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMClientError(f"Malformed LLM response structure: {exc}") from exc

    if isinstance(content, str):
        stripped = content.strip()
        if stripped:
            return stripped
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
            and part.get("type") in ("text", "output_text", None)
            and isinstance(part.get("text"), str)
        ]
        joined = "".join(parts).strip()
        if joined:
            return joined
    raise LLMClientError("LLM response content is empty or unsupported")


class MultimodalLLMClient:
    """Async client for OpenAI/LiteLLM-compatible Chat Completions endpoints."""

    def __init__(
        self,
        config: LLMConfig,
        system_prompt: str,
        metrics: MetricsRegistry | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._system_prompt = system_prompt
        self._metrics = metrics
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._rate_limited_until = 0.0
        self._rate_limit_streak = 0

    def _pause_for_rate_limit(self, response: httpx.Response) -> None:
        self._rate_limit_streak += 1
        delay = _retry_after_seconds(response.headers.get("Retry-After"))
        if delay is None:
            delay = min(60.0, self._config.rate_limit_backoff_base * 2 ** min(self._rate_limit_streak - 1, 8))
            delay += random.uniform(0, min(2.0, delay * 0.1))
        self._rate_limited_until = max(self._rate_limited_until, time.monotonic() + max(0.1, delay))
        if self._metrics is not None:
            self._metrics.inc("llm_rate_limited")
        logger.warning("LLM returned HTTP 429; pausing sends for %.1fs", self._rate_limited_until - time.monotonic())

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            pool_size = max(10, self._config.max_concurrent_requests * 2)
            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self._config.timeout),
                "verify": mounted_ca_context(),
                "limits": httpx.Limits(
                    max_connections=pool_size,
                    max_keepalive_connections=pool_size,
                ),
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**client_kwargs)
        return self._client

    async def start(self) -> None:
        """Eagerly initialize the shared HTTPX client."""
        self._get_client()

    async def aclose(self) -> None:
        """Close the shared HTTPX connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> MultimodalLLMClient:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def answer_question(
        self,
        jpeg_bytes: bytes,
        *,
        image_media_type: str | None = None,
        prior_views: tuple[ChatView, ...] = (),
        superseded: asyncio.Event | None = None,
    ) -> LLMResponse:
        """Submit image bytes to the configured LLM endpoint with retries."""
        payload = build_chat_payload(
            jpeg_bytes=jpeg_bytes,
            model=self._config.model,
            system_prompt=self._system_prompt,
            temperature=self._config.temperature,
            stream=self._config.stream,
            max_tokens=self._config.max_tokens,
            image_media_type=image_media_type,
            prior_views=prior_views,
        )
        body_bytes = json.dumps(payload).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        api_key = self._config.api_key.get_secret_value().strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if self._metrics is not None:
            self._metrics.inc("llm_requests_total")

        client = self._get_client()
        start_ts = time.perf_counter()
        first_upload_mono: float | None = None
        last_error: Exception | None = None
        attempts = 0

        def check_current() -> None:
            if superseded is not None and superseded.is_set():
                raise LLMRequestSuperseded(attempted=attempts > 0)

        def _on_upload_done(ts: float) -> None:
            nonlocal first_upload_mono
            if first_upload_mono is None:
                first_upload_mono = ts

        for attempt in range(self._config.max_retries + 1):
            check_current()
            while (cooldown := self._rate_limited_until - time.monotonic()) > 0:
                await _wait_for_retry(cooldown, superseded)
                check_current()

            try:
                req = client.build_request(
                    "POST",
                    self._config.endpoint,
                    content=body_bytes,
                    headers=headers,
                )
                if isinstance(req.stream, httpx.AsyncByteStream):
                    req.stream = _UploadTimingStream(req.stream, _on_upload_done)

                if self._metrics is not None:
                    self._metrics.inc("llm_http_attempts")
                    if attempts:
                        self._metrics.inc("llm_retries")
                attempts += 1
                response = await client.send(req)
                if first_upload_mono is None:
                    first_upload_mono = time.perf_counter()

                if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                    self._pause_for_rate_limit(response)
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Retryable HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                if response.status_code >= 400:
                    raise LLMClientError(
                        f"LLM endpoint returned HTTP {response.status_code}"
                    )

                data = response.json()
                text = extract_response_text(data)
                if time.monotonic() >= self._rate_limited_until:
                    self._rate_limit_streak = 0
                completed_mono = time.perf_counter()
                latency_ms = round((completed_mono - start_ts) * 1000.0, 2)
                if self._metrics is not None:
                    self._metrics.inc("llm_requests_succeeded")
                    self._metrics.set_value("last_llm_latency_ms", latency_ms)
                return LLMResponse(
                    text=text,
                    latency_ms=latency_ms,
                    model=self._config.model,
                    first_upload_completed_mono=first_upload_mono,
                    response_completed_mono=completed_mono,
                )
            except LLMClientError:
                if self._metrics is not None:
                    self._metrics.inc("llm_requests_failed")
                raise
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_error = exc
                check_current()
                if attempt == self._config.max_retries:
                    break
                rate_limited = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code == httpx.codes.TOO_MANY_REQUESTS
                )
                if not rate_limited:
                    backoff = self._config.retry_backoff_base * (2**attempt)
                    logger.warning(
                        "LLM request attempt %d failed (%s); retrying in %.1fs",
                        attempt + 1,
                        type(exc).__name__,
                        backoff,
                    )
                    await _wait_for_retry(backoff, superseded)
            except Exception as exc:
                last_error = exc
                break

        if self._metrics is not None:
            self._metrics.inc("llm_requests_failed")
        detail = (
            f"HTTP {last_error.response.status_code}" if isinstance(last_error, httpx.HTTPStatusError)
            else type(last_error).__name__
        )
        raise LLMClientError(f"LLM request failed after {attempts} attempts ({detail})")
