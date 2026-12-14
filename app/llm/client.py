"""OpenAI-compatible multimodal LLM client using HTTPX."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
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
from app.detection.classifier import evaluate_text_only_safety, is_safe_text_only_question, sanitize_ocr_text_for_llm
from app.metrics import MetricsRegistry
from app.tls import mounted_ca_context

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PRIOR_VIEWS = 2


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
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ChatView:
    image_bytes: bytes
    media_type: str
    answer_text: str | None
    text_content: str | None = None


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


def _image_part(
    image_bytes: bytes,
    media_type: str,
    *,
    detail: str | None = None,
) -> dict[str, Any]:
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    image_url: dict[str, Any] = {"url": f"data:{media_type};base64,{encoded_image}"}
    if detail is not None:
        image_url["detail"] = detail
    return {
        "type": "image_url",
        "image_url": image_url,
    }


def build_chat_payload(
    *,
    jpeg_bytes: bytes = b"",
    model: str,
    system_prompt: str,
    temperature: float = 0.0,
    stream: bool = False,
    max_tokens: int | None = None,
    image_media_type: str | None = None,
    image_detail: str | None = None,
    prompt_cache_key: str | None = None,
    prior_views: tuple[ChatView, ...] = (),
    text_only_content: str | None = None,
) -> dict[str, Any]:
    """Construct the OpenAI-compatible Chat Completions payload (vision or text-only)."""
    if prior_views:
        system_prompt += (
            "\n\nThese views show successive captures of the same question. "
            "Use earlier views for context and the newest view for any newly visible "
            "text or choices. Only revise the earlier answer if newly visible information "
            "requires it; otherwise keep the same answer using the required output format."
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if text_only_content is not None and not prior_views:
        messages.append({"role": "user", "content": sanitize_ocr_text_for_llm(text_only_content)})
    else:
        media_type = image_media_type or _infer_media_type(jpeg_bytes)
        image_parts = []
        for view in prior_views[-MAX_PRIOR_VIEWS:]:
            if view.text_content is not None:
                if image_parts:
                    messages.append({"role": "user", "content": image_parts})
                    image_parts = []
                messages.append({"role": "user", "content": view.text_content})
            else:
                image_parts.append(
                    _image_part(view.image_bytes, view.media_type, detail=image_detail)
                )
            if view.answer_text and image_parts:
                messages.append({"role": "user", "content": image_parts})
                image_parts = []
            if view.answer_text:
                messages.append({"role": "assistant", "content": view.answer_text[:4096]})
        image_parts.append(_image_part(jpeg_bytes, media_type, detail=image_detail))
        messages.append({"role": "user", "content": image_parts})
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "stream": stream,
        "messages": messages,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key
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


def extract_stream_delta_text(chunk: dict[str, Any]) -> str:
    """Extract incremental token text from an OpenAI-compatible SSE chunk."""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    container = choice.get("delta")
    if not isinstance(container, dict):
        container = choice.get("message")
    if not isinstance(container, dict):
        return ""
    content = container.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
            and part.get("type") in ("text", "output_text", None)
            and isinstance(part.get("text"), str)
        )
    return ""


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

    @property
    def prompt_version(self) -> str:
        return hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()[:12]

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
            elif importlib.util.find_spec("h2") is not None:
                client_kwargs["http2"] = True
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

    def evaluate_text_only_route(
        self,
        text: str,
        *,
        has_visual_figure: bool,
        ocr_score: float,
        figure_detail: str = "",
    ) -> tuple[bool, str | None]:
        """Return ``(use_text_only, vision_reason)`` for config and visual-safety rules."""
        if not self._config.text_only_fast_path:
            return False, "fast_path_disabled"
        return evaluate_text_only_safety(
            text,
            has_visual_figure=has_visual_figure,
            ocr_score=ocr_score,
            min_ocr_score=self._config.text_only_min_ocr_score,
            figure_detail=figure_detail,
        )

    def text_only_allowed(
        self,
        text: str,
        *,
        has_visual_figure: bool,
        ocr_mean_score: float,
        figure_detail: str = "",
    ) -> bool:
        """Return True when config and strict visual-safety rules permit text-only mode."""
        allowed, _ = self.evaluate_text_only_route(
            text,
            has_visual_figure=has_visual_figure,
            ocr_score=ocr_mean_score,
            figure_detail=figure_detail,
        )
        return allowed

    def select_model(
        self,
        *,
        mode: str = "vision",
        model_override: str | None = None,
    ) -> str:
        """Select primary model for the given submission mode and optional override."""
        override = (model_override or "").strip()
        if override:
            return override
        if mode == "text_only":
            fast = (self._config.fast_model or "").strip()
            if fast:
                return fast
        return self._config.model

    async def answer_question(
        self,
        jpeg_bytes: bytes = b"",
        *,
        image_media_type: str | None = None,
        image_detail: str | None = None,
        model: str | None = None,
        prior_views: tuple[ChatView, ...] = (),
        text_only_content: str | None = None,
        superseded: asyncio.Event | None = None,
        on_delta: Callable[[str], None] | None = None,
        request_id: str | None = None,
    ) -> LLMResponse:
        """Submit question payload (vision or text-only) with retries, streaming, and fallback."""
        mode = "text_only" if (text_only_content is not None and not prior_views) else "vision"
        active_model = self.select_model(mode=mode, model_override=model)
        fallback_model = (self._config.fallback_model or "").strip() or None
        used_fallback_model = False

        def _build_body(target_model: str) -> bytes:
            payload = build_chat_payload(
                jpeg_bytes=jpeg_bytes,
                model=target_model,
                system_prompt=self._system_prompt,
                temperature=self._config.temperature,
                stream=self._config.stream,
                max_tokens=self._config.max_tokens,
                image_media_type=image_media_type,
                image_detail=(
                    image_detail if image_detail is not None else self._config.image_detail
                ),
                prompt_cache_key=self._config.prompt_cache_key,
                prior_views=prior_views,
                text_only_content=text_only_content if mode == "text_only" else None,
            )
            return json.dumps(payload).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if request_id is not None:
            headers["X-Request-ID"] = request_id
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
        retry_attempt = 0

        def check_current() -> None:
            if superseded is not None and superseded.is_set():
                raise LLMRequestSuperseded(attempted=attempts > 0)

        def _on_upload_done(ts: float) -> None:
            nonlocal first_upload_mono
            if first_upload_mono is None:
                first_upload_mono = ts

        while True:
            check_current()
            while (cooldown := self._rate_limited_until - time.monotonic()) > 0:
                await _wait_for_retry(cooldown, superseded)
                check_current()

            can_fallback = bool(
                fallback_model
                and not used_fallback_model
                and fallback_model != active_model
            )
            fallback_timeout = self._config.fallback_timeout_seconds
            enforce_timeout = (
                min(self._config.timeout, fallback_timeout)
                if (can_fallback and fallback_timeout is not None)
                else self._config.timeout
            )
            body_bytes = _build_body(active_model)
            received_delta = False
            response_id: str | None = None
            proxy_call_id: str | None = None

            try:
                req = client.build_request(
                    "POST",
                    self._config.endpoint,
                    content=body_bytes,
                    headers=headers,
                    timeout=httpx.Timeout(enforce_timeout),
                )
                if isinstance(req.stream, httpx.AsyncByteStream):
                    req.stream = _UploadTimingStream(req.stream, _on_upload_done)

                if self._metrics is not None:
                    self._metrics.inc("llm_http_attempts")
                    if attempts:
                        self._metrics.inc("llm_retries")
                attempts += 1

                usage_info: dict[str, int | None] = {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                }

                def _record_usage(raw_usage: Any) -> None:
                    if isinstance(raw_usage, dict):
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            val = raw_usage.get(key)
                            if isinstance(val, int):
                                usage_info[key] = val

                async def _execute_once() -> str:
                    nonlocal first_upload_mono, received_delta, response_id, proxy_call_id
                    response = await client.send(req, stream=self._config.stream)
                    proxy_call_id = response.headers.get("x-litellm-call-id")
                    is_event_stream = self._config.stream and (
                        "text/event-stream" in response.headers.get("content-type", "").lower()
                    )
                    try:
                        if first_upload_mono is None:
                            first_upload_mono = time.perf_counter()

                        if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                            if self._config.stream:
                                await response.aread()
                            if can_fallback:
                                raise httpx.HTTPStatusError(
                                    "Primary HTTP 429",
                                    request=response.request,
                                    response=response,
                                )
                            self._pause_for_rate_limit(response)
                        if response.status_code in _RETRYABLE_STATUS_CODES:
                            if self._config.stream:
                                await response.aread()
                            raise httpx.HTTPStatusError(
                                f"Retryable HTTP {response.status_code}",
                                request=response.request,
                                response=response,
                            )
                        if response.status_code >= 400:
                            if self._config.stream:
                                await response.aread()
                            raise LLMClientError(
                                f"LLM endpoint returned HTTP {response.status_code}"
                            )

                        if is_event_stream:
                            delta_parts: list[str] = []
                            finish_reason = None
                            async for raw_line in response.aiter_lines():
                                line = raw_line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                except ValueError as exc:
                                    raise LLMClientError(f"Malformed SSE JSON chunk: {exc}") from exc
                                if not isinstance(chunk, dict) or chunk.get("error"):
                                    raise LLMClientError("LLM stream returned an error")
                                _record_usage(chunk.get("usage"))
                                response_id = chunk.get("id") or response_id
                                choices = chunk.get("choices") or []
                                if choices and isinstance(choices[0], dict):
                                    finish_reason = choices[0].get("finish_reason") or finish_reason
                                delta = extract_stream_delta_text(chunk)
                                if delta:
                                    received_delta = True
                                    delta_parts.append(delta)
                                    if on_delta is not None:
                                        on_delta(delta)
                            if finish_reason is None:
                                raise LLMClientError("LLM stream ended before completion")
                            if finish_reason != "stop":
                                raise LLMClientError("LLM stream ended without a complete answer")
                            parsed_text = "".join(delta_parts).strip()
                            if not parsed_text:
                                raise LLMClientError("LLM stream content is empty")
                            return parsed_text
                        if self._config.stream:
                            await response.aread()
                        data = response.json()
                        response_id = data.get("id")
                        _record_usage(data.get("usage"))
                        answer = extract_response_text(data)
                        if data["choices"][0].get("finish_reason") not in (None, "stop"):
                            raise LLMClientError("LLM returned an incomplete answer")
                        return answer
                    finally:
                        if self._config.stream:
                            await response.aclose()

                if can_fallback and fallback_timeout is not None:
                    text = await asyncio.wait_for(_execute_once(), timeout=enforce_timeout)
                else:
                    text = await _execute_once()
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
                    model=active_model,
                    first_upload_completed_mono=first_upload_mono,
                    response_completed_mono=completed_mono,
                    prompt_tokens=usage_info["prompt_tokens"],
                    completion_tokens=usage_info["completion_tokens"],
                    total_tokens=usage_info["total_tokens"],
                )
            except LLMRequestSuperseded:
                raise
            except LLMClientError:
                if self._metrics is not None:
                    self._metrics.inc("llm_requests_failed")
                raise
            except (httpx.TransportError, httpx.TimeoutException, TimeoutError, httpx.HTTPStatusError) as exc:
                last_error = exc
                check_current()
                if received_delta:
                    break
                is_429 = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code == httpx.codes.TOO_MANY_REQUESTS
                )
                is_timeout = isinstance(exc, (httpx.TimeoutException, TimeoutError))
                if can_fallback and (is_429 or is_timeout):
                    assert fallback_model is not None
                    logger.warning(
                        "Primary model %s failed (%s); falling back once to %s",
                        active_model,
                        "HTTP 429" if is_429 else "timeout",
                        fallback_model,
                    )
                    used_fallback_model = True
                    active_model = fallback_model
                    continue
                if retry_attempt >= self._config.max_retries:
                    break
                if not is_429:
                    backoff = self._config.retry_backoff_base * (2**retry_attempt)
                    logger.warning(
                        "LLM request attempt %d failed (%s); retrying in %.1fs",
                        retry_attempt + 1,
                        type(exc).__name__,
                        backoff,
                    )
                    await _wait_for_retry(backoff, superseded)
                retry_attempt += 1
            except Exception as exc:
                last_error = exc
                break
            finally:
                if request_id is not None:
                    logger.info(
                        "llm_request_id=%s attempt=%d response_id=%s litellm_call_id=%s",
                        request_id, attempts, response_id or "none", proxy_call_id or "none",
                    )

        if self._metrics is not None:
            self._metrics.inc("llm_requests_failed")
        detail = (
            f"HTTP {last_error.response.status_code}" if isinstance(last_error, httpx.HTTPStatusError)
            else type(last_error).__name__
        )
        raise LLMClientError(f"LLM request failed after {attempts} attempts ({detail})")
