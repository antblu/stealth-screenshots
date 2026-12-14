"""Tests for multimodal LLM request formatting, response extraction, and retries."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from app.config import LLMConfig
from app.llm.client import (
    ChatView,
    LLMClientError,
    MultimodalLLMClient,
    build_chat_payload,
    extract_response_text,
)
from app.metrics import MetricsRegistry
from tests.conftest import make_question_jpeg


def test_multi_view_payload_keeps_only_recent_views_in_their_original_modality() -> None:
    payload = build_chat_payload(
        jpeg_bytes=b"current image",
        model="test-model",
        system_prompt="Answer.",
        prior_views=(
            ChatView(b"expired image", "image/jpeg", "expired answer"),
            ChatView(b"unsent image", "image/jpeg", "first answer", text_content="OCR prompt"),
            ChatView(b"recent image", "image/jpeg", None),
        ),
    )
    _, text_turn, answer_turn, image_turn = payload["messages"]
    assert text_turn == {"role": "user", "content": "OCR prompt"}
    assert answer_turn == {"role": "assistant", "content": "first answer"}
    assert [
        base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        for part in image_turn["content"]
    ] == [b"recent image", b"current image"]


def test_build_chat_payload_exact_structure() -> None:
    jpeg_bytes = make_question_jpeg(["What is 2 + 2?"])
    payload = build_chat_payload(
        jpeg_bytes=jpeg_bytes,
        model="gemma-4-E4B-it-GGUF:UD-Q4_K_XL",
        system_prompt="Return only the final answer.",
        temperature=0.0,
        stream=False,
        max_tokens=64,
    )

    assert payload["model"] == "gemma-4-E4B-it-GGUF:UD-Q4_K_XL"
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert payload["max_tokens"] == 64
    assert payload["messages"][0] == {
        "role": "system",
        "content": "Return only the final answer.",
    }
    user_content = payload["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    expected_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    assert user_content[0]["image_url"]["url"] == f"data:image/jpeg;base64,{expected_b64}"


def test_extract_response_text() -> None:
    assert extract_response_text({"choices": [{"message": {"content": " 42 \n"}}]}) == "42"
    assert (
        extract_response_text(
            {"choices": [{"message": {"content": [{"type": "output_text", "text": "Part 1\n"}, {"type": "text", "text": "Part 2"}]}}]}
        )
        == "Part 1\nPart 2"
    )
    with pytest.raises(LLMClientError):
        extract_response_text({"choices": []})
    with pytest.raises(LLMClientError):
        extract_response_text({"choices": [{"message": {"content": "   \n"}}]})


@pytest.mark.asyncio
async def test_llm_client_posts_directly_and_retries_transient_errors() -> None:
    jpeg_bytes = make_question_jpeg(["What is 3 * 7?"])
    seen_urls: list[str] = []
    seen_headers: list[httpx.Headers] = []
    seen_bodies: list[dict] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_urls.append(str(request.url))
        seen_headers.append(request.headers)
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        if calls == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "21"}}]},
        )

    cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        api_key="super-secret-llm-key",
        model="gemma-4-E4B-it-GGUF:UD-Q4_K_XL",
        system_prompt="Answer only.",
        temperature=0.0,
        stream=False,
        max_retries=2,
        retry_backoff_base=0.01,
        rate_limit_backoff_base=0.02,
    )
    metrics = MetricsRegistry()
    client = MultimodalLLMClient(
        cfg,
        "Answer only.",
        metrics=metrics,
        transport=httpx.MockTransport(handler),
    )

    resp = await client.answer_question(jpeg_bytes)
    assert resp.text == "21"
    assert calls == 2
    assert seen_urls[0] == "https://llm.example.com/v1/chat/completions"
    assert seen_headers[0]["Authorization"] == "Bearer super-secret-llm-key"
    assert seen_headers[0]["Content-Type"] == "application/json"
    assert seen_bodies[0]["model"] == "gemma-4-E4B-it-GGUF:UD-Q4_K_XL"
    assert metrics.llm_requests_succeeded == 1
    assert metrics.llm_retries == 1
    assert metrics.llm_http_attempts == 2
    assert metrics.llm_rate_limited == 1


@pytest.mark.asyncio
async def test_llm_client_does_not_leak_api_key_on_auth_error() -> None:
    secret = "sk-do-not-leak-me"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        api_key=secret,
        model="gemma-4-E4B-it-GGUF:UD-Q4_K_XL",
        system_prompt="Answer only.",
        max_retries=1,
        retry_backoff_base=0.01,
    )
    client = MultimodalLLMClient(
        cfg, "Answer only.", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LLMClientError) as exc_info:
        await client.answer_question(make_question_jpeg(["Test?"]))
    assert secret not in str(exc_info.value)


def test_build_chat_payload_optional_detail_and_cache_key() -> None:
    from app.llm.client import build_chat_payload

    plain = build_chat_payload(
        jpeg_bytes=b"\xff\xd8\xff",
        model="vision",
        system_prompt="Answer.",
    )
    assert "prompt_cache_key" not in plain
    assert "detail" not in plain["messages"][1]["content"][0]["image_url"]

    configured = build_chat_payload(
        jpeg_bytes=b"\xff\xd8\xff",
        model="vision",
        system_prompt="Answer.",
        image_detail="high",
        prompt_cache_key="exam-v1",
    )
    assert configured["prompt_cache_key"] == "exam-v1"
    assert configured["messages"][1]["content"][0]["image_url"]["detail"] == "high"


@pytest.mark.asyncio
async def test_llm_client_streams_sse_deltas_and_falls_back_to_json() -> None:
    class _ChunkStream(httpx.AsyncByteStream):
        def __init__(self, chunks: tuple[bytes, ...]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for chunk in self._chunks:
                yield chunk

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        if calls == 1:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_ChunkStream(
                    (
                        b'data: {"choices":[{"delta":{"content":"B. "}}]}\n\n',
                        b'data: {"choices":[{"delta":{"content":"42"}}]}\n\n',
                        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
                        b"data: [DONE]\n\n",
                    )
                ),
            )
        # Non-streaming JSON response when stream=True must fall back gracefully
        return httpx.Response(200, json={"choices": [{"message": {"content": "Fallback JSON"}}]})

    cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="vision",
        stream=True,
    )
    deltas: list[str] = []
    async with MultimodalLLMClient(
        cfg, "Answer.", transport=httpx.MockTransport(handler)
    ) as client:
        resp1 = await client.answer_question(
            make_question_jpeg(["What is 6 * 7?"]),
            on_delta=deltas.append,
        )
        assert deltas == ["B. ", "42"]
        assert resp1.text == "B. 42"

        resp2 = await client.answer_question(make_question_jpeg(["Fallback?"]))
        assert resp2.text == "Fallback JSON"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "done", "error"),
    [
        ("stop", False, None),
        ("finish_reason_unspecified", True, "without a complete answer"),
        ("length", True, "without a complete answer"),
        (None, True, "before completion"),
        (None, False, "before completion"),
    ],
)
async def test_sse_finish_reason_controls_whether_answer_is_complete(
    finish_reason: str | None, done: bool, error: str | None,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        event = {
            "choices": [{"delta": {"content": "1. Inspect"}, "finish_reason": finish_reason}],
        }
        stream = f"data: {json.dumps(event)}\n\n"
        if done:
            stream += "data: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

    cfg = LLMConfig(endpoint="https://llm.example.com/v1/chat/completions", model="vision", stream=True)
    async with MultimodalLLMClient(cfg, "Answer.", transport=httpx.MockTransport(handler)) as client:
        if error is None:
            assert (await client.answer_question(text_only_content="What do you see?")).text == "1. Inspect"
        else:
            with pytest.raises(LLMClientError, match=error):
                await client.answer_question(text_only_content="What do you see?")


@pytest.mark.asyncio
async def test_tiered_routing_fast_model_for_text_only_and_fallback_on_429_and_timeout() -> None:
    import asyncio

    seen: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        call_idx = len(seen)
        if call_idx == 1:
            # text_only uses fast_model and omits image_url
            return httpx.Response(200, json={"choices": [{"message": {"content": "fast-ok"}}]})
        if call_idx == 2:
            # Simulate HTTP 429 on primary model -> fallback once to fallback_model
            return httpx.Response(429, headers={"Retry-After": "0"})
        if call_idx == 3:
            return httpx.Response(200, json={"choices": [{"message": {"content": "fallback-429-ok"}}]})
        if call_idx == 4:
            # Simulate slow primary exceeding fallback_timeout_seconds
            await asyncio.sleep(0.25)
            return httpx.Response(200, json={"choices": [{"message": {"content": "too-late"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "fallback-timeout-ok"}}]})

    cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="primary-vision",
        fast_model="fast-text-model",
        fallback_model="reliable-fallback",
        fallback_timeout_seconds=0.05,
        stream=False,
        max_retries=0,
    )
    async with MultimodalLLMClient(
        cfg, "Answer only.", transport=httpx.MockTransport(handler)
    ) as client:
        r_text = await client.answer_question(text_only_content="What is the capital of France?")
        assert r_text.text == "fast-ok"
        assert r_text.model == "fast-text-model"
        assert seen[0]["model"] == "fast-text-model"
        assert seen[0]["messages"][1] == {
            "role": "user",
            "content": "What is the capital of France?",
        }

        jpg = make_question_jpeg(["Question 1: What is 2 + 2?"])
        r_429 = await client.answer_question(jpg)
        assert r_429.text == "fallback-429-ok"
        assert r_429.model == "reliable-fallback"
        assert seen[1]["model"] == "primary-vision"
        assert seen[2]["model"] == "reliable-fallback"

        r_to = await client.answer_question(jpg)
        assert r_to.text == "fallback-timeout-ok"
        assert r_to.model == "reliable-fallback"
        assert seen[3]["model"] == "primary-vision"
        assert seen[4]["model"] == "reliable-fallback"


@pytest.mark.asyncio
async def test_new_capture_does_not_interrupt_an_active_sse_stream() -> None:
    import asyncio
    from app.metrics import MetricsRegistry

    superseded = asyncio.Event()
    metrics = MetricsRegistry()

    class _SlowSseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Part 1 "}}]}\n\n'
            superseded.set()
            yield b'data: {"choices":[{"delta":{"content":"Part 2"},"finish_reason":"stop"}]}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_SlowSseStream(),
        )

    cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="vision",
        stream=True,
        max_retries=0,
    )
    async with MultimodalLLMClient(
        cfg, "Answer only.", metrics=metrics, transport=httpx.MockTransport(handler)
    ) as client:
        response = await client.answer_question(
            make_question_jpeg(["Question 1: Test?"]),
            superseded=superseded,
        )
    assert response.text == "Part 1 Part 2"
    assert metrics.llm_requests_succeeded == 1
    assert metrics.llm_requests_failed == 0
