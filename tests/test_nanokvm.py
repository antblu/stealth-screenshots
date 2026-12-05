"""Regression coverage for authenticated NanoKVM capture through LLM submission."""

from __future__ import annotations

import asyncio
import base64
import json
from urllib.parse import unquote

import httpx
import pytest

from app.config import load_config
from app.detection.state import QuestionDetector
from app.detection.visual import decode_jpeg
from app.llm.client import MultimodalLLMClient
from app.metrics import MetricsRegistry
from app.processing.worker import ProcessingWorker
from app.source.buffer import BoundedFrameBuffer
from app.source.mjpeg import MjpegClient
from app.storage.repository import InMemoryQuestionRepository
from tests.conftest import make_question_jpeg


class StaticOnIdleStream(httpx.AsyncByteStream):
    def __init__(self, frames: asyncio.Queue[bytes]) -> None:
        self.frames = frames

    async def __aiter__(self):
        while True:
            jpeg = await self.frames.get()
            part = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
            yield part.encode() + jpeg + b"\r\n"


@pytest.mark.parametrize("login_mode", ["plain", "encrypted"])
async def test_nanokvm_sends_only_stable_new_questions(monkeypatch, tmp_path, login_mode) -> None:
    password = tmp_path / "nano-password"
    password.write_text("viewer-password\n")
    api_key = tmp_path / "llm-key"
    api_key.write_text("llm-secret\n")
    for key, value in {
        "NANOKVM_URL": "http://nanokvm.example.test/device/",
        "NANOKVM_USERNAME": "viewer",
        "NANOKVM_PASSWORD_FILE": str(password),
        "NANOKVM_LOGIN_MODE": login_mode,
        "CAPTURE_INTERVAL": "20ms",
        "LLM_ENDPOINT_URL": "https://llm.example.test/v1/chat/completions",
        "LLM_API_KEY_FILE": str(api_key),
        "LLM_SYSTEM_PROMPT": "Answer briefly.",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("NANOKVM_PASSWORD", "LLM_API_KEY", "LLM_ENDPOINT", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    config = load_config(load_dotenv=False)
    assert config.llm.model == "default"
    assert config.llm.resolve_system_prompt() == "Answer briefly."
    assert config.detection.crop is None
    config.detection.stability_frames = 2
    config.detection.settle_seconds = 0.0
    config.detection.upload_crop = None
    config.detection.visual_change_phash_threshold = 64
    config.llm.text_only_fast_path = False

    q1_text = ["Question 1: What is the capital of France?", "A) Berlin", "B) Paris"]
    blank = make_question_jpeg(["Welcome to Chapter 3."])
    q1 = make_question_jpeg(q1_text)
    duplicate = make_question_jpeg(q1_text, bg_color=(222, 230, 240))
    q2 = make_question_jpeg(["Question 2: Solve for x: 2x + 5 = 15"])
    pending_frames: asyncio.Queue[bytes] = asyncio.Queue()
    login_count = 0
    stream_count = 0

    async def nano_handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_count, stream_count
        if request.url.path == "/device/api/auth/login":
            credentials = json.loads(request.content)
            assert credentials["username"] == "viewer"
            if login_mode == "plain":
                assert credentials["password"] == "viewer-password"
            else:
                assert base64.b64decode(unquote(credentials["password"])).startswith(b"Salted__")
            login_count += 1
            token = f"session-{login_count}"
            if login_mode == "plain":
                return httpx.Response(200, json={"code": 0, "data": {"token": token}})
            return httpx.Response(
                200, json={"code": 0},
                headers={"Set-Cookie": f"nano-kvm-token={token}; Path=/device; HttpOnly"},
            )
        assert request.url.path == "/device/api/stream/mjpeg"
        if request.headers.get("Cookie") == "nano-kvm-token=session-1":
            return httpx.Response(401)
        assert request.headers.get("Cookie") == "nano-kvm-token=session-2"
        stream_count += 1
        return httpx.Response(
            200, headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"},
            stream=StaticOnIdleStream(pending_frames),
        )

    uploads = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer llm-secret"
        payload = json.loads(request.content)
        image_url = payload["messages"][1]["content"][0]["image_url"]["url"]
        jpeg = decode_jpeg(base64.b64decode(image_url.split(",", 1)[1]))
        assert jpeg is not None
        assert jpeg.shape[:2] == (400, 800)
        uploads.append(payload)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})

    buffer = BoundedFrameBuffer(max_size=config.source.max_queue_size)
    metrics = MetricsRegistry()
    source = MjpegClient(config.source, buffer, metrics, transport=httpx.MockTransport(nano_handler))
    llm = MultimodalLLMClient(
        config.llm, config.llm.resolve_system_prompt(), metrics, transport=httpx.MockTransport(llm_handler),
    )
    worker = ProcessingWorker(
        buffer=buffer, detector=QuestionDetector(config.detection), llm_client=llm,
        repository=InMemoryQuestionRepository(), metrics=metrics, model_name=config.llm.model,
    )
    source_task = asyncio.create_task(source.run())

    async def wait_for_sample(jpeg: bytes):
        async with asyncio.timeout(3):
            while True:
                frame = await buffer.get()
                if frame.jpeg_bytes == jpeg:
                    return frame

    try:
        for jpeg, expected_count in ((blank, 0), (q1, 1), (duplicate, 1), (q2, 2)):
            previous_count = len(uploads)
            pending_frames.put_nowait(jpeg)
            for sample in range(3):
                frame = await wait_for_sample(jpeg)
                await worker.process_one(frame.frame_id, frame.jpeg_bytes)
                if sample == 0:
                    assert len(uploads) == previous_count
            assert len(uploads) == expected_count
    finally:
        source.stop()
        await source_task
        await llm.aclose()

    assert login_count == 2
    assert stream_count == 1
    assert metrics.frames_received == 4
    assert metrics.duplicates_skipped == 1
    assert metrics.llm_requests_succeeded == 2
