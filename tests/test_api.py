"""Tests for FastAPI endpoints, bearer authentication, and worker integration."""

from __future__ import annotations

import httpx
import pytest

from app.main import create_app
from tests.conftest import make_test_config


@pytest.mark.asyncio
async def test_api_auth_and_endpoints() -> None:
    cfg = make_test_config(server_token="api-secret-token")
    app = create_app(cfg, start_background=False)
    repo = app.state.container.repository
    metrics = app.state.container.metrics

    rec = repo.create_pending(
        frame_id=1,
        ocr_text="What is 2 + 2?",
        confidence=0.9,
        model=cfg.llm.model,
    )
    repo.mark_completed(rec.id, answer_text="4", latency_ms=123.4)
    metrics.inc("questions_detected")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # Public health check
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        # Private endpoints reject missing/invalid bearer token
        for path in ("/", "/status", "/latest", "/latest/text", "/history", f"/questions/{rec.id}", "/metrics"):
            unauth = await client.get(path)
            assert unauth.status_code == 401
            wrong = await client.get(path, headers={"Authorization": "Bearer wrong"})
            assert wrong.status_code == 401

        auth_headers = {"Authorization": "Bearer api-secret-token"}

        root_text = await client.get("/", headers=auth_headers)
        assert root_text.status_code == 200
        assert root_text.headers["content-type"].startswith("text/plain")
        assert root_text.text == "4"

        latest_text = await client.get("/latest/text", headers=auth_headers)
        assert latest_text.status_code == 200
        assert latest_text.headers["content-type"].startswith("text/plain")
        assert latest_text.text == "4"

        latest_json = await client.get("/latest", headers=auth_headers)
        assert latest_json.status_code == 200
        assert latest_json.json()["id"] == rec.id
        assert latest_json.json()["answer_text"] == "4"

        history = await client.get("/history", headers=auth_headers)
        assert history.status_code == 200
        assert history.json()["total"] == 1

        by_id = await client.get(f"/questions/{rec.id}", headers=auth_headers)
        assert by_id.status_code == 200
        assert by_id.json()["id"] == rec.id

        missing = await client.get("/questions/q-999999", headers=auth_headers)
        assert missing.status_code == 404

        status_resp = await client.get("/status", headers=auth_headers)
        assert status_resp.status_code == 200
        assert status_resp.json()["model"] == cfg.llm.model

        metrics_resp = await client.get("/metrics", headers=auth_headers)
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["questions_detected"] == 1


@pytest.mark.asyncio
async def test_api_rejects_when_server_token_unconfigured() -> None:
    cfg = make_test_config(server_token="")
    app = create_app(cfg, start_background=False)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.get("/latest", headers={"Authorization": "Bearer anything"})
        assert resp.status_code == 503


async def test_latest_endpoints_serve_most_recent_nonempty_completed_output() -> None:
    cfg = make_test_config()
    app = create_app(cfg, start_background=False)
    repo = app.state.container.repository
    headers = {"Authorization": f"Bearer {cfg.server.bearer_token.get_secret_value()}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        assert (await client.get("/", headers=headers)).status_code == 404
        assert (await client.get("/latest", headers=headers)).status_code == 404

        first = repo.create_pending(frame_id=1, ocr_text="Question 6?", confidence=0.9, model=cfg.llm.model)
        repo.update_partial_answer(first.id, answer_text="1. Inspect")
        pending = await client.get("/latest", headers=headers)
        assert pending.status_code == 202
        assert pending.json()["id"] == first.id
        assert pending.json()["answer_text"] is None
        for path in ("/", "/latest/text"):
            text = await client.get(path, headers=headers)
            assert text.status_code == 204 and text.content == b""
            assert text.headers["Cache-Control"] == "no-store"

        repo.mark_completed(first.id, answer_text="6. Carbon dioxide", latency_ms=1000)
        current = repo.create_pending(frame_id=2, ocr_text="Question 7?", confidence=0.9, model=cfg.llm.model)

        # Pending or failed newer records must not hide the latest non-empty completed output.
        for path in ("/", "/latest/text"):
            text = await client.get(path, headers=headers)
            assert text.status_code == 200
            assert text.text == "6. Carbon dioxide"
            assert text.headers["Cache-Control"] == "no-store"
        latest = await client.get("/latest", headers=headers)
        assert latest.status_code == 200
        assert latest.json()["id"] == first.id
        assert latest.json()["answer_text"] == "6. Carbon dioxide"

        repo.mark_failed(current.id, error="HTTP 429")
        empty = repo.create_pending(frame_id=3, ocr_text="Question 7?", confidence=0.9, model=cfg.llm.model)
        repo.mark_completed(empty.id, answer_text="   \n", latency_ms=200)
        assert (await client.get("/", headers=headers)).text == "6. Carbon dioxide"
        assert (await client.get("/latest", headers=headers)).json()["id"] == first.id

        newest = repo.create_pending(frame_id=4, ocr_text="Question 7?", confidence=0.9, model=cfg.llm.model)
        repo.mark_completed(newest.id, answer_text="7. Oxygen", latency_ms=500)
        assert (await client.get("/", headers=headers)).text == "7. Oxygen"
        assert (await client.get("/latest/text", headers=headers)).text == "7. Oxygen"
        assert (await client.get("/latest", headers=headers)).json()["id"] == newest.id

        finished = repo.create_pending(frame_id=5, ocr_text="Grow /data", confidence=0.9, model=cfg.llm.model)
        repo.mark_completed(finished.id, answer_text=None, latency_ms=500)
        for path in ("/", "/latest/text"):
            cleared = await client.get(path, headers=headers)
            assert cleared.status_code == 204 and cleared.content == b""
        latest = await client.get("/latest", headers=headers)
        assert latest.json()["id"] == finished.id
        assert latest.json()["status"] == "completed" and latest.json()["answer_text"] is None
        assert (await client.get("/ui/latest", headers=headers)).json()["answer_text"] == ""


@pytest.mark.asyncio
async def test_processing_worker_end_to_end() -> None:
    from app.detection.state import QuestionDetector
    from app.llm.client import MultimodalLLMClient
    from app.metrics import MetricsRegistry
    from app.processing.worker import ProcessingWorker
    from app.source.buffer import BoundedFrameBuffer
    from app.storage.repository import InMemoryQuestionRepository
    from tests.conftest import FakeOcrEngine, make_question_jpeg

    def llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "42"}}]})

    cfg = make_test_config(stability_frames=2)
    metrics = MetricsRegistry()
    buffer = BoundedFrameBuffer(max_size=4)
    detector = QuestionDetector(
        cfg.detection,
        ocr_engine=FakeOcrEngine(default_text="What is 6 * 7?"),
    )
    llm_client = MultimodalLLMClient(
        cfg.llm,
        "Answer only.",
        metrics=metrics,
        transport=httpx.MockTransport(llm_handler),
    )
    repo = InMemoryQuestionRepository(max_history=10)
    worker = ProcessingWorker(
        buffer=buffer,
        detector=detector,
        llm_client=llm_client,
        repository=repo,
        metrics=metrics,
        model_name=cfg.llm.model,
    )

    jpeg = make_question_jpeg(["What is 6 * 7?"])
    await worker.process_one(1, jpeg)
    assert repo.count() == 0  # awaiting stability

    await worker.process_one(2, jpeg)
    latest = repo.get_latest_completed()
    assert latest is not None
    assert latest.answer_text == "42"
    assert metrics.questions_detected == 1
    assert metrics.llm_requests_succeeded == 1


@pytest.mark.asyncio
async def test_sse_events_endpoint_streams_deltas_and_cached_replay() -> None:
    import asyncio
    import json

    cfg = make_test_config(server_token="sse-secret")
    app = create_app(cfg, start_background=False)
    repo = app.state.container.repository

    # ASGITransport awaits app completion before returning response headers, so drive
    # the live StreamingResponse via ASGI scope/receive/send directly.
    receive_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    status_code: int | None = None
    data_lines: list[str] = []
    connected = asyncio.Event()
    five_received = asyncio.Event()

    async def receive() -> dict[str, object]:
        return await receive_queue.get()

    async def send(message: dict[str, object]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])  # type: ignore[arg-type]
        elif message["type"] == "http.response.body":
            chunk = bytes(message.get("body", b"")).decode("utf-8")  # type: ignore[arg-type]
            for line in chunk.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line)
                    connected.set()
            if len(data_lines) >= 5:
                five_received.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "path": "/events",
        "raw_path": b"/events",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sse-secret")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
        "scheme": "http",
    }

    asgi_task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(connected.wait(), timeout=2.0)

    rec = repo.create_pending(frame_id=1, ocr_text="Q1?", confidence=0.9, model=cfg.llm.model)
    repo.update_partial_answer(rec.id, answer_text="B.", delta="B.")
    repo.mark_completed(rec.id, answer_text="B. Paris", latency_ms=100.0)
    repo.replay_completed(rec.id, frame_id=2)

    await asyncio.wait_for(five_received.wait(), timeout=2.0)
    await receive_queue.put({"type": "http.disconnect"})
    await asyncio.wait_for(asgi_task, timeout=2.0)

    assert status_code == 200
    events = [json.loads(line[5:].strip())["event"] for line in data_lines]
    assert events == ["connected", "question_pending", "answer_delta", "answer_completed", "cached_replay"]


@pytest.mark.asyncio
async def test_manual_capture_endpoints_and_near_misses_debug_api() -> None:
    import json

    from app.detection.state import QuestionDetector
    from app.detection.visual import decode_jpeg
    from app.llm.client import MultimodalLLMClient
    from app.processing.worker import ProcessingWorker
    from tests.conftest import FakeOcrEngine, make_question_jpeg

    cfg = make_test_config(server_token="manual-secret", stability_frames=1, settle_seconds=0.0)
    app = create_app(cfg, start_background=False)
    ctx = app.state.container

    recorded_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(body)
        idx = len(recorded_requests)
        return httpx.Response(200, json={"choices": [{"message": {"content": f"ans-{idx}"}}]})

    img_a = make_question_jpeg(["Not recognized screen"], width=1024, height=768, bg_color=(255, 255, 255))
    img_b = make_question_jpeg(
        ["Option overview", "A. Option one", "B. Option two", "C. Option three"],
        width=1024,
        height=768,
        bg_color=(220, 225, 230),
    )
    dec_a = decode_jpeg(img_a)
    dec_b = decode_jpeg(img_b)
    assert dec_a is not None and dec_b is not None

    ocr = FakeOcrEngine(
        mapping={
            int(dec_a.mean()): "Not recognized screen",
            int(dec_b.mean()): "Option overview\nA. Option one\nB. Option two\nC. Option three",
        }
    )
    detector = QuestionDetector(cfg.detection, ocr_engine=ocr)
    llm_client = MultimodalLLMClient(
        cfg.llm,
        "Answer only.",
        metrics=ctx.metrics,
        transport=httpx.MockTransport(handler),
    )
    worker = ProcessingWorker(
        buffer=ctx.buffer,
        detector=detector,
        llm_client=llm_client,
        repository=ctx.repository,
        metrics=ctx.metrics,
        model_name=cfg.llm.model,
    )
    ctx.detector = detector
    ctx.llm_client = llm_client
    ctx.worker = worker

    headers = {"Authorization": "Bearer manual-secret"}
    async with llm_client:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Auth required
            assert (await client.post("/api/capture/force")).status_code == 401
            assert (await client.get("/api/debug/near-misses")).status_code == 401

            # 2. 409 when no captured frame yet
            assert (await client.post("/api/capture/force", headers=headers)).status_code == 409
            assert (await client.post("/api/capture/retry-full", headers=headers)).status_code == 409
            assert (await client.post("/api/capture/attach-view", headers=headers)).status_code == 409

            # 3. Push frame and trigger /api/capture/force
            ctx.buffer.push_nowait(img_a)
            force_resp = await client.post("/api/capture/force", headers=headers)
            assert force_resp.status_code == 200
            force_data = force_resp.json()
            assert force_data["answer_text"] == "ans-1"
            conv_id = force_data["conversation_id"]

            # 4. Push second frame and trigger /api/capture/attach-view
            ctx.buffer.push_nowait(img_b)
            attach_resp = await client.post("/api/capture/attach-view", headers=headers)
            assert attach_resp.status_code == 200
            attach_data = attach_resp.json()
            assert attach_data["conversation_id"] == conv_id
            assert attach_data["answer_text"] == "ans-2"
            assert len(recorded_requests[1]["messages"]) == 4  # prior view + answer + new view

            # 5. Trigger /api/capture/retry-full with model override and verify detail=high
            retry_resp = await client.post(
                "/api/capture/retry-full",
                headers=headers,
                json={"model": "gpt-4o-override"},
            )
            assert retry_resp.status_code == 200
            retry_data = retry_resp.json()
            assert retry_data["model"] == "gpt-4o-override"
            assert retry_data["answer_text"] == "ans-3"
            assert recorded_requests[2]["model"] == "gpt-4o-override"
            assert recorded_requests[2]["messages"][-1]["content"][-1]["image_url"]["detail"] == "high"

            # 6. Trigger a gray-zone near-miss and inspect GET /api/debug/near-misses
            miss_res = detector.evaluate_frame(img_b)
            assert miss_res.reason == "not_a_question"
            nm_resp = await client.get("/api/debug/near-misses", headers=headers)
            assert nm_resp.status_code == 200
            nm_body = nm_resp.json()
            assert nm_body["total"] == 1
            assert nm_body["items"][0]["reason"] == "not_a_question"
            assert 0.25 <= nm_body["items"][0]["confidence"] < 0.6
