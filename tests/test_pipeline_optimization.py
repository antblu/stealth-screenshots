"""Tests for decoupled submission queue, HTTPX reuse, upload cropping, and latency metrics."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import httpx
import pytest

from app.config import CropConfig, DetectionConfig, LLMConfig, UploadCropConfig
from app.detection.state import QuestionDetector
from app.detection.visual import decode_jpeg, encode_image
from app.llm.client import ChatView, LLMRequestSuperseded, MultimodalLLMClient, build_chat_payload
from app.main import create_app
from app.metrics import MetricsRegistry
from app.processing.worker import ProcessingWorker
from app.source.buffer import BoundedFrameBuffer
from app.storage.repository import InMemoryQuestionRepository
from tests.conftest import FakeOcrEngine, make_question_jpeg, make_test_config


class _LocalBodyTimingServer:
    """Minimal local HTTP/1.1 server recording exact request-body receipt timestamps."""

    def __init__(self, delay_by_seq: dict[int, float] | None = None, fail_seqs: set[int] | None = None) -> None:
        self.delay_by_seq = delay_by_seq or {}
        self.fail_seqs = fail_seqs or set()
        self.receipts: list[tuple[int, float, dict]] = []
        self._seq = 0
        self._server: asyncio.AbstractServer | None = None
        self.port = 0

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                headers = await reader.readuntil(b"\r\n\r\n")
                content_length = 0
                for line in headers.decode("latin-1").split("\r\n")[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        if k.strip().lower() == "content-length":
                            content_length = int(v.strip())
                body = await reader.readexactly(content_length)
                recv_mono = time.perf_counter()
                self._seq += 1
                seq = self._seq
                parsed = json.loads(body.decode("utf-8"))
                self.receipts.append((seq, recv_mono, parsed))

                if seq in self.fail_seqs:
                    resp_body = json.dumps({"error": "rate_limited"}).encode("utf-8")
                    status_line = b"HTTP/1.1 429 Too Many Requests\r\n"
                else:
                    delay = self.delay_by_seq.get(seq, 0.0)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    resp_body = json.dumps(
                        {"choices": [{"message": {"content": f"answer-{seq}"}}]}
                    ).encode("utf-8")
                    status_line = b"HTTP/1.1 200 OK\r\n"

                writer.write(
                    status_line
                    + b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(resp_body)}\r\n".encode("ascii")
                    + b"Connection: keep-alive\r\n\r\n"
                    + resp_body
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, EOFError):
            pass
        finally:
            writer.close()


@pytest.mark.asyncio
async def test_transport_upload_completion_matches_local_receiver_and_reuses_client() -> None:
    server = _LocalBodyTimingServer(delay_by_seq={1: 0.25, 2: 0.25})
    await server.start()
    try:
        cfg = LLMConfig(
            endpoint=f"http://127.0.0.1:{server.port}/v1/chat/completions",
            api_key="secret",
            model="test-model",
            system_prompt="Answer only.",
            timeout=5.0,
        )
        jpg = make_question_jpeg(["What is 2 + 2?"])
        async with MultimodalLLMClient(cfg, "Answer only.") as client:
            http_client_1 = client._get_client()
            resp1 = await client.answer_question(jpg)
            resp2 = await client.answer_question(jpg)
            http_client_2 = client._get_client()

            assert http_client_1 is http_client_2
            assert resp1.first_upload_completed_mono is not None
            assert resp2.first_upload_completed_mono is not None
            # Upload completes ~250ms BEFORE response completes
            assert (resp1.response_completed_mono - resp1.first_upload_completed_mono) >= 0.20  # type: ignore[operator]
            # Transport upload timestamp matches server full-body receipt within 50ms
            assert abs(server.receipts[0][1] - resp1.first_upload_completed_mono) < 0.05
            assert abs(server.receipts[1][1] - resp2.first_upload_completed_mono) < 0.05
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_decoupled_worker_out_of_order_completion_and_latest_semantics() -> None:
    # Request 1 (Q1) takes 0.35s, Request 2 (Q2) takes 0.05s -> Q2 completes first!
    server = _LocalBodyTimingServer(delay_by_seq={1: 0.35, 2: 0.05})
    await server.start()
    try:
        q1 = make_question_jpeg(["Q1: First question?"], bg_color=(250, 250, 250))
        q2 = make_question_jpeg(["Q2: Second question?"], bg_color=(220, 230, 240))
        img1 = decode_jpeg(q1)
        img2 = decode_jpeg(q2)
        assert img1 is not None and img2 is not None

        ocr = FakeOcrEngine(
            mapping={int(img1.mean()): "Q1: First question?", int(img2.mean()): "Q2: Second question?"}
        )
        cfg = make_test_config(
            llm_endpoint=f"http://127.0.0.1:{server.port}/v1/chat/completions",
            stability_frames=1,
        )
        cfg.detection.crop = None
        cfg.llm.max_concurrent_requests = 2

        metrics = MetricsRegistry()
        buffer = BoundedFrameBuffer(max_size=1)
        detector = QuestionDetector(cfg.detection, ocr_engine=ocr)
        llm_client = MultimodalLLMClient(cfg.llm, "Answer only.", metrics=metrics)
        repo = InMemoryQuestionRepository(max_history=10)
        worker = ProcessingWorker(
            buffer=buffer,
            detector=detector,
            llm_client=llm_client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
            max_concurrent_requests=2,
        )

        task = asyncio.create_task(worker.run())
        buffer.push_nowait(q1)
        await asyncio.sleep(0.05)
        buffer.push_nowait(q2)

        for _ in range(100):
            if metrics.llm_requests_succeeded >= 2:
                break
            await asyncio.sleep(0.02)

        worker.stop()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await llm_client.aclose()

        r1 = repo.get_by_id("q-000001")
        r2 = repo.get_by_id("q-000002")
        assert r1 is not None and r2 is not None
        assert r1.answer_text == "answer-1"
        assert r2.answer_text == "answer-2"
        # /latest must return Q2 (newest detected question with completed answer)
        latest = repo.get_latest_completed()
        assert latest is not None and latest.id == "q-000002"

        # Verify each sent screenshot matches its detected question
        sent_b64_1 = server.receipts[0][2]["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1]
        sent_b64_2 = server.receipts[1][2]["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1]
        assert base64.b64decode(sent_b64_1) == q1
        assert base64.b64decode(sent_b64_2) == q2
    finally:
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ocr_line_separator", [" ", "\n"], ids=["single-line", "wrapped"])
async def test_graphic_selection_prompt_reaches_llm_endpoint(ocr_line_separator: str) -> None:
    lines = [
        "Please indicate which of the solar system's objects pictured here",
        "are moons of the planet Jupiter. Indicate your selections by selecting",
        "them from the graphic shown. You may select up to four objects.",
    ]
    frame = make_question_jpeg(lines, width=1200)
    config = make_test_config()
    ocr = FakeOcrEngine(default_text=ocr_line_separator.join(lines))
    metrics = MetricsRegistry()
    sent_images: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url == config.llm.endpoint
        image_url = json.loads(request.content)["messages"][1]["content"][0]["image_url"]["url"]
        sent_images.append(base64.b64decode(image_url.split(",", 1)[1]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    transport = httpx.MockTransport(handle)
    async with MultimodalLLMClient(config.llm, "Answer only.", metrics=metrics, transport=transport) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(config.detection, ocr_engine=ocr),
            llm_client=client,
            repository=InMemoryQuestionRepository(),
            metrics=metrics,
            model_name=config.llm.model,
        )
        for frame_id in range(1, 4):
            await worker.process_one(frame_id, frame)

    assert sent_images == [frame]
    assert metrics.questions_detected == metrics.llm_requests_succeeded == 1


@pytest.mark.asyncio
async def test_same_question_screen_changes_do_not_add_llm_requests() -> None:
    first_text = "Question 1: What is the capital of France?"
    second_text = "Question 2: Which value represents the speed of light?"
    first = make_question_jpeg([first_text])
    cursor_image = decode_jpeg(first)
    assert cursor_image is not None
    cursor_image[360:368, 750:758] = 0
    with_cursor, _ = encode_image(cursor_image, quality=90)
    repainted = make_question_jpeg([first_text], bg_color=(230, 235, 240))
    second = make_question_jpeg([second_text])
    repainted_image = decode_jpeg(repainted)
    second_image = decode_jpeg(second)
    assert repainted_image is not None and second_image is not None
    ocr = FakeOcrEngine(
        mapping={
            int(repainted_image.mean()): f"{first_text} 0:05",
            int(second_image.mean()): second_text,
        },
        default_text=first_text,
    )
    config = make_test_config()
    sent_images: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        url = data["messages"][1]["content"][0]["image_url"]["url"]
        sent_images.append(base64.b64decode(url.split(",", 1)[1]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    metrics = MetricsRegistry()
    detector = QuestionDetector(config.detection, ocr_engine=ocr)
    transport = httpx.MockTransport(handle)
    async with MultimodalLLMClient(config.llm, "Answer only.", transport=transport) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(max_size=1),
            detector=detector,
            llm_client=client,
            repository=InMemoryQuestionRepository(max_history=10),
            metrics=metrics,
            model_name=config.llm.model,
        )
        frames = (
            first, first, first, with_cursor, with_cursor,
            repainted, repainted, second, second,
        )
        for frame_id, frame in enumerate(frames, start=1):
            await worker.process_one(frame_id, frame)

    assert sent_images == [first, second]
    assert metrics.duplicates_skipped >= 1
    assert ocr.calls <= 4
    assert metrics.snapshot()["frame_to_upload_p50_ms"] is not None


@pytest.mark.asyncio
async def test_only_new_questions_send_requests_across_idle_selection_and_loading_frames() -> None:
    stem = "Question 6: Which gas is released in photosynthesis?"
    texts = [
        stem,
        stem + "\nA) Carbon dioxide\nB) Oxygen",
        stem + "\n✓ B) Oxygen",
        "B) Oxygen\nC) Nitrogen\nD) Hydrogen",
        "",
        "Question 7: Loading...\nPlease wait",
        stem,
        stem.replace("Question 6", "Question 7"),
    ]
    frames = [
        make_question_jpeg(text.splitlines(), bg_color=(shade, shade, shade))
        for text, shade in zip(texts, (255, 235, 215, 195, 175, 155, 135, 115))
    ]
    mapping = {}
    for jpeg, text in zip(frames, texts):
        image = decode_jpeg(jpeg)
        assert image is not None
        mapping[int(image.mean())] = text
    config = make_test_config(stability_frames=1, visual_change_phash_threshold=64)
    config.detection.scroll_continuation_enabled = False
    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": f"Answer {len(requests)}"}}]})

    async with MultimodalLLMClient(config.llm, "Answer briefly.", transport=httpx.MockTransport(handle)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(), repository=repo, metrics=metrics,
            detector=QuestionDetector(config.detection, ocr_engine=FakeOcrEngine(mapping=mapping)),
            llm_client=client, model_name=config.llm.model,
        )
        for frame_id, jpeg in enumerate(frames, start=1):
            await worker.process_one(frame_id, jpeg)
            await worker.process_one(frame_id, jpeg)

    assert len(requests) == 2
    for messages, expected in zip(requests, (frames[0], frames[-1])):
        assert [message["role"] for message in messages] == ["system", "user"]
        image_url = messages[1]["content"][0]["image_url"]["url"]
        assert base64.b64decode(image_url.split(",", 1)[1]) == expected
    assert [record.conversation_id for record in reversed(repo.list_history())] == [
        "q-000001", "q-000002",
    ]
    assert metrics.snapshot()["detection_reasons"]["not_a_question"] == 3


def test_pending_first_answer_does_not_prevent_followup_from_including_both_images() -> None:
    payload = build_chat_payload(
        jpeg_bytes=b"dropdown", model="vision", system_prompt="Answer.",
        prior_views=(ChatView(b"prompt", "image/jpeg", None),),
    )
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    parts = payload["messages"][-1]["content"]
    assert [base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) for part in parts] == [
        b"prompt", b"dropdown",
    ]


async def test_dropdowns_do_not_queue_while_first_request_is_pending() -> None:
    cfg = make_test_config(stability_frames=1)
    cfg.detection.visual_change_detection = False
    ocr = FakeOcrEngine()
    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    seen = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"])
        if len(seen) == 1:
            first_started.set()
            await release_first.wait()
        else:
            second_started.set()
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    async with MultimodalLLMClient(cfg.llm, "Answer only.", transport=httpx.MockTransport(handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(), repository=repo, metrics=metrics,
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client, model_name=cfg.llm.model,
        )
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0)
        try:
            stem = "Question 6: Match each term with its definition."
            ocr.default_text = stem
            first = make_question_jpeg([stem])
            await worker.process_one(1, first)
            await asyncio.wait_for(first_started.wait(), timeout=1)

            for index in range(1, 11):
                ocr.default_text = f"{stem}\nDropdown {index}\nA) Mass\nB) Length"
                newest = make_question_jpeg(ocr.default_text.splitlines())
                await worker.process_one(index + 1, newest)
            assert len(seen) == 1
            assert worker.submission_queue_size == 0
            assert metrics.submissions_superseded == 0

            ocr.default_text = "Question 7: What is the boiling point of water?"
            newest = make_question_jpeg([ocr.default_text])
            await worker.process_one(12, newest)
            assert worker.submission_queue_size == 1
            release_first.set()
            await asyncio.wait_for(second_started.wait(), timeout=1)
        finally:
            release_first.set()
            worker.stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    latest = repo.get_latest()
    assert latest is not None and latest.status == "completed"
    assert len(seen) == 2
    roles = [message["role"] for message in seen[1]]
    assert roles == ["system", "user"]
    latest_url = seen[1][-1]["content"][-1]["image_url"]["url"]
    assert base64.b64decode(latest_url.split(",", 1)[1]) == newest
    assert latest.conversation_id == "q-000002"


@pytest.mark.asyncio
async def test_429_pauses_new_views_and_abandons_the_obsolete_retry() -> None:
    events: list[tuple[bytes, float]] = []
    first_attempt = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        img_url = body["messages"][1]["content"][0]["image_url"]["url"]
        events.append((base64.b64decode(img_url.split(",", 1)[1]), time.perf_counter()))
        if len(events) == 1:
            first_attempt.set()
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    cfg = make_test_config()
    jpg1 = make_question_jpeg(["Q1?"], bg_color=(250, 250, 250))
    jpg2 = make_question_jpeg(["Q2?"], bg_color=(200, 200, 200))
    superseded = asyncio.Event()
    async with MultimodalLLMClient(cfg.llm, "Answer only.", transport=httpx.MockTransport(handler)) as client:
        obsolete = asyncio.create_task(client.answer_question(jpg1, superseded=superseded))
        await asyncio.wait_for(first_attempt.wait(), timeout=1)
        superseded.set()
        with pytest.raises(LLMRequestSuperseded) as exc:
            await asyncio.wait_for(obsolete, timeout=0.5)
        assert exc.value.attempted
        resp2 = await asyncio.wait_for(client.answer_question(jpg2), timeout=3)
    assert resp2.text == "ok"
    assert [image for image, _ in events] == [jpg1, jpg2]
    assert events[1][1] - events[0][1] >= 0.98


@pytest.mark.asyncio
async def test_queue_saturation_and_shutdown_leave_no_stranded_pending_records() -> None:
    server = _LocalBodyTimingServer(delay_by_seq={1: 1.0, 2: 1.0, 3: 1.0})
    await server.start()
    try:
        cfg = make_test_config(
            llm_endpoint=f"http://127.0.0.1:{server.port}/v1/chat/completions",
            stability_frames=1,
        )
        cfg.detection.crop = None
        cfg.detection.deduplication = False
        cfg.llm.max_concurrent_requests = 1

        app = create_app(cfg, start_background=False)
        ctx = app.state.container
        # Replace detector OCR with deterministic stub
        ocr = FakeOcrEngine()
        ctx.detector = QuestionDetector(cfg.detection, ocr_engine=ocr)
        ctx.worker._detector = ctx.detector

        worker_task = asyncio.create_task(ctx.worker.run())
        await asyncio.sleep(0.02)

        # Send 4 distinct frames rapidly while server delays 1.0s
        for i in range(4):
            ocr.default_text = f"Question {i}: What is the value of {i}?"
            # Vary color so pHash changes
            jpg = make_question_jpeg(
                [f"Question {i}: What is {i}?"],
                bg_color=(250 - i * 40, 250 - i * 20, 240),
            )
            await ctx.worker.process_one(i + 1, jpg)
            await asyncio.sleep(0.02)

        # Older pending snapshots are displaced while the sender is busy.
        assert ctx.metrics.submission_queue_dropped >= 1
        assert ctx.metrics.questions_never_reached_endpoint >= 1

        # Shutdown immediately while remaining items are in-flight/queued
        ctx.worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
        await ctx.llm_client.aclose()

        # Verify ZERO stranded pending records
        history = ctx.repository.list_history(limit=20)
        assert all(rec.status != "pending" for rec in history)
    finally:
        await server.stop()


def test_upload_crop_and_png_data_url() -> None:
    # Dark mode slide with diagram + text
    jpg = make_question_jpeg(
        ["Question: What is shown?", "A) Circle", "B) Square"],
        width=1920,
        height=1080,
        bg_color=(20, 24, 34),
        fg_color=(240, 240, 240),
    )
    det_cfg = DetectionConfig(
        stability_check=False,
        crop=CropConfig(left=0.26, top=0.06, right=0.74, bottom=1.0),
        upload_crop=UploadCropConfig(mode="content", format="png", max_dim=1024),
    )
    detector = QuestionDetector(
        det_cfg, ocr_engine=FakeOcrEngine(default_text="Question: What is shown?")
    )
    res = detector.evaluate_frame(jpg)
    assert res.should_process is True
    assert res.accepted_mono is not None
    assert res.prepared_mono is not None
    assert res.prepared_mono >= res.accepted_mono
    assert res.upload_media_type == "image/png"
    assert res.cropped_jpeg_bytes is not None
    assert res.cropped_jpeg_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    payload = build_chat_payload(
        jpeg_bytes=res.cropped_jpeg_bytes,
        model="test-model",
        system_prompt="Answer only.",
        image_media_type=res.upload_media_type,
    )
    url = payload["messages"][1]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_failed_llm_upload_releases_dedup_reservation_and_retries() -> None:
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.llm.max_retries = 0
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, json={"error": "upstream_error"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    jpg = make_question_jpeg(["Question 1: What is 2 + 2?"])
    ocr = FakeOcrEngine(default_text="Question 1: What is 2 + 2?")
    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()

    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", metrics=metrics, transport=httpx.MockTransport(handler)
    ) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, jpg)
        assert attempts == 1
        assert repo.get_latest_completed() is None

        # Next identical frame must retry (not blocked by scene_already_triggered or dedup)
        await worker.process_one(2, jpg)
        assert attempts == 2
        latest = repo.get_latest_completed()
        assert latest is not None and latest.answer_text == "4"

        # Subsequent frame is now deduped because Q1 was committed on success
        await worker.process_one(3, jpg)
        assert attempts == 2


@pytest.mark.asyncio
async def test_superseded_upload_releases_dedup_reservation() -> None:
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.llm.stream = True
    q0 = make_question_jpeg(["Question 0: What is 1 + 1?"], bg_color=(255, 255, 255))
    q1 = make_question_jpeg(["Question 1: What is 2 + 2?"], bg_color=(230, 235, 240))
    q2 = make_question_jpeg(["Question 2: What is 3 + 3?"], bg_color=(200, 210, 220))
    img0, img1, img2 = decode_jpeg(q0), decode_jpeg(q1), decode_jpeg(q2)
    assert img0 is not None and img1 is not None and img2 is not None
    ocr = FakeOcrEngine(
        mapping={
            int(img0.mean()): "Question 0: What is 1 + 1?",
            int(img1.mean()): "Question 1: What is 2 + 2?",
            int(img2.mean()): "Question 2: What is 3 + 3?",
        }
    )

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    sent: list[bytes] = []
    repository = InMemoryQuestionRepository()
    events = repository.subscribe()

    class SlowAnswer(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            first_started.set()
            await release_first.wait()
            yield b'data: {"choices":[{"delta":{"content":" complete"},"finish_reason":"stop"}]}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        img_url = json.loads(request.content)["messages"][1]["content"][0]["image_url"]["url"]
        payload = base64.b64decode(img_url.split(",", 1)[1])
        sent.append(payload)
        if len(sent) == 1:
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=SlowAnswer()
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", transport=httpx.MockTransport(handler)
    ) as client:
        detector = QuestionDetector(cfg.detection, ocr_engine=ocr)
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=detector,
            llm_client=client,
            repository=repository,
            metrics=MetricsRegistry(),
            model_name=cfg.llm.model,
        )
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0)
        try:
            # Q0 is in-flight; Q1 sits in queue; Q2 displaces (supersedes) Q1
            await worker.process_one(1, q0)
            await asyncio.wait_for(first_started.wait(), timeout=1.0)
            await worker.process_one(2, q1)
            await worker.process_one(3, q2)
            assert worker._metrics.submissions_superseded == 1
            first = repository.get_by_id("q-000001")
            assert first is not None and first.status == "pending" and first.answer_text is None
            assert sent == [q0]

            release_first.set()
            for _ in range(50):
                if len(sent) >= 2:
                    break
                await asyncio.sleep(0.02)
            assert sent == [q0, q2]
            assert first.status == "completed"
            assert first.answer_text == "first complete"
            while not events.empty():
                assert events.get_nowait()["event"] != "answer_delta"

            # Revisiting Q1 must trigger because Q1 was displaced (never committed)
            await worker.process_one(4, q1)
            for _ in range(50):
                if len(sent) >= 3:
                    break
                await asyncio.sleep(0.02)
            assert sent == [q0, q2, q1]

            # Revisiting Q2 is deduped because Q2 completed and committed
            await worker.process_one(5, q2)
            await asyncio.sleep(0.05)
            assert len(sent) == 3
        finally:
            release_first.set()
            worker.stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_structured_decision_logging_emits_expected_fields(caplog) -> None:
    import logging

    caplog.set_level(logging.DEBUG, logger="app.processing.worker")
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.detection.upload_crop = UploadCropConfig(mode="content", max_dim=1280, padding=0.04)

    non_q = make_question_jpeg(["Are you sure?"], bg_color=(245, 245, 245))
    q1 = make_question_jpeg(["Question 1: What is the slope of this graph?"], bg_color=(255, 255, 255))
    q1_dup = make_question_jpeg(["Question 1: What is the slope of this graph?"], bg_color=(210, 215, 220))
    img_non = decode_jpeg(non_q)
    img_q1 = decode_jpeg(q1)
    img_dup = decode_jpeg(q1_dup)
    assert img_non is not None and img_q1 is not None and img_dup is not None

    ocr = FakeOcrEngine(
        mapping={
            int(img_non.mean()): "Are you sure?",
            int(img_q1.mean()): "Question 1: What is the slope of this graph?",
            int(img_dup.mean()): "Question 1: What is the slope of this graph?",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "2"}}]})

    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", transport=httpx.MockTransport(handler)
    ) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client,
            repository=InMemoryQuestionRepository(),
            metrics=MetricsRegistry(),
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, non_q)
        await worker.process_one(2, q1)
        await worker.process_one(3, q1_dup)

    logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "decision=not_a_question" in logs
    assert "decision=sent" in logs
    assert "decision=duplicate" in logs
    assert "settle_ms=" in logs
    assert "ocr=" in logs
    assert "conf=" in logs
    assert "signals=" in logs
    assert "size=" in logs
    assert "bytes=" in logs


@pytest.mark.asyncio
async def test_cached_replay_re_emits_answer_for_a_b_a_with_zero_llm_calls() -> None:
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    qa = make_question_jpeg(["Question 1: What is 2 + 2?"], bg_color=(255, 255, 255))
    qb = make_question_jpeg(["Question 2: What is 3 + 3?"], bg_color=(210, 220, 230))
    img_a = decode_jpeg(qa)
    img_b = decode_jpeg(qb)
    assert img_a is not None and img_b is not None
    ocr = FakeOcrEngine(
        mapping={
            int(img_a.mean()): "Question 1: What is 2 + 2?",
            int(img_b.mean()): "Question 2: What is 3 + 3?",
        }
    )

    llm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "4" if llm_calls == 1 else "6"}}]},
        )

    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", metrics=metrics, transport=httpx.MockTransport(handler)
    ) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
        )
        # A -> B -> A
        await worker.process_one(1, qa)
        assert repo.get_latest_completed().answer_text == "4"  # type: ignore[union-attr]
        await worker.process_one(2, qb)
        assert repo.get_latest_completed().answer_text == "6"  # type: ignore[union-attr]
        assert llm_calls == 2

        await worker.process_one(3, qa)
        assert llm_calls == 2  # Zero upstream LLM calls!
        replayed = repo.get_latest_completed()
        assert replayed is not None
        assert replayed.answer_text == "4"
        assert replayed.latency_ms == 0.0
        assert metrics.cached_replays == 1


@pytest.mark.asyncio
async def test_scroll_continuation_attaches_prior_views_to_active_conversation() -> None:
    now = 100.0
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    q_top = make_question_jpeg(["Question 4: Calculate the net force shown."], bg_color=(255, 255, 255))
    q_choices = make_question_jpeg(
        ["A. 10 N", "B. 20 N", "C. 30 N", "D. 40 N"],
        bg_color=(220, 225, 230),
    )
    settings_jpg = make_question_jpeg(
        ["Settings", "1) Home", "2) Display", "3) Audio"],
        bg_color=(190, 200, 210),
    )
    new_question = "Air pressure is measured with what instrument?"
    new_jpg = make_question_jpeg([new_question], bg_color=(160, 160, 165))
    img_top = decode_jpeg(q_top)
    img_choices = decode_jpeg(q_choices)
    img_settings = decode_jpeg(settings_jpg)
    img_new = decode_jpeg(new_jpg)
    assert all(img is not None for img in (img_top, img_choices, img_settings, img_new))

    ocr = FakeOcrEngine(
        mapping={
            int(img_top.mean()): "Question 4: Calculate the net force shown.",
            int(img_choices.mean()): "A. 10 N\nB. 20 N\nC. 30 N\nD. 40 N",
            int(img_settings.mean()): "Settings\n1) Home\n2) Display\n3) Audio",
            int(img_new.mean()): new_question,
        }
    )

    # Without an active question, choices-only must remain rejected (1h safeguard)
    fresh_detector = QuestionDetector(cfg.detection, ocr_engine=ocr, clock=lambda: now)
    assert fresh_detector.evaluate_frame(q_choices).reason == "not_a_question"

    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        idx = len(captured_payloads)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Need choices." if idx == 1 else "B. 20 N"}}
                ]
            },
        )

    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", metrics=metrics, transport=httpx.MockTransport(handler)
    ) as client:
        detector = QuestionDetector(cfg.detection, ocr_engine=ocr, clock=lambda: now)
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=detector,
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, q_top)
        rec1 = repo.get_latest_completed()
        assert rec1 is not None

        # Within 15s window: settings menu must still NOT fire scroll_continuation
        now = 102.0
        await worker.process_one(2, settings_jpg)
        assert len(captured_payloads) == 1

        # Within 15s window: choices-only lower scroll attaches prior_views and conversation_id
        now = 105.0
        await worker.process_one(3, q_choices)
        assert len(captured_payloads) == 2
        rec2 = repo.get_latest_completed()
        assert rec2 is not None
        assert rec2.id != rec1.id
        assert rec2.conversation_id == rec1.conversation_id
        assert rec2.answer_text == "B. 20 N"

        # Verify multi-turn prior_views were included in the second LLM request
        msgs = captured_payloads[1]["messages"]
        assert len(msgs) == 4  # system, user(view1), assistant(ans1), user(view2)
        assert msgs[2] == {"role": "assistant", "content": "Need choices."}

        for _ in range(5):
            attached = await worker.attach_view()
            assert attached.conversation_id == rec1.conversation_id
        messages = captured_payloads[-1]["messages"]
        images = [part for msg in messages if msg["role"] == "user" for part in msg["content"]]
        assert len(images) == 3
        assert all(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) == q_choices for part in images)

        # A weak unnumbered stem within the scroll window starts a fresh conversation.
        now = 106.0
        await worker.process_one(4, new_jpg)
        latest = repo.get_latest_completed()
        assert latest is not None and latest.conversation_id != rec1.conversation_id
        assert latest.frame_id == 4
        assert [msg["role"] for msg in captured_payloads[-1]["messages"]] == ["system", "user"]


@pytest.mark.asyncio
async def test_text_only_fast_path_and_visual_escalation_safety() -> None:
    from app.detection.ocr import OcrResult

    class ScoredStubOcr:
        name = "scored-stub"

        def __init__(self) -> None:
            self.entries: dict[int, OcrResult] = {}

        def extract_text(self, image) -> str:
            return self.extract_details(image).text

        def extract_details(self, image) -> OcrResult:
            key = int(image.mean())
            return self.entries.get(key, OcrResult(text="", boxes=[], scores=[], mean_score=0.0))

    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.detection.crop_before_ocr = False
    cfg.llm.text_only_fast_path = True
    cfg.llm.text_only_min_ocr_score = 0.90
    cfg.llm.fast_model = "fast-text-model"

    import cv2

    plain_jpg = make_question_jpeg(["Question 1: Capital of Japan?"], bg_color=(255, 255, 255))
    low_score_jpg = make_question_jpeg(["Question 2: Capital of Italy?"], bg_color=(240, 240, 240))
    keyword_jpg = make_question_jpeg(["Question 3: Which figure is shown below?"], bg_color=(225, 225, 225))
    code_jpg = make_question_jpeg(["Question 4: Output of for i in range(3): print(i)"], bg_color=(210, 210, 210))
    fig_base = decode_jpeg(make_question_jpeg(["Question 5: Match this item."], bg_color=(195, 195, 195)))
    assert fig_base is not None
    cv2.rectangle(fig_base, (220, 160), (420, 320), (20, 20, 20), 3)
    cv2.line(fig_base, (220, 320), (420, 160), (20, 20, 20), 2)
    from app.detection.visual import encode_jpeg

    fig_jpg = encode_jpeg(fig_base)
    cont_jpg = make_question_jpeg(["A. Alpha", "B. Beta", "C. Gamma", "D. Delta"], bg_color=(180, 180, 180))

    ocr = ScoredStubOcr()
    for jpg, text, score in (
        (plain_jpg, "Question 1: Capital of Japan?\nA. Kyoto\nB. Tokyo", 0.96),
        (low_score_jpg, "Question 2: Capital of Italy?\nA. Rome\nB. Milan", 0.82),
        (keyword_jpg, "Question 3: Which figure is shown below?", 0.97),
        (code_jpg, "Question 4: Output of:\nfor i in range(3): print(i)", 0.97),
        (fig_jpg, "Question 5: Match this item.", 0.98),
        (cont_jpg, "A. Alpha\nB. Beta\nC. Gamma\nD. Delta", 0.98),
    ):
        img = decode_jpeg(jpg)
        assert img is not None
        ocr.entries[int(img.mean())] = OcrResult(
            text=text, boxes=[[0, 0, 800, 140]], scores=[score], mean_score=score
        )

    sent_payloads: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sent_payloads.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    async with MultimodalLLMClient(
        cfg.llm, "Answer only.", metrics=metrics, transport=httpx.MockTransport(handler)
    ) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, plain_jpg)
        await worker.process_one(2, low_score_jpg)
        await worker.process_one(3, keyword_jpg)
        await worker.process_one(4, code_jpg)
        await worker.process_one(5, fig_jpg)
        await worker.process_one(6, cont_jpg)
        await worker.retry_full()

    assert len(sent_payloads) == 7
    # 1. Clean plain-text high-score MCQ uses text_only + fast_model (no image_url)
    assert sent_payloads[0]["model"] == "fast-text-model"
    assert isinstance(sent_payloads[0]["messages"][1]["content"], str)
    # 2..5. Low OCR score, visual cue keyword, code block, and drawn figure all escalate to vision
    for idx in (1, 2, 3, 4):
        assert sent_payloads[idx]["model"] == cfg.llm.model
        assert sent_payloads[idx]["messages"][1]["content"][0]["type"] == "image_url"
    # 6. Scroll continuation (prior_views) escalates to vision
    assert len(sent_payloads[5]["messages"]) == 4
    assert sent_payloads[5]["messages"][-1]["content"][-1]["type"] == "image_url"
    # 7. Manual retry-full stays vision with detail=high
    assert sent_payloads[6]["messages"][-1]["content"][-1]["image_url"]["detail"] == "high"


def test_replay_benchmark_cli_smoke(tmp_path, capsys) -> None:
    from scripts.replay_benchmark import main as bench_main

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    q1 = make_question_jpeg(["Question 1: What is the capital of France?", "A. Berlin", "B. Paris"], width=1280, height=720)
    noise = make_question_jpeg(["Loading next question..."], width=1280, height=720, bg_color=(240, 240, 240))
    for i in range(5):
        (frames_dir / f"f_{i:03d}.jpg").write_bytes(q1)
    for i in range(5, 8):
        (frames_dir / f"f_{i:03d}.jpg").write_bytes(noise)

    rc = bench_main(["--input", str(frames_dir), "--fps", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Total frames" in out
    assert "Vision triggers" in out
    assert "Vision Escalation Reasons" in out
    assert "Text-only triggers" in out
    assert "Estimated token savings" in out
