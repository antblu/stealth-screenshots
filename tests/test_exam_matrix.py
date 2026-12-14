"""Cross-platform end-to-end verification matrix using real RapidOCR and 1920x1080 synthetic UIs."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import DetectionConfig, LLMConfig, load_config
from app.detection.classifier import evaluate_text_only_safety
from app.detection.ocr import RapidOcrEngine
from app.detection.state import QuestionDetector
from app.detection.visual import decode_jpeg, detect_content_bounds
from app.llm.client import MultimodalLLMClient
from app.metrics import MetricsRegistry
from app.processing.worker import ProcessingWorker
from app.source.buffer import BoundedFrameBuffer
from app.storage.repository import InMemoryQuestionRepository


def _load_prod_detection_config(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settle_seconds: float = 0.0,
    stability_frames: int = 1,
) -> DetectionConfig:
    monkeypatch.setenv("MJPEG_URL", "http://127.0.0.1:8080/stream")
    monkeypatch.setenv("LLM_ENDPOINT", "https://llm.example.com/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("SERVER_TOKEN", "server-key")
    cfg = load_config(Path("configuration.yaml"), load_dotenv=False)
    return cfg.detection.model_copy(
        update={
            "settle_seconds": settle_seconds,
            "stability_frames": stability_frames,
        }
    )


def _render_ui_frame(
    lines: list[str],
    *,
    width: int = 1920,
    height: int = 1080,
    dark: bool = False,
    windowed_chrome: bool = True,
    content_top: int = 180,
    content_left: int = 240,
    font_size: int = 28,
    line_spacing: int = 44,
    card_bg: tuple[int, int, int] | None = None,
    highlight_box: tuple[int, int, int, int] | None = None,
    sidebar: bool = False,
    timer: tuple[tuple[int, int], str] | None = None,
    graph: str | None = None,
    quality: int = 90,
) -> bytes:
    bg = (22, 26, 36) if dark else (246, 247, 250)
    fg = (238, 240, 244) if dark else (22, 24, 28)
    chrome_bg = (36, 40, 52) if dark else (222, 226, 234)
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    if windowed_chrome:
        draw.rectangle([0, 0, width, 80], fill=chrome_bg)
        draw.text((24, 24), "LMS Portal - Assessment | Tab 2", fill=fg, font=ImageFont.load_default(size=20))
        draw.rectangle([0, height - 48, width, height], fill=chrome_bg)
        draw.text((24, height - 36), "Start   Search   12:04 PM", fill=fg, font=ImageFont.load_default(size=18))

    if sidebar:
        sb_color = (34, 42, 58) if dark else (210, 218, 230)
        draw.rectangle([0, 82 if windowed_chrome else 0, 200, height - (50 if windowed_chrome else 0)], fill=sb_color)
        sb_font = ImageFont.load_default(size=20)
        for idx in range(1, 10):
            draw.text((24, 110 + idx * 42), f"Item {idx}", fill=fg, font=sb_font)

    if card_bg is not None:
        draw.rectangle([content_left - 30, content_top - 30, width - 160, height - 100], fill=card_bg)

    if highlight_box is not None:
        hl = (45, 85, 135) if dark else (210, 232, 255)
        draw.rectangle(list(highlight_box), fill=hl, outline=(60, 140, 230), width=3)

    font = ImageFont.load_default(size=font_size)
    y = content_top
    for line in lines:
        draw.text((content_left, y), line, fill=fg, font=font)
        y += line_spacing

    if graph is not None:
        gx0, gy0, gx1, gy1 = content_left, y + 20, content_left + 720, y + 400
        axis_color = (160, 170, 185) if dark else (90, 95, 105)
        grid_color = (45, 52, 68) if dark else (228, 230, 235)
        for gx in range(gx0, gx1 + 1, 90):
            draw.line([(gx, gy0), (gx, gy1)], fill=grid_color, width=1)
        for gy in range(gy0, gy1 + 1, 76):
            draw.line([(gx0, gy), (gx1, gy)], fill=grid_color, width=1)
        mid_x = (gx0 + gx1) // 2
        mid_y = (gy0 + gy1) // 2
        draw.line([(gx0, mid_y), (gx1, mid_y)], fill=axis_color, width=2)
        draw.line([(mid_x, gy0), (mid_x, gy1)], fill=axis_color, width=2)
        axis_font = ImageFont.load_default(size=18)
        draw.text((gx1 - 24, mid_y + 6), "x", fill=fg, font=axis_font)
        draw.text((mid_x + 8, gy0 + 4), "y", fill=fg, font=axis_font)
        if graph == "linear":
            draw.line([(gx0 + 60, gy1 - 30), (gx1 - 60, gy0 + 30)], fill=(220, 60, 60), width=4)
        elif graph == "parabola":
            pts = [
                (x, int(mid_y + 120 - 0.0028 * ((x - mid_x) ** 2)))
                for x in range(gx0 + 90, gx1 - 89, 12)
            ]
            draw.line(pts, fill=(50, 140, 240), width=4)

    if timer is not None:
        (tx, ty), t_label = timer
        t_bg = (30, 36, 48) if dark else (255, 255, 255)
        draw.rectangle([tx, ty, tx + 96, ty + 30], fill=t_bg)
        draw.text((tx + 4, ty + 4), t_label, fill=fg, font=ImageFont.load_default(size=20))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@dataclass
class MatrixRecord:
    scenario: str
    expected: str
    actual: str
    ocr_summary: str
    crop_info: str
    passed: bool


@pytest.fixture(scope="module")
def shared_rapidocr() -> RapidOcrEngine:
    return RapidOcrEngine(threads=4)


def _print_records(records: list[MatrixRecord]) -> None:
    for rec in records:
        status = "PASS" if rec.passed else "FAIL"
        print(
            f"[MATRIX] {rec.scenario:32s} | {rec.expected:12s} | {rec.actual:30s} | "
            f"{rec.ocr_summary:55s} | {rec.crop_info:18s} | {status}"
        )


@pytest.mark.asyncio
async def test_pbq_sends_the_instructions_and_terminal_to_the_vision_model(
    monkeypatch: pytest.MonkeyPatch, shared_rapidocr: RapidOcrEngine,
) -> None:
    detection = _load_prod_detection_config(monkeypatch)
    llm = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="vision-model",
        fast_model="text-model",
        text_only_fast_path=True,
        text_only_min_ocr_score=0.0,
    )
    with Image.open(io.BytesIO(_render_ui_frame([
        "Partition the new disk.",
        "Extend the logical volume and resize the filesystem.",
    ], content_left=100, content_top=260, font_size=31))) as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle([930, 128, 1870, 1010], fill=(25, 26, 30))
        draw.text((960, 210), "student@vm:~$", fill="white", font=ImageFont.load_default(size=30))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        frame = buffer.getvalue()

    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    repository = InMemoryQuestionRepository()
    async with MultimodalLLMClient(llm, "Answer.", transport=httpx.MockTransport(handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(detection, ocr_engine=shared_rapidocr),
            llm_client=client,
            repository=repository,
            metrics=MetricsRegistry(),
            model_name=llm.model,
        )
        await worker.process_one(1, frame)
        await worker.process_one(2, frame)

    assert len(sent_payloads) == 1
    assert sent_payloads[0]["model"] == "vision-model"
    image_part = sent_payloads[0]["messages"][-1]["content"][0]
    assert image_part["type"] == "image_url"
    image_url = image_part["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as uploaded:
        assert uploaded.size == (1280, 720)
        assert all(channel > 220 for channel in uploaded.getpixel((550, 220)))
        assert all(channel < 40 for channel in uploaded.getpixel((1200, 220)))
    latest = repository.get_latest_completed()
    assert latest is not None and latest.submission_mode == "vision"


def _render_hands_on_frame(terminal_lines: list[str]) -> bytes:
    instructions = [
        "Performance-based task",
        "Grow the /data Filesystem",
        "Add the new disk to the existing volume group.",
        "Extend the logical volume for /data to 40 GiB.",
        "Grow the ext4 filesystem to use all 40 GiB.",
        "Verify the filesystem size and click Submit.",
    ]
    with Image.open(io.BytesIO(_render_ui_frame(
        instructions, content_left=80, content_top=235, font_size=30,
    ))) as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle([930, 155, 1890, 980], fill=(25, 26, 30))
        font = ImageFont.load_default(size=32)
        for index, line in enumerate(terminal_lines):
            draw.text((970, 210 + 51 * index), line, fill="white", font=font)
        draw.rectangle([80, 770, 250, 835], fill=(30, 80, 160))
        draw.text((112, 785), "Submit", fill="white", font=font)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=94)
        return output.getvalue()


def _hands_on_replay() -> list[tuple[bytes, int]]:
    initial = ["root@files01:~#"]
    intermediate = [
        "root@files01:~# lvs",
        "lv_data vg_data 40.00g",
        "root@files01:~# df -h /data",
        "Filesystem Size Used Avail Mounted on",
        "/dev/mapper/vg_data-lv_data 20G 10G 10G /data",
        "root@files01:~#",
    ]
    complete = [
        "root@files01:~# resize2fs /dev/vg_data/lv_data",
        "The filesystem was resized successfully.",
        "root@files01:~# df -h /data",
        "Filesystem Size Used Avail Mounted on",
        "/dev/mapper/vg_data-lv_data 40G 10G 30G /data",
        "root@files01:~#",
    ]
    return [
        (_render_hands_on_frame(initial), 1),
        (_render_hands_on_frame(["root@files01:~# lvex"]), 1),
        (_render_hands_on_frame(intermediate), 2),
        (_render_hands_on_frame([*intermediate[:-1], "root@files01:~# resize2"]), 2),
        (_render_hands_on_frame(complete), 3),
        (_render_hands_on_frame(complete), 3),
        (_render_ui_frame(["Keep these display settings?", "Keep changes", "Revert"]), 3),
        (_render_ui_frame(["Google", "All Images Videos News Shopping", "What is an example question?"]), 3),
    ]


@pytest.mark.asyncio
async def test_hands_on_replay_coalesces_duplicates_and_keeps_only_complete_answers(
    monkeypatch: pytest.MonkeyPatch, shared_rapidocr: RapidOcrEngine,
) -> None:
    detection = _load_prod_detection_config(monkeypatch, stability_frames=2)
    llm = LLMConfig(endpoint="https://llm.example.com/v1/chat/completions", model="vision", stream=True)
    canned = ("lsblk -f\nvgs\nlvs", "resize2fs /dev/vg_data/lv_data", None)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        index = len(requests) - 1
        if index == 2:
            chunks = ("[NO_", "COMMANDS]")
        elif index == 1:
            chunks = ("1. resize2fs /dev/vg_data/lv_data",)
        else:
            chunks = (canned[index] if index < len(canned) else "chmod 4755 /usr",)
        events = []
        for chunk in chunks:
            data = {"id": f"resp_{index}", "choices": [{"delta": {"content": chunk}}]}
            events.append(f"data: {json.dumps(data)}\n\n")
        stream = "".join(events)
        finish = "stop" if index < len(canned) else "finish_reason_unspecified"
        terminal = {"choices": [{"delta": {}, "finish_reason": finish}]}
        stream += f"data: {json.dumps(terminal)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

    metrics = MetricsRegistry()
    repository = InMemoryQuestionRepository()
    events = repository.subscribe()
    detector = QuestionDetector(detection, ocr_engine=shared_rapidocr)
    async with MultimodalLLMClient(llm, "Answer.", metrics=metrics, transport=httpx.MockTransport(handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(), detector=detector, llm_client=client,
            repository=repository, metrics=metrics, model_name=llm.model,
        )
        for index, (jpeg, count) in enumerate(_hands_on_replay()):
            await worker.process_one(2 * index + 1, jpeg)
            await worker.process_one(2 * index + 2, jpeg)
            assert len(requests) == count, metrics.snapshot()["detection_reasons"]
            assert repository.get_latest_completed().answer_text == canned[count - 1]

        assert len({record.conversation_id for record in repository.list_history()}) == 1
        assert all(record.submission_mode == "vision" for record in repository.list_history())
        assert all(
            len(json.loads(request.content)["messages"][-1]["content"]) == 1 for request in requests
        )
        assert len({request.headers["X-Request-ID"] for request in requests}) == 3
        failed = await worker.force_capture()
        assert failed.status == "failed" and failed.answer_text is None
        assert "without a complete answer" in failed.error
        assert repository.get_latest_completed().answer_text == canned[-1]
        while not events.empty():
            event = events.get_nowait()
            assert event["event"] != "answer_delta"
            assert "[NO_" not in json.dumps(event)
            assert "chmod 4755 /usr" not in json.dumps(event)


@pytest.mark.asyncio
async def test_exam_matrix_formats_and_layouts(
    monkeypatch: pytest.MonkeyPatch, shared_rapidocr: RapidOcrEngine
) -> None:
    """Verify question formats (light & dark) and fullscreen/sidebar layouts end to end."""
    det_cfg = _load_prod_detection_config(monkeypatch, settle_seconds=0.0, stability_frames=1)
    llm_cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="test",
        max_retries=0,
        text_only_min_ocr_score=0.84,
    )
    records: list[MatrixRecord] = []

    async def eval_single(name: str, frame: bytes, *, expected_send: bool) -> tuple[MatrixRecord, bytes | None]:
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

        detector = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
        res = detector.evaluate_frame(frame)
        payload_bytes: bytes | None = None
        if res.should_process:
            payload_bytes = res.cropped_jpeg_bytes or frame
            use_text_only, vision_reason = evaluate_text_only_safety(
                res.raw_text,
                has_visual_figure=res.has_visual_figure,
                ocr_score=res.ocr_weighted_score or res.ocr_mean_score,
                min_ocr_score=llm_cfg.text_only_min_ocr_score,
                figure_detail=res.figure_detail,
            )
            async with MultimodalLLMClient(llm_cfg, "Answer.", transport=httpx.MockTransport(handler)) as client:
                await client.answer_question(
                    payload_bytes,
                    image_media_type=res.upload_media_type,
                    text_only_content=(res.clean_text or res.raw_text) if use_text_only else None,
                )
            crop_info = f"{res.upload_width}x{res.upload_height} ({len(payload_bytes)/1024:.1f}KB)"
        else:
            use_text_only = False
            vision_reason = None
            crop_info = "none (0.0KB)"
        passed = res.should_process == expected_send
        if name in ("1a_colon_mcq_light", "1c_true_false_light") and res.has_visual_figure:
            passed = False
        if name == "9a_text_only_false_pos_phrases" and res.should_process:
            if not use_text_only or res.has_visual_figure:
                passed = False
        if name == "1e_math_symbolic" and res.should_process:
            assert res.upload_width is not None and res.upload_height is not None
            if (res.upload_width * res.upload_height) >= (1280 * 720):
                passed = False
            if use_text_only or vision_reason != "math_code(symbolic_math)":
                passed = False
        if name == "1f_code_cli_output" and res.should_process:
            if use_text_only or vision_reason != "math_code(multiline_code)":
                passed = False
        rec = MatrixRecord(
            scenario=name,
            expected="SEND" if expected_send else "SKIP",
            actual=f"{'SEND' if res.should_process else 'SKIP'} ({res.reason}{'/' + ('text_only' if use_text_only else str(vision_reason)) if res.should_process else ''})",
            ocr_summary=f"conf={res.confidence:.2f} {res.raw_text.replace(chr(10), ' | ')[:42]}",
            crop_info=crop_info,
            passed=passed,
        )
        return rec, payload_bytes

    format_cases = [
        ("1a_colon_mcq_light", ["The primary function of ARP is to:", "A. Route packets", "B. Resolve IP to MAC", "C. Encrypt frames", "D. Assign ports"], False, True),
        ("1b_colon_mcq_dark", ["The primary function of ARP is to:", "A. Route packets", "B. Resolve IP to MAC", "C. Encrypt frames", "D. Assign ports"], True, True),
        ("1c_true_false_light", ["TCP is a connectionless protocol.", "True", "False"], False, True),
        ("1c_true_false_dark", ["TCP is a connectionless protocol.", "True", "False"], True, True),
        ("1d_short_multiselect", ["Select two.", "A. HTTP", "B. FTP", "C. ARP", "D. ICMP"], False, True),
        ("1e_math_symbolic", ["Evaluate: 3x^2 - 12 = 0", "A) 2", "B) -2", "C) 2, -2", "D) 4"], False, True),
        ("1f_code_cli_output", ["Output of:", "for i in range(3): print(i)", "A) 0 1 2", "B) 1 2 3", "C) 0 1", "D) Error"], False, True),
        ("1g_fill_blank_colon", ["Capital of France: ____"], False, True),
        ("1h_choices_only_scroll", ["A. First option text", "B. Second option text", "C. Third option text", "D. Fourth option text"], False, False),
        ("1i_feedback_review_screen", ["Incorrect! Explanation: ARP maps IPv4 to MAC.", "Question 2: What is the primary function of ARP?"], False, False),
        (
            "9a_text_only_false_pos_phrases",
            [
                "Question 7: Which of the options below uses TCP/IP on 10.0.0.1/24?",
                "A. ARP maps IP to MAC in the routing table (50% load)",
                "B. Docker image with 24-bit mask on port 443 (RFC 1918)",
                "C. All of the above",
                "D. None of the above",
            ],
            False,
            True,
        ),
    ]
    for name, lines, dark, expected_send in format_cases:
        frame = _render_ui_frame(lines, dark=dark)
        rec, _ = await eval_single(name, frame, expected_send=expected_send)
        records.append(rec)

    # Fullscreen kiosk layout: header at y=0.025 (27px) and choice at y=0.968 (1045px)
    fs_lines = [
        "Question 1: What is the boiling point of water?",
        *[f"Exhibit note {i}" for i in range(1, 14)],
        "D. 100 degrees Celsius at 1 atm",
    ]
    fs_frame = _render_ui_frame(fs_lines, windowed_chrome=False, content_top=27, content_left=80, line_spacing=72)
    fs_rec, fs_bytes = await eval_single("2_fullscreen_y025_to_y97", fs_frame, expected_send=True)
    # Re-OCR the cropped upload to verify top/bottom lines were not clipped by ignore_regions
    if fs_bytes is not None:
        cropped_img = decode_jpeg(fs_bytes)
        assert cropped_img is not None
        cropped_ocr = shared_rapidocr.extract_text(cropped_img)
        has_top = "boiling point" in cropped_ocr.lower()
        has_bottom = "100 degrees" in cropped_ocr.lower()
        fs_rec.passed = fs_rec.passed and has_top and has_bottom
        if not (has_top and has_bottom):
            fs_rec.actual += f" [CLIPPED top={has_top} bot={has_bottom}]"
    records.append(fs_rec)

    # Sidebar + white card on light-grey page (#FFFFFF on #F6F7FA)
    sb_frame = _render_ui_frame(["Question 5: Which graph represents y = 2x + 1?"], sidebar=True, card_bg=(255, 255, 255), content_left=260)
    sb_rec, _ = await eval_single("3_sidebar_white_card", sb_frame, expected_send=True)
    records.append(sb_rec)

    # Light-mode Chrome (#DEE1E6 tab bar + taskbar on #FFFFFF page) must strip chrome tightly
    chrome_img = Image.new("RGB", (1920, 1080), (255, 255, 255))
    cdraw = ImageDraw.Draw(chrome_img)
    cdraw.rectangle([0, 0, 1920, 82], fill=(222, 225, 230))
    cdraw.text((24, 24), "Chrome Exam Tab", fill=(30, 32, 36), font=ImageFont.load_default(size=20))
    cdraw.rectangle([0, 1030, 1920, 1080], fill=(222, 225, 230))
    cdraw.text((24, 1044), "Taskbar 12:05 PM", fill=(30, 32, 36), font=ImageFont.load_default(size=18))
    cdraw.text((240, 220), "Question 8: Solve for x: 4x - 8 = 12", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    cdraw.text((240, 268), "A) 3    B) 5    C) 7    D) 9", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    cbuf = io.BytesIO()
    chrome_img.save(cbuf, format="JPEG", quality=90)
    lc_rec, lc_bytes = await eval_single("3b_light_chrome_dee1e6_on_white", cbuf.getvalue(), expected_send=True)
    if lc_bytes is not None:
        lc_decoded = decode_jpeg(lc_bytes)
        assert lc_decoded is not None
        assert (lc_decoded.shape[1] * lc_decoded.shape[0]) < (1280 * 720)
    records.append(lc_rec)

    # 3c. Windowed Chrome with tabs + URL bar + bookmarks bar (~125px) + taskbar (~54px)
    bm_img = Image.new("RGB", (1920, 1080), (255, 255, 255))
    bdraw = ImageDraw.Draw(bm_img)
    # Tab bar (0..40), 1px hairline border (40..41), URL bar (42..86), 1px border (86..87), Bookmarks bar (87..125)
    bdraw.rectangle([0, 0, 1920, 40], fill=(222, 225, 230))
    bdraw.text((24, 10), "Chrome Tab - Exam", fill=(30, 32, 36), font=ImageFont.load_default(size=18))
    bdraw.rectangle([0, 42, 1920, 86], fill=(241, 243, 244))
    bdraw.text((24, 54), "https://exam.example.com/quiz", fill=(40, 44, 52), font=ImageFont.load_default(size=18))
    bdraw.rectangle([0, 87, 1920, 125], fill=(232, 234, 237))
    bdraw.text((24, 96), "Bookmarks: Algebra | Calculus | Notes", fill=(40, 44, 52), font=ImageFont.load_default(size=18))
    # Windows 11 taskbar (1026..1080 = 54px)
    bdraw.rectangle([0, 1026, 1920, 1080], fill=(32, 36, 44))
    bdraw.text((24, 1044), "Start   Search   Taskbar 12:05 PM", fill=(235, 238, 244), font=ImageFont.load_default(size=18))
    # Place question text close enough to both edges so unclamped 0.04 padding (43px) would re-enter chrome
    bdraw.text((160, 148), "Question 9: What is the derivative of sin(x)?", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    bdraw.text((160, 196), "A) cos(x)   B) -cos(x)   C) sin(x)   D) -sin(x)", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    bdraw.text((160, 992), "Note: Choose the single best option.", fill=(20, 22, 25), font=ImageFont.load_default(size=24))
    bbuf = io.BytesIO()
    bm_img.save(bbuf, format="JPEG", quality=90)
    bm_bytes = bbuf.getvalue()
    bm_rec, bm_up = await eval_single("3c_chrome_tabs_url_bookmarks_taskbar", bm_bytes, expected_send=True)
    if bm_up is not None:
        bm_decoded = decode_jpeg(bm_up)
        assert bm_decoded is not None
        bm_bounds = detect_content_bounds(
            decode_jpeg(bm_bytes),
            padding=0.04,
            chrome_regions=det_cfg.ignore_regions,
        )
        bm_ocr = shared_rapidocr.extract_text(bm_decoded).lower()
        no_chrome_ocr = not any(w in bm_ocr for w in ("bookmarks", "taskbar", "chrome tab", "exam.example"))
        has_q = "derivative" in bm_ocr and "cos" in bm_ocr
        # Top and bottom edges of uploaded crop must be clean white page, zero dark/grey bar pixels
        top_edge_clean = float(bm_decoded[:4, :, :].mean()) > 245.0
        bot_edge_clean = float(bm_decoded[-4:, :, :].mean()) > 245.0
        clamped_ok = bm_bounds is not None and bm_bounds[1] >= (125.0 / 1080.0) and bm_bounds[3] <= (1026.0 / 1080.0)
        bm_rec.passed = bm_rec.passed and no_chrome_ocr and has_q and top_edge_clean and bot_edge_clean and clamped_ok
        if not bm_rec.passed:
            bm_rec.actual += f" [no_chrome={no_chrome_ocr} has_q={has_q} top={top_edge_clean} bot={bot_edge_clean} clamp={clamped_ok}]"
    records.append(bm_rec)

    # 3d. Windowed Chrome without bookmarks bar (~86px top chrome) with header near y=0.10
    nb_img = Image.new("RGB", (1920, 1080), (255, 255, 255))
    ndraw = ImageDraw.Draw(nb_img)
    ndraw.rectangle([0, 0, 1920, 40], fill=(222, 225, 230))
    ndraw.text((24, 10), "Chrome Tab - Exam", fill=(30, 32, 36), font=ImageFont.load_default(size=18))
    ndraw.rectangle([0, 41, 1920, 86], fill=(241, 243, 244))
    ndraw.text((24, 54), "https://exam.example.com/quiz", fill=(40, 44, 52), font=ImageFont.load_default(size=18))
    ndraw.rectangle([0, 1032, 1920, 1080], fill=(32, 36, 44))
    ndraw.text((24, 1046), "Start   Search   Taskbar 12:05 PM", fill=(235, 238, 244), font=ImageFont.load_default(size=18))
    ndraw.text((160, 108), "Question 10: Compute the integral of 2x dx?", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    ndraw.text((160, 160), "A) x^2 + C   B) 2x + C   C) x + C   D) 2", fill=(20, 22, 25), font=ImageFont.load_default(size=28))
    nbuf = io.BytesIO()
    nb_img.save(nbuf, format="JPEG", quality=90)
    nb_bytes = nbuf.getvalue()
    nb_rec, nb_up = await eval_single("3d_chrome_no_bookmarks_header_y10", nb_bytes, expected_send=True)
    if nb_up is not None:
        nb_decoded = decode_jpeg(nb_up)
        assert nb_decoded is not None
        nb_ocr = shared_rapidocr.extract_text(nb_decoded).lower()
        has_header = "question 10" in nb_ocr and "integral" in nb_ocr
        no_chrome_ocr = not any(w in nb_ocr for w in ("chrome tab", "taskbar", "exam.example"))
        top_edge_clean = float(nb_decoded[:4, :, :].mean()) > 245.0
        bot_edge_clean = float(nb_decoded[-4:, :, :].mean()) > 245.0
        nb_rec.passed = nb_rec.passed and has_header and no_chrome_ocr and top_edge_clean and bot_edge_clean
        if not nb_rec.passed:
            nb_rec.actual += f" [header={has_header} no_chrome={no_chrome_ocr} top={top_edge_clean} bot={bot_edge_clean}]"
    records.append(nb_rec)

    # 3e. Dense windowed page (area_ratio > 0.92) must still strip top/bottom chrome
    dense_img = Image.new("RGB", (1920, 1080), (255, 255, 255))
    ddraw = ImageDraw.Draw(dense_img)
    ddraw.rectangle([0, 0, 1920, 32], fill=(222, 225, 230))
    ddraw.text((24, 6), "Chrome Compact Tab", fill=(30, 32, 36), font=ImageFont.load_default(size=18))
    ddraw.rectangle([0, 1048, 1920, 1080], fill=(32, 36, 44))
    ddraw.text((24, 1056), "Taskbar 12:05 PM", fill=(235, 238, 244), font=ImageFont.load_default(size=16))
    # Fill viewport from x=12..1908 and y=38..1042 so morphological close yields area_ratio > 0.92
    ddraw.rectangle([12, 38, 1908, 1042], outline=(120, 130, 145), width=2)
    dfont = ImageFont.load_default(size=24)
    for row_idx, ry in enumerate(range(46, 1020, 48)):
        line = (
            f"Question {row_idx + 11}: Which protocol operates at Layer 3 of the OSI model and routes IP packets across networks?"
            if row_idx == 0
            else f"Exhibit line {row_idx}: A) IP   B) TCP   C) ARP   D) Ethernet   [Reference specification data block #{row_idx:02d}]"
        )
        ddraw.text((20, ry), line, fill=(20, 22, 25), font=dfont)
        ddraw.text((1640, ry), f"[Col2 #{row_idx:02d}: 100%]", fill=(20, 22, 25), font=dfont)
    dbuf = io.BytesIO()
    dense_img.save(dbuf, format="JPEG", quality=90)
    dense_bytes = dbuf.getvalue()
    dense_bounds = detect_content_bounds(
        decode_jpeg(dense_bytes),
        padding=0.04,
        chrome_regions=det_cfg.ignore_regions,
    )
    dense_rec, dense_up = await eval_single("3e_dense_windowed_page_fallback", dense_bytes, expected_send=True)
    if dense_up is not None:
        dense_decoded = decode_jpeg(dense_up)
        assert dense_decoded is not None
        dense_h, dense_w = dense_decoded.shape[:2]
        dense_ocr = shared_rapidocr.extract_text(dense_decoded).lower()
        stripped_size = dense_w == 1280 and dense_h < 720
        bounds_ok = dense_bounds is not None and dense_bounds[1] >= (32.0 / 1080.0) and dense_bounds[3] <= (1048.0 / 1080.0)
        no_chrome_ocr = "chrome compact" not in dense_ocr and "taskbar" not in dense_ocr
        top_edge_clean = float(dense_decoded[:2, :, :].mean()) > 235.0
        bot_edge_clean = float(dense_decoded[-2:, :, :].mean()) > 235.0
        dense_rec.passed = dense_rec.passed and stripped_size and bounds_ok and no_chrome_ocr and top_edge_clean and bot_edge_clean
        if not dense_rec.passed:
            dense_rec.actual += f" [size={dense_w}x{dense_h} bounds={dense_bounds} no_chrome={no_chrome_ocr} top={top_edge_clean} bot={bot_edge_clean}]"
    records.append(dense_rec)

    # 9b. Realistic web-styled MCQ (bordered option cards, radio buttons, progress bar, Next button) -> text_only
    web_img = Image.new("RGB", (1920, 1080), (248, 249, 252))
    wdraw = ImageDraw.Draw(web_img)
    wdraw.rectangle([0, 0, 1920, 80], fill=(222, 225, 230))
    wdraw.rectangle([0, 1032, 1920, 1080], fill=(32, 36, 44))
    wdraw.rectangle([200, 110, 1720, 124], fill=(220, 224, 232))
    wdraw.rectangle([200, 110, 860, 124], fill=(59, 130, 246))
    wfont = ImageFont.load_default(size=28)
    wdraw.text((220, 165), "Question 12: Which protocol resolves an IPv4 address to a MAC address?", fill=(22, 24, 28), font=wfont)
    for idx, opt in enumerate(("A. ARP", "B. DNS", "C. DHCP", "D. ICMP")):
        oy1 = 230 + idx * 96
        oy2 = oy1 + 72
        wdraw.rectangle([220, oy1, 960, oy2], fill=(255, 255, 255), outline=(200, 208, 220), width=2)
        wdraw.ellipse([246, oy1 + 24, 270, oy1 + 48], outline=(120, 130, 145), width=2)
        wdraw.text((292, oy1 + 20), opt, fill=(22, 24, 28), font=wfont)
    wdraw.rectangle([780, 640, 960, 700], fill=(37, 99, 235))
    wdraw.text((838, 654), "Next", fill=(255, 255, 255), font=wfont)
    wbuf = io.BytesIO()
    web_img.save(wbuf, format="JPEG", quality=90)
    web_rec, _ = await eval_single("9b_web_ui_mcq_text_only", wbuf.getvalue(), expected_send=True)
    if "/text_only" not in web_rec.actual:
        web_rec.passed = False
    records.append(web_rec)

    _print_records(records)
    failures = [r.scenario for r in records if not r.passed]
    assert not failures, f"Failed matrix scenarios: {failures}"


@pytest.mark.asyncio
async def test_exam_matrix_behaviors_and_faults(
    monkeypatch: pytest.MonkeyPatch, shared_rapidocr: RapidOcrEngine
) -> None:
    """Verify timers, user interactions, graphs, multi-question scroll, UI noise, and fault/supersede handling."""
    det_cfg = _load_prod_detection_config(monkeypatch, settle_seconds=0.0, stability_frames=1)
    records: list[MatrixRecord] = []

    # 3. Moving countdown timer in 3 different corners (inside page viewport, outside 0.13/0.94 chrome bands)
    for corner_name, coords in (
        ("top_right", (1680, 155)),
        ("bottom_left", (80, 930)),
        ("top_center", (910, 150)),
    ):
        now = 100.0
        base = _render_ui_frame(["Question 1: Find the derivative of x^2."], timer=(coords, "10:00"))
        det = QuestionDetector(
            det_cfg.model_copy(update={"retrigger_cooldown_seconds": 0.0}),
            ocr_engine=shared_rapidocr,
            clock=lambda: now,
        )
        det.evaluate_frame(base)
        reasons = []
        for tick, lbl in enumerate(("09:59", "09:58", "09:57", "09:56", "09:55"), start=1):
            now = 100.0 + tick
            res = det.evaluate_frame(_render_ui_frame(["Question 1: Find the derivative of x^2."], timer=(coords, lbl)))
            reasons.append(res.reason)
        ok = all(r == "scene_already_triggered" for r in reasons) and len(det.state.dynamic_ignore_tiles) >= 1
        records.append(MatrixRecord(
            scenario=f"timer_{corner_name}",
            expected="IDLE+MASK",
            actual=f"tiles={sorted(det.state.dynamic_ignore_tiles)}",
            ocr_summary=f"reasons={set(reasons)}",
            crop_info="none",
            passed=ok,
        ))

    # 4a. User clicking/highlighting an answer choice (plus heavier selection badge variant)
    q_base = _render_ui_frame(["Question 1: What is the capital of France?", "A. Berlin", "B. Paris", "C. Rome", "D. Madrid"])
    q_hl = _render_ui_frame(
        ["Question 1: What is the capital of France?", "A. Berlin", "B. Paris", "C. Rome", "D. Madrid"],
        highlight_box=(220, 262, 700, 304),
    )
    q_hl_heavy = _render_ui_frame(
        ["Question 1: What is the capital of France?", "A. Berlin", "* B. Paris", "C. Rome", "D. Madrid"],
        highlight_box=(232, 258, 520, 308),
    )
    det_click = QuestionDetector(det_cfg.model_copy(update={"retrigger_cooldown_seconds": 0.0}), ocr_engine=shared_rapidocr)
    det_click.evaluate_frame(q_base)
    r_hl = det_click.evaluate_frame(q_hl)
    r_hl_heavy = det_click.evaluate_frame(q_hl_heavy)
    records.append(MatrixRecord(
        scenario="4a_click_highlight_option",
        expected="SKIP",
        actual=f"{'SEND' if r_hl.should_process else 'SKIP'} ({r_hl.reason})",
        ocr_summary=f"conf={r_hl.confidence:.2f} pdist={r_hl.dedup_phash_distance}",
        crop_info=f"{r_hl.upload_width}x{r_hl.upload_height}" if r_hl.should_process else "none",
        passed=(not r_hl.should_process),
    ))
    records.append(MatrixRecord(
        scenario="4a_heavy_highlight_badge",
        expected="SKIP",
        actual=f"{'SEND' if r_hl_heavy.should_process else 'SKIP'} ({r_hl_heavy.reason})",
        ocr_summary=f"conf={r_hl_heavy.confidence:.2f} pdist={r_hl_heavy.dedup_phash_distance}",
        crop_info=f"{r_hl_heavy.upload_width}x{r_hl_heavy.upload_height}" if r_hl_heavy.should_process else "none",
        passed=(not r_hl_heavy.should_process),
    ))

    # 4b. User scrolling same question vertically by 160px (e.g. expanding hint / slight scroll)
    q_scrolled = _render_ui_frame(
        ["Question 1: What is the capital of France?", "A. Berlin", "B. Paris", "C. Rome", "D. Madrid"],
        content_top=340,
    )
    det_vscroll = QuestionDetector(det_cfg.model_copy(update={"retrigger_cooldown_seconds": 0.0}), ocr_engine=shared_rapidocr)
    det_vscroll.evaluate_frame(q_base)
    r_vs = det_vscroll.evaluate_frame(q_scrolled)
    records.append(MatrixRecord(
        scenario="4b_vertical_shift_160px",
        expected="SKIP",
        actual=f"{'SEND' if r_vs.should_process else 'SKIP'} ({r_vs.reason})",
        ocr_summary=f"conf={r_vs.confidence:.2f} pdist={r_vs.dedup_phash_distance}",
        crop_info=f"{r_vs.upload_width}x{r_vs.upload_height}" if r_vs.should_process else "none",
        passed=(not r_vs.should_process),
    ))

    # 5. Same prompt text with two visually distinct plotted graphs (light & dark)
    for dark_mode in (False, True):
        g_lin = _render_ui_frame(["Which equation matches the graph below?"], dark=dark_mode, graph="linear")
        g_par = _render_ui_frame(["Which equation matches the graph below?"], dark=dark_mode, graph="parabola")
        det_g = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
        r_lin = det_g.evaluate_frame(g_lin)
        r_par = det_g.evaluate_frame(g_par)
        crop_info = (
            f"{r_par.upload_width}x{r_par.upload_height} ({len(r_par.cropped_jpeg_bytes or b'')/1024:.1f}KB)"
            if r_par.should_process
            else f"{r_lin.upload_width}x{r_lin.upload_height} / none"
        )
        tight_crop = (
            r_lin.upload_width is not None
            and r_lin.upload_height is not None
            and r_par.upload_width is not None
            and r_par.upload_height is not None
            and (r_lin.upload_width * r_lin.upload_height) < (1280 * 720)
            and (r_par.upload_width * r_par.upload_height) < (1280 * 720)
        )
        records.append(MatrixRecord(
            scenario=f"5_two_graphs_dark={dark_mode}",
            expected="BOTH_SEND",
            actual=f"lin={r_lin.should_process}, par={r_par.should_process} ({r_par.reason})",
            ocr_summary=f"pdist={r_par.dedup_phash_distance} fig=({r_lin.has_visual_figure},{r_par.has_visual_figure})",
            crop_info=crop_info,
            passed=(
                r_lin.should_process
                and r_par.should_process
                and r_lin.has_visual_figure
                and r_par.has_visual_figure
                and tight_crop
            ),
        ))

    # 5b. Unlabeled diagram/graph swap ("Find the value of x." with no "graph" keyword)
    def make_diagram_slide(kind: str) -> bytes:
        img = Image.new("RGB", (1920, 1080), (246, 247, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 1920, 80], fill=(222, 226, 234))
        d.rectangle([0, 1032, 1920, 1080], fill=(222, 226, 234))
        d.text((240, 180), "Find the value of x.", fill=(22, 24, 28), font=ImageFont.load_default(size=28))
        if kind == "triangle":
            d.polygon([(300, 620), (750, 620), (300, 320)], outline=(30, 80, 180), width=4)
            d.text((260, 460), "6", fill=(22, 24, 28), font=ImageFont.load_default(size=24))
            d.text((510, 635), "8", fill=(22, 24, 28), font=ImageFont.load_default(size=24))
            d.text((540, 440), "x", fill=(22, 24, 28), font=ImageFont.load_default(size=24))
        else:
            d.ellipse([320, 300, 720, 700], outline=(200, 40, 40), width=4)
            d.line([(520, 500), (720, 500)], fill=(30, 30, 30), width=3)
            d.text((610, 470), "x = ?", fill=(22, 24, 28), font=ImageFont.load_default(size=24))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    diag_a = make_diagram_slide("triangle")
    diag_b = make_diagram_slide("circle")
    det_diag = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
    rd_a = det_diag.evaluate_frame(diag_a)
    rd_b = det_diag.evaluate_frame(diag_b)
    records.append(MatrixRecord(
        scenario="5b_unlabeled_diagram_swap",
        expected="BOTH_SEND",
        actual=f"tri={rd_a.should_process}, cir={rd_b.should_process} ({rd_b.reason})",
        ocr_summary=f"pdist={rd_b.dedup_phash_distance} fig=({rd_a.has_visual_figure},{rd_b.has_visual_figure})",
        crop_info=f"{rd_b.upload_width}x{rd_b.upload_height} ({len(rd_b.cropped_jpeg_bytes or b'')/1024:.1f}KB)" if rd_b.should_process else "none",
        passed=(
            rd_a.should_process
            and rd_b.should_process
            and rd_a.has_visual_figure
            and rd_b.has_visual_figure
        ),
    ))

    # 6a. Two-question scrollable page: Q1+Q2 -> Q2+Q3 (after 2.0s retrigger cooldown)
    scroll_now = 100.0
    p12 = _render_ui_frame(["Question 1: What is 2 + 2?", "A. 3", "B. 4", "", "Question 2: What is 5 * 5?", "A. 20", "B. 25"])
    p23 = _render_ui_frame(["Question 2: What is 5 * 5?", "A. 20", "B. 25", "", "Question 3: What is 9 * 9?", "A. 72", "B. 81"])
    det_s1 = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr, clock=lambda: scroll_now)
    r12 = det_s1.evaluate_frame(p12)
    scroll_now = 102.5
    r23 = det_s1.evaluate_frame(p23)
    tight_6a = (
        r23.upload_width is not None
        and r23.upload_height is not None
        and (r23.upload_width * r23.upload_height) < (1280 * 720)
    )
    records.append(MatrixRecord(
        scenario="6a_scroll_q1q2_to_q2q3",
        expected="BOTH_SEND",
        actual=f"r12={r12.should_process}, r23={r23.should_process} ({r23.reason})",
        ocr_summary=f"pdist={r23.dedup_phash_distance}",
        crop_info=f"{r23.upload_width}x{r23.upload_height} ({len(r23.cropped_jpeg_bytes or b'')/1024:.1f}KB)" if r23.should_process else "none",
        passed=(r12.should_process and r23.should_process and tight_6a),
    ))

    # 6b. Partial scroll where Q1 stays at top and Q2 newly appears at bottom
    p_top = _render_ui_frame(["Question 1: What is 2 + 2?", "A. 3", "B. 4"])
    p_top_plus_q2 = _render_ui_frame(["Question 1: What is 2 + 2?", "A. 3", "B. 4", "", "Question 2: What is 5 * 5?", "A. 20", "B. 25"])
    det_s2 = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
    rs1 = det_s2.evaluate_frame(p_top)
    rs2 = det_s2.evaluate_frame(p_top_plus_q2)
    tight_6b = (
        rs2.upload_width is not None
        and rs2.upload_height is not None
        and (rs2.upload_width * rs2.upload_height) < (1280 * 720)
    )
    records.append(MatrixRecord(
        scenario="6b_scroll_q1_reveals_q2",
        expected="BOTH_SEND",
        actual=f"rs1={rs1.should_process}, rs2={rs2.should_process} ({rs2.reason})",
        ocr_summary=f"pdist={rs2.dedup_phash_distance} sim={rs2.dedup_similarity}",
        crop_info=f"{rs2.upload_width}x{rs2.upload_height} ({len(rs2.cropped_jpeg_bytes or b'')/1024:.1f}KB)" if rs2.should_process else "none",
        passed=(rs1.should_process and rs2.should_process and tight_6b),
    ))

    # 6c. Short 1-line equation transition on 1920x1080 (only 3 changed 32x32 tiles vs min_tiles=4)
    short_now = 100.0
    s_q10 = _render_ui_frame(["Question 10: What is 10 + 10?"])
    s_q11 = _render_ui_frame(["Question 11: What is 11 + 11?"])
    det_s3 = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr, clock=lambda: short_now)
    rs10 = det_s3.evaluate_frame(s_q10)
    short_now = 103.0
    rs11 = det_s3.evaluate_frame(s_q11)
    records.append(MatrixRecord(
        scenario="6c_short_1line_swap_3tiles",
        expected="BOTH_SEND",
        actual=f"q10={rs10.should_process}, q11={rs11.should_process} ({rs11.reason})",
        ocr_summary=f"min_tiles={det_cfg.text_detail_min_tiles}",
        crop_info=f"{rs11.upload_width}x{rs11.upload_height}" if rs11.should_process else "none",
        passed=(rs10.should_process and rs11.should_process),
    ))

    # 6d. Unnumbered scroll where Q1 stays at top and Q2 appears below (after cooldown)
    unnum_now = 100.0
    u_top = _render_ui_frame(["What is 2 + 2?", "A. 3", "B. 4"])
    u_top_q2 = _render_ui_frame(["What is 2 + 2?", "A. 3", "B. 4", "", "What is 5 * 5?", "A. 20", "B. 25"])
    det_s4 = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr, clock=lambda: unnum_now)
    ru1 = det_s4.evaluate_frame(u_top)
    unnum_now = 101.5
    ru2 = det_s4.evaluate_frame(u_top_q2)
    records.append(MatrixRecord(
        scenario="6d_unnumbered_q1_reveals_q2",
        expected="BOTH_SEND",
        actual=f"ru1={ru1.should_process}, ru2={ru2.should_process} ({ru2.reason})",
        ocr_summary=f"pdist={ru2.dedup_phash_distance} sim={ru2.dedup_similarity}",
        crop_info=f"{ru2.upload_width}x{ru2.upload_height}" if ru2.should_process else "none",
        passed=(ru1.should_process and ru2.should_process),
    ))

    # 7. Non-question transitions
    det_ui = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
    for ui_name, ui_lines in (
        ("7a_loading", ["Loading question 4 of 20...", "Please wait"]),
        ("7b_confirm_modal", ["Are you sure you want to submit your exam?"]),
        ("7c_blank", []),
        ("7d_settings_menu", ["Settings", "1) Home", "2) Display", "3) Audio"]),
    ):
        ui_res = det_ui.evaluate_frame(_render_ui_frame(ui_lines))
        records.append(MatrixRecord(
            scenario=ui_name,
            expected="SKIP",
            actual=f"{'SEND' if ui_res.should_process else 'SKIP'} ({ui_res.reason})",
            ocr_summary=f"conf={ui_res.confidence:.2f} {ui_res.raw_text.replace(chr(10), ' | ')[:40]}",
            crop_info="none",
            passed=(not ui_res.should_process),
        ))

    # 8a. Fault injection: 429 releases reservation and retries
    attempts = 0

    def fault_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    llm_cfg = LLMConfig(
        endpoint="https://llm.example.com/v1/chat/completions",
        model="test",
        max_retries=0,
        rate_limit_backoff_base=0.1,
    )
    q_fault = _render_ui_frame(["Question 1: What is the slope of this line?"])
    repo = InMemoryQuestionRepository()
    metrics = MetricsRegistry()
    async with MultimodalLLMClient(llm_cfg, "Answer.", metrics=metrics, transport=httpx.MockTransport(fault_handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(det_cfg, ocr_engine=shared_rapidocr),
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=llm_cfg.model,
        )
        await worker.process_one(1, q_fault)
        await asyncio.sleep(0.15)
        await worker.process_one(2, q_fault)
    latest = repo.get_latest_completed()
    records.append(MatrixRecord(
        scenario="8a_fault_429_retry",
        expected="RETRY_OK",
        actual=f"attempts={attempts}, ans={latest.answer_text if latest else None}",
        ocr_summary=f"rate_limited={metrics.llm_rate_limited}",
        crop_info="ok",
        passed=(attempts == 2 and latest is not None and latest.answer_text == "4"),
    ))

    # 8b. Rapid superseding frame does not poison dedup
    q0 = _render_ui_frame(["Question 10: What is the capital of Japan?", "A. Kyoto", "B. Tokyo"], dark=False)
    q1 = _render_ui_frame(["Question 11: Calculate the derivative of x^3 + 2x.", "A. 3x^2 + 2", "B. 3x^2"], dark=True)
    q2 = _render_ui_frame(["Question 12: Which protocol resolves IP addresses to MAC addresses?", "A. DNS", "B. ARP"], dark=False, card_bg=(255, 255, 255))
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    sent_q: list[int] = []

    async def sup_handler(req: httpx.Request) -> httpx.Response:
        sent_q.append(len(sent_q) + 1)
        if len(sent_q) == 1:
            first_started.set()
            await release_first.wait()
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with MultimodalLLMClient(llm_cfg, "Answer.", transport=httpx.MockTransport(sup_handler)) as client:
        worker2 = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(det_cfg, ocr_engine=shared_rapidocr),
            llm_client=client,
            repository=InMemoryQuestionRepository(),
            metrics=MetricsRegistry(),
            model_name=llm_cfg.model,
        )
        task = asyncio.create_task(worker2.run())
        await asyncio.sleep(0)
        try:
            await worker2.process_one(1, q0)
            await asyncio.wait_for(first_started.wait(), timeout=1.0)
            await worker2.process_one(2, q1)
            await worker2.process_one(3, q2)
            release_first.set()
            for _ in range(50):
                if len(sent_q) >= 2:
                    break
                await asyncio.sleep(0.02)
            # Revisiting displaced q1 must still send
            await worker2.process_one(4, q1)
            for _ in range(50):
                if len(sent_q) >= 3:
                    break
                await asyncio.sleep(0.02)
        finally:
            release_first.set()
            worker2.stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    records.append(MatrixRecord(
        scenario="8b_supersede_no_poison",
        expected="3_SENDS",
        actual=f"sends={len(sent_q)}, dropped={worker2._metrics.submissions_superseded}",
        ocr_summary="displaced q1 re-accepted",
        crop_info="ok",
        passed=(len(sent_q) == 3 and worker2._metrics.submissions_superseded == 1),
    ))

    # 8c. White card (#FFFFFF) on #F2F4F7 page: pure-text MCQ -> text_only, with graph -> vision
    def _make_card_slide(*, with_graph: bool) -> bytes:
        cimg = Image.new("RGB", (1920, 1080), (242, 244, 247))
        cd = ImageDraw.Draw(cimg)
        cd.rectangle([0, 0, 1920, 80], fill=(222, 225, 230))
        cd.rectangle([0, 1032, 1920, 1080], fill=(32, 36, 44))
        cd.rectangle([148, 128, 1772, 952], fill=(224, 228, 235))
        cd.rectangle([140, 120, 1764, 944], fill=(255, 255, 255), outline=(200, 206, 218), width=2)
        cfont = ImageFont.load_default(size=28)
        cd.text((200, 175), "Question 15: Which equation matches the relationship?", fill=(22, 24, 28), font=cfont)
        if with_graph:
            cd.line([(240, 560), (760, 560)], fill=(70, 75, 85), width=2)
            cd.line([(500, 260), (500, 620)], fill=(70, 75, 85), width=2)
            cd.line([(280, 590), (720, 300)], fill=(210, 45, 45), width=4)
        else:
            for idx, opt in enumerate(("A. TCP", "B. UDP", "C. ARP", "D. DNS")):
                oy1 = 250 + idx * 92
                cd.rectangle([200, oy1, 1000, oy1 + 68], fill=(255, 255, 255), outline=(205, 210, 220), width=2)
                cd.ellipse([226, oy1 + 22, 250, oy1 + 46], outline=(120, 130, 145), width=2)
                cd.text((272, oy1 + 18), opt, fill=(22, 24, 28), font=cfont)
        cd.rectangle([1540, 860, 1710, 916], fill=(37, 99, 235))
        cd.text((1592, 874), "Next", fill=(255, 255, 255), font=cfont)
        cbuf = io.BytesIO()
        cimg.save(cbuf, format="JPEG", quality=90)
        return cbuf.getvalue()

    card_text_res = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr).evaluate_frame(
        _make_card_slide(with_graph=False)
    )
    card_graph_res = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr).evaluate_frame(
        _make_card_slide(with_graph=True)
    )
    card_text_ok, _ = evaluate_text_only_safety(
        card_text_res.raw_text,
        has_visual_figure=card_text_res.has_visual_figure,
        ocr_score=card_text_res.ocr_weighted_score or card_text_res.ocr_mean_score,
        min_ocr_score=0.84,
        figure_detail=card_text_res.figure_detail,
    )
    card_graph_ok, card_graph_reason = evaluate_text_only_safety(
        card_graph_res.raw_text,
        has_visual_figure=card_graph_res.has_visual_figure,
        ocr_score=card_graph_res.ocr_weighted_score or card_graph_res.ocr_mean_score,
        min_ocr_score=0.84,
        figure_detail=card_graph_res.figure_detail,
    )
    records.append(MatrixRecord(
        scenario="8c_white_card_text_vs_graph",
        expected="TEXT+GRAPH",
        actual=f"text_fig={card_text_res.has_visual_figure}, graph_fig={card_graph_res.has_visual_figure} ({card_graph_reason})",
        ocr_summary=f"text_only={card_text_ok}, graph_vision={not card_graph_ok}",
        crop_info=f"{card_graph_res.upload_width}x{card_graph_res.upload_height}",
        passed=(
            card_text_res.should_process
            and not card_text_res.has_visual_figure
            and card_text_ok
            and card_graph_res.should_process
            and card_graph_res.has_visual_figure
            and not card_graph_ok
        ),
    ))

    _print_records(records)
    failures = [r.scenario for r in records if not r.passed]
    assert not failures, f"Failed behavior scenarios: {failures}"
