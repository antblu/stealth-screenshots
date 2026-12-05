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
from app.detection.ocr import RapidOcrEngine
from app.detection.state import QuestionDetector
from app.detection.visual import decode_jpeg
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
async def test_exam_matrix_formats_and_layouts(
    monkeypatch: pytest.MonkeyPatch, shared_rapidocr: RapidOcrEngine
) -> None:
    """Verify question formats (light & dark) and fullscreen/sidebar layouts end to end."""
    det_cfg = _load_prod_detection_config(monkeypatch, settle_seconds=0.0, stability_frames=1)
    llm_cfg = LLMConfig(endpoint="https://llm.example.com/v1/chat/completions", model="test", max_retries=0)
    records: list[MatrixRecord] = []

    async def eval_single(name: str, frame: bytes, *, expected_send: bool) -> tuple[MatrixRecord, bytes | None]:
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

        detector = QuestionDetector(det_cfg, ocr_engine=shared_rapidocr)
        res = detector.evaluate_frame(frame)
        payload_bytes: bytes | None = None
        if res.should_process:
            payload_bytes = res.cropped_jpeg_bytes or frame
            async with MultimodalLLMClient(llm_cfg, "Answer.", transport=httpx.MockTransport(handler)) as client:
                await client.answer_question(payload_bytes, image_media_type=res.upload_media_type)
            crop_info = f"{res.upload_width}x{res.upload_height} ({len(payload_bytes)/1024:.1f}KB)"
        else:
            crop_info = "none (0.0KB)"
        passed = res.should_process == expected_send
        if name in ("1a_colon_mcq_light", "1c_true_false_light") and res.has_visual_figure:
            passed = False
        if name == "1e_math_symbolic" and res.should_process:
            assert res.upload_width is not None and res.upload_height is not None
            if (res.upload_width * res.upload_height) >= (1280 * 720):
                passed = False
        rec = MatrixRecord(
            scenario=name,
            expected="SEND" if expected_send else "SKIP",
            actual=f"{'SEND' if res.should_process else 'SKIP'} ({res.reason})",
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

    # 3. Moving countdown timer in 3 different corners
    for corner_name, coords in (
        ("top_right", (1680, 120)),
        ("bottom_left", (80, 930)),
        ("top_center", (910, 110)),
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

    _print_records(records)
    failures = [r.scenario for r in records if not r.passed]
    assert not failures, f"Failed behavior scenarios: {failures}"
