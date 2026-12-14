"""Tests for visual analysis, question classification, stability, and deduplication."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from app.config import DetectionConfig
from app.detection.classifier import classify_question, evaluate_text_only_safety
from app.detection.similarity import DuplicateDetector, normalize_text, text_similarity
from app.detection.state import QuestionDetector
from app.detection.visual import compute_phash, compute_ssim, decode_jpeg, hamming_distance, to_normalized_gray
from tests.conftest import FakeOcrEngine, make_question_jpeg


def test_phash_and_ssim_detect_visual_change() -> None:
    jpg_a = make_question_jpeg(["What is the boiling point of water?"])
    jpg_b = make_question_jpeg(["What is the boiling point of water?"])
    jpg_c = make_question_jpeg(
        ["Calculate the derivative of x^3 + 2x^2.", "A) 3x^2 + 4x", "B) x^2 + 2x"],
        bg_color=(30, 35, 50),
        fg_color=(240, 240, 240),
        header_color=(180, 60, 60),
    )

    img_a = decode_jpeg(jpg_a)
    img_b = decode_jpeg(jpg_b)
    img_c = decode_jpeg(jpg_c)
    assert img_a is not None and img_b is not None and img_c is not None

    assert hamming_distance(compute_phash(img_a), compute_phash(img_b)) == 0
    assert compute_ssim(to_normalized_gray(img_a), to_normalized_gray(img_b)) > 0.99
    assert compute_ssim(to_normalized_gray(img_a), to_normalized_gray(img_c)) < 0.90


def test_question_classifier() -> None:
    q1 = classify_question("What is the capital of France? A) Paris B) London")
    assert q1.is_question is True
    assert q1.confidence >= 0.7

    q2 = classify_question("Solve for x: 2x + 5 = 15")
    assert q2.is_question is True

    non_q = classify_question("Welcome to Chapter 3.")
    assert non_q.is_question is False

    assert classify_question("Match each term with its definition.").is_question
    assert classify_question("Indicate your selections on the solar system graphic.").is_question
    assert classify_question("Please choose the object with the greatest mass.").is_question
    assert not classify_question("Please select an answer.").is_question
    statement = classify_question("Q07/20\nWater boils at a lower temperature at high altitude.")
    assert statement.is_question and statement.number == "7"
    assert not classify_question("Question 7\nNext\nTime remaining: 05:42").is_question


@pytest.mark.parametrize("text", [
    "1) Partition the new disk.\n2) Extend the logical volume and grow the ext4 filesystem.",
    "Fix the broken unit file and enable the service at boot.",
    "Create the user buildbot and configure the sudoers drop-in.",
    "Harden /etc/ssh/sshd_config and configure firewalld rules.",
    "PBQ 4\nUsing the provided VM, complete the tasks in the instructions.",
    "Make the required changes.\nFix the issue.\n[student@vm ~]$",
    "In the provided VM, /srv/archive must be mounted at boot.",
])
def test_pbq_instructions_are_detected_and_require_a_screenshot(text: str) -> None:
    result = classify_question(text)
    assert result.is_question and result.is_pbq
    assert evaluate_text_only_safety(text, has_visual_figure=False, ocr_score=0.99) == (
        False, "performance_based_task"
    )


def test_linux_terminal_without_a_task_is_ignored_and_linux_mcq_can_use_text() -> None:
    terminal = "Ubuntu 24.04 LTS\nstudent@vm:~$ lsblk\nNAME MAJ:MIN RM SIZE RO TYPE\nstudent@vm:~$"
    assert not classify_question(terminal).is_question
    assert not classify_question("Performance-based question\nLinux terminal\nNext").is_question

    mcq = "Create a user with no login shell. Which command does this?\nA. useradd\nB. usermod"
    result = classify_question(mcq)
    assert result.is_question and not result.is_pbq
    assert evaluate_text_only_safety(mcq, has_visual_figure=False, ocr_score=0.99) == (True, None)


def test_text_normalization_and_similarity() -> None:
    a = normalize_text("Question 1:  What is 2 + 2?\n")
    b = normalize_text("question 1: what is 2 + 2?")
    assert a == b
    assert text_similarity(a, b) == 100.0


def test_unconventional_assessment_prompts() -> None:
    prompts = [
        "Kindly specify the unit.",
        "You are asked to determine the largest value.",
        "You are to decide whether the results agree.",
        "Your task is to complete the circuit.",
        "Can you identify the organism.",
        "Would you expect the reaction to reverse.",
        "Click on the part of the diagram that stores energy.",
        "Tap each object that reflects light.",
        "Mark the location of the epicenter.",
        "Point to the feature that blocks the flow.",
        "Place a marker where the lines meet.",
        "Check every statement that applies.",
        "Drop each label onto its region.",
        "Reorder the tiles so that the pattern repeats.",
        "Cite evidence for the author's conclusion.",
        "Quote a detail that shows the speaker's attitude.",
        "Using the graph,\nestimate the peak value.",
        "Given the information below, determine the velocity.",
        "From the data shown, deduce the relationship.",
        "With reference to the excerpt, assess the claim.",
        "Plot the ordered pair shown above.",
        "Shade the region where the curves overlap.",
        "Supply the missing value.",
        "Account for the difference between the readings.",
        "Formulate a claim about population growth.",
        "The figure that completes the series is shown below.",
        "A valid counterexample would be an instance of this rule failing.",
        "All of the following are true except the statement about speed.",
        "Please\nindicate which objects are moons.",
    ]
    for prompt in prompts:
        result = classify_question(prompt)
        assert result.is_question, prompt
        assert "interrogative_or_directive" in result.reasons, prompt


def test_assessment_context_requires_additional_evidence() -> None:
    for clue in (
        "Consider the case where the object moves freely.",
        "According to the passage, the population increased.",
        "You may select up to four objects.",
        "Give your answer to the nearest tenth.",
        "Show how you arrived at your answer.",
        "Choose a response for each statement.",
    ):
        assert not classify_question(clue).is_question, clue
        assert "assessment_context" in classify_question(clue).reasons, clue
        assert classify_question(f"{clue}\nHow far did the object travel?").is_question, clue

    assert not classify_question("Click Next\nPlease select an answer").is_question


def test_fuzzy_dedup_keeps_similar_questions_with_different_numbers_or_qualifiers() -> None:
    dedup = DuplicateDetector(similarity_threshold=85)
    first = normalize_text("Which of the following numbers is divisible by 7 without a remainder?")
    dedup.record(first)
    assert dedup.is_duplicate(first)
    assert not dedup.is_duplicate(first.replace("7", "8"))
    assert not dedup.is_duplicate(first.replace("is divisible", "is not divisible"))


def test_returning_to_an_earlier_question_is_deduplicated_across_window() -> None:
    first, second = "Question 1: What is 2 + 2?", "Question 2: What is 3 + 3?"
    engine = Mock()
    engine.extract_text.side_effect = [first, second, first, first]
    detector = QuestionDetector(DetectionConfig(visual_change_detection=False), ocr_engine=engine)
    first_frame, second_frame = [make_question_jpeg([text]) for text in (first, second)]
    assert detector.evaluate_frame(first_frame).should_process
    assert detector.evaluate_frame(second_frame).should_process
    revisited = detector.evaluate_frame(first_frame)
    assert not revisited.should_process
    assert revisited.reason == "duplicate_question"
    assert revisited.is_duplicate
    assert detector.evaluate_frame(first_frame).is_duplicate


def test_unchanged_question_with_ocr_jitter_or_clock_is_deduplicated() -> None:
    base_text = "What is the boiling point of water at standard pressure?\n1:58 AM\nTime remaining: 05:42"
    jittered_text = "What is the boi1ing point of water at standard pressure\n1:59 AM\nTime remaining: 05:41"
    reordered_text = "A) Saturn\nB) Jupiter\nWhich planet has the most moons?"
    primary_text = "Which planet has the most moons?\nA) Saturn\nB) Jupiter"
    engine = Mock()
    engine.extract_text.side_effect = [
        base_text,
        jittered_text,
        base_text,
        primary_text,
        reordered_text,
    ]
    detector = QuestionDetector(DetectionConfig(visual_change_detection=False), ocr_engine=engine)
    frame = make_question_jpeg(["What is the boiling point of water?"])
    frame2 = make_question_jpeg(["Which planet has the most moons?", "A) Saturn", "B) Jupiter"], bg_color=(220, 230, 240))

    first = detector.evaluate_frame(frame)
    assert first.should_process is True
    assert "1:58" not in first.normalized_text
    assert "05:42" not in first.normalized_text

    second = detector.evaluate_frame(frame)
    assert second.should_process is False
    assert second.reason == "duplicate_question"
    assert second.is_duplicate is True

    third = detector.evaluate_frame(frame)
    assert third.should_process is False
    assert third.is_duplicate is True

    fourth = detector.evaluate_frame(frame2)
    assert fourth.should_process is True

    fifth = detector.evaluate_frame(frame2)
    assert fifth.should_process is False
    assert fifth.reason == "duplicate_question"
    assert fifth.is_duplicate is True


def test_small_digit_change_reaches_ocr_even_when_global_view_is_similar() -> None:
    common = [
        "Learning portal     Dashboard     Practice assignment",
        "Unit 4 | Electricity and motion",
        "Check your answer and submit once finished",
    ]
    prompts = [f"Find the value when resistance equals {number} ohms." for number in (83, 84)]
    first, second = [
        make_question_jpeg(
            [*common, prompt, "A) 5    B) 10    C) 20    D) 40"],
            width=1920, height=1080,
        )
        for prompt in prompts
    ]
    engine = Mock()
    engine.extract_text.side_effect = prompts
    detector = QuestionDetector(
        DetectionConfig(
            stability_frames=2,
            settle_seconds=0.0,
            retrigger_cooldown_seconds=0.0,
            text_detail_min_tiles=1,
        ),
        ocr_engine=engine,
    )

    assert detector.evaluate_frame(first).reason == "awaiting_stability"
    assert detector.evaluate_frame(first).should_process
    assert detector.evaluate_frame(second).reason == "awaiting_stability"
    result = detector.evaluate_frame(second)
    assert result.should_process


def test_detector_stability_and_deduplication() -> None:
    q1_jpg = make_question_jpeg(["Question 1: What is 2 + 2?"], bg_color=(250, 250, 250), header_color=(30, 80, 160))
    q1_recolored_jpg = make_question_jpeg(
        ["Question 1: What is 2 + 2?", "Select one option below."],
        bg_color=(35, 40, 55),
        fg_color=(240, 240, 240),
        header_color=(180, 60, 60),
    )
    q2_jpg = make_question_jpeg(
        ["Question 2: What is 5 * 6?", "A) 25", "B) 30", "C) 35"],
        bg_color=(245, 245, 230),
        header_color=(20, 120, 70),
    )

    ocr = FakeOcrEngine(
        mapping={
            248: "Question 1: What is 2 + 2?",
            218: "Question 1: What is 2 + 2?",
            119: "Question 2: What is 5 * 6?",
        },
        default_text="Question 1: What is 2 + 2?",
    )
    # Build exact mean->text mapping from decoded images
    for jpg, txt in [
        (q1_jpg, "Question 1: What is 2 + 2?"),
        (q1_recolored_jpg, "Question 1: What is 2 + 2?"),
        (q2_jpg, "Question 2: What is 5 * 6?"),
    ]:
        img = decode_jpeg(jpg)
        assert img is not None
        ocr.mapping[int(img.mean())] = txt

    cfg = DetectionConfig(
        stability_frames=2,
        settle_seconds=0.0,
        text_similarity_threshold=85.0,
        visual_change_phash_threshold=64,
        crop_before_ocr=False,
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr)

    # Frame 1 of Q1: awaits stability
    r1 = detector.evaluate_frame(q1_jpg)
    assert r1.should_process is False
    assert r1.reason == "awaiting_stability"

    # Frame 2 of Q1: stable -> triggers!
    r2 = detector.evaluate_frame(q1_jpg)
    assert r2.should_process is True
    assert r2.reason == "new_question_detected"

    # Frame 3 of Q1: same scene -> skipped without re-running OCR
    prev_ocr_calls = ocr.calls
    r3 = detector.evaluate_frame(q1_jpg)
    assert r3.should_process is False
    assert r3.reason == "scene_already_triggered"
    assert ocr.calls == prev_ocr_calls

    # Visually different rendering of Q1 -> reaches stability, caught by deduplication
    assert detector.evaluate_frame(q1_recolored_jpg).reason == "awaiting_stability"
    r4 = detector.evaluate_frame(q1_recolored_jpg)
    assert r4.should_process is False
    assert r4.reason == "duplicate_question"
    assert r4.is_duplicate is True

    # New question Q2 -> reaches stability and triggers
    assert detector.evaluate_frame(q2_jpg).reason == "awaiting_stability"
    r5 = detector.evaluate_frame(q2_jpg)
    assert r5.should_process is True
    assert r5.reason == "new_question_detected"


def test_rapidocr_extracts_clean_question_text() -> None:
    from app.detection.ocr import RapidOcrEngine

    jpg = make_question_jpeg(
        ["Question 1: What is the capital of France?", "A) Berlin", "B) Paris"]
    )
    img = decode_jpeg(jpg)
    assert img is not None

    engine = RapidOcrEngine()
    text = engine.extract_text(img)
    assert "capital of France" in text
    assert "Paris" in text


def test_identical_visual_frames_skip_repeated_decode_and_ssim(monkeypatch) -> None:
    from app.detection import state, visual

    image = make_question_jpeg(["What is the capital of France?"])
    # A JPEG comment changes the bytes while leaving the pixels alone.
    with_comment = image[:2] + b"\xff\xfe\x00\x03x" + image[2:]
    ocr = FakeOcrEngine(default_text="What is the capital of France?")
    detector = QuestionDetector(DetectionConfig(stability_check=False), ocr_engine=ocr)
    assert detector.evaluate_frame(image).should_process

    def unexpected_analysis(*args):
        raise AssertionError("Repeated frame ran expensive visual analysis")

    monkeypatch.setattr(visual, "compute_ssim", unexpected_analysis)
    assert detector.evaluate_frame(with_comment).reason == "scene_already_triggered"
    monkeypatch.setattr(state, "decode_jpeg", unexpected_analysis)
    assert detector.evaluate_frame(with_comment).reason == "scene_already_triggered"
    assert ocr.calls == 1


def test_detector_catches_localized_quiz_question_change() -> None:
    """Simulate a browser quiz where 80% of the page is static and only the question changes."""
    shared_header = [
        "Browser Tabs | Bookmarks | Training Portal | User Dashboard",
        "Linux and Bash Quiz - Systems Applications",
    ]
    q1 = make_question_jpeg(
        shared_header + ["Question 1/10: How do I terminate a running process?", "A) ctrl-c  B) ctrl-z"]
    )
    q2 = make_question_jpeg(
        shared_header + ["Question 2/10: Which command prints environment variables?", "A) env  B) pwd"]
    )

    detector = QuestionDetector(DetectionConfig(stability_frames=2, settle_seconds=0.0))

    assert detector.evaluate_frame(q1).reason == "awaiting_stability"
    assert detector.evaluate_frame(q1).should_process is True
    assert detector.evaluate_frame(q1).reason == "scene_already_triggered"

    # Transition to Question 2 on the same browser template must trigger!
    assert detector.evaluate_frame(q2).reason == "awaiting_stability"
    r2 = detector.evaluate_frame(q2)
    assert r2.should_process is True
    assert r2.reason == "new_question_detected"


def test_detector_crops_roi_and_returns_cropped_jpeg() -> None:
    from app.config import CropConfig

    jpg = make_question_jpeg(
        ["Question 1: What is 2 + 2?", "A) 3", "B) 4"],
        width=1000,
        height=500,
    )
    ocr = FakeOcrEngine(default_text="Question 1: What is 2 + 2?")
    cfg = DetectionConfig(
        stability_check=True,
        stability_frames=2,
        settle_seconds=0.0,
        crop=CropConfig(left=0.26, top=0.06, right=0.74, bottom=1.0),
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr)

    r1 = detector.evaluate_frame(jpg)
    assert r1.should_process is False
    assert r1.reason == "awaiting_stability"

    r2 = detector.evaluate_frame(jpg)
    assert r2.should_process is True
    assert r2.cropped_jpeg_bytes is not None

    cropped_img = decode_jpeg(r2.cropped_jpeg_bytes)
    assert cropped_img is not None
    assert cropped_img.shape[:2] == (470, 480)


def test_detector_downscales_large_cropped_image() -> None:
    from app.config import CropConfig

    jpg = make_question_jpeg(
        ["Question 1: What is 2 + 2?", "A) 3", "B) 4"],
        width=2400,
        height=1600,
    )
    ocr = FakeOcrEngine(default_text="Question 1: What is 2 + 2?")
    cfg = DetectionConfig(
        stability_check=False,
        crop=CropConfig(
            left=0.25,
            top=0.0,
            right=0.75,
            bottom=1.0,
            max_dim=1024,
            jpeg_quality=75,
        ),
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr)
    result = detector.evaluate_frame(jpg)
    assert result.should_process is True
    assert result.cropped_jpeg_bytes is not None
    assert len(result.cropped_jpeg_bytes) < len(jpg)

    out_img = decode_jpeg(result.cropped_jpeg_bytes)
    assert out_img is not None
    assert max(out_img.shape[:2]) == 1024


def test_settle_window_requires_both_stability_frames_and_settle_seconds() -> None:
    now = 100.0
    jpg = make_question_jpeg(["What is the slope of this graph?"])
    ocr = FakeOcrEngine(default_text="What is the slope of this graph?")
    detector = QuestionDetector(
        DetectionConfig(adaptive_settle=False), ocr_engine=ocr, clock=lambda: now
    )

    # First 4 frames arrive before settle_seconds (1.0s) has elapsed
    for offset in (0.0, 0.25, 0.50, 0.75):
        now = 100.0 + offset
        res = detector.evaluate_frame(jpg)
        assert res.should_process is False
        assert res.reason == "awaiting_stability"

    # Once both >= 4 frames and >= 1.0s elapsed, OCR triggers
    now = 101.0
    res = detector.evaluate_frame(jpg)
    assert res.should_process is True
    assert res.settle_elapsed_ms == 1000.0

    # Also verify >= 1.0s with < 4 frames still awaits stability_frames
    now = 200.0
    detector2 = QuestionDetector(
        DetectionConfig(adaptive_settle=False), ocr_engine=ocr, clock=lambda: now
    )
    assert detector2.evaluate_frame(jpg).reason == "awaiting_stability"
    now = 202.0
    assert detector2.evaluate_frame(jpg).reason == "awaiting_stability"
    assert detector2.evaluate_frame(jpg).reason == "awaiting_stability"
    assert detector2.evaluate_frame(jpg).should_process is True


def test_ignore_regions_prevent_timer_from_resetting_settle_or_waking_idle_scene() -> None:
    import cv2

    now = 10.0
    base = make_question_jpeg(["Question 1: What is the velocity?"])
    base_img = decode_jpeg(base)
    assert base_img is not None

    def make_timer_frame(label: str) -> bytes:
        from app.detection.visual import encode_jpeg

        frame = base_img.copy()
        # Draw changing timer inside [0.75, 0.05, 0.98, 0.25]
        cv2.rectangle(frame, (610, 25), (780, 95), (240, 240, 240), -1)
        cv2.putText(frame, label, (620, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
        return encode_jpeg(frame, quality=90)

    ocr = FakeOcrEngine(default_text="Question 1: What is the velocity?")
    cfg = DetectionConfig(
        stability_frames=3,
        settle_seconds=0.5,
        retrigger_cooldown_seconds=1.0,
        ignore_regions=[(0.75, 0.05, 0.98, 0.25)],
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)

    for idx, dt in enumerate((0.0, 0.25, 0.50)):
        now = 10.0 + dt
        res = detector.evaluate_frame(make_timer_frame(f"05:{50 - idx}"))
        if idx < 2:
            assert res.reason == "awaiting_stability"
        else:
            assert res.should_process is True

    calls_after_trigger = ocr.calls
    # Even past cooldown, ticking timer inside ignore_regions must not wake OCR
    for idx in range(5):
        now = 12.0 + idx * 0.5
        res = detector.evaluate_frame(make_timer_frame(f"05:{40 - idx}"))
        assert res.reason == "scene_already_triggered"
    assert ocr.calls == calls_after_trigger


def test_single_tile_jitter_and_retrigger_cooldown_block_idle_wakeups() -> None:
    from app.detection.visual import encode_jpeg

    now = 50.0
    base = make_question_jpeg(["Question 1: Find the area of the triangle."])
    base_img = decode_jpeg(base)
    assert base_img is not None
    jitter_img = base_img.copy()
    jitter_img[305:312, 505:512] = 0  # Single 32x32 tile change (cursor blink)
    jitter_jpg = encode_jpeg(jitter_img, quality=90)

    ocr = FakeOcrEngine(default_text="Question 1: Find the area of the triangle.")
    cfg = DetectionConfig(
        stability_frames=2,
        settle_seconds=0.0,
        retrigger_cooldown_seconds=2.0,
        text_detail_min_tiles=2,
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)
    assert detector.evaluate_frame(base).reason == "awaiting_stability"
    assert detector.evaluate_frame(base).should_process is True
    calls = ocr.calls

    # Even after cooldown, single-tile cursor/jitter does not wake OCR
    now = 55.0
    assert detector.evaluate_frame(jitter_jpg).reason == "scene_already_triggered"
    assert ocr.calls == calls

    # Multi-tile localized change is suppressed during cooldown (< 2.0s), then wakes after cooldown
    multi_img = base_img.copy()
    multi_img[305:312, 100:115] = 0
    multi_img[305:312, 505:520] = 0
    multi_jpg = encode_jpeg(multi_img, quality=90)
    now = 50.5  # reset test clock reference via fresh detector with cooldown
    detector2 = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)
    now = 50.0
    assert detector2.evaluate_frame(base).reason == "awaiting_stability"
    assert detector2.evaluate_frame(base).should_process is True
    calls2 = ocr.calls
    now = 51.0  # within 2.0s cooldown -> blocked
    assert detector2.evaluate_frame(multi_jpg).reason == "scene_already_triggered"
    assert ocr.calls == calls2
    now = 52.5  # past 2.0s cooldown -> wakes
    assert detector2.evaluate_frame(multi_jpg).reason == "awaiting_stability"


def test_same_text_with_different_graph_is_not_deduped() -> None:
    import cv2
    import numpy as np
    from app.detection.visual import encode_jpeg

    def make_graph_slide(kind: str) -> bytes:
        img = np.full((600, 900, 3), 255, dtype=np.uint8)
        cv2.putText(
            img,
            "Which equation matches the graph below?",
            (60, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 20, 20),
            2,
        )
        cv2.line(img, (150, 350), (750, 350), (0, 0, 0), 2)
        cv2.line(img, (450, 150), (450, 550), (0, 0, 0), 2)
        if kind == "line":
            cv2.line(img, (200, 500), (700, 200), (200, 30, 30), 5)
        else:
            pts = np.array(
                [[x, int(450 - 0.004 * (x - 450) ** 2)] for x in range(250, 651, 10)],
                dtype=np.int32,
            )
            cv2.polylines(img, [pts], False, (30, 30, 200), 5)
        return encode_jpeg(img, quality=90)

    g1 = make_graph_slide("line")
    g2 = make_graph_slide("parabola")
    ocr = FakeOcrEngine(default_text="Which equation matches the graph below?")
    detector = QuestionDetector(
        DetectionConfig(stability_frames=1, settle_seconds=0.0, visual_change_phash_threshold=12),
        ocr_engine=ocr,
    )
    assert detector.evaluate_frame(g1).should_process is True
    assert detector.evaluate_frame(g2).should_process is True


def test_same_question_number_with_different_text_and_image_is_not_deduped() -> None:
    q4_a = make_question_jpeg(["Question 4: What is the derivative of x^2?"], bg_color=(250, 250, 250))
    q4_b = make_question_jpeg(
        ["Question 4: Explain how cellular respiration produces ATP.", "A) Glycolysis", "B) Osmosis"],
        bg_color=(30, 40, 55),
        fg_color=(240, 240, 240),
    )
    img_a = decode_jpeg(q4_a)
    img_b = decode_jpeg(q4_b)
    assert img_a is not None and img_b is not None
    ocr = FakeOcrEngine(
        mapping={
            int(img_a.mean()): "Question 4: What is the derivative of x^2?",
            int(img_b.mean()): "Question 4: Explain how cellular respiration produces ATP.",
        }
    )
    detector = QuestionDetector(
        DetectionConfig(stability_frames=1, settle_seconds=0.0, crop_before_ocr=False),
        ocr_engine=ocr,
    )
    assert detector.evaluate_frame(q4_a).should_process is True
    assert detector.evaluate_frame(q4_b).should_process is True


def test_classifier_rejects_ui_false_positives_and_preserves_terse_visual_questions() -> None:
    false_positives = [
        "Are you sure?",
        "Loading question 1 of 20...",
        "Select an option",
        "____",
        "1) Home\n2) Settings",
        "Main Menu\n1) Home\n2) Settings",
        "Show details",
        "Enter your username",
    ]
    for sample in false_positives:
        assert not classify_question(sample).is_question, sample

    valid_questions = [
        "What is the slope of this graph?",
        "Question 3\nFind the value of x.",
        "Which graph represents f(x)?",
        "The value of x is ____.",
        "Question: What is shown?",
    ]
    for sample in valid_questions:
        assert classify_question(sample).is_question, sample


def test_detect_content_bounds_preserves_graphs_on_light_and_dark_and_caps_max_dim() -> None:
    import cv2
    import numpy as np
    from app.config import CropConfig, UploadCropConfig
    from app.detection.visual import prepare_upload_image_details

    for bg, axis_color, curve_color in (
        ((255, 255, 255), (180, 180, 180), (200, 30, 30)),
        ((20, 24, 34), (90, 100, 120), (100, 220, 255)),
    ):
        img = np.full((1440, 2560, 3), bg, dtype=np.uint8)
        # Simulated browser chrome / taskbar inside ignore_regions
        cv2.rectangle(img, (0, 0), (2560, 80), (45, 45, 45), -1)
        cv2.rectangle(img, (0, 1360), (2560, 1440), (45, 45, 45), -1)
        # Graph axes + label inside content area
        cv2.putText(img, "What is the slope?", (500, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, curve_color, 3)
        cv2.line(img, (500, 750), (1600, 750), axis_color, 2)
        cv2.line(img, (1050, 400), (1050, 1100), axis_color, 2)
        cv2.line(img, (550, 1050), (1550, 450), curve_color, 4)

        data, media_type, _, out_w, out_h = prepare_upload_image_details(
            img,
            detection_crop=CropConfig(left=0.0, top=0.06, right=1.0, bottom=0.94),
            upload_crop=UploadCropConfig(mode="content", padding=0.04, max_dim=1280),
            ignore_regions=[(0.0, 0.0, 1.0, 0.06), (0.0, 0.94, 1.0, 1.0)],
        )
        assert data is not None
        assert media_type == "image/jpeg"
        assert max(out_w, out_h) <= 1280
        # Cropped tighter than full 2560x1440 while keeping graph proportions
        assert out_w > 600 and out_h > 400


def test_tesseract_preprocess_handles_dark_mode_without_otsu_dropout() -> None:
    import numpy as np
    from app.detection.ocr import TesseractOcrEngine

    dark_jpg = make_question_jpeg(
        ["Question 1: What is 2 + 2?"],
        width=600,
        height=300,
        bg_color=(20, 24, 34),
        fg_color=(235, 235, 235),
        header_color=(30, 40, 60),
    )
    dark_img = decode_jpeg(dark_jpg)
    assert dark_img is not None
    processed = TesseractOcrEngine().preprocess(dark_img)
    assert processed.ndim == 2
    # Inverted so background is light (> 127) and text is dark (< 127)
    assert float(np.median(processed)) > 127.0
    assert int(processed.min()) < 80
    # Upscaled 2x from 600px wide
    assert processed.shape == (600, 1200)


def test_adaptive_settle_uses_fast_mode_for_click_and_full_mode_for_scroll() -> None:
    now = 100.0
    q1 = make_question_jpeg(["Question 1: What is 2 + 2?"], bg_color=(255, 255, 255))
    q2 = make_question_jpeg(["Question 2: What is 3 + 3?"], bg_color=(220, 230, 240))
    q3 = make_question_jpeg(["Question 3: What is 4 + 4?"], bg_color=(190, 205, 225))
    q4 = make_question_jpeg(["Question 4: What is 5 + 5?"], bg_color=(160, 180, 205))
    imgs = {int(decode_jpeg(f).mean()): txt for f, txt in (
        (q1, "Question 1: What is 2 + 2?"),
        (q2, "Question 2: What is 3 + 3?"),
        (q3, "Question 3: What is 4 + 4?"),
        (q4, "Question 4: What is 5 + 5?"),
    )}
    cfg = DetectionConfig(
        adaptive_settle=True,
        fast_settle_seconds=0.45,
        fast_settle_frames=2,
        scroll_motion_frames=3,
        settle_seconds=1.0,
        stability_frames=4,
        crop_before_ocr=False,
    )
    detector = QuestionDetector(cfg, ocr_engine=FakeOcrEngine(mapping=imgs), clock=lambda: now)

    # Clean click (1 moving frame < 3): settles in fast mode (2 frames, 0.45s)
    r_click_1 = detector.evaluate_frame(q1)
    assert r_click_1.reason == "awaiting_stability"
    assert r_click_1.settle_mode == "fast"
    now = 100.45
    r_click_2 = detector.evaluate_frame(q1)
    assert r_click_2.should_process is True
    assert r_click_2.settle_mode == "fast"

    # Active scroll (3 consecutive changing frames): requires full scroll mode (4 frames, 1.0s)
    now = 105.0
    assert detector.evaluate_frame(q2).reason == "awaiting_stability"  # motion_frames=1
    now = 105.1
    assert detector.evaluate_frame(q3).reason == "awaiting_stability"  # motion_frames=2
    now = 105.2
    r_scroll_1 = detector.evaluate_frame(q4)  # motion_frames=3 -> scroll mode
    assert r_scroll_1.reason == "awaiting_stability"
    assert r_scroll_1.settle_mode == "scroll"
    now = 105.70  # >= 0.45s & 2 frames would have passed fast, but scroll needs 4 frames & 1.0s
    assert detector.evaluate_frame(q4).reason == "awaiting_stability"
    now = 106.25  # >= 1.0s, 3rd frame (< 4)
    assert detector.evaluate_frame(q4).reason == "awaiting_stability"
    now = 106.30  # 4th frame & >= 1.0s -> triggers!
    r_scroll_done = detector.evaluate_frame(q4)
    assert r_scroll_done.should_process is True
    assert r_scroll_done.settle_mode == "scroll"


def test_hot_tile_auto_masks_ticking_timer_and_stops_waking_ocr() -> None:
    import cv2
    from app.detection.visual import encode_jpeg

    now = 100.0
    base = make_question_jpeg(
        ["Question 1: Find the slope of the line."],
        width=1024,
        height=512,
    )
    base_img = decode_jpeg(base)
    assert base_img is not None

    def make_timer_tick(label: str) -> bytes:
        frame = base_img.copy()
        # Small localized timer strictly inside 1-2 tiles (row 5 in 512x512) outside ignore_regions
        cv2.rectangle(frame, (864, 164), (920, 186), (255, 255, 255), -1)
        cv2.putText(frame, label, (866, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)
        return encode_jpeg(frame, quality=92)

    ocr = FakeOcrEngine(default_text="Question 1: Find the slope of the line.")
    cfg = DetectionConfig(
        stability_frames=2,
        settle_seconds=0.0,
        retrigger_cooldown_seconds=0.0,
        text_detail_min_tiles=4,
        hot_tile_masking=True,
        hot_tile_trigger_count=3,
        hot_tile_window_seconds=10.0,
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)
    assert detector.evaluate_frame(base).reason == "awaiting_stability"
    assert detector.evaluate_frame(base).should_process is True
    assert not detector.state.dynamic_ignore_tiles

    # 3 ticks within 10s promote the timer tile(s) into dynamic_ignore_tiles
    for idx, label in enumerate(("05:59", "05:58", "05:57"), start=1):
        now = 100.0 + idx
        res = detector.evaluate_frame(make_timer_tick(label))
        if idx == 3:
            assert res.reason == "scene_already_triggered"

    assert len(detector.state.dynamic_ignore_tiles) >= 1
    assert len(detector.state.dynamic_ignore_tiles) <= 2

    # Subsequent ticks in that area must never wake OCR or reset stability
    ocr_calls_after_mask = ocr.calls
    for idx, label in enumerate(("05:56", "05:55", "05:54"), start=4):
        now = 100.0 + idx
        res = detector.evaluate_frame(make_timer_tick(label))
        assert res.reason == "scene_already_triggered"
    assert ocr.calls == ocr_calls_after_mask


def test_macro_scene_change_clears_dynamic_ignore_tiles_and_detects_new_question() -> None:
    import cv2
    from app.detection.visual import encode_jpeg

    now = 200.0
    q1 = make_question_jpeg(
        ["Question 1: What is 2 + 2?"],
        width=1024,
        height=512,
        bg_color=(255, 255, 255),
    )
    q1_img = decode_jpeg(q1)
    assert q1_img is not None

    def make_q1_timer(label: str) -> bytes:
        frame = q1_img.copy()
        cv2.rectangle(frame, (864, 164), (920, 186), (255, 255, 255), -1)
        cv2.putText(frame, label, (866, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)
        return encode_jpeg(frame, quality=92)

    q2 = make_question_jpeg(
        [
            "Question 2: Calculate the integral of 3x^2 from 0 to 2.",
            "A) 4    B) 6    C) 8    D) 12",
        ],
        width=1024,
        height=512,
        bg_color=(220, 230, 242),
    )
    q2_img = decode_jpeg(q2)
    assert q2_img is not None

    ocr = FakeOcrEngine(
        mapping={
            int(q1_img.mean()): "Question 1: What is 2 + 2?",
            int(q2_img.mean()): "Question 2: Calculate the integral of 3x^2 from 0 to 2.",
        }
    )
    cfg = DetectionConfig(
        stability_frames=2,
        settle_seconds=0.0,
        retrigger_cooldown_seconds=0.0,
        hot_tile_masking=True,
        hot_tile_trigger_count=3,
        crop_before_ocr=False,
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)
    assert detector.evaluate_frame(q1).reason == "awaiting_stability"
    assert detector.evaluate_frame(q1).should_process is True

    for idx, label in enumerate(("04:59", "04:58", "04:57"), start=1):
        now = 200.0 + idx
        detector.evaluate_frame(make_q1_timer(label))
    assert len(detector.state.dynamic_ignore_tiles) >= 1

    # Macro scene change (> 0.02 changed_fraction) clears dynamic_ignore_tiles
    now = 205.0
    assert detector.evaluate_frame(q2).reason == "awaiting_stability"
    assert not detector.state.dynamic_ignore_tiles
    assert not detector.state.hot_tile_history
    now = 205.25
    res2 = detector.evaluate_frame(q2)
    assert res2.should_process is True
    assert "Question 2" in res2.raw_text


def test_real_localized_change_across_four_or_more_tiles_triggers_with_default_threshold() -> None:
    import cv2
    from app.detection.visual import encode_jpeg

    now = 300.0
    shared = [
        "Learning Portal | Assessment Module",
        "Unit 3: Linear Equations and Graphs",
        "Use the coordinate plane below.",
    ]
    q1 = make_question_jpeg(
        [*shared, "Question 1: What is the y-intercept?", "A) 1   B) 2   C) 3   D) 4"],
        width=1280,
        height=720,
    )
    q1_img = decode_jpeg(q1)
    assert q1_img is not None

    # Change >= 4 tiles locally in the question/graph area while keeping >95% of slide identical
    q2_img = q1_img.copy()
    cv2.rectangle(q2_img, (40, 210), (1100, 320), (255, 255, 255), -1)
    cv2.putText(
        q2_img,
        "Question 2: Which equation has slope -3?",
        (42, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
    )
    cv2.putText(
        q2_img,
        "A) y = -3x + 1   B) y = 3x - 2",
        (42, 305),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
    )
    q2 = encode_jpeg(q2_img, quality=90)

    q1_text = "Question 1: What is the y-intercept?"
    q2_text = "Question 2: Which equation has slope -3?"

    class TwoStateOcr:
        def __init__(self) -> None:
            self.calls = 0

        def extract_text(self, image) -> str:
            self.calls += 1
            return q1_text if self.calls == 1 else q2_text

    cfg = DetectionConfig(
        stability_frames=2,
        settle_seconds=0.0,
        retrigger_cooldown_seconds=2.0,
        text_detail_min_tiles=4,
    )
    detector = QuestionDetector(cfg, ocr_engine=TwoStateOcr(), clock=lambda: now)
    assert detector.evaluate_frame(q1).reason == "awaiting_stability"
    assert detector.evaluate_frame(q1).should_process is True

    # After cooldown, >= 4 changed tiles must wake OCR and detect Question 2
    now = 303.0
    assert detector.evaluate_frame(q2).reason == "awaiting_stability"
    res2 = detector.evaluate_frame(q2)
    assert res2.should_process is True
    assert res2.raw_text == q2_text


def test_scoped_feedback_filtering_accepts_new_question_below_prior_feedback() -> None:
    # Graded Q1 visible at top + ungraded Q2 rendered below -> must pass
    mixed_q1_q2 = "\n".join(
        [
            "Question 1: What protocol maps hostnames to IP?",
            "Your answer: B",
            "Incorrect! Explanation: DNS maps hostnames to IP addresses.",
            "Question 2: What is the primary function of ARP?",
            "A. Route packets",
            "B. Resolve IP to MAC",
        ]
    )
    res_mixed = classify_question(mixed_q1_q2)
    assert res_mixed.is_question is True
    assert res_mixed.number == "2"

    # Scrolled tail of Q1 feedback + full MCQ Q2 below -> must pass
    scrolled_tail_plus_q2 = "\n".join(
        [
            "Incorrect! Explanation: DNS maps names to IPs.",
            "Question 2: What is the primary function of ARP?",
            "A. Route packets",
            "B. Resolve IP to MAC",
            "C. Encrypt frames",
            "D. Assign ports",
        ]
    )
    res_scrolled = classify_question(scrolled_tail_plus_q2)
    assert res_scrolled.is_question is True

    # Single-question review banner directly above reviewed question (1i pattern) -> must reject
    pure_review = "\n".join(
        [
            "Incorrect! Explanation: ARP maps IPv4 to MAC.",
            "Question 2: What is the primary function of ARP?",
        ]
    )
    res_review = classify_question(pure_review)
    assert res_review.is_question is False
    assert "feedback_screen" in res_review.reasons

    # Feedback below Q2 itself -> must reject
    q2_with_own_feedback = "\n".join(
        [
            "Question 2: What is the primary function of ARP?",
            "A. Route packets",
            "B. Resolve IP to MAC",
            "Your answer: A",
            "Incorrect! Explanation: ARP maps IPv4 to MAC.",
        ]
    )
    res_own = classify_question(q2_with_own_feedback)
    assert res_own.is_question is False
    assert "feedback_screen" in res_own.reasons


def test_near_miss_ring_buffer_and_optional_dir_dump(tmp_path) -> None:
    now = 50.0
    cfg = DetectionConfig(
        stability_frames=1,
        settle_seconds=0.0,
        near_miss_buffer_size=5,
        near_miss_dir=str(tmp_path),
        crop_before_ocr=False,
    )
    # 1. Zero-confidence non-question ("hi") should NOT enter near-miss buffer
    # 2. Gray-zone (0.25 <= conf < 0.6) choices-only text SHOULD enter near-miss buffer
    gray_jpg = make_question_jpeg(["Option overview", "A. Alpha", "B. Beta", "C. Gamma"])
    short_jpg = make_question_jpeg(["hi"], bg_color=(235, 235, 235))
    img_gray = decode_jpeg(gray_jpg)
    img_short = decode_jpeg(short_jpg)
    assert img_gray is not None and img_short is not None

    ocr = FakeOcrEngine(
        mapping={
            int(img_short.mean()): "hi",
            int(img_gray.mean()): "Option overview\nA. Alpha\nB. Beta\nC. Gamma",
        }
    )
    detector = QuestionDetector(cfg, ocr_engine=ocr, clock=lambda: now)
    assert detector.evaluate_frame(short_jpg).reason == "not_a_question"
    assert detector.get_near_misses() == []

    res_gray = detector.evaluate_frame(gray_jpg)
    assert res_gray.reason == "not_a_question"
    assert 0.25 <= res_gray.confidence < cfg.min_question_confidence

    misses = detector.get_near_misses()
    assert len(misses) == 1
    assert misses[0]["reason"] == "not_a_question"
    assert misses[0]["saved_image_path"] is not None
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_visual_figure_confidence_boost_and_structured_ocr_with_crop_before_ocr() -> None:
    import cv2
    from app.detection.ocr import RapidOcrEngine
    from app.detection.visual import crop_for_ocr, detect_visual_figure, encode_jpeg

    # Terse diagram stem + options scores 0.35 without figure, boosted to 0.60 with figure
    terse = "Slope?\nA. 1\nB. 2\nC. 3"
    assert classify_question(terse, has_visual_figure=False).is_question is False
    boosted = classify_question(
        terse, has_visual_figure=True, visual_figure_confidence_boost=0.25
    )
    assert boosted.is_question is True
    assert boosted.confidence == 0.8
    assert "visual_figure" in boosted.reasons

    # Render sparse 1920x1080 windowed frame with a graph figure -> crop_for_ocr shrinks ROI & retains boxes/scores
    base_jpg = make_question_jpeg(
        ["Question 3: Match this plot.", "A. Linear", "B. Quadratic"],
        width=1920,
        height=1080,
    )
    img = decode_jpeg(base_jpg)
    assert img is not None
    cv2.line(img, (200, 500), (500, 500), (20, 20, 20), 2)
    cv2.line(img, (350, 380), (350, 620), (20, 20, 20), 2)
    cv2.line(img, (230, 590), (470, 410), (200, 40, 40), 4)

    roi, bounds = crop_for_ocr(img, max_dim=1280)
    assert bounds is not None
    assert (roi.shape[1] * roi.shape[0]) < (1920 * 1080)

    ocr = RapidOcrEngine(threads=2)
    details = ocr.extract_details(roi)
    assert details.text
    assert len(details.boxes) >= 1
    assert len(details.scores) >= 1
    assert details.mean_score > 0.5
    fig = detect_visual_figure(roi, details.boxes)
    assert fig.has_figure is True
    assert fig.max_contour_dims[0] >= 40 and fig.max_contour_dims[1] >= 40

    # Plain-text crop without drawn plot must report has_figure=False
    plain_img = decode_jpeg(
        make_question_jpeg(
            ["Question 4: What is the capital of Japan?", "A. Kyoto", "B. Tokyo"],
            width=1280,
            height=720,
        )
    )
    assert plain_img is not None
    plain_roi, _ = crop_for_ocr(plain_img, max_dim=1280)
    plain_details = ocr.extract_details(plain_roi)
    plain_fig = detect_visual_figure(plain_roi, plain_details.boxes)
    assert plain_fig.has_figure is False


def test_text_only_question_still_deduplicates_if_non_figure_phash_shifts() -> None:
    import cv2
    from app.detection.ocr import OcrResult
    from app.detection.visual import encode_jpeg

    class _BoxStubOcr:
        def extract_text(self, image) -> str:
            return self.extract_details(image).text

        def extract_details(self, image) -> OcrResult:
            return OcrResult(
                text="Question 1: What is the capital of France?\nA. Berlin\nB. Paris",
                boxes=[[30, 60, 760, 220]],
                scores=[0.96],
                mean_score=0.96,
            )

    q1 = make_question_jpeg(
        ["Question 1: What is the capital of France?", "A. Berlin", "B. Paris"],
        bg_color=(255, 255, 255),
        header_color=(255, 255, 255),
    )
    img2 = decode_jpeg(q1)
    assert img2 is not None
    # Large UI banner/tooltip change shifts cropped pHash > 10 without adding a real figure or changing text
    cv2.rectangle(img2, (0, 310), (799, 340), (40, 40, 40), -1)
    q1_banner_shift = encode_jpeg(img2)

    detector = QuestionDetector(
        DetectionConfig(
            stability_frames=1,
            settle_seconds=0.0,
            crop_before_ocr=False,
            visual_change_phash_threshold=4,
        ),
        ocr_engine=_BoxStubOcr(),
    )
    assert detector.evaluate_frame(q1).should_process is True
    res2 = detector.evaluate_frame(q1_banner_shift)
    assert res2.should_process is False
    assert res2.reason == "duplicate_question"


def test_text_only_classifier_allows_clean_networking_text_and_reports_vision_reasons() -> None:
    from app.detection.classifier import evaluate_text_only_safety
    from app.detection.ocr import OcrResult

    # Pure-text networking/IT MCQs with previously over-broad words & inline punctuation
    pure_text_cases = [
        (
            "Question 1: Which of the options below describes TCP/IP on 10.0.0.1/24 at port 443?\n"
            "A. ARP maps IP to MAC using the routing table\n"
            "B. Docker image uses a virtual circuit (RFC 1918) with 24-bit mask\n"
            "C. Studies have shown 50% gain\n"
            "D. All of the above\n"
            "E. None of the above"
        ),
        "Question 2: Select the true statement:\nA. First choice\nB. None of the above",
    ]
    for txt in pure_text_cases:
        safe, reason = evaluate_text_only_safety(
            txt, has_visual_figure=False, ocr_score=0.92, min_ocr_score=0.84
        )
        assert safe is True, f"Expected text_only, got {reason} for: {txt}"
        assert reason is None

    # Low OCR score
    safe, reason = evaluate_text_only_safety(
        pure_text_cases[0], has_visual_figure=False, ocr_score=0.79, min_ocr_score=0.84
    )
    assert safe is False
    assert reason == "ocr_score(0.79<0.84)"

    # Contextual visual keywords must still escalate
    for cue_text in (
        "Question 3: Based on the table below, which host is unreachable?",
        "Question 4: Refer to the figure shown to determine the slope.",
    ):
        safe, reason = evaluate_text_only_safety(
            cue_text, has_visual_figure=False, ocr_score=0.95, min_ocr_score=0.84
        )
        assert safe is False
        assert reason is not None and reason.startswith("visual_keyword(")

    # Math/code must still escalate
    for mc_text, expected_sub in (
        ("Evaluate: 3x^2 - 12 = 0\nA) 2\nB) -2", "math_code(symbolic_math)"),
        ("Output of:\nfor i in range(3): print(i)\nA) 0 1 2", "math_code(multiline_code)"),
        ("Compute ∫ x dx for π ≤ θ", "math_code(non_ascii_symbol)"),
    ):
        safe, reason = evaluate_text_only_safety(
            mc_text, has_visual_figure=False, ocr_score=0.96, min_ocr_score=0.84
        )
        assert safe is False
        assert reason == expected_sub

    # Character-weighted OCR confidence ignores 2 stray 1-char low-score UI artifact boxes
    ocr_res = OcrResult(
        text="Question 5: Which protocol resolves IP addresses to MAC addresses?\nO\n*",
        boxes=[[10, 10, 500, 40], [10, 60, 24, 74], [10, 90, 24, 104]],
        scores=[0.93, 0.52, 0.52],
        mean_score=0.6567,
    )
    assert ocr_res.weighted_score is not None
    assert ocr_res.weighted_score >= 0.84
    safe, reason = evaluate_text_only_safety(
        ocr_res.text,
        has_visual_figure=False,
        ocr_score=ocr_res.weighted_score,
        min_ocr_score=0.84,
    )
    assert safe is True
    assert reason is None


def test_detect_visual_figure_ignores_realistic_web_ui_mcq_chrome() -> None:
    import cv2
    import numpy as np
    from app.detection.ocr import RapidOcrEngine
    from app.detection.visual import detect_visual_figure

    img = np.full((720, 1280, 3), (248, 249, 252), dtype=np.uint8)
    # Top progress bar (wide extreme aspect ratio) and small corner icon
    cv2.rectangle(img, (40, 20), (1240, 32), (220, 224, 232), -1)
    cv2.rectangle(img, (40, 20), (540, 32), (59, 130, 246), -1)
    cv2.rectangle(img, (1210, 8), (1264, 62), (100, 110, 130), 2)
    cv2.circle(img, (1237, 35), 14, (59, 130, 246), 2)
    # Question prompt
    cv2.putText(
        img,
        "Question 1: Which protocol maps IP to MAC?",
        (120, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (24, 26, 32),
        2,
    )
    # Bordered option cards with radio buttons
    options = ["A. ARP", "B. DNS", "C. HTTP", "D. SNMP"]
    for idx, opt in enumerate(options):
        y1 = 175 + idx * 88
        y2 = y1 + 66
        cv2.rectangle(img, (120, y1), (760, y2), (255, 255, 255), -1)
        cv2.rectangle(img, (120, y1), (760, y2), (205, 212, 224), 2)
        cv2.circle(img, (152, (y1 + y2) // 2), 10, (130, 140, 155), 2)
        cv2.putText(
            img,
            opt,
            (182, (y1 + y2) // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (28, 30, 36),
            2,
        )
    # Colored filled "Next" button
    cv2.rectangle(img, (600, 565), (760, 620), (37, 99, 235), -1)
    cv2.putText(
        img,
        "Next",
        (648, 601),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    ocr = RapidOcrEngine(threads=2)
    details = ocr.extract_details(img)
    assert "ARP" in details.text
    fig = detect_visual_figure(img, details.boxes)
    assert fig.has_figure is False, f"False visual figure on UI MCQ: {fig}"


@pytest.mark.asyncio
async def test_worker_decision_log_and_manual_vision_reasons(caplog) -> None:
    import logging
    import httpx
    from app.llm.client import MultimodalLLMClient
    from app.metrics import MetricsRegistry
    from app.processing.worker import ProcessingWorker
    from app.source.buffer import BoundedFrameBuffer
    from app.storage.repository import InMemoryQuestionRepository
    from tests.conftest import make_test_config
    from app.detection.ocr import OcrResult

    class _StubOcr:
        name = "stub"

        def __init__(self) -> None:
            self.entries: dict[int, OcrResult] = {}

        def extract_text(self, image) -> str:
            return self.extract_details(image).text

        def extract_details(self, image) -> OcrResult:
            return self.entries.get(int(image.mean()), OcrResult(text="", boxes=[], scores=[], mean_score=0.0))

    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.detection.crop_before_ocr = False
    cfg.llm.text_only_fast_path = True
    cfg.llm.text_only_min_ocr_score = 0.84

    plain_jpg = make_question_jpeg(["Question 1: What is TCP/IP?\nA. Protocol suite\nB. None of the above"], bg_color=(255, 255, 255))
    low_jpg = make_question_jpeg(["Question 2: What is UDP?"], bg_color=(235, 235, 235))
    ocr = _StubOcr()
    ocr.entries[int(decode_jpeg(plain_jpg).mean())] = OcrResult(
        text="Question 1: What is TCP/IP?\nA. Protocol suite\nB. None of the above",
        boxes=[[0, 0, 700, 140]],
        scores=[0.95],
        mean_score=0.95,
    )
    ocr.entries[int(decode_jpeg(low_jpg).mean())] = OcrResult(
        text="Question 2: What is UDP?\nA. Stateless\nB. Stateful",
        boxes=[[0, 0, 700, 140]],
        scores=[0.78],
        mean_score=0.78,
    )

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    caplog.set_level(logging.INFO, logger="app.processing.worker")
    async with MultimodalLLMClient(cfg.llm, "Answer.", transport=httpx.MockTransport(handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=ocr),
            llm_client=client,
            repository=InMemoryQuestionRepository(),
            metrics=MetricsRegistry(),
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, plain_jpg)
        await worker.process_one(2, low_jpg)
        await worker.attach_view()
        await worker.retry_full()

    decision_lines = [r.message for r in caplog.records if "decision=sent" in r.message]
    assert len(decision_lines) == 4
    assert "mode=text_only" in decision_lines[0] and "vision_reason=none" in decision_lines[0]
    assert "mode=vision" in decision_lines[1] and "vision_reason=ocr_score(0.78<0.84)" in decision_lines[1]
    assert "mode=vision" in decision_lines[2] and "vision_reason=manual_override" in decision_lines[2]
    assert "mode=vision" in decision_lines[3] and "vision_reason=manual_override" in decision_lines[3]


@pytest.mark.asyncio
async def test_blocked_ocr_terms_omitted_from_llm_payload() -> None:
    import json
    import httpx
    from app.detection.classifier import content_lines, sanitize_ocr_text_for_llm
    from app.detection.ocr import OcrResult
    from app.llm.client import MultimodalLLMClient, build_chat_payload
    from app.metrics import MetricsRegistry
    from app.processing.worker import ProcessingWorker
    from app.source.buffer import BoundedFrameBuffer
    from app.storage.repository import InMemoryQuestionRepository
    from tests.conftest import make_test_config

    raw = (
        "LinkedIn | Learning Career Hub\n"
        "Pearson OnVUE\n"
        "Time Remaining: 12:34\n"
        "4\n"
        "Question 1: On LinkedIn Learning Career Hub, which Pearson OnVue rule applies?\n"
        "○\n"
        "A. TCP/IP\n"
        "4\n"
        "□\n"
        "B. None of the above\n"
        "Submit"
    )
    sanitized = sanitize_ocr_text_for_llm(raw)
    for term in ("linkedin", "learning career hub", "pearson", "onvue", "time remaining", "submit"):
        assert term not in sanitized.lower()
    assert "Question 1:" in sanitized
    assert "TCP/IP" in sanitized
    assert {"4", "○", "□"}.isdisjoint(sanitized.splitlines())
    assert sanitize_ocr_text_for_llm("Question 4: How many sides?\n○\n3\n○\n4\n○\n5") == (
        "Question 4: How many sides?\n3\n4\n5"
    )
    cleaned_joined = "\n".join(content_lines(raw))
    assert "None of the above" in cleaned_joined
    assert "12:34" not in cleaned_joined

    payload = build_chat_payload(
        jpeg_bytes=b"",
        model="test-model",
        system_prompt="Answer.",
        text_only_content=raw,
    )
    user_msg = payload["messages"][1]["content"]
    for term in ("linkedin", "learning career hub", "pearson", "onvue", "time remaining", "submit"):
        assert term not in user_msg.lower()

    class _StubOcr:
        name = "stub"

        def extract_text(self, image) -> str:
            return raw

        def extract_details(self, image) -> OcrResult:
            return OcrResult(text=raw, boxes=[[0, 0, 700, 140]], scores=[0.96], mean_score=0.96)

    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.detection.crop_before_ocr = False
    cfg.llm.text_only_fast_path = True
    cfg.llm.text_only_min_ocr_score = 0.84

    sent_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    jpg = make_question_jpeg(["Question 1: Which rule applies?", "A. TCP/IP", "B. None of the above"])
    async with MultimodalLLMClient(cfg.llm, "Answer.", transport=httpx.MockTransport(handler)) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=_StubOcr()),
            llm_client=client,
            repository=InMemoryQuestionRepository(),
            metrics=MetricsRegistry(),
            model_name=cfg.llm.model,
        )
        await worker.process_one(1, jpg)

    assert len(sent_bodies) == 1
    sent_text = sent_bodies[0]["messages"][1]["content"]
    assert isinstance(sent_text, str)
    for term in ("linkedin", "learning career hub", "pearson", "onvue", "time remaining", "submit"):
        assert term not in sent_text.lower()
    assert {"4", "○", "□"}.isdisjoint(sent_text.splitlines())


def test_detect_visual_figure_white_card_on_grey_page_distinguishes_text_vs_graph() -> None:
    import cv2
    import numpy as np
    from app.detection.classifier import evaluate_text_only_safety
    from app.detection.ocr import RapidOcrEngine
    from app.detection.visual import detect_visual_figure

    def _build_card_page(*, with_graph: bool) -> np.ndarray:
        img = np.full((720, 1280, 3), (242, 244, 247), dtype=np.uint8)  # #F2F4F7
        # Header bar
        cv2.rectangle(img, (0, 0), (1280, 52), (226, 230, 238), -1)
        cv2.putText(img, "Practice Assessment", (28, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (35, 40, 50), 2)
        # Drop shadow + white card
        cv2.rectangle(img, (86, 86), (1202, 670), (222, 226, 232), -1)
        cv2.rectangle(img, (80, 80), (1196, 664), (255, 255, 255), -1)
        cv2.rectangle(img, (80, 80), (1196, 664), (205, 210, 220), 2)
        cv2.putText(
            img,
            "Question 2: Which protocol operates at Layer 3?",
            (130, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (24, 26, 32),
            2,
        )
        if with_graph:
            # Embedded plot inside the white card
            cv2.line(img, (180, 420), (540, 420), (60, 65, 75), 2)
            cv2.line(img, (360, 200), (360, 460), (60, 65, 75), 2)
            cv2.line(img, (200, 440), (520, 220), (210, 45, 45), 4)
        else:
            for idx, opt in enumerate(("A. IP", "B. ARP", "C. Ethernet", "D. Hub")):
                y1 = 195 + idx * 80
                cv2.rectangle(img, (130, y1), (780, y1 + 58), (255, 255, 255), -1)
                cv2.rectangle(img, (130, y1), (780, y1 + 58), (210, 215, 225), 2)
                cv2.circle(img, (158, y1 + 29), 9, (130, 140, 155), 2)
                cv2.putText(img, opt, (184, y1 + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (28, 30, 36), 2)
        cv2.rectangle(img, (1010, 585), (1150, 635), (37, 99, 235), -1)
        cv2.putText(img, "Next", (1050, 618), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        return img

    ocr = RapidOcrEngine(threads=2)
    text_card = _build_card_page(with_graph=False)
    text_details = ocr.extract_details(text_card)
    text_fig = detect_visual_figure(text_card, text_details.boxes)
    assert text_fig.has_figure is False, f"False figure on white card MCQ: {text_fig}"
    safe, reason = evaluate_text_only_safety(
        text_details.text,
        has_visual_figure=text_fig.has_figure,
        ocr_score=text_details.weighted_score or 0.9,
        min_ocr_score=0.84,
    )
    assert safe is True and reason is None

    graph_card = _build_card_page(with_graph=True)
    graph_details = ocr.extract_details(graph_card)
    graph_fig = detect_visual_figure(graph_card, graph_details.boxes)
    assert graph_fig.has_figure is True
    assert graph_fig.max_contour_dims[0] < 900 and graph_fig.max_contour_dims[1] < 500
    safe_g, reason_g = evaluate_text_only_safety(
        graph_details.text,
        has_visual_figure=graph_fig.has_figure,
        ocr_score=graph_details.weighted_score or 0.9,
        min_ocr_score=0.84,
        figure_detail=graph_fig.detail,
    )
    assert safe_g is False and reason_g is not None and reason_g.startswith("has_figure(")


@pytest.mark.asyncio
async def test_live_duplicate_jitter_does_not_supersede_inflight_and_cached_log() -> None:
    import asyncio
    import cv2
    import httpx
    from app.detection.ocr import OcrResult
    from app.detection.visual import encode_jpeg
    from app.llm.client import MultimodalLLMClient
    from app.metrics import MetricsRegistry
    from app.processing.worker import ProcessingWorker, _format_decision_log
    from app.source.buffer import BoundedFrameBuffer
    from app.storage.repository import InMemoryQuestionRepository
    from tests.conftest import make_test_config

    # Verify cached_replay formatting emits mode=cached and bytes=0
    cached_line = _format_decision_log(
        frame_id=800,
        decision="cached_replay",
        settle_elapsed_ms=505.0,
        settle_mode="fast",
        ocr_engine="rapidocr",
        confidence=0.95,
        classifier_reasons=("readable_prompt",),
        dedup_similarity=100.0,
        dedup_phash_distance=0,
        upload_width=None,
        upload_height=None,
        payload_size_bytes=138540,
    )
    assert "mode=cached" in cached_line
    assert "bytes=0" in cached_line

    # Live-style duplicate regression: frame 1 in-flight, frame 2 settles 1.5s later with
    # phash_dist <= 2, OCR punctuation/digit-label jitter, and a small tooltip.
    base_jpg = make_question_jpeg(
        [
            "Question 14: Which protocol resolves IPv4 addresses to MAC addresses?",
            "A. ARP",
            "B. DNS",
            "C. ICMP",
            "D. DHCP",
        ],
        width=1280,
        height=720,
        bg_color=(255, 255, 255),
    )
    img2 = decode_jpeg(base_jpg)
    assert img2 is not None
    # Tooltip change (>0.2% pixels) keeping dedup phash_dist == 2
    cv2.rectangle(img2, (480, 180), (570, 208), (230, 232, 238), -1)
    jitter_jpg = encode_jpeg(img2)

    class _JitterOcr:
        name = "jitter-stub"

        def __init__(self) -> None:
            self.calls = 0

        def extract_text(self, image) -> str:
            return self.extract_details(image).text

        def extract_details(self, image) -> OcrResult:
            self.calls += 1
            if self.calls == 1:
                txt = (
                    "Question 14: Which protocol resolves IPv4 addresses to MAC addresses?\n"
                    "A. ARP\nB. DNS\nC. ICMP\nD. DHCP"
                )
            else:
                # Simulated MJPEG OCR jitter: misread '14' -> '4', dropped '?' and tooltip word
                txt = (
                    "Question 4: Which protocol resolves IPv4 addresses to MAC addresses\n"
                    "A ARP\nB. DNS\nC. ICMP\nD. DHCP\nSave"
                )
            return OcrResult(text=txt, boxes=[[0, 0, 700, 140]], scores=[0.95], mean_score=0.95)

    now = 100.0
    cfg = make_test_config(stability_frames=1, settle_seconds=0.0)
    cfg.detection.crop_before_ocr = False
    cfg.detection.retrigger_cooldown_seconds = 0.0
    cfg.detection.text_detail_min_tiles = 1
    cfg.llm.text_only_fast_path = True
    cfg.llm.text_only_min_ocr_score = 0.84

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    requests_sent: list[dict] = []

    async def slow_handler(req: httpx.Request) -> httpx.Response:
        import json

        requests_sent.append(json.loads(req.content.decode("utf-8")))
        first_started.set()
        await release_first.wait()
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    metrics = MetricsRegistry()
    repo = InMemoryQuestionRepository()
    async with MultimodalLLMClient(
        cfg.llm, "Answer.", metrics=metrics, transport=httpx.MockTransport(slow_handler)
    ) as client:
        worker = ProcessingWorker(
            buffer=BoundedFrameBuffer(),
            detector=QuestionDetector(cfg.detection, ocr_engine=_JitterOcr(), clock=lambda: now),
            llm_client=client,
            repository=repo,
            metrics=metrics,
            model_name=cfg.llm.model,
        )
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0)
        try:
            await worker.process_one(1, base_jpg)
            await asyncio.wait_for(first_started.wait(), timeout=1.0)
            now = 101.5
            await worker.process_one(2, jitter_jpg)
            release_first.set()
            for _ in range(50):
                if repo.get_latest_completed() is not None:
                    break
                await asyncio.sleep(0.02)
        finally:
            release_first.set()
            worker.stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert len(requests_sent) == 1
    assert metrics.submissions_superseded == 0
    assert metrics.duplicates_skipped == 1


def test_committed_question_number_jitter_dedup_and_equation_swap_distinct() -> None:
    # 1. Committed "Question 14: What does ARP resolve?" followed by "Question 4: ..."
    # and unlabeled "What does ARP resolve?" at phash_dist=0 and phash_dist=4 -> deduped.
    base_hash = 0x123456789ABCDEF0
    for p_dist, second_hash in ((0, base_hash), (4, base_hash ^ 0xF)):
        dedup = DuplicateDetector(
            window_size=50,
            similarity_threshold=92.0,
            phash_threshold=4,
            near_identical_phash_threshold=4,
            visual_change_phash_threshold=10,
        )
        tok = dedup.reserve(
            normalize_text("Question 14: What does ARP resolve?"),
            phash=base_hash,
            question_number="14",
            prompt_text="what does arp resolve",
        )
        assert dedup.commit(tok, answer_id="q-000001", conversation_id="q-000001") is True

        m_jitter = dedup.check_duplicate(
            normalize_text("Question 4: What does ARP resolve?"),
            phash=second_hash,
            question_number="4",
            prompt_text="what does arp resolve",
            prompt_is_interrogative=True,
        )
        assert m_jitter.is_duplicate is True, f"Failed for phash_dist={p_dist}"
        assert m_jitter.phash_distance == p_dist

        m_unlabeled = dedup.check_duplicate(
            normalize_text("What does ARP resolve?"),
            phash=second_hash,
            question_number=None,
            prompt_text="what does arp resolve",
            prompt_is_interrogative=True,
        )
        assert m_unlabeled.is_duplicate is True, f"Failed unlabeled for phash_dist={p_dist}"
        assert m_unlabeled.phash_distance == p_dist

    # 2. Committed "Question 10: What is 10 + 10?" followed by "Question 11: What is 11 + 11?"
    # at phash_dist=0 -> NOT deduped.
    dedup_eq = DuplicateDetector(
        window_size=50,
        similarity_threshold=92.0,
        phash_threshold=4,
        near_identical_phash_threshold=4,
        visual_change_phash_threshold=10,
    )
    tok_eq = dedup_eq.reserve(
        normalize_text("Question 10: What is 10 + 10?"),
        phash=base_hash,
        question_number="10",
        prompt_text="what is 10 + 10",
    )
    assert dedup_eq.commit(tok_eq, answer_id="q-000001", conversation_id="q-000001") is True
    m_eq = dedup_eq.check_duplicate(
        normalize_text("Question 11: What is 11 + 11?"),
        phash=base_hash,
        question_number="11",
        prompt_text="what is 11 + 11",
        prompt_is_interrogative=True,
    )
    assert m_eq.is_duplicate is False
