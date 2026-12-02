"""Question detection state machine (isolated from LLM request state)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from app.config import DetectionConfig
from app.detection.classifier import QuestionClassification, classify_question, content_lines
from app.detection.ocr import OcrEngine, create_ocr_engine
from app.detection.similarity import DuplicateDetector, normalize_text
from app.detection.visual import (
    compute_changed_fraction,
    compute_phash,
    crop_image,
    decode_jpeg,
    frames_similar,
    prepare_upload_image,
    text_detail_changed,
    to_normalized_gray,
)


@dataclass(frozen=True, slots=True)
class DetectionResult:
    should_process: bool
    reason: str
    raw_text: str = ""
    normalized_text: str = ""
    confidence: float = 0.0
    phash: int | None = None
    is_duplicate: bool = False
    cropped_jpeg_bytes: bytes | None = None
    upload_media_type: str = "image/jpeg"
    accepted_mono: float | None = None
    prepared_mono: float | None = None
    used_wider_fallback: bool = False
    ocr_ms: float | None = None
    used_ocr_fallback: bool = False
    is_followup: bool = False


@dataclass(frozen=True, slots=True)
class QuestionView:
    raw_text: str
    normalized: str
    lines: frozenset[str]
    classification: QuestionClassification


@dataclass(slots=True)
class ActiveQuestion:
    number: str | None
    prompt: str
    first_lines: frozenset[str]
    last_lines: frozenset[str]
    last_seen: float


@dataclass
class DetectionState:
    """Tracks visual scene stability and deduplication independently of LLM state."""

    last_phash: int | None = None
    last_gray: np.ndarray | None = None
    stable_count: int = 0
    scene_triggered: bool = False
    frames_analyzed: int = 0
    duplicates_skipped: int = 0
    questions_detected: int = 0
    reasons_history: list[str] = field(default_factory=list)


class QuestionDetector:
    """Modular question detection engine combining visual, OCR, and text signals."""

    def __init__(
        self,
        config: DetectionConfig,
        ocr_engine: OcrEngine | None = None,
    ) -> None:
        self._config = config
        backend = "tesseract" if config.ocr_backend == "hybrid" else config.ocr_backend
        self._ocr: OcrEngine = ocr_engine or create_ocr_engine(
            backend, threads=config.ocr_threads
        )
        self._fallback_ocr = (
            create_ocr_engine("rapidocr", threads=config.ocr_threads)
            if ocr_engine is None and config.ocr_backend == "hybrid"
            else None
        )
        self._dedup = DuplicateDetector(
            window_size=config.dedup_window_size,
            similarity_threshold=config.text_similarity_threshold,
            phash_threshold=config.phash_threshold,
        )
        self.state = DetectionState()
        self._last_visual_frame: tuple[bytes, int] | None = None
        self._active_question: ActiveQuestion | None = None
        self._active_scene = False

    def _recognize(self, engine: OcrEngine, image: np.ndarray) -> QuestionView:
        text = engine.extract_text(image)
        lines = content_lines(text)
        return QuestionView(
            raw_text=text,
            normalized=normalize_text("\n".join(lines)),
            lines=frozenset(filter(None, map(normalize_text, lines))),
            classification=classify_question(
                text,
                min_confidence=self._config.min_question_confidence,
                min_length=self._config.min_text_length,
            ),
        )

    def _is_followup(self, view: QuestionView, now: float) -> bool:
        active = self._active_question
        if active is None or not view.normalized:
            return False

        classification = view.classification
        if classification.number is not None and active.number is not None:
            return classification.number == active.number

        prompt = normalize_text(classification.prompt.split("?", 1)[0]).rstrip(".")
        if prompt and active.prompt:
            return prompt == active.prompt

        if view.lines == active.last_lines:
            return True
        overlap = view.lines & (active.first_lines | active.last_lines)
        if len(overlap) >= 2 or any(len(line) >= 16 for line in overlap):
            return True

        # After a scroll, a choice list can remain visible while the stem is off-screen.
        return not prompt and classification.choice_count >= 2 and now - active.last_seen <= 8

    def _touch_active_scene(self) -> None:
        if self._active_scene and self._active_question is not None:
            self._active_question.last_seen = time.perf_counter()

    def evaluate_frame(self, jpeg_bytes: bytes) -> DetectionResult:
        """Analyze a JPEG frame and decide whether it contains a new question."""
        last_frame = self._last_visual_frame
        if (
            self.state.scene_triggered
            and last_frame is not None
            and jpeg_bytes == last_frame[0]
        ):
            self.state.frames_analyzed += 1
            self.state.stable_count += 1
            self._touch_active_scene()
            return DetectionResult(
                should_process=False,
                reason="scene_already_triggered",
                phash=last_frame[1],
            )

        full_image = decode_jpeg(jpeg_bytes)
        if full_image is None:
            return DetectionResult(should_process=False, reason="invalid_image")

        if self._config.crop is not None:
            image = crop_image(
                full_image,
                left=self._config.crop.left,
                top=self._config.crop.top,
                right=self._config.crop.right,
                bottom=self._config.crop.bottom,
            )
        else:
            image = full_image

        self.state.frames_analyzed += 1
        phash = compute_phash(image)
        gray = to_normalized_gray(image, size=(512, 512))

        if self._config.visual_change_detection:
            self._last_visual_frame = (jpeg_bytes, phash)
            if self.state.last_phash is not None and self.state.last_gray is not None:
                similar = frames_similar(
                    phash,
                    self.state.last_phash,
                    gray,
                    self.state.last_gray,
                    phash_threshold=self._config.phash_threshold,
                    ssim_threshold=self._config.ssim_threshold,
                )
            else:
                similar = False
            if similar and self.state.scene_triggered and self._config.ocr_enabled:
                assert self.state.last_gray is not None
                similar = not text_detail_changed(gray, self.state.last_gray)
            elif not similar and not self.state.scene_triggered and self.state.last_gray is not None:
                # A blinking cursor or timer can change a global hash while a view settles.
                similar = compute_changed_fraction(gray, self.state.last_gray, pixel_delta=25) <= 0.002

            if similar:
                self.state.stable_count += 1
                if self.state.scene_triggered:
                    self._touch_active_scene()
                    return DetectionResult(
                        should_process=False,
                        reason="scene_already_triggered",
                        phash=phash,
                    )
            else:
                self.state.last_phash = phash
                self.state.last_gray = gray
                self.state.stable_count = 1
                self.state.scene_triggered = False
                self._active_scene = False

            if (
                self._config.stability_check
                and self.state.stable_count < self._config.stability_frames
            ):
                return DetectionResult(
                    should_process=False,
                    reason="awaiting_stability",
                    phash=phash,
                )

        # Mark scene as evaluated so we don't re-run OCR repeatedly on an idle slide.
        self.state.scene_triggered = True

        raw_text = ""
        normalized = ""
        confidence = 1.0
        ocr_ms = None
        used_ocr_fallback = False
        followup = False
        view = None

        if self._config.ocr_enabled:
            ocr_started = time.perf_counter()
            view = self._recognize(self._ocr, image)
            followup = self._is_followup(view, ocr_started)
            if not (view.classification.is_question or followup) and self._fallback_ocr is not None:
                used_ocr_fallback = True
                alternative = self._recognize(self._fallback_ocr, image)
                alternative_followup = self._is_followup(alternative, ocr_started)
                if alternative_followup or alternative.classification.confidence > view.classification.confidence:
                    view, followup = alternative, alternative_followup

            ocr_ms = (time.perf_counter() - ocr_started) * 1000.0
            raw_text, normalized = view.raw_text, view.normalized
            confidence = view.classification.confidence
            self._active_scene = followup
            self._touch_active_scene()
            if not (view.classification.is_question or followup):
                return DetectionResult(
                    should_process=False,
                    reason="not_a_question",
                    raw_text=raw_text,
                    normalized_text=normalized,
                    confidence=confidence,
                    phash=phash,
                    ocr_ms=ocr_ms,
                    used_ocr_fallback=used_ocr_fallback,
                )

        # A recognized transition back to an earlier question still changes the current answer.
        if (
            self._config.deduplication
            and (view is None or followup)
            and self._dedup.is_duplicate(normalized, phash=phash)
        ):
            self.state.duplicates_skipped += 1
            return DetectionResult(
                should_process=False,
                reason="duplicate_question",
                raw_text=raw_text,
                normalized_text=normalized,
                confidence=confidence,
                phash=phash,
                is_duplicate=True,
                ocr_ms=ocr_ms,
                used_ocr_fallback=used_ocr_fallback,
            )

        if self._config.deduplication:
            self._dedup.record(normalized, phash=phash)

        self.state.questions_detected += 1
        accepted_mono = time.perf_counter()
        if view is not None:
            classification = view.classification
            prompt = normalize_text(classification.prompt.split("?", 1)[0]).rstrip(".")
            active = self._active_question
            if followup and active is not None:
                active.number = active.number or classification.number
                active.prompt = active.prompt or prompt
                active.last_lines = view.lines
                active.last_seen = accepted_mono
            else:
                self._active_question = ActiveQuestion(
                    classification.number, prompt, view.lines, view.lines, accepted_mono
                )
            self._active_scene = True
        upload_bytes, upload_media_type, used_fallback = prepare_upload_image(
            full_image,
            detection_crop=self._config.crop,
            upload_crop=self._config.upload_crop,
            detection_image=image,
        )
        prepared_mono = time.perf_counter()
        return DetectionResult(
            should_process=True,
            reason="question_followup" if followup else "new_question_detected",
            raw_text=raw_text,
            normalized_text=normalized,
            confidence=confidence,
            phash=phash,
            cropped_jpeg_bytes=upload_bytes,
            upload_media_type=upload_media_type,
            accepted_mono=accepted_mono,
            prepared_mono=prepared_mono,
            used_wider_fallback=used_fallback,
            ocr_ms=ocr_ms,
            used_ocr_fallback=used_ocr_fallback,
            is_followup=followup,
        )
