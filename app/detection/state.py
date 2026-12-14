"""Question detection state machine (isolated from LLM request state)."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.config import DetectionConfig
from app.detection.classifier import (
    QuestionClassification,
    classify_question,
    content_lines,
    has_visual_cue,
)
from app.detection.ocr import OcrEngine, OcrResult, create_ocr_engine, extract_ocr_details
from app.detection.similarity import DuplicateDetector, DuplicateMatch, normalize_text
from app.detection.terminal import HandsOnFrame
from app.detection.visual import (
    VisualFigureResult,
    apply_ignore_regions,
    apply_ignore_tiles,
    changed_text_detail_tiles,
    compute_changed_fraction,
    compute_content_phash,
    compute_phash,
    compute_ssim,
    crop_for_ocr,
    crop_image,
    decode_jpeg,
    detect_visual_figure,
    frames_similar,
    hamming_distance,
    prepare_upload_image_details,
    text_detail_changed,
    to_normalized_gray,
)

logger = logging.getLogger(__name__)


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
    settle_elapsed_ms: float | None = None
    ocr_engine: str = ""
    classifier_reasons: tuple[str, ...] = ()
    dedup_similarity: float | None = None
    dedup_phash_distance: int | None = None
    upload_width: int | None = None
    upload_height: int | None = None
    dedup_token: str | None = None
    settle_mode: str = ""
    replay_answer_id: str | None = None
    replay_conversation_id: str | None = None
    is_continuation: bool = False
    is_pbq: bool = False
    continuation_conversation_id: str | None = None
    ocr_mean_score: float = 0.0
    ocr_weighted_score: float = 0.0
    has_visual_figure: bool = False
    figure_area_ratio: float = 0.0
    figure_detail: str = ""
    clean_text: str = ""


@dataclass(frozen=True, slots=True)
class QuestionView:
    raw_text: str
    clean_text: str
    normalized: str
    classification: QuestionClassification
    ocr_result: OcrResult
    figure_result: VisualFigureResult


@dataclass
class DetectionState:
    """Tracks visual scene stability and deduplication independently of LLM state."""

    last_phash: int | None = None
    last_gray: np.ndarray | None = None
    stable_count: int = 0
    motion_frames: int = 0
    scene_triggered: bool = False
    first_change_mono: float | None = None
    last_triggered_mono: float | None = None
    frames_analyzed: int = 0
    duplicates_skipped: int = 0
    questions_detected: int = 0
    reasons_history: list[str] = field(default_factory=list)
    dynamic_ignore_tiles: set[tuple[int, int]] = field(default_factory=set)
    hot_tile_history: dict[tuple[int, int], deque[float]] = field(default_factory=dict)


class QuestionDetector:
    """Modular question detection engine combining visual, OCR, and text signals."""

    def __init__(
        self,
        config: DetectionConfig,
        ocr_engine: OcrEngine | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._clock = clock
        self._lock = threading.Lock()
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
            near_identical_phash_threshold=config.near_identical_phash_threshold,
            visual_change_phash_threshold=config.visual_change_phash_threshold,
        )
        self.state = DetectionState()
        self._last_visual_frame: tuple[bytes, int] | None = None
        self._active_question: QuestionClassification | None = None
        self._active_token: str | None = None
        self._displayed_answer_id: str | None = None
        self._last_active_mono: float | None = None
        self._last_active_token: str | None = None
        self._last_active_conversation_id: str | None = None
        self._hands_on_frame: HandsOnFrame | None = None
        self._completed_hands_on_frame: HandsOnFrame | None = None
        self._near_misses: deque[dict[str, Any]] = deque(
            maxlen=max(1, config.near_miss_buffer_size)
        )
        self._near_miss_seq: int = 0

    def _recognize(self, engine: OcrEngine, image: np.ndarray) -> QuestionView:
        ocr_res = extract_ocr_details(engine, image)
        fig_res = detect_visual_figure(image, ocr_res.boxes)
        lines = content_lines(ocr_res.text)
        clean_text = "\n".join(lines)
        return QuestionView(
            raw_text=ocr_res.text,
            clean_text=clean_text,
            normalized=normalize_text(clean_text),
            classification=classify_question(
                ocr_res.text,
                min_confidence=self._config.min_question_confidence,
                min_length=self._config.min_text_length,
                skip_feedback_screens=self._config.skip_feedback_screens,
                has_visual_figure=fig_res.has_figure,
                visual_figure_confidence_boost=self._config.visual_figure_confidence_boost,
            ),
            ocr_result=ocr_res,
            figure_result=fig_res,
        )

    @staticmethod
    def _prompt_key(classification: QuestionClassification) -> tuple[str, bool]:
        raw_prompt = classification.prompt
        is_interrogative = "?" in raw_prompt
        normalized = normalize_text(raw_prompt.split("?", 1)[0]).rstrip(".")
        return normalized, is_interrogative

    def commit_question(
        self,
        token: str | None,
        *,
        answer_id: str | None = None,
        conversation_id: str | None = None,
    ) -> bool:
        """Promote a reserved question into the committed sliding window."""
        if token is None:
            return False
        with self._lock:
            committed = self._dedup.commit(
                token,
                answer_id=answer_id,
                conversation_id=conversation_id,
            )
            if committed and token == self._active_token:
                if answer_id is not None:
                    self._displayed_answer_id = answer_id
                self._completed_hands_on_frame = self._hands_on_frame
            if committed and conversation_id is not None and token == self._last_active_token:
                self._last_active_conversation_id = conversation_id
            return committed

    def set_active_conversation(self, token: str | None, conversation_id: str) -> None:
        """Bind a created conversation_id to the currently active question token."""
        if not conversation_id:
            return
        with self._lock:
            if token is not None and token == self._last_active_token:
                self._last_active_conversation_id = conversation_id
            elif self._last_active_conversation_id is None and self._active_token == token:
                self._last_active_conversation_id = conversation_id

    def get_near_misses(self) -> list[dict[str, Any]]:
        """Return buffered near-miss detection entries, newest first."""
        with self._lock:
            return list(reversed(self._near_misses))

    def _record_near_miss_locked(
        self,
        *,
        reason: str,
        confidence: float,
        ocr_text: str,
        classifier_reasons: tuple[str, ...],
        dedup_similarity: float | None,
        dedup_phash_distance: int | None,
        ocr_engine: str,
        settle_mode: str,
        jpeg_bytes: bytes,
    ) -> None:
        if self._config.near_miss_buffer_size <= 0:
            return
        is_gray_zone_non_question = (
            reason == "not_a_question"
            and 0.25 <= confidence < self._config.min_question_confidence
        )
        is_low_sim_duplicate = (
            reason == "duplicate_question"
            and dedup_similarity is not None
            and dedup_similarity < 85.0
        )
        if not (is_gray_zone_non_question or is_low_sim_duplicate):
            return

        self._near_miss_seq += 1
        now_dt = datetime.now(timezone.utc)
        saved_image_path: str | None = None
        if self._config.near_miss_dir:
            try:
                out_dir = Path(self._config.near_miss_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{now_dt.strftime('%Y%m%dT%H%M%SZ')}_{self._near_miss_seq:04d}_{reason}"
                img_path = out_dir / f"{stem}.jpg"
                meta_path = out_dir / f"{stem}.json"
                img_path.write_bytes(jpeg_bytes)
                saved_image_path = str(img_path)
                meta_payload = {
                    "timestamp": now_dt.isoformat(),
                    "reason": reason,
                    "confidence": confidence,
                    "ocr_text": ocr_text,
                    "classifier_reasons": list(classifier_reasons),
                    "dedup_similarity": dedup_similarity,
                    "dedup_phash_distance": dedup_phash_distance,
                    "ocr_engine": ocr_engine,
                    "settle_mode": settle_mode,
                    "image_path": saved_image_path,
                }
                meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            except OSError as exc:
                logger.warning("Failed writing near-miss audit artifact: %s", exc)

        self._near_misses.append(
            {
                "timestamp": now_dt.isoformat(),
                "reason": reason,
                "confidence": confidence,
                "ocr_text": ocr_text,
                "classifier_reasons": list(classifier_reasons),
                "dedup_similarity": dedup_similarity,
                "dedup_phash_distance": dedup_phash_distance,
                "ocr_engine": ocr_engine,
                "settle_mode": settle_mode,
                "saved_image_path": saved_image_path,
            }
        )

    def _classify_followup_locked(
        self, view: QuestionView, now: float,
    ) -> Literal["scroll_continuation", "new_question"] | None:
        if not self._config.scroll_continuation_enabled:
            return None
        active = self._active_question
        if active is None or self._last_active_conversation_id is None or self._last_active_mono is None:
            return None
        if (now - self._last_active_mono) > self._config.scroll_continuation_window_seconds:
            return None
        candidate = view.classification
        reasons = set(candidate.reasons)
        if reasons.intersection({"text_too_short", "feedback_screen", "ui_menu", "non_question_screen"}):
            return None
        has_choices = candidate.choice_count >= 2
        has_stem = "readable_prompt" in reasons or "question_label" in reasons
        if candidate.number is not None and candidate.number != active.number:
            return "new_question" if has_stem or has_choices else None
        current_prompt, _ = self._prompt_key(candidate)
        active_prompt, _ = self._prompt_key(active)
        if current_prompt:
            if current_prompt == active_prompt:
                return "scroll_continuation"
            if has_stem or has_choices:
                return "new_question"
            return None
        if has_choices:
            return "scroll_continuation"
        return None

    def prepare_manual_upload(
        self, jpeg_bytes: bytes, *, full_resolution: bool = False
    ) -> tuple[bytes, str, int | None, int | None, str]:
        """Prepare JPEG bytes for manual escape-hatch capture, bypassing gates."""
        full_image = decode_jpeg(jpeg_bytes)
        if full_image is None:
            return jpeg_bytes, "image/jpeg", None, None, ""
        full_h, full_w = full_image.shape[:2]
        detection_image = (
            crop_image(full_image, self._config.crop)
            if self._config.crop is not None
            else full_image
        )
        ocr_text = self._ocr.extract_text(detection_image) if self._config.ocr_enabled else ""
        if full_resolution:
            return jpeg_bytes, "image/jpeg", full_w, full_h, ocr_text

        respect_ignore = bool(
            self._config.upload_crop is not None
            and self._config.upload_crop.respect_ignore_regions
        )
        auto_chrome = (
            True
            if self._config.upload_crop is None
            else self._config.upload_crop.auto_strip_chrome
        )
        upload_bytes, media_type, _, upload_w, upload_h = prepare_upload_image_details(
            full_image,
            detection_crop=self._config.crop,
            upload_crop=self._config.upload_crop,
            detection_image=detection_image,
            ignore_regions=self._config.ignore_regions if respect_ignore else (),
            chrome_regions=(
                self._config.ignore_regions if (not respect_ignore and auto_chrome) else ()
            ),
        )
        return (
            upload_bytes if upload_bytes is not None else jpeg_bytes,
            media_type,
            upload_w,
            upload_h,
            ocr_text,
        )

    def release_pending(self, token: str | None) -> bool:
        """Release a reserved question on failure or supersede so it can retry."""
        if token is None:
            return False
        with self._lock:
            released = self._dedup.release(token)
            if released and self._active_token == token:
                self._hands_on_frame = self._completed_hands_on_frame
                self._active_token = None
                self._active_question = None
                if self._last_active_token == token:
                    self._last_active_token = None
                self.state.scene_triggered = False
                self.state.last_triggered_mono = None
            return released

    def evaluate_frame(self, jpeg_bytes: bytes) -> DetectionResult:
        """Analyze a JPEG frame and decide whether it contains a new question."""
        with self._lock:
            last_frame = self._last_visual_frame
            if (
                self.state.scene_triggered
                and last_frame is not None
                and jpeg_bytes == last_frame[0]
            ):
                self.state.frames_analyzed += 1
                self.state.stable_count += 1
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

        if self._config.ignore_regions:
            masked_full = apply_ignore_regions(full_image, self._config.ignore_regions)
            if self._config.crop is not None:
                analysis_image = crop_image(
                    masked_full,
                    left=self._config.crop.left,
                    top=self._config.crop.top,
                    right=self._config.crop.right,
                    bottom=self._config.crop.bottom,
                )
            else:
                analysis_image = masked_full
        else:
            analysis_image = image

        raw_phash = compute_phash(analysis_image)
        raw_gray = to_normalized_gray(analysis_image, size=(512, 512))

        with self._lock:
            now = self._clock()
            self.state.frames_analyzed += 1

            if self._config.visual_change_detection:
                cooldown_suppressed = False
                active_ignore_tiles = (
                    set(self.state.dynamic_ignore_tiles)
                    if self._config.hot_tile_masking
                    else set()
                )
                if (
                    active_ignore_tiles
                    and self.state.last_gray is not None
                    and self.state.last_phash is not None
                ):
                    gray = apply_ignore_tiles(raw_gray, active_ignore_tiles)
                    baseline_gray = apply_ignore_tiles(self.state.last_gray, active_ignore_tiles)
                    phash = compute_phash(gray)
                    baseline_phash = compute_phash(baseline_gray)
                else:
                    gray = raw_gray
                    baseline_gray = self.state.last_gray
                    phash = raw_phash
                    baseline_phash = self.state.last_phash

                if baseline_phash is not None and baseline_gray is not None:
                    changed_fraction_15 = compute_changed_fraction(
                        gray, baseline_gray, pixel_delta=15
                    )
                    changed_fraction_25 = compute_changed_fraction(
                        gray, baseline_gray, pixel_delta=25
                    )
                    phash_dist = hamming_distance(phash, baseline_phash)
                    macro_scene_change = (
                        changed_fraction_25 > self._config.hot_tile_reset_changed_fraction
                        or (
                            phash_dist > self._config.phash_threshold
                            and changed_fraction_25 > self._config.hot_tile_max_changed_fraction
                        )
                    )
                    if macro_scene_change and (
                        self.state.dynamic_ignore_tiles or self.state.hot_tile_history
                    ):
                        logger.debug(
                            "Clearing %d dynamic hot-tile masks on macro scene change (changed_fraction=%.4f, phash_dist=%d)",
                            len(self.state.dynamic_ignore_tiles),
                            changed_fraction_25,
                            phash_dist,
                        )
                        self.state.dynamic_ignore_tiles.clear()
                        self.state.hot_tile_history.clear()
                        active_ignore_tiles.clear()
                        gray = raw_gray
                        baseline_gray = self.state.last_gray
                        phash = raw_phash
                        baseline_phash = self.state.last_phash
                        changed_fraction_15 = compute_changed_fraction(
                            gray, baseline_gray, pixel_delta=15
                        )
                        changed_fraction_25 = compute_changed_fraction(
                            gray, baseline_gray, pixel_delta=25
                        )

                    similar = frames_similar(
                        phash,
                        baseline_phash,
                        gray,
                        baseline_gray,
                        phash_threshold=self._config.phash_threshold,
                        ssim_threshold=self._config.ssim_threshold,
                    )
                else:
                    changed_fraction_15 = 0.0
                    changed_fraction_25 = 0.0
                    similar = False

                if (
                    self.state.scene_triggered
                    and self._config.ocr_enabled
                    and self._config.hot_tile_masking
                    and baseline_gray is not None
                ):
                    changed_tiles = changed_text_detail_tiles(
                        gray,
                        baseline_gray,
                        pixel_threshold=25.0,
                        tile_pixel_count=self._config.text_detail_tile_pixels,
                        ignore_tiles=active_ignore_tiles,
                    )
                    if (
                        changed_tiles
                        and changed_fraction_15 <= self._config.hot_tile_max_changed_fraction
                        and len(changed_tiles) <= self._config.hot_tile_max_tiles_per_frame
                    ):
                        cutoff = now - self._config.hot_tile_window_seconds
                        promoted = False
                        for tile in changed_tiles:
                            hist = self.state.hot_tile_history.setdefault(tile, deque())
                            while hist and hist[0] < cutoff:
                                hist.popleft()
                            hist.append(now)
                            if len(hist) >= self._config.hot_tile_trigger_count:
                                if tile not in self.state.dynamic_ignore_tiles:
                                    self.state.dynamic_ignore_tiles.add(tile)
                                    active_ignore_tiles.add(tile)
                                    promoted = True
                                    logger.info(
                                        "Auto-masked dynamic hot tile %s (%d triggers in %.1fs)",
                                        tile,
                                        len(hist),
                                        self._config.hot_tile_window_seconds,
                                    )
                        if promoted:
                            gray = apply_ignore_tiles(raw_gray, active_ignore_tiles)
                            baseline_gray = apply_ignore_tiles(
                                self.state.last_gray, active_ignore_tiles
                            )
                            phash = compute_phash(gray)
                            changed_tiles -= active_ignore_tiles
                        if len(changed_tiles) < self._config.text_detail_min_tiles:
                            similar = True

                if (
                    not similar
                    and baseline_gray is not None
                    and changed_fraction_15 <= 0.002
                    and (
                        not self.state.scene_triggered
                        or compute_ssim(gray, baseline_gray) >= self._config.ssim_threshold
                    )
                ):
                    # A blinking cursor or timer can shift global pHash while <= 0.2% of pixels changed.
                    similar = True

                if similar and self.state.scene_triggered and self._config.ocr_enabled:
                    assert baseline_gray is not None
                    cooldown_elapsed = (
                        now - self.state.last_triggered_mono
                        if self.state.last_triggered_mono is not None
                        else self._config.retrigger_cooldown_seconds
                    )
                    if cooldown_elapsed >= self._config.retrigger_cooldown_seconds:
                        similar = not text_detail_changed(
                            gray,
                            baseline_gray,
                            tile_pixel_count=self._config.text_detail_tile_pixels,
                            min_changed_tiles=self._config.text_detail_min_tiles,
                            ignore_tiles=active_ignore_tiles,
                        )
                    elif not np.array_equal(gray, baseline_gray):
                        cooldown_suppressed = text_detail_changed(
                            gray,
                            baseline_gray,
                            tile_pixel_count=self._config.text_detail_tile_pixels,
                            min_changed_tiles=self._config.text_detail_min_tiles,
                            ignore_tiles=active_ignore_tiles,
                        )

                if not cooldown_suppressed:
                    self._last_visual_frame = (jpeg_bytes, raw_phash)

                if similar:
                    self.state.stable_count += 1
                    if self.state.scene_triggered:
                        return DetectionResult(
                            should_process=False,
                            reason="scene_already_triggered",
                            phash=raw_phash,
                        )
                else:
                    if self.state.scene_triggered or self.state.last_phash is None:
                        self.state.motion_frames = 1
                    else:
                        self.state.motion_frames += 1
                    self.state.last_phash = raw_phash
                    self.state.last_gray = raw_gray
                    self.state.stable_count = 1
                    self.state.scene_triggered = False
                    self.state.first_change_mono = now

                if (
                    self._config.adaptive_settle
                    and self.state.motion_frames < self._config.scroll_motion_frames
                ):
                    req_frames = min(
                        self._config.stability_frames, self._config.fast_settle_frames
                    )
                    req_seconds = min(
                        self._config.settle_seconds, self._config.fast_settle_seconds
                    )
                    settle_mode = "fast"
                else:
                    req_frames = self._config.stability_frames
                    req_seconds = self._config.settle_seconds
                    settle_mode = "scroll" if self._config.adaptive_settle else "fixed"

                settle_elapsed_s = max(
                    0.0,
                    now - (
                        self.state.first_change_mono
                        if self.state.first_change_mono is not None
                        else now
                    ),
                )
                if self._config.stability_check and (
                    self.state.stable_count < req_frames
                    or settle_elapsed_s < req_seconds
                ):
                    return DetectionResult(
                        should_process=False,
                        reason="awaiting_stability",
                        phash=phash,
                        settle_elapsed_ms=settle_elapsed_s * 1000.0,
                        settle_mode=settle_mode,
                    )
            else:
                phash = raw_phash
                settle_elapsed_s = 0.0
                settle_mode = "fixed"

            # Mark scene as evaluated so we don't re-run OCR repeatedly on an idle slide.
            self.state.scene_triggered = True
            self.state.last_triggered_mono = now
            settle_elapsed_ms = settle_elapsed_s * 1000.0

        if not self._config.ocr_enabled:
            return DetectionResult(
                should_process=False,
                reason="ocr_disabled",
                phash=phash,
                settle_elapsed_ms=settle_elapsed_ms,
            )

        content_padding = (
            self._config.upload_crop.padding
            if self._config.upload_crop is not None
            else 0.04
        )
        respect_ignore = bool(
            self._config.upload_crop is not None
            and self._config.upload_crop.respect_ignore_regions
        )
        auto_chrome = (
            True
            if self._config.upload_crop is None
            else self._config.upload_crop.auto_strip_chrome
        )
        content_ignore_regions = self._config.ignore_regions if respect_ignore else ()
        content_chrome_regions = (
            self._config.ignore_regions if (not respect_ignore and auto_chrome) else ()
        )
        ocr_max_dim = (
            self._config.upload_crop.max_dim
            if self._config.upload_crop is not None
            else 1280
        )

        ocr_started = time.perf_counter()
        if self._config.crop_before_ocr:
            ocr_image, _ = crop_for_ocr(
                image,
                padding=content_padding,
                ignore_regions=content_ignore_regions,
                chrome_regions=content_chrome_regions,
                max_dim=ocr_max_dim,
            )
        else:
            ocr_image = image
        view = self._recognize(self._ocr, ocr_image)
        ocr_engine_used = getattr(self._ocr, "name", type(self._ocr).__name__)
        used_ocr_fallback = False
        if not view.classification.is_question and self._fallback_ocr is not None:
            used_ocr_fallback = True
            alternative = self._recognize(self._fallback_ocr, ocr_image)
            if alternative.classification.is_question:
                view = alternative
                ocr_engine_used = getattr(
                    self._fallback_ocr, "name", type(self._fallback_ocr).__name__
                )

        ocr_ms = (time.perf_counter() - ocr_started) * 1000.0
        prompt_key, prompt_is_interrogative = self._prompt_key(view.classification)
        similarity_threshold = None if self._config.deduplication else 100.0
        dedup_phash = (
            compute_content_phash(
                full_image,
                detection_crop=self._config.crop,
                detection_image=image,
                ignore_regions=content_ignore_regions,
                chrome_regions=content_chrome_regions,
                padding=content_padding,
            )
            if self._config.visual_change_detection
            else None
        )

        with self._lock:
            hands_on = (
                HandsOnFrame.from_ocr(view.classification, view.ocr_result)
                if view.classification.is_pbq and view.classification.is_question
                else None
            )
            previous_hands_on = self._hands_on_frame
            same_task = (
                hands_on is not None and previous_hands_on is not None
                and hands_on.same_task(previous_hands_on)
            )
            hands_on_progress = bool(
                same_task and hands_on.has_new_output(previous_hands_on)
            )
            if same_task and not hands_on_progress:
                self.state.duplicates_skipped += 1
                return DetectionResult(
                    should_process=False, reason="duplicate_question", is_duplicate=True,
                    classifier_reasons=tuple(view.classification.reasons),
                    raw_text=view.raw_text, confidence=view.classification.confidence,
                    ocr_ms=ocr_ms, used_ocr_fallback=used_ocr_fallback,
                    ocr_engine=ocr_engine_used, settle_mode=settle_mode,
                    settle_elapsed_ms=settle_elapsed_ms,
                )
            if hands_on is not None or "non_question_screen" in view.classification.reasons:
                match = DuplicateMatch(is_duplicate=False)
            else:
                match = self._dedup.check_duplicate(
                    view.normalized,
                    phash=dedup_phash,
                    question_number=view.classification.number,
                    prompt_text=prompt_key,
                    prompt_is_interrogative=prompt_is_interrogative,
                    similarity_threshold=similarity_threshold,
                    allow_visual_override=(
                        view.figure_result.has_figure or has_visual_cue(view.clean_text)
                    ),
                )
            continuation_conversation_id = (
                self._last_active_conversation_id if hands_on_progress else None
            )
            is_continuation = continuation_conversation_id is not None
            if match.is_duplicate or not view.classification.is_question:
                if match.is_duplicate:
                    self.state.duplicates_skipped += 1
                    matched = match.matched_entry
                    if (
                        matched is not None
                        and matched.answer_id is not None
                        and matched.answer_id != self._displayed_answer_id
                    ):
                        self._displayed_answer_id = matched.answer_id
                        self._active_question = view.classification
                        self._active_token = None
                        self._hands_on_frame = None
                        self._completed_hands_on_frame = None
                        self._last_active_mono = now
                        self._last_active_token = None
                        self._last_active_conversation_id = matched.conversation_id
                        return DetectionResult(
                            should_process=False,
                            reason="cached_replay",
                            raw_text=view.raw_text,
                            normalized_text=view.normalized,
                            confidence=view.classification.confidence,
                            phash=phash,
                            is_duplicate=True,
                            ocr_ms=ocr_ms,
                            used_ocr_fallback=used_ocr_fallback,
                            settle_elapsed_ms=settle_elapsed_ms,
                            settle_mode=settle_mode,
                            ocr_engine=ocr_engine_used,
                            classifier_reasons=tuple(view.classification.reasons),
                            dedup_similarity=match.similarity,
                            dedup_phash_distance=match.phash_distance,
                            replay_answer_id=matched.answer_id,
                            replay_conversation_id=matched.conversation_id,
                            ocr_mean_score=view.ocr_result.mean_score,
                            ocr_weighted_score=(
                                view.ocr_result.weighted_score
                                if view.ocr_result.weighted_score is not None
                                else view.ocr_result.mean_score
                            ),
                            has_visual_figure=view.figure_result.has_figure,
                            figure_area_ratio=view.figure_result.figure_area_ratio,
                            figure_detail=view.figure_result.detail,
                            clean_text=view.clean_text,
                        )
                followup = (
                    self._classify_followup_locked(view, now)
                    if not match.is_duplicate and self._hands_on_frame is None
                    else None
                )
                if followup == "scroll_continuation":
                    is_continuation = True
                    continuation_conversation_id = self._last_active_conversation_id

                if not is_continuation and followup != "new_question":
                    rej_reason = "duplicate_question" if match.is_duplicate else "not_a_question"
                    self._record_near_miss_locked(
                        reason=rej_reason,
                        confidence=view.classification.confidence,
                        ocr_text=view.raw_text,
                        classifier_reasons=tuple(view.classification.reasons),
                        dedup_similarity=match.similarity,
                        dedup_phash_distance=match.phash_distance,
                        ocr_engine=ocr_engine_used,
                        settle_mode=settle_mode,
                        jpeg_bytes=jpeg_bytes,
                    )
                    return DetectionResult(
                        should_process=False,
                        reason=rej_reason,
                        raw_text=view.raw_text,
                        normalized_text=view.normalized,
                        confidence=view.classification.confidence,
                        phash=phash,
                        is_duplicate=match.is_duplicate,
                        ocr_ms=ocr_ms,
                        used_ocr_fallback=used_ocr_fallback,
                        settle_elapsed_ms=settle_elapsed_ms,
                        settle_mode=settle_mode,
                        ocr_engine=ocr_engine_used,
                        classifier_reasons=tuple(view.classification.reasons),
                        dedup_similarity=match.similarity,
                        dedup_phash_distance=match.phash_distance,
                        ocr_mean_score=view.ocr_result.mean_score,
                        ocr_weighted_score=(
                            view.ocr_result.weighted_score
                            if view.ocr_result.weighted_score is not None
                            else view.ocr_result.mean_score
                        ),
                        has_visual_figure=view.figure_result.has_figure,
                        figure_area_ratio=view.figure_result.figure_area_ratio,
                        figure_detail=view.figure_result.detail,
                        clean_text=view.clean_text,
                    )

            dedup_token = self._dedup.reserve(
                view.normalized,
                phash=dedup_phash,
                question_number=view.classification.number,
                prompt_text=prompt_key,
            )
            if not is_continuation or hands_on_progress:
                self._active_question = view.classification
            self._active_token = dedup_token
            self._hands_on_frame = hands_on
            if not hands_on_progress:
                self._completed_hands_on_frame = None
            self._last_active_mono = now
            self._last_active_token = dedup_token
            if not is_continuation:
                self._last_active_conversation_id = None
            self.state.questions_detected += 1

        accepted_mono = time.perf_counter()
        upload_crop = self._config.upload_crop
        if (
            view.classification.is_pbq
            and upload_crop is not None
            and upload_crop.mode == "content"
            and not upload_crop.respect_ignore_regions
        ):
            # The instructions and live terminal can occupy separate panes.
            upload_crop = upload_crop.model_copy(update={"mode": "full"})
        upload_bytes, upload_media_type, used_fallback, upload_w, upload_h = (
            prepare_upload_image_details(
                full_image,
                detection_crop=self._config.crop,
                upload_crop=upload_crop,
                detection_image=image,
                ignore_regions=content_ignore_regions,
                chrome_regions=content_chrome_regions,
            )
        )
        prepared_mono = time.perf_counter()
        return DetectionResult(
            should_process=True,
            reason=(
                "hands_on_progress" if hands_on_progress
                else "scroll_continuation" if is_continuation
                else "new_question_detected"
            ),
            raw_text=view.raw_text,
            normalized_text=view.normalized,
            confidence=view.classification.confidence,
            phash=phash,
            cropped_jpeg_bytes=upload_bytes,
            upload_media_type=upload_media_type,
            accepted_mono=accepted_mono,
            prepared_mono=prepared_mono,
            used_wider_fallback=used_fallback,
            ocr_ms=ocr_ms,
            used_ocr_fallback=used_ocr_fallback,
            settle_elapsed_ms=settle_elapsed_ms,
            settle_mode=settle_mode,
            ocr_engine=ocr_engine_used,
            classifier_reasons=tuple(view.classification.reasons),
            dedup_similarity=match.similarity,
            dedup_phash_distance=match.phash_distance,
            upload_width=upload_w,
            upload_height=upload_h,
            dedup_token=dedup_token,
            is_continuation=is_continuation,
            is_pbq=hands_on is not None,
            continuation_conversation_id=continuation_conversation_id,
            ocr_mean_score=view.ocr_result.mean_score,
            ocr_weighted_score=(
                view.ocr_result.weighted_score
                if view.ocr_result.weighted_score is not None
                else view.ocr_result.mean_score
            ),
            has_visual_figure=view.figure_result.has_figure,
            figure_area_ratio=view.figure_result.figure_area_ratio,
            figure_detail=view.figure_result.detail,
            clean_text=view.clean_text,
        )
