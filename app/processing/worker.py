"""Async worker coordinating serial question detection and bounded concurrent LLM submission."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.detection.classifier import classify_question, sanitize_ocr_text_for_llm
from app.detection.state import QuestionDetector
from app.llm.client import (
    MAX_PRIOR_VIEWS,
    ChatView,
    LLMClientError,
    LLMRequestSuperseded,
    MultimodalLLMClient,
)
from app.metrics import MetricsRegistry
from app.source.buffer import BoundedFrameBuffer
from app.storage.repository import InMemoryQuestionRepository, QuestionRecord

logger = logging.getLogger(__name__)
_NO_COMMANDS = "[NO_COMMANDS]"
_COMMAND_LIST_PREFIX_RE = re.compile(r"^[ \t]*\d+[.)][ \t]+", re.MULTILINE)


def _build_version() -> str:
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()[:12]


class NoCapturedFrameError(RuntimeError):
    """Raised when a manual capture action runs before any frame has arrived."""


class NoActiveQuestionError(RuntimeError):
    """Raised when attach-view runs without an active question conversation."""


def _format_decision_log(
    *,
    frame_id: int,
    decision: str,
    mode: str = "vision",
    settle_elapsed_ms: float | None,
    settle_mode: str = "",
    ocr_engine: str,
    confidence: float,
    classifier_reasons: tuple[str, ...],
    dedup_similarity: float | None,
    dedup_phash_distance: int | None,
    upload_width: int | None,
    upload_height: int | None,
    payload_size_bytes: int | None,
    vision_reason: str | None = None,
) -> str:
    settle = f"{settle_elapsed_ms:.0f}" if settle_elapsed_ms is not None else "na"
    smode = settle_mode or "na"
    ocr = ocr_engine or "na"
    signals = ",".join(classifier_reasons) if classifier_reasons else "none"
    sim = f"{dedup_similarity:.1f}" if dedup_similarity is not None else "na"
    pdist = str(dedup_phash_distance) if dedup_phash_distance is not None else "na"
    dims = (
        f"{upload_width}x{upload_height}"
        if upload_width is not None and upload_height is not None
        else "na"
    )
    nbytes = "0" if (decision == "cached_replay" or payload_size_bytes is None) else str(payload_size_bytes)
    effective_mode = "cached" if decision == "cached_replay" else mode
    vreason = vision_reason or "none"
    return (
        f"frame={frame_id} decision={decision} mode={effective_mode} settle_ms={settle} settle_mode={smode} "
        f"ocr={ocr} conf={confidence:.2f} signals={signals} dedup_sim={sim} "
        f"phash_dist={pdist} size={dims} bytes={nbytes} vision_reason={vreason}"
    )


@dataclass(frozen=True, slots=True)
class SubmissionItem:
    """One newly detected question awaiting submission."""

    record_id: str
    conversation_id: str
    frame_id: int
    payload_bytes: bytes
    media_type: str
    arrived_mono: float
    accepted_mono: float
    enqueued_mono: float
    superseded: asyncio.Event
    dedup_token: str | None = None
    settle_elapsed_ms: float | None = None
    settle_mode: str = ""
    ocr_engine: str = ""
    confidence: float = 0.0
    classifier_reasons: tuple[str, ...] = ()
    dedup_similarity: float | None = None
    dedup_phash_distance: int | None = None
    upload_width: int | None = None
    upload_height: int | None = None
    image_detail: str | None = None
    model_override: str | None = None
    prior_views: tuple[ChatView, ...] = ()
    is_pbq: bool = False
    mode: str = "vision"
    text_only_content: str | None = None
    vision_reason: str | None = None


class ProcessingWorker:
    """Consumes frames from BoundedFrameBuffer, runs serial detection, and dispatches LLM sends."""

    def __init__(
        self,
        *,
        buffer: BoundedFrameBuffer,
        detector: QuestionDetector,
        llm_client: MultimodalLLMClient,
        repository: InMemoryQuestionRepository,
        metrics: MetricsRegistry,
        model_name: str,
        max_concurrent_requests: int = 1,
    ) -> None:
        self._buffer = buffer
        self._instance_id = uuid4().hex
        self._build_version = _build_version()
        self._detector = detector
        self._llm_client = llm_client
        self._repository = repository
        self._metrics = metrics
        self._model_name = model_name
        self._max_concurrent_requests = max(1, max_concurrent_requests)
        self._submission_queue: asyncio.Queue[SubmissionItem] = asyncio.Queue(maxsize=1)
        self._latest_submission: SubmissionItem | None = None
        self._active_submissions = 0
        self._stop_event = asyncio.Event()
        self.processing_active: bool = False
        self._latest_frame: tuple[int, bytes, float] | None = None
        self._active_conversation_id: str | None = None
        self._views_by_conversation: OrderedDict[str, OrderedDict[str, ChatView]] = OrderedDict()

        self._metrics.set_value(
            "submission_queue_capacity", self._submission_queue.maxsize
        )
        self._metrics.set_value("submission_queue_size", 0)

    @property
    def submission_queue_size(self) -> int:
        return self._submission_queue.qsize()

    @property
    def submission_queue_maxsize(self) -> int:
        return self._submission_queue.maxsize

    def stop(self) -> None:
        self._stop_event.set()

    async def run(self) -> None:
        """Process buffered frames and dispatch the newest pending view."""
        logger.info(
            "Capture worker started instance=%s host=%s pid=%d build=%s prompt=%s",
            self._instance_id, socket.gethostname(), os.getpid(), self._build_version,
            self._llm_client.prompt_version,
        )
        self.processing_active = True
        senders = [
            asyncio.create_task(self._sender_loop(), name=f"llm-sender-{index}")
            for index in range(self._max_concurrent_requests)
        ]
        try:
            while not self._stop_event.is_set():
                try:
                    envelope = await asyncio.wait_for(self._buffer.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue

                await self.process_one(
                    envelope.frame_id,
                    envelope.jpeg_bytes,
                    arrived_mono=envelope.arrived_mono,
                )
        finally:
            self._stop_event.set()
            for sender in senders:
                sender.cancel()
            await asyncio.gather(*senders, return_exceptions=True)
            if not self._submission_queue.empty():
                queued = self._submission_queue.get_nowait()
                self._detector.release_pending(queued.dedup_token)
                self._repository.mark_failed(queued.record_id, error="worker_shutdown")
                self._metrics.inc("questions_never_reached_endpoint")
            self._metrics.set_value("submission_queue_size", 0)
            self.processing_active = False

    async def _sender_loop(self) -> None:
        while not self._stop_event.is_set():
            item = await self._submission_queue.get()
            self._metrics.set_value("submission_queue_size", self._submission_queue.qsize())
            await self._submit_item(item)

    def _log_item_decision(self, item: SubmissionItem, decision: str) -> None:
        nbytes = (
            len(item.text_only_content.encode("utf-8"))
            if item.mode == "text_only" and item.text_only_content is not None
            else len(item.payload_bytes)
        )
        logger.info(
            "%s request_id=%s-%s instance=%s build=%s prompt=%s trigger=%s",
            _format_decision_log(
                frame_id=item.frame_id,
                decision=decision,
                mode=item.mode,
                settle_elapsed_ms=item.settle_elapsed_ms,
                settle_mode=item.settle_mode,
                ocr_engine=item.ocr_engine,
                confidence=item.confidence,
                classifier_reasons=item.classifier_reasons,
                dedup_similarity=item.dedup_similarity,
                dedup_phash_distance=item.dedup_phash_distance,
                upload_width=None if item.mode == "text_only" else item.upload_width,
                upload_height=None if item.mode == "text_only" else item.upload_height,
                payload_size_bytes=nbytes,
                vision_reason=item.vision_reason,
            ),
            self._instance_id,
            item.record_id,
            self._instance_id,
            self._build_version,
            self._llm_client.prompt_version,
            item.classifier_reasons[0] if item.vision_reason == "manual_override" else "automatic",
        )

    def _mark_superseded(self, item: SubmissionItem, *, attempted: bool) -> None:
        self._detector.release_pending(item.dedup_token)
        self._repository.mark_failed(item.record_id, error="superseded")
        self._metrics.inc("submissions_superseded")
        if not attempted:
            self._metrics.inc("questions_never_reached_endpoint")
        self._log_item_decision(item, "superseded")

    async def _submit_item(self, item: SubmissionItem) -> None:
        started = False
        try:
            if item.superseded.is_set():
                self._mark_superseded(item, attempted=False)
                return
            self._log_item_decision(item, "sending")
            self._metrics.record_latency(
                "queue_wait_ms", (time.perf_counter() - item.enqueued_mono) * 1000.0
            )
            started = True
            self._active_submissions += 1
            self._metrics.set_value("in_flight_llm_requests", self._active_submissions)
            llm_response = await self._llm_client.answer_question(
                item.payload_bytes,
                image_media_type=item.media_type,
                image_detail=item.image_detail,
                model=item.model_override,
                prior_views=item.prior_views,
                text_only_content=item.text_only_content,
                superseded=item.superseded,
                request_id=f"{self._instance_id}-{item.record_id}",
            )
            text = llm_response.text
            if item.is_pbq:
                text = _COMMAND_LIST_PREFIX_RE.sub("", text).strip()
            answer_text = None if text == _NO_COMMANDS else text
            if llm_response.first_upload_completed_mono is not None:
                d2s_ms = (
                    llm_response.first_upload_completed_mono - item.accepted_mono
                ) * 1000.0
                self._metrics.record_latency("detected_to_sent_ms", d2s_ms)
                self._metrics.record_latency(
                    "frame_to_upload_ms",
                    (llm_response.first_upload_completed_mono - item.arrived_mono) * 1000.0,
                )
            self._detector.commit_question(
                item.dedup_token,
                answer_id=item.record_id,
                conversation_id=item.conversation_id,
            )
            views = self._views_by_conversation.get(item.conversation_id)
            if views is not None and item.record_id in views:
                views[item.record_id] = replace(views[item.record_id], answer_text=answer_text)
            self._repository.set_usage(
                item.record_id,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
                total_tokens=llm_response.total_tokens,
            )
            self._repository.mark_completed(
                item.record_id,
                answer_text=answer_text,
                latency_ms=llm_response.latency_ms,
                model=llm_response.model,
            )
            self._log_item_decision(item, "sent")
            logger.info(
                "Question %s answered (%d ms)",
                item.record_id,
                int(llm_response.latency_ms),
            )
        except LLMRequestSuperseded as exc:
            self._mark_superseded(item, attempted=exc.attempted)
        except asyncio.CancelledError:
            self._detector.release_pending(item.dedup_token)
            self._repository.mark_failed(item.record_id, error="worker_shutdown")
            if not started:
                self._metrics.inc("questions_never_reached_endpoint")
            raise
        except LLMClientError as exc:
            self._detector.release_pending(item.dedup_token)
            self._repository.mark_failed(item.record_id, error=str(exc))
            self._log_item_decision(item, "failed")
            logger.warning("Question %s LLM processing failed: %s", item.record_id, exc)
        except Exception as exc:
            self._detector.release_pending(item.dedup_token)
            self._repository.mark_failed(item.record_id, error=type(exc).__name__)
            self._log_item_decision(item, "failed")
            logger.exception("Unexpected error processing question %s", item.record_id)
        finally:
            if started:
                self._active_submissions -= 1
                self._metrics.set_value("in_flight_llm_requests", self._active_submissions)

    def _get_latest_frame(self) -> tuple[int, bytes, float]:
        buf_latest = self._buffer.latest()
        if buf_latest is not None and (
            self._latest_frame is None or buf_latest.frame_id >= self._latest_frame[0]
        ):
            return buf_latest.frame_id, buf_latest.jpeg_bytes, buf_latest.arrived_mono
        if self._latest_frame is not None:
            return self._latest_frame
        raise NoCapturedFrameError("No captured frame available")

    def _register_view(
        self,
        *,
        record_id: str,
        conversation_id: str,
        view: ChatView,
        append: bool,
    ) -> tuple[ChatView, ...]:
        if not append or conversation_id not in self._views_by_conversation:
            self._views_by_conversation[conversation_id] = OrderedDict()
        views = self._views_by_conversation[conversation_id]
        prior_views = tuple(views.values())[-MAX_PRIOR_VIEWS:]
        views[record_id] = view
        if len(views) > MAX_PRIOR_VIEWS + 1:
            views.popitem(last=False)
        self._views_by_conversation.move_to_end(conversation_id)
        if len(self._views_by_conversation) > 20:
            self._views_by_conversation.popitem(last=False)
        self._active_conversation_id = conversation_id
        return prior_views

    async def _dispatch_item(self, item: SubmissionItem) -> None:
        self._repository.set_submission_payload(
            item.record_id,
            image_bytes=item.payload_bytes,
            image_media_type=item.media_type,
            submission_mode=item.mode,
            sent_text=item.text_only_content,
        )
        if self._latest_submission is not None:
            self._latest_submission.superseded.set()
        self._latest_submission = item

        if not self.processing_active:
            await self._submit_item(item)
            return

        if not self._submission_queue.empty():
            displaced = self._submission_queue.get_nowait()
            self._mark_superseded(displaced, attempted=False)
            self._metrics.inc("submission_queue_dropped")
        self._submission_queue.put_nowait(item)
        self._metrics.set_value("submission_queue_size", self._submission_queue.qsize())

    async def force_capture(self) -> QuestionRecord:
        """Bypass detection gates and submit the latest captured frame immediately."""
        frame_id, jpeg_bytes, arrived_mono = self._get_latest_frame()
        upload_bytes, media_type, upload_w, upload_h, ocr_text = await asyncio.to_thread(
            self._detector.prepare_manual_upload, jpeg_bytes, full_resolution=False
        )
        now_mono = time.perf_counter()
        self._metrics.inc("questions_detected")
        self._metrics.set_value("last_question_at", datetime.now(timezone.utc))
        record = self._repository.create_pending(
            frame_id=frame_id,
            ocr_text=ocr_text or "[manual_force]",
            confidence=1.0,
            model=self._model_name,
        )
        self._register_view(
            record_id=record.id,
            conversation_id=record.conversation_id,
            view=ChatView(upload_bytes, media_type, None),
            append=False,
        )
        item = SubmissionItem(
            record_id=record.id,
            conversation_id=record.conversation_id,
            frame_id=frame_id,
            payload_bytes=upload_bytes,
            media_type=media_type,
            arrived_mono=arrived_mono,
            accepted_mono=now_mono,
            enqueued_mono=now_mono,
            superseded=asyncio.Event(),
            confidence=1.0,
            classifier_reasons=("manual_force",),
            upload_width=upload_w,
            upload_height=upload_h,
            is_pbq=classify_question(ocr_text).is_pbq,
            vision_reason="manual_override",
        )
        await self._dispatch_item(item)
        return self._repository.get_by_id(record.id) or record

    async def retry_full(self, *, model: str | None = None) -> QuestionRecord:
        """Re-send the latest captured frame uncropped at detail=high with optional model override."""
        frame_id, jpeg_bytes, arrived_mono = self._get_latest_frame()
        upload_bytes, media_type, upload_w, upload_h, ocr_text = await asyncio.to_thread(
            self._detector.prepare_manual_upload, jpeg_bytes, full_resolution=True
        )
        resolved_model = (model or "").strip() or self._model_name
        now_mono = time.perf_counter()
        self._metrics.inc("questions_detected")
        self._metrics.set_value("last_question_at", datetime.now(timezone.utc))
        record = self._repository.create_pending(
            frame_id=frame_id,
            ocr_text=ocr_text or "[manual_retry_full]",
            confidence=1.0,
            model=resolved_model,
            conversation_id=self._active_conversation_id,
        )
        item = SubmissionItem(
            record_id=record.id,
            conversation_id=record.conversation_id,
            frame_id=frame_id,
            payload_bytes=upload_bytes,
            media_type=media_type,
            arrived_mono=arrived_mono,
            accepted_mono=now_mono,
            enqueued_mono=now_mono,
            superseded=asyncio.Event(),
            confidence=1.0,
            classifier_reasons=("manual_retry_full",),
            upload_width=upload_w,
            upload_height=upload_h,
            image_detail="high",
            model_override=resolved_model if model else None,
            is_pbq=classify_question(ocr_text).is_pbq,
            vision_reason="manual_override",
        )
        await self._dispatch_item(item)
        return self._repository.get_by_id(record.id) or record

    async def attach_view(self) -> QuestionRecord:
        """Attach the latest frame as an additional view to the active question conversation."""
        conv_id = self._active_conversation_id
        if not conv_id or not self._views_by_conversation.get(conv_id):
            raise NoActiveQuestionError("No active question to attach view to")
        frame_id, jpeg_bytes, arrived_mono = self._get_latest_frame()
        upload_bytes, media_type, upload_w, upload_h, ocr_text = await asyncio.to_thread(
            self._detector.prepare_manual_upload, jpeg_bytes, full_resolution=False
        )
        now_mono = time.perf_counter()
        self._metrics.inc("questions_detected")
        self._metrics.set_value("last_question_at", datetime.now(timezone.utc))
        record = self._repository.create_pending(
            frame_id=frame_id,
            ocr_text=ocr_text or "[manual_attach_view]",
            confidence=1.0,
            model=self._model_name,
            conversation_id=conv_id,
        )
        prior_views = self._register_view(
            record_id=record.id,
            conversation_id=conv_id,
            view=ChatView(upload_bytes, media_type, None),
            append=True,
        )
        item = SubmissionItem(
            record_id=record.id,
            conversation_id=conv_id,
            frame_id=frame_id,
            payload_bytes=upload_bytes,
            media_type=media_type,
            arrived_mono=arrived_mono,
            accepted_mono=now_mono,
            enqueued_mono=now_mono,
            superseded=asyncio.Event(),
            confidence=1.0,
            classifier_reasons=("manual_attach_view",),
            upload_width=upload_w,
            upload_height=upload_h,
            prior_views=prior_views,
            is_pbq=classify_question(ocr_text).is_pbq,
            vision_reason="manual_override",
        )
        await self._dispatch_item(item)
        return self._repository.get_by_id(record.id) or record

    async def process_one(
        self,
        frame_id: int,
        jpeg_bytes: bytes,
        *,
        arrived_mono: float | None = None,
    ) -> None:
        """Analyze a single frame serially and enqueue accepted questions for LLM submission."""
        frame_arrived = arrived_mono if arrived_mono is not None else time.perf_counter()
        self._latest_frame = (frame_id, jpeg_bytes, frame_arrived)
        result = await asyncio.to_thread(self._detector.evaluate_frame, jpeg_bytes)
        self._metrics.record_detection(result.reason, used_ocr_fallback=result.used_ocr_fallback)
        if result.ocr_ms is not None:
            self._metrics.record_latency("ocr_ms", result.ocr_ms)
        if result.reason == "invalid_image":
            self._metrics.inc("malformed_frames")

        if result.is_duplicate:
            self._metrics.inc("duplicates_skipped")
        if result.reason == "cached_replay" and result.replay_answer_id is not None:
            replayed = self._repository.replay_completed(
                result.replay_answer_id, frame_id=frame_id
            )
            if replayed is not None:
                self._active_conversation_id = replayed.conversation_id
                self._metrics.inc("cached_replays")
                logger.info(
                    _format_decision_log(
                        frame_id=frame_id,
                        decision="cached_replay",
                        mode="cached",
                        settle_elapsed_ms=result.settle_elapsed_ms,
                        settle_mode=result.settle_mode,
                        ocr_engine=result.ocr_engine,
                        confidence=result.confidence,
                        classifier_reasons=result.classifier_reasons,
                        dedup_similarity=result.dedup_similarity,
                        dedup_phash_distance=result.dedup_phash_distance,
                        upload_width=None,
                        upload_height=None,
                        payload_size_bytes=0,
                    )
                )
        elif result.reason in ("not_a_question", "duplicate_question"):
            decision = "duplicate" if result.reason == "duplicate_question" else "not_a_question"
            logger.debug(
                _format_decision_log(
                    frame_id=frame_id,
                    decision=decision,
                    settle_elapsed_ms=result.settle_elapsed_ms,
                    settle_mode=result.settle_mode,
                    ocr_engine=result.ocr_engine,
                    confidence=result.confidence,
                    classifier_reasons=result.classifier_reasons,
                    dedup_similarity=result.dedup_similarity,
                    dedup_phash_distance=result.dedup_phash_distance,
                    upload_width=None,
                    upload_height=None,
                    payload_size_bytes=len(jpeg_bytes),
                )
            )
        if not result.should_process:
            return

        accepted_mono = result.accepted_mono or time.perf_counter()
        prepared_mono = result.prepared_mono or accepted_mono
        self._metrics.record_latency(
            "frame_to_detection_ms", (accepted_mono - frame_arrived) * 1000.0
        )
        self._metrics.record_latency(
            "image_prep_ms", (prepared_mono - accepted_mono) * 1000.0
        )

        logger.info(
            "New question detected (frame %d, reason=%s, confidence=%.2f)",
            frame_id,
            result.reason,
            result.confidence,
        )

        self._metrics.inc("questions_detected")
        self._metrics.set_value("last_question_at", datetime.now(timezone.utc))

        target_conv_id = result.continuation_conversation_id
        if result.is_pbq:
            use_text_only = False
            vision_reason: str | None = "performance_based_task"
        elif target_conv_id is not None:
            use_text_only = False
            vision_reason = "scroll_continuation"
        else:
            ocr_score = result.ocr_weighted_score or result.ocr_mean_score
            use_text_only, vision_reason = self._llm_client.evaluate_text_only_route(
                result.raw_text,
                has_visual_figure=result.has_visual_figure,
                ocr_score=ocr_score,
                figure_detail=result.figure_detail,
            )
        mode = "text_only" if use_text_only else "vision"
        selected_model = self._llm_client.select_model(mode=mode)
        clean_text = (
            sanitize_ocr_text_for_llm(result.clean_text or result.raw_text)
            if use_text_only
            else None
        )

        record = self._repository.create_pending(
            frame_id=frame_id,
            ocr_text=result.raw_text,
            confidence=result.confidence,
            model=selected_model,
            conversation_id=target_conv_id,
        )
        self._detector.set_active_conversation(result.dedup_token, record.conversation_id)

        payload_bytes = (
            result.cropped_jpeg_bytes
            if result.cropped_jpeg_bytes is not None
            else jpeg_bytes
        )
        prior_views = self._register_view(
            record_id=record.id,
            conversation_id=record.conversation_id,
            view=ChatView(payload_bytes, result.upload_media_type, None, text_content=clean_text),
            append=target_conv_id is not None and not result.is_pbq,
        )
        enqueued_mono = time.perf_counter()
        item = SubmissionItem(
            record_id=record.id,
            conversation_id=record.conversation_id,
            frame_id=frame_id,
            payload_bytes=payload_bytes,
            media_type=result.upload_media_type,
            arrived_mono=frame_arrived,
            accepted_mono=accepted_mono,
            enqueued_mono=enqueued_mono,
            superseded=asyncio.Event(),
            dedup_token=result.dedup_token,
            settle_elapsed_ms=result.settle_elapsed_ms,
            settle_mode=result.settle_mode,
            ocr_engine=result.ocr_engine,
            confidence=result.confidence,
            classifier_reasons=result.classifier_reasons,
            dedup_similarity=result.dedup_similarity,
            dedup_phash_distance=result.dedup_phash_distance,
            upload_width=result.upload_width,
            upload_height=result.upload_height,
            prior_views=prior_views,
            is_pbq=result.is_pbq,
            mode=mode,
            text_only_content=clean_text,
            vision_reason=None if mode == "text_only" else vision_reason,
        )
        await self._dispatch_item(item)
