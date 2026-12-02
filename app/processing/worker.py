"""Async worker coordinating serial question detection and bounded concurrent LLM submission."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from app.detection.state import QuestionDetector
from app.llm.client import LLMClientError, LLMRequestSuperseded, MultimodalLLMClient
from app.metrics import MetricsRegistry
from app.source.buffer import BoundedFrameBuffer
from app.storage.repository import InMemoryQuestionRepository

logger = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class SubmissionItem:
    """One newly detected question awaiting submission."""

    record_id: str
    payload_bytes: bytes
    media_type: str
    arrived_mono: float
    accepted_mono: float
    enqueued_mono: float
    superseded: asyncio.Event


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
                self._repository.mark_failed(queued.record_id, error="worker_shutdown")
                self._metrics.inc("questions_never_reached_endpoint")
            self._metrics.set_value("submission_queue_size", 0)
            self.processing_active = False

    async def _sender_loop(self) -> None:
        while not self._stop_event.is_set():
            item = await self._submission_queue.get()
            self._metrics.set_value("submission_queue_size", self._submission_queue.qsize())
            await self._submit_item(item)

    def _mark_superseded(self, item: SubmissionItem, *, attempted: bool) -> None:
        self._repository.mark_failed(item.record_id, error="superseded")
        self._metrics.inc("submissions_superseded")
        if not attempted:
            self._metrics.inc("questions_never_reached_endpoint")

    async def _submit_item(self, item: SubmissionItem) -> None:
        started = False
        try:
            if item.superseded.is_set():
                self._mark_superseded(item, attempted=False)
                return
            self._metrics.record_latency(
                "queue_wait_ms", (time.perf_counter() - item.enqueued_mono) * 1000.0
            )
            started = True
            self._active_submissions += 1
            self._metrics.set_value("in_flight_llm_requests", self._active_submissions)
            llm_response = await self._llm_client.answer_question(
                item.payload_bytes,
                image_media_type=item.media_type,
                superseded=item.superseded,
            )
            if llm_response.first_upload_completed_mono is not None:
                d2s_ms = (
                    llm_response.first_upload_completed_mono - item.accepted_mono
                ) * 1000.0
                self._metrics.record_latency("detected_to_sent_ms", d2s_ms)
                self._metrics.record_latency(
                    "frame_to_upload_ms",
                    (llm_response.first_upload_completed_mono - item.arrived_mono) * 1000.0,
                )
            self._repository.mark_completed(
                item.record_id,
                answer_text=llm_response.text,
                latency_ms=llm_response.latency_ms,
            )
            logger.info(
                "Question %s answered (%d ms)",
                item.record_id,
                int(llm_response.latency_ms),
            )
        except LLMRequestSuperseded as exc:
            self._mark_superseded(item, attempted=exc.attempted)
        except asyncio.CancelledError:
            self._repository.mark_failed(item.record_id, error="worker_shutdown")
            if not started:
                self._metrics.inc("questions_never_reached_endpoint")
            raise
        except LLMClientError as exc:
            self._repository.mark_failed(item.record_id, error=str(exc))
            logger.warning("Question %s LLM processing failed: %s", item.record_id, exc)
        except Exception as exc:
            self._repository.mark_failed(item.record_id, error=type(exc).__name__)
            logger.exception("Unexpected error processing question %s", item.record_id)
        finally:
            if started:
                self._active_submissions -= 1
                self._metrics.set_value("in_flight_llm_requests", self._active_submissions)

    async def process_one(
        self,
        frame_id: int,
        jpeg_bytes: bytes,
        *,
        arrived_mono: float | None = None,
    ) -> None:
        """Analyze a single frame serially and enqueue accepted questions for LLM submission."""
        frame_arrived = arrived_mono if arrived_mono is not None else time.perf_counter()
        result = await asyncio.to_thread(self._detector.evaluate_frame, jpeg_bytes)
        self._metrics.record_detection(result.reason, used_ocr_fallback=result.used_ocr_fallback)
        if result.ocr_ms is not None:
            self._metrics.record_latency("ocr_ms", result.ocr_ms)
        if result.reason == "invalid_image":
            self._metrics.inc("malformed_frames")

        if result.is_duplicate:
            self._metrics.inc("duplicates_skipped")
            logger.debug("Skipped duplicate question (frame %d)", frame_id)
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
            "New question detected (frame %d, confidence=%.2f)",
            frame_id,
            result.confidence,
        )

        self._metrics.inc("questions_detected")
        self._metrics.set_value("last_question_at", datetime.now(timezone.utc))

        record = self._repository.create_pending(
            frame_id=frame_id,
            ocr_text=result.raw_text,
            confidence=result.confidence,
            model=self._model_name,
        )

        payload_bytes = (
            result.cropped_jpeg_bytes
            if result.cropped_jpeg_bytes is not None
            else jpeg_bytes
        )
        enqueued_mono = time.perf_counter()
        item = SubmissionItem(
            record_id=record.id,
            payload_bytes=payload_bytes,
            media_type=result.upload_media_type,
            arrived_mono=frame_arrived,
            accepted_mono=accepted_mono,
            enqueued_mono=enqueued_mono,
            superseded=asyncio.Event(),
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
