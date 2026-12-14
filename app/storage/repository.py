"""Bounded in-memory repository for detected questions and LLM responses."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal


@dataclass(slots=True)
class QuestionRecord:
    id: str
    conversation_id: str
    frame_id: int
    detected_at: datetime
    status: Literal["pending", "completed", "failed"]
    ocr_text: str
    confidence: float
    model: str
    completed_at: datetime | None = None
    answer_text: str | None = None
    error: str | None = None
    latency_ms: float | None = None
    image_bytes: bytes | None = None
    image_media_type: str = "image/jpeg"
    submission_mode: str = "image"
    sent_text: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class InMemoryQuestionRepository:
    """Thread-safe bounded in-memory history of question processing records."""

    def __init__(self, max_history: int = 100) -> None:
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        self._max_history = max_history
        self._lock = threading.Lock()
        self._order: deque[str] = deque()
        self._records: dict[str, QuestionRecord] = {}
        self._seq: int = 0
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def subscribe(self, max_queue_size: int = 128) -> asyncio.Queue[dict[str, Any]]:
        """Subscribe to live question/answer events for SSE delivery."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove an SSE subscriber queue."""
        with self._lock:
            self._subscribers = [item for item in self._subscribers if item[1] is not queue]

    @staticmethod
    def _push_queue(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

    def _notify_locked(self, event_type: str, record: QuestionRecord, *, delta: str | None = None) -> None:
        if not self._subscribers:
            return
        payload: dict[str, Any] = {
            "event": event_type,
            "id": record.id,
            "conversation_id": record.conversation_id,
            "frame_id": record.frame_id,
            "status": record.status,
            "answer_text": record.answer_text,
            "latency_ms": record.latency_ms,
            "error": record.error,
        }
        if delta is not None:
            payload["delta"] = delta
        for loop, queue in list(self._subscribers):
            if loop.is_closed():
                continue
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self._push_queue(queue, payload)
            else:
                loop.call_soon_threadsafe(self._push_queue, queue, payload)

    def create_pending(
        self,
        *,
        frame_id: int,
        ocr_text: str,
        confidence: float,
        model: str,
        conversation_id: str | None = None,
    ) -> QuestionRecord:
        with self._lock:
            self._seq += 1
            qid = f"q-{self._seq:06d}"
            record = QuestionRecord(
                id=qid,
                conversation_id=conversation_id or qid,
                frame_id=frame_id,
                detected_at=datetime.now(timezone.utc),
                status="pending",
                ocr_text=ocr_text,
                confidence=confidence,
                model=model,
            )
            if len(self._order) >= self._max_history:
                oldest_id = self._order.popleft()
                self._records.pop(oldest_id, None)
            self._order.append(qid)
            self._records[qid] = record
            self._notify_locked("question_pending", record)
            return record

    def set_submission_payload(
        self,
        question_id: str,
        *,
        image_bytes: bytes | None,
        image_media_type: str,
        submission_mode: str,
        sent_text: str | None,
    ) -> None:
        """Attach captured screenshot and submission mode metadata to a record."""
        with self._lock:
            record = self._records.get(question_id)
            if record is None:
                return
            record.image_bytes = image_bytes
            record.image_media_type = image_media_type
            record.submission_mode = submission_mode
            record.sent_text = sent_text

    def set_usage(
        self,
        question_id: str,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int | None,
    ) -> None:
        """Store token usage counts reported by the LLM endpoint."""
        with self._lock:
            record = self._records.get(question_id)
            if record is None:
                return
            record.prompt_tokens = prompt_tokens
            record.completion_tokens = completion_tokens
            record.total_tokens = total_tokens

    def update_partial_answer(
        self,
        question_id: str,
        *,
        answer_text: str,
        delta: str | None = None,
    ) -> QuestionRecord | None:
        """Store partial streaming answer text on a pending record and notify SSE subscribers."""
        with self._lock:
            record = self._records.get(question_id)
            if record is None or record.status != "pending":
                return None
            record.answer_text = answer_text
            self._notify_locked("answer_delta", record, delta=delta)
            return record

    def mark_completed(
        self,
        question_id: str,
        *,
        answer_text: str | None,
        latency_ms: float,
        model: str | None = None,
    ) -> QuestionRecord | None:
        with self._lock:
            record = self._records.get(question_id)
            if record is None or record.status != "pending":
                return None
            record.status = "completed"
            record.answer_text = answer_text
            record.latency_ms = latency_ms
            if model is not None:
                record.model = model
            record.completed_at = datetime.now(timezone.utc)
            self._notify_locked("answer_completed", record)
            return record

    def replay_completed(
        self,
        source_question_id: str,
        *,
        frame_id: int,
    ) -> QuestionRecord | None:
        """Re-emit a cached completed answer as the latest record with zero LLM latency."""
        with self._lock:
            source = self._records.get(source_question_id)
            if (
                source is None
                or source.status != "completed"
                or (source.answer_text is not None and not source.answer_text.strip())
            ):
                return None
            self._seq += 1
            qid = f"q-{self._seq:06d}"
            now = datetime.now(timezone.utc)
            replayed = QuestionRecord(
                id=qid,
                conversation_id=source.conversation_id,
                frame_id=frame_id,
                detected_at=now,
                completed_at=now,
                status="completed",
                ocr_text=source.ocr_text,
                confidence=source.confidence,
                model=source.model,
                answer_text=source.answer_text,
                latency_ms=0.0,
            )
            if len(self._order) >= self._max_history:
                oldest_id = self._order.popleft()
                self._records.pop(oldest_id, None)
            self._order.append(qid)
            self._records[qid] = replayed
            self._notify_locked("cached_replay", replayed)
            return replayed

    def mark_failed(
        self,
        question_id: str,
        *,
        error: str,
        latency_ms: float | None = None,
    ) -> QuestionRecord | None:
        with self._lock:
            record = self._records.get(question_id)
            if record is None or record.status != "pending":
                return None
            record.status = "failed"
            record.answer_text = None
            record.error = error
            record.latency_ms = latency_ms
            record.completed_at = datetime.now(timezone.utc)
            self._notify_locked("answer_failed", record)
            return record

    def get_by_id(self, question_id: str) -> QuestionRecord | None:
        with self._lock:
            return self._records.get(question_id)

    def get_latest(self) -> QuestionRecord | None:
        with self._lock:
            return self._records[self._order[-1]] if self._order else None

    def get_latest_completed(self) -> QuestionRecord | None:
        with self._lock:
            for qid in reversed(self._order):
                record = self._records.get(qid)
                if (
                    record is not None
                    and record.status == "completed"
                    and (record.answer_text is None or record.answer_text.strip())
                ):
                    return record
            return None

    def list_history(self, limit: int = 50) -> list[QuestionRecord]:
        with self._lock:
            ids = list(reversed(self._order))[: max(0, limit)]
            return [self._records[qid] for qid in ids if qid in self._records]

    def count(self) -> int:
        with self._lock:
            return len(self._records)
