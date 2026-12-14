"""FastAPI route definitions for health, status, responses, history, and metrics."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import HTMLResponse, StreamingResponse

from app.api.auth import require_bearer_token
from app.api.schemas import (
    HealthResponse,
    HistoryResponse,
    QuestionResponse,
    RetryFullRequest,
    StatusResponse,
)
from app.processing.worker import NoActiveQuestionError, NoCapturedFrameError
from app.storage.repository import QuestionRecord

router = APIRouter()
_LIVE_HEADERS = {"Cache-Control": "no-store"}


def _to_schema(record: QuestionRecord) -> QuestionResponse:
    return QuestionResponse(
        id=record.id,
        conversation_id=record.conversation_id,
        frame_id=record.frame_id,
        detected_at=record.detected_at,
        completed_at=record.completed_at,
        status=record.status,
        ocr_text=record.ocr_text,
        confidence=record.confidence,
        model=record.model,
        answer_text=record.answer_text,
        error=record.error,
        latency_ms=record.latency_ms,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def get_health() -> HealthResponse:
    """Public liveness/health endpoint."""
    return HealthResponse(status="ok")


@router.get(
    "/status",
    response_model=StatusResponse,
    dependencies=[Depends(require_bearer_token)],
    tags=["system"],
)
async def get_status(request: Request) -> StatusResponse:
    """Return runtime status of the MJPEG source, worker, and repository."""
    ctx = request.app.state.container
    q_size = ctx.worker.submission_queue_size
    q_max = ctx.worker.submission_queue_maxsize
    return StatusResponse(
        source_connected=ctx.mjpeg_client.connected,
        source_url=ctx.config.source.url,
        source_last_error=ctx.mjpeg_client.last_error,
        buffer_size=ctx.buffer.qsize(),
        worker_active=ctx.worker.processing_active,
        model=ctx.config.llm.model,
        history_count=ctx.repository.count(),
        submission_queue_size=q_size,
        submission_queue_maxsize=q_max,
        submission_queue_dropped=ctx.metrics.submission_queue_dropped,
        submission_queue_saturated=(q_max > 0 and q_size >= q_max),
    )


@router.get(
    "/latest",
    response_model=QuestionResponse,
    responses={202: {"model": QuestionResponse}},
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
)
async def get_latest(request: Request, response: Response) -> QuestionResponse:
    """Return the latest completed result, or the current status before completion."""
    repo = request.app.state.container.repository
    record = repo.get_latest_completed()
    if record is None:
        record = repo.get_latest()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No question detected yet",
            headers=_LIVE_HEADERS,
        )
    response.headers.update(_LIVE_HEADERS)
    if record.status == "pending":
        response.status_code = status.HTTP_202_ACCEPTED
    result = _to_schema(record)
    if record.status != "completed":
        result.answer_text = None
    return result


@router.get(
    "/",
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
    responses={200: {"content": {"text/plain": {}}}, 204: {"description": "Current answer unavailable"}},
)
@router.get(
    "/latest/text",
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
    responses={200: {"content": {"text/plain": {}}}, 204: {"description": "Current answer unavailable"}},
)
async def get_latest_text(request: Request) -> Response:
    """Return the most recent non-empty completed LLM output as text/plain."""
    repo = request.app.state.container.repository
    record = repo.get_latest_completed()
    if record is not None and record.answer_text is not None:
        return Response(content=record.answer_text, media_type="text/plain", headers=_LIVE_HEADERS)
    if repo.get_latest() is not None:
        return Response(status_code=status.HTTP_204_NO_CONTENT, headers=_LIVE_HEADERS)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="No question detected yet",
        headers=_LIVE_HEADERS,
    )


@router.get(
    "/history",
    response_model=HistoryResponse,
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
)
async def get_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
) -> HistoryResponse:
    """Return recent question processing history (newest first)."""
    repo = request.app.state.container.repository
    records = repo.list_history(limit=limit)
    return HistoryResponse(
        items=[_to_schema(r) for r in records],
        total=repo.count(),
    )


@router.get(
    "/questions/{question_id}",
    response_model=QuestionResponse,
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
)
async def get_question(question_id: str, request: Request) -> QuestionResponse:
    """Return a specific question and response by ID."""
    record = request.app.state.container.repository.get_by_id(question_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Question {question_id} not found",
        )
    return _to_schema(record)


@router.get(
    "/events",
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
)
async def stream_events(request: Request) -> StreamingResponse:
    """Stream live question detection, completion, failure, and replay events over SSE."""
    repo = request.app.state.container.repository
    queue = repo.subscribe()

    async def event_stream() -> AsyncIterator[str]:
        try:
            yield f"data: {json.dumps({'event': 'connected'})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: {item['event']}\ndata: {json.dumps(item)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            repo.unsubscribe(queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=_LIVE_HEADERS,
    )


@router.get(
    "/metrics",
    dependencies=[Depends(require_bearer_token)],
    tags=["system"],
)
async def get_metrics(request: Request) -> dict[str, Any]:
    """Return operational metrics."""
    return request.app.state.container.metrics.snapshot()


def _respond_manual_capture(record: QuestionRecord, response: Response) -> QuestionResponse:
    response.headers.update(_LIVE_HEADERS)
    if record.status == "pending":
        response.status_code = status.HTTP_202_ACCEPTED
    return _to_schema(record)


@router.post(
    "/api/capture/force",
    response_model=QuestionResponse,
    responses={202: {"model": QuestionResponse}, 409: {"description": "No captured frame"}},
    dependencies=[Depends(require_bearer_token)],
    tags=["capture"],
)
async def force_capture(request: Request, response: Response) -> QuestionResponse:
    """Force immediate capture and submission of the latest frame, bypassing gates."""
    worker = request.app.state.container.worker
    try:
        record = await worker.force_capture()
    except NoCapturedFrameError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _respond_manual_capture(record, response)


@router.post(
    "/api/capture/retry-full",
    response_model=QuestionResponse,
    responses={202: {"model": QuestionResponse}, 409: {"description": "No captured frame"}},
    dependencies=[Depends(require_bearer_token)],
    tags=["capture"],
)
async def retry_full_capture(
    request: Request,
    response: Response,
    payload: RetryFullRequest | None = Body(default=None),
) -> QuestionResponse:
    """Re-send the latest frame uncropped at detail=high with optional model override."""
    worker = request.app.state.container.worker
    model = payload.model if payload is not None else None
    try:
        record = await worker.retry_full(model=model)
    except NoCapturedFrameError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _respond_manual_capture(record, response)


@router.post(
    "/api/capture/attach-view",
    response_model=QuestionResponse,
    responses={202: {"model": QuestionResponse}, 409: {"description": "No active question or frame"}},
    dependencies=[Depends(require_bearer_token)],
    tags=["capture"],
)
async def attach_view_capture(request: Request, response: Response) -> QuestionResponse:
    """Attach the latest frame as an additional view to the active question conversation."""
    worker = request.app.state.container.worker
    try:
        record = await worker.attach_view()
    except (NoCapturedFrameError, NoActiveQuestionError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _respond_manual_capture(record, response)


@router.get(
    "/api/debug/near-misses",
    dependencies=[Depends(require_bearer_token)],
    tags=["debug"],
)
async def get_near_misses(request: Request) -> dict[str, Any]:
    """Return buffered gray-zone and low-similarity near-miss rejections for auditing."""
    items = request.app.state.container.detector.get_near_misses()
    return {"items": items, "total": len(items)}


@router.get(
    "/latest/image",
    dependencies=[Depends(require_bearer_token)],
    tags=["questions"],
)
async def get_latest_image(request: Request) -> Response:
    """Return the screenshot associated with the most recent completed answer."""
    repo = request.app.state.container.repository
    record = repo.get_latest_completed()
    if record is None or record.submission_mode == "text_only" or not record.image_bytes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No completed question image available",
            headers=_LIVE_HEADERS,
        )
    return Response(
        content=record.image_bytes,
        media_type=record.image_media_type,
        headers=_LIVE_HEADERS,
    )


@router.get(
    "/ui/latest",
    dependencies=[Depends(require_bearer_token)],
    tags=["ui"],
)
async def get_ui_latest(request: Request, response: Response) -> dict[str, Any]:
    """Return latest completed answer along with prompt text and image metadata for /ui."""
    repo = request.app.state.container.repository
    record = repo.get_latest_completed()
    if record is None:
        if repo.get_latest() is not None:
            response.status_code = status.HTTP_204_NO_CONTENT
            response.headers.update(_LIVE_HEADERS)
            return {}
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No completed question yet",
            headers=_LIVE_HEADERS,
        )
    response.headers.update(_LIVE_HEADERS)
    return {
        "id": record.id,
        "frame_id": record.frame_id,
        "model": record.model,
        "latency_ms": record.latency_ms,
        "completed_at": record.completed_at.isoformat() if record.completed_at else None,
        "answer_text": record.answer_text or "",
        "submission_mode": record.submission_mode,
        "image_sent": record.submission_mode != "text_only",
        "sent_text": record.sent_text if record.submission_mode == "text_only" else None,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        "total_tokens": record.total_tokens,
        "has_image": record.submission_mode != "text_only" and bool(record.image_bytes),
    }


_TEMP_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Stealth Screenshots — Live View</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1117;
      --panel: #171a23;
      --border: #282d3d;
      --text: #e6e8ef;
      --muted: #939ab0;
      --accent: #6ea8fe;
      --ok: #3fb950;
      --warn: #d29922;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 16px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
      padding: 12px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    .title { font-weight: 600; font-size: 16px; }
    .meta { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; font-size: 13px; color: var(--muted); }
    .badge {
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: #232838;
      color: var(--text);
    }
    .badge.ok { background: rgba(63, 185, 80, 0.16); color: var(--ok); }
    .badge.warn { background: rgba(210, 153, 34, 0.16); color: var(--warn); }
    .token-box { display: flex; align-items: center; gap: 6px; }
    input[type="password"], input[type="text"] {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 9px;
      font-size: 13px;
      width: 140px;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 16px;
    }
    @media (max-width: 960px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      min-height: 220px;
    }
    .card h2 {
      margin: 0;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 14px;
      line-height: 1.55;
    }
    .answer-text {
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      font-size: 16px;
      line-height: 1.6;
    }
    .shot-wrap {
      background: #090b10;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 180px;
    }
    .shot-wrap img {
      max-width: 100%;
      max-height: 420px;
      border-radius: 4px;
      display: block;
    }
    .empty { color: var(--muted); font-size: 13px; font-style: italic; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">Stealth Screenshots — Temporary Live GUI</div>
      <div class="meta" id="meta">Waiting for data...</div>
    </div>
    <div class="meta">
      <span class="badge" id="statusBadge">Connecting</span>
      <label class="token-box">
        Token:
        <input id="tokenInput" type="password" placeholder="SERVER_TOKEN" />
      </label>
    </div>
  </header>

  <div class="grid">
    <section class="card">
      <h2>
        <span>Latest Completed Answer</span>
        <span id="answerId" class="badge"></span>
      </h2>
      <pre id="answerText" class="answer-text empty">No completed answer yet.</pre>
    </section>

    <div style="display:flex; flex-direction:column; gap:16px;">
      <section class="card">
        <h2>
          <span>Screenshot</span>
          <span id="modeBadge" class="badge"></span>
        </h2>
        <div class="shot-wrap">
          <img id="shotImg" alt="Latest screenshot" style="display:none;" />
          <span id="shotEmpty" class="empty">No screenshot yet.</span>
        </div>
      </section>

      <section class="card">
        <h2>
          <span>Exact OCR Text Sent to LLM</span>
          <span id="textHint" class="badge"></span>
        </h2>
        <pre id="sentText" class="empty">No text sent yet.</pre>
      </section>
    </div>
  </div>

  <script>
    const params = new URLSearchParams(window.location.search);
    const tokenInput = document.getElementById("tokenInput");
    const initialToken = params.get("token") || localStorage.getItem("ss_token") || "test";
    tokenInput.value = initialToken;
    tokenInput.addEventListener("input", () => {
      localStorage.setItem("ss_token", tokenInput.value);
    });

    const statusBadge = document.getElementById("statusBadge");
    const metaEl = document.getElementById("meta");
    const answerIdEl = document.getElementById("answerId");
    const answerTextEl = document.getElementById("answerText");
    const modeBadgeEl = document.getElementById("modeBadge");
    const shotImgEl = document.getElementById("shotImg");
    const shotEmptyEl = document.getElementById("shotEmpty");
    const textHintEl = document.getElementById("textHint");
    const sentTextEl = document.getElementById("sentText");

    let lastImageId = null;
    let currentBlobUrl = null;

    async function refresh() {
      const token = tokenInput.value.trim();
      const headers = token ? { Authorization: `Bearer ${token}` } : {};
      try {
        const res = await fetch("/ui/latest", { headers, cache: "no-store" });
        if (res.status === 401 || res.status === 503) {
          statusBadge.textContent = "Auth error (" + res.status + ")";
          statusBadge.className = "badge warn";
          return;
        }
        if (res.status === 404 || res.status === 204) {
          statusBadge.textContent = res.status === 204 ? "Pending first answer..." : "Waiting for question";
          statusBadge.className = "badge warn";
          return;
        }
        if (!res.ok) {
          statusBadge.textContent = "HTTP " + res.status;
          statusBadge.className = "badge warn";
          return;
        }

        const data = await res.json();
        statusBadge.textContent = "Live (1s)";
        statusBadge.className = "badge ok";

        const latency = data.latency_ms != null ? `${Math.round(data.latency_ms)} ms` : "—";
        const ts = data.completed_at ? new Date(data.completed_at).toLocaleTimeString() : "—";
        const tokensSent = data.prompt_tokens != null ? `${data.prompt_tokens}` : "—";
        const totalTok = data.total_tokens != null ? ` (total ${data.total_tokens})` : "";
        const imgSentLabel = data.image_sent ? "Yes" : "No";
        metaEl.textContent =
          `Model: ${data.model} · Image sent: ${imgSentLabel} · Tokens sent: ${tokensSent}${totalTok} · Latency: ${latency} · Completed: ${ts}`;

        answerIdEl.textContent = data.id;
        answerTextEl.textContent = data.answer_text;
        answerTextEl.classList.remove("empty");

        const imageSent = Boolean(data.image_sent);
        modeBadgeEl.textContent = imageSent
          ? "Image sent to LLM: YES (vision)"
          : "Image sent to LLM: NO (text-only fast-path)";
        modeBadgeEl.className = imageSent ? "badge ok" : "badge warn";

        if (!imageSent) {
          textHintEl.textContent = "Sent to LLM";
          sentTextEl.textContent = data.sent_text || "(empty)";
          sentTextEl.classList.remove("empty");
        } else {
          textHintEl.textContent = "Not sent (vision mode)";
          sentTextEl.textContent = "(None — image was sent to the LLM, no OCR text was sent.)";
          sentTextEl.classList.add("empty");
        }

        if (data.has_image && data.id !== lastImageId) {
          const imgRes = await fetch("/latest/image", { headers, cache: "no-store" });
          if (imgRes.ok) {
            const blob = await imgRes.blob();
            if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
            currentBlobUrl = URL.createObjectURL(blob);
            shotImgEl.src = currentBlobUrl;
            shotImgEl.style.display = "block";
            shotEmptyEl.style.display = "none";
            lastImageId = data.id;
          }
        } else if (!data.has_image) {
          shotImgEl.style.display = "none";
          shotEmptyEl.textContent = imageSent
            ? "No screenshot available."
            : "No image sent to LLM (text-only fast-path used).";
          shotEmptyEl.style.display = "block";
          lastImageId = null;
        }
      } catch (err) {
        statusBadge.textContent = "Disconnected";
        statusBadge.className = "badge warn";
      }
    }

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


@router.get("/ui", response_class=HTMLResponse, tags=["ui"])
async def get_temp_ui() -> HTMLResponse:
    """Serve a temporary live-updating GUI showing the latest answer, screenshot, and prompt text."""
    return HTMLResponse(content=_TEMP_UI_HTML, headers=_LIVE_HEADERS)
