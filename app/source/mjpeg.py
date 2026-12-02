"""Asynchronous MJPEG HTTP streaming client."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

import httpx

from app.config import SourceConfig
from app.metrics import MetricsRegistry
from app.source.buffer import BoundedFrameBuffer
from app.source.nanokvm import MAX_FRAME_BYTES, login
from app.source.parser import MjpegStreamParser, extract_boundary
from app.tls import mounted_ca_context

logger = logging.getLogger(__name__)


class MjpegClient:
    """Persistent async HTTP client that ingests MJPEG frames into a bounded buffer."""

    def __init__(
        self,
        config: SourceConfig,
        buffer: BoundedFrameBuffer,
        metrics: MetricsRegistry,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._buffer = buffer
        self._metrics = metrics
        self._transport = transport
        self._verify = mounted_ca_context()
        self._stop_event = asyncio.Event()
        self.connected: bool = False
        self.last_error: str | None = None

    def stop(self) -> None:
        """Signal the client loop to stop."""
        self._stop_event.set()

    async def run(self) -> None:
        """Continuously consume the MJPEG stream with automatic reconnection."""
        delay = self._config.reconnect_delay

        while not self._stop_event.is_set():
            previous_frame_count = self._metrics.frames_received
            try:
                await self._consume_once()
                delay = self._config.reconnect_delay
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception as exc:
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("MJPEG stream error: %s", self.last_error)
                if self._metrics.frames_received > previous_frame_count:
                    delay = self._config.reconnect_delay

            if self._stop_event.is_set() or not self._config.reconnect:
                break

            self._metrics.inc("reconnects")
            logger.info("Reconnecting to MJPEG source in %.1fs", delay)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            delay = min(delay * 2.0, self._config.max_reconnect_delay)

        self.connected = False

    async def _consume_once(self) -> None:
        timeout = httpx.Timeout(
            connect=self._config.connect_timeout,
            read=self._config.read_timeout,
            write=10.0,
            pool=10.0,
        )
        client_kwargs: dict = {
            "timeout": timeout,
            "verify": self._verify,
            "follow_redirects": self._config.nanokvm is None,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            nano = self._config.nanokvm
            if nano is None:
                await self._read_stream(client, sample_interval=self._config.sample_interval)
                return

            if nano.username:
                await login(client, nano, self._config.url)
            interval = nano.capture_interval.total_seconds()
            try:
                await self._read_stream(client, sample_interval=interval)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 401 or not nano.username:
                    raise
                self.connected = False
                await login(client, nano, self._config.url)
                await self._read_stream(client, sample_interval=interval)

    async def _read_stream(
        self, client: httpx.AsyncClient, *, sample_interval: float | None = None
    ) -> None:
        async with client.stream(
            "GET", self._config.url, headers=self._config.headers or None
        ) as response:
            response.raise_for_status()
            self.connected = True
            self.last_error = None

            content_type = response.headers.get("content-type", "")
            boundary = extract_boundary(content_type)
            parser_limit = self._config.max_buffer_bytes
            is_nanokvm = self._config.nanokvm is not None
            if is_nanokvm:
                if content_type.split(";", 1)[0].strip().lower() != "multipart/x-mixed-replace" or not boundary:
                    raise ValueError("Expected a multipart NanoKVM MJPEG stream")
                parser_limit = min(parser_limit, MAX_FRAME_BYTES + 64 * 1024)
            parser = MjpegStreamParser(
                boundary=boundary,
                max_buffer_bytes=parser_limit,
                validate_decode=False,  # The detector decodes the frames it consumes.
            )

            latest: tuple[bytes, float] | None = None
            first_frame = asyncio.Event()

            async def read_frames() -> None:
                nonlocal latest
                async for chunk in response.aiter_bytes():
                    previous_malformed = parser.malformed_frames
                    for jpeg_bytes in parser.feed(chunk):
                        if is_nanokvm and len(jpeg_bytes) > MAX_FRAME_BYTES:
                            raise ValueError("NanoKVM frame exceeds 4 MiB")
                        frame = (jpeg_bytes, time.perf_counter())
                        self._metrics.inc("frames_received")
                        self._metrics.set_value("last_frame_at", datetime.now(timezone.utc))
                        if sample_interval is None or latest is None:
                            self._publish_frame(*frame)
                        latest = frame
                        first_frame.set()
                    if parser.malformed_frames > previous_malformed:
                        self._metrics.inc("malformed_frames", parser.malformed_frames - previous_malformed)

            async def sample_frames(interval: float) -> None:
                await first_frame.wait()
                while True:
                    await asyncio.sleep(interval)
                    # Change-only streams can pause after one JPEG on a static screen.
                    if latest is not None:
                        self._publish_frame(*latest)

            reader = asyncio.create_task(read_frames())
            stopped = asyncio.create_task(self._stop_event.wait())
            tasks = [reader, stopped]
            if sample_interval is not None:
                tasks.append(asyncio.create_task(sample_frames(sample_interval)))
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
            finally:
                self.connected = False
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    def _publish_frame(self, jpeg_bytes: bytes, arrived_mono: float) -> None:
        previous_dropped = self._buffer.dropped_count
        self._buffer.push_nowait(jpeg_bytes, arrived_mono=arrived_mono)
        if self._buffer.dropped_count > previous_dropped:
            self._metrics.inc("frames_dropped")
