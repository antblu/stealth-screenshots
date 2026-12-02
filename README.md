# MJPEG Question Detection & Multimodal LLM Application

A lightweight, containerized Python 3.12+ application that consumes a continuous MJPEG HTTP stream, detects new questions in authorized educational content using perceptual hashing, SSIM, local OCR, and RapidFuzz deduplication, submits question images to an OpenAI-compatible multimodal LLM endpoint, and exposes answers via a bearer-authenticated FastAPI HTTP API.

## Architecture

- **MJPEG Ingestion (`app/source/`)**: Persistent async `httpx` streaming client with multipart boundary detection, bounded frame buffering, and exponential-backoff reconnection. NanoKVM capture samples the latest frame and can establish stability when the device pauses on a static screen.
- **Question Detection (`app/detection/`)**: Perceptual hashing, localized visual comparison, and frame stability checks gate local OCR. The default hybrid backend tries Tesseract first and falls back to RapidOCR when the first pass cannot identify a question or follow-up.
- **Multimodal LLM Client (`app/llm/`)**: Chat Completions requests with bounded retries and a shared cooldown after HTTP 429. Scrolling or opening an answer menu can send a follow-up with up to three earlier screenshots and their available answers. The endpoint must accept multiple images per conversation.
- **Output HTTP API (`app/api/`)**: FastAPI server on port `8000` with public `/health` and bearer-authenticated `/status`, `/latest`, `/latest/text`, `/history`, `/questions/{id}`, and `/metrics`.

## Configuration

1. Copy `.env.example` to `.env` and fill in your values (do not commit `.env`):
   - `MJPEG_URL`: e.g. `http://127.0.0.1:8080/stream` (native) or `http://host.docker.internal:8080/stream` (Docker)
   - `LLM_ENDPOINT`: `https://llm.example.com/v1/chat/completions`
   - `LLM_MODEL`: `gemma-4-E4B-it-GGUF:UD-Q4_K_XL`
   - `LLM_API_KEY`: your LiteLLM API key
   - `SERVER_TOKEN`: a separate bearer token for this application's HTTP API
2. Adjust `configuration.yaml` or `system_prompt.txt` as needed without modifying source code.

`detection.ocr_backend` accepts `hybrid`, `rapidocr`, and `tesseract`. For local hybrid operation, install Tesseract and the English language data. Adjust `detection.ocr_threads` to control RapidOCR's CPU threads. The default stability check requires two visually similar samples before OCR. The default sends the accepted MJPEG image directly. If you set a crop, make sure it includes prompts, choices, and expanded menus at every scroll position.

The app starts one LLM submission at a time by default (`llm.max_concurrent_requests: 1`). While it is busy, the newest view replaces any pending view. Follow-ups wait for a short pause in changes (`llm.followup_debounce: 0.75` seconds). The app skips retries for superseded views. A 429 pauses submissions and retries in that container for the server's `Retry-After` period. Without that header, the cooldown starts at `llm.rate_limit_backoff_base: 10` seconds and grows on repeated rejections.

### NanoKVM

Set `NANOKVM_URL` to the device's HTTP(S) base URL to use its built-in MJPEG stream. Set `NANOKVM_USERNAME` and `NANOKVM_PASSWORD` (or `NANOKVM_PASSWORD_FILE`) for an authenticated device. The default login mode is `encrypted`. Set `NANOKVM_LOGIN_MODE=plain` for firmware that uses plain web login.

The NanoKVM source uses one long-lived MJPEG connection and samples the newest frame every `CAPTURE_INTERVAL` (default `250ms`). Change an existing `CAPTURE_INTERVAL=10s` override to `250ms` to use the faster cadence.

For a direct `MJPEG_URL` stream, the bundled `source.sample_interval` sets the same 0.25-second cadence. Set it to `null` in a custom YAML file to feed every received frame to detection.

| Setting | Starting value |
| --- | --- |
| Video format and resolution | MJPEG at 1920×1080 |
| MJPEG quality | High (80% on NanoKVM Cube and PCIe) |
| Stream frame rate | 10 FPS on a wired LAN, or 5 FPS if bandwidth is tight |
| Frame Difference Detection | Off on a wired LAN for the quickest update after idle. Enable it to save bandwidth if idle reconnects and wake-up delay are acceptable. |
| Browser zoom | 125% to 150% if small text is difficult to read at 1080p |

Try increasing the zoom or using the next JPEG quality setting when individual characters are blurry. Keep video and application capture settings separate. The hardware FPS controls network traffic, while `CAPTURE_INTERVAL` controls how frequently the app checks for changes. [Sipeed NanoKVM User Guide](https://github.com/sipeed/sipeed_wiki/blob/main/docs/hardware/en/kvm/NanoKVM/user_guide.md#resolution-frame-rate-and-image-quality-settings) · [NanoKVM PCIe quality settings](https://github.com/sipeed/sipeed_wiki/blob/main/docs/hardware/en/kvm/NanoKVM_PCIe/user_guide.md#resolution-format-frame-rate-and-image-quality-settings)

Existing `LLM_ENDPOINT_URL`, `LLM_API_KEY_FILE`, and `LLM_SYSTEM_PROMPT` settings continue to work. For private HTTPS certificates, mount the PEM files and point `SSL_CERT_DIR` to their directory.

## Running Natively

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m app.main
```

## Running with Docker Compose

```bash
docker compose up --build
```

For Linux host networking, uncomment `network_mode: host` in `docker-compose.yaml` (and remove `ports` / `extra_hosts`), then set `MJPEG_URL=http://127.0.0.1:8080/stream`.

## API Usage

```bash
curl http://127.0.0.1:8000/health

curl -H "Authorization: Bearer ${SERVER_TOKEN}" http://127.0.0.1:8000/latest/text
curl -H "Authorization: Bearer ${SERVER_TOKEN}" http://127.0.0.1:8000/latest
curl -H "Authorization: Bearer ${SERVER_TOKEN}" http://127.0.0.1:8000/status
curl -H "Authorization: Bearer ${SERVER_TOKEN}" http://127.0.0.1:8000/history
curl -H "Authorization: Bearer ${SERVER_TOKEN}" http://127.0.0.1:8000/metrics
```

`/latest` returns the newest detected view with HTTP 202 while its answer is pending. `/` and `/latest/text` return HTTP 204 while the newest view has no answer. Older answers are available through `/history` and `/questions/{id}`. Successive views of the same question share a `conversation_id`.

Use `detection_reasons`, `ocr_fallbacks`, and `ocr_p95_ms` in `/metrics` to distinguish stability, OCR, deduplication, and follow-up decisions. Use `submissions_superseded`, `llm_http_attempts`, and `llm_rate_limited` to distinguish replacement of pending views from requests the LLM rejected. `frame_to_upload_p50_ms` and `frame_to_upload_p95_ms` measure from receipt of the accepted frame to the first completed client upload for requests that returned an answer. They can exclude the time between the first and second distinct frames and any upstream delay.

## Testing

Run unit and mocked integration tests:

```bash
pytest -m "not integration"
```

Run the opt-in live LiteLLM integration test (requires `LIVE_INTEGRATION=1` and `LLM_API_KEY`):

```bash
LIVE_INTEGRATION=1 LLM_API_KEY=your_key pytest -m integration
```
