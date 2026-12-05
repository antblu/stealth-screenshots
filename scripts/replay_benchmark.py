"""Offline MJPEG / frame-folder replay benchmark for detection, cropping, and routing."""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import AppConfig, DetectionConfig, LLMConfig, load_config  # noqa: E402
from app.detection.classifier import evaluate_text_only_safety  # noqa: E402
from app.detection.state import QuestionDetector  # noqa: E402
from app.detection.visual import decode_jpeg  # noqa: E402


def _extract_mjpeg_frames(path: Path) -> list[bytes]:
    """Extract concatenated JPEG frames from an MJPEG or multipart stream capture."""
    data = path.read_bytes()
    frames: list[bytes] = []
    pos = 0
    while True:
        start = data.find(b"\xff\xd8", pos)
        if start == -1:
            break
        end = data.find(b"\xff\xd9", start + 2)
        if end == -1:
            break
        frames.append(data[start : end + 2])
        pos = end + 2
    return frames


def load_replay_frames(input_path: Path) -> list[bytes]:
    """Load frame bytes from an .mjpeg file or a directory of JPEG/PNG images."""
    if input_path.is_dir():
        files = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        return [p.read_bytes() for p in files]
    if input_path.is_file():
        if input_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            return [input_path.read_bytes()]
        return _extract_mjpeg_frames(input_path)
    raise FileNotFoundError(f"Replay input not found: {input_path}")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _estimate_vision_prompt_tokens(width: int, height: int, *, system_tokens: int = 250) -> int:
    # Approximate vision tile cost + base prompt overhead (matches typical VLM tile scaling).
    longest = max(1, width, height)
    if longest > 2048:
        scale = 2048.0 / float(longest)
        width = max(1, int(round(width * scale)))
        height = max(1, int(round(height * scale)))
    tiles = math.ceil(width / 512.0) * math.ceil(height / 512.0)
    return system_tokens + 85 + (170 * max(1, tiles))


def _load_benchmark_config(config_path: Path | None) -> tuple[DetectionConfig, LLMConfig]:
    if config_path is None or not config_path.exists():
        return DetectionConfig(ocr_backend="rapidocr"), LLMConfig(
            endpoint="http://127.0.0.1:8000/v1/chat/completions",
            model="benchmark",
        )
    os.environ.setdefault("MJPEG_URL", "http://127.0.0.1:8080/stream")
    os.environ.setdefault("LLM_ENDPOINT", "http://127.0.0.1:8000/v1/chat/completions")
    os.environ.setdefault("LLM_MODEL", "benchmark")
    cfg: AppConfig = load_config(config_path, load_dotenv=False)
    return cfg.detection, cfg.llm


def run_benchmark(
    frames: Iterable[bytes],
    *,
    detection_config: DetectionConfig,
    llm_config: LLMConfig,
    fps: float = 5.0,
) -> dict[str, object]:
    """Replay frames offline through QuestionDetector and return benchmark summary metrics."""
    step = 1.0 / max(0.1, fps)
    sim_now = 100.0
    detector = QuestionDetector(detection_config, clock=lambda: sim_now)

    total_frames = 0
    settled_frames = 0
    vision_triggers = 0
    text_only_triggers = 0
    cached_replays = 0
    duplicate_skips = 0
    not_a_question_skips = 0
    settle_samples: list[float] = []
    ocr_samples: list[float] = []
    raw_tokens_est = 0
    actual_tokens_est = 0
    vision_reasons: Counter[str] = Counter()
    active_conv_id: str | None = None
    seq = 0

    for idx, frame_bytes in enumerate(frames):
        total_frames += 1
        sim_now = 100.0 + (idx * step)
        res = detector.evaluate_frame(frame_bytes)
        if res.ocr_ms is not None:
            settled_frames += 1
            ocr_samples.append(res.ocr_ms)
        if res.should_process and res.settle_elapsed_ms is not None:
            settle_samples.append(res.settle_elapsed_ms)

        decoded = decode_jpeg(frame_bytes)
        raw_h, raw_w = decoded.shape[:2] if decoded is not None else (1080, 1920)
        per_frame_raw_tokens = _estimate_vision_prompt_tokens(raw_w, raw_h)

        if res.should_process:
            seq += 1
            answer_id = f"bench-{seq:04d}"
            conv_id = (
                (res.continuation_conversation_id or active_conv_id or answer_id)
                if res.is_continuation
                else answer_id
            )
            active_conv_id = conv_id
            detector.set_active_conversation(res.dedup_token, conv_id)
            detector.commit_question(
                res.dedup_token, answer_id=answer_id, conversation_id=conv_id
            )
            if res.is_continuation:
                use_text_only = False
                vision_reason: str | None = "scroll_continuation"
            elif not llm_config.text_only_fast_path:
                use_text_only = False
                vision_reason = "fast_path_disabled"
            else:
                ocr_score = res.ocr_weighted_score or res.ocr_mean_score
                use_text_only, vision_reason = evaluate_text_only_safety(
                    res.raw_text,
                    has_visual_figure=res.has_visual_figure,
                    ocr_score=ocr_score,
                    min_ocr_score=llm_config.text_only_min_ocr_score,
                    figure_detail=res.figure_detail,
                )
            raw_tokens_est += per_frame_raw_tokens
            if use_text_only:
                text_only_triggers += 1
                clean = res.clean_text or res.raw_text
                actual_tokens_est += 250 + max(1, len(clean) // 4)
            else:
                vision_triggers += 1
                reason_key = (vision_reason or "unknown").split("(", 1)[0]
                vision_reasons[reason_key] += 1
                up_w = res.upload_width or raw_w
                up_h = res.upload_height or raw_h
                actual_tokens_est += _estimate_vision_prompt_tokens(up_w, up_h)
        elif res.reason == "cached_replay":
            cached_replays += 1
            raw_tokens_est += per_frame_raw_tokens
        elif res.reason == "duplicate_question":
            duplicate_skips += 1
        elif res.reason == "not_a_question":
            not_a_question_skips += 1

    saved_tokens = max(0, raw_tokens_est - actual_tokens_est)
    saved_pct = (saved_tokens / raw_tokens_est * 100.0) if raw_tokens_est > 0 else 0.0
    return {
        "total_frames": total_frames,
        "settled_frames": settled_frames,
        "vision_triggers": vision_triggers,
        "text_only_triggers": text_only_triggers,
        "cached_replays": cached_replays,
        "duplicate_skips": duplicate_skips,
        "not_a_question_skips": not_a_question_skips,
        "near_miss_count": len(detector.get_near_misses()),
        "settle_p50_ms": round(_percentile(settle_samples, 50.0), 1),
        "settle_p95_ms": round(_percentile(settle_samples, 95.0), 1),
        "ocr_p50_ms": round(_percentile(ocr_samples, 50.0), 1),
        "ocr_p95_ms": round(_percentile(ocr_samples, 95.0), 1),
        "raw_tokens_est": raw_tokens_est,
        "actual_tokens_est": actual_tokens_est,
        "saved_tokens": saved_tokens,
        "saved_pct": round(saved_pct, 1),
        "vision_reasons": dict(vision_reasons),
    }


def format_summary_table(stats: dict[str, object]) -> str:
    vision_reasons = stats.get("vision_reasons") or {}
    if isinstance(vision_reasons, dict) and vision_reasons:
        reasons_str = ", ".join(
            f"{k}={v}" for k, v in sorted(vision_reasons.items(), key=lambda kv: (-kv[1], kv[0]))
        )
    else:
        reasons_str = "none"
    rows = [
        ("Total frames", stats["total_frames"]),
        ("Settled frames (OCR run)", stats["settled_frames"]),
        ("Vision triggers", stats["vision_triggers"]),
        ("Vision Escalation Reasons", reasons_str),
        ("Text-only triggers", stats["text_only_triggers"]),
        ("Cached replay hits", stats["cached_replays"]),
        ("Duplicate skips", stats["duplicate_skips"]),
        ("Not-a-question skips", stats["not_a_question_skips"]),
        ("Near-miss count", stats["near_miss_count"]),
        ("Settle ms (p50 / p95)", f"{stats['settle_p50_ms']} / {stats['settle_p95_ms']}"),
        ("OCR ms (p50 / p95)", f"{stats['ocr_p50_ms']} / {stats['ocr_p95_ms']}"),
        (
            "Prompt tokens (raw -> actual)",
            f"{stats['raw_tokens_est']} -> {stats['actual_tokens_est']}",
        ),
        ("Estimated token savings", f"{stats['saved_tokens']} ({stats['saved_pct']}%)"),
    ]
    width = max(len(label) for label, _ in rows)
    lines = ["=== Replay Benchmark Summary ==="]
    for label, value in rows:
        lines.append(f"{label:<{width}} : {value}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay an MJPEG capture or frame directory through the detection pipeline."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to .mjpeg file or directory of frames")
    parser.add_argument("--config", default=Path("configuration.yaml"), type=Path, help="Path to configuration.yaml")
    parser.add_argument("--fps", default=5.0, type=float, help="Simulated frame rate (FPS)")
    args = parser.parse_args(argv)

    det_cfg, llm_cfg = _load_benchmark_config(args.config)
    frames = load_replay_frames(args.input)
    stats = run_benchmark(
        frames,
        detection_config=det_cfg,
        llm_config=llm_cfg,
        fps=args.fps,
    )
    print(format_summary_table(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
