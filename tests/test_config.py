"""Configuration loading and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import AppConfig, expand_env_vars, load_config


def test_expand_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_HOST", "127.0.0.1")
    data = {
        "url": "http://${TEST_HOST}:8080/stream",
        "fallback": "${MISSING_VAR:-default_val}",
        "empty": "${MISSING_VAR}",
    }
    expanded = expand_env_vars(data)
    assert expanded["url"] == "http://127.0.0.1:8080/stream"
    assert expanded["fallback"] == "default_val"
    assert expanded["empty"] == ""


def test_load_project_configuration_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MJPEG_URL", "http://127.0.0.1:8080/stream")
    monkeypatch.setenv("LLM_ENDPOINT", "https://llm.example.com/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "gemma-4-E4B-it-GGUF:UD-Q4_K_XL")
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")
    monkeypatch.setenv("SERVER_TOKEN", "server-secret")

    cfg = load_config(Path("configuration.yaml"), load_dotenv=False)
    assert cfg.source.url == "http://127.0.0.1:8080/stream"
    assert cfg.source.max_queue_size == 1
    assert cfg.detection.stability_check is True
    assert cfg.detection.ocr_backend == "rapidocr"
    assert cfg.detection.stability_frames == 4
    assert cfg.detection.settle_seconds == 1.0
    assert cfg.detection.adaptive_settle is True
    assert cfg.detection.fast_settle_seconds == 0.45
    assert cfg.detection.fast_settle_frames == 2
    assert cfg.detection.scroll_motion_frames == 3
    assert cfg.detection.retrigger_cooldown_seconds == 1.0
    assert cfg.detection.text_detail_min_tiles == 3
    assert cfg.detection.phash_threshold == 4
    assert cfg.detection.near_identical_phash_threshold == 4
    assert cfg.detection.visual_change_phash_threshold == 10
    assert cfg.detection.skip_feedback_screens is True
    assert cfg.detection.hot_tile_masking is True
    assert cfg.detection.hot_tile_trigger_count == 3
    assert cfg.detection.hot_tile_window_seconds == 10.0
    assert cfg.detection.hot_tile_max_changed_fraction == 0.005
    assert cfg.detection.hot_tile_max_tiles_per_frame == 3
    assert cfg.detection.hot_tile_reset_changed_fraction == 0.02
    assert cfg.detection.ignore_regions == [(0.0, 0.0, 1.0, 0.13), (0.0, 0.94, 1.0, 1.0)]
    assert cfg.detection.min_question_confidence == 0.6
    assert cfg.detection.crop is None
    assert cfg.detection.upload_crop is not None
    assert cfg.detection.upload_crop.mode == "content"
    assert cfg.detection.upload_crop.max_dimension == 1280
    assert cfg.detection.upload_crop.padding == 0.04
    assert cfg.detection.upload_crop.respect_ignore_regions is False
    assert cfg.detection.upload_crop.auto_strip_chrome is True
    assert cfg.llm.endpoint == "https://llm.example.com/v1/chat/completions"
    assert cfg.llm.model == "gemma-4-E4B-it-GGUF:UD-Q4_K_XL"
    assert cfg.llm.stream is True
    assert cfg.server.port == 8000
    prompt = cfg.llm.resolve_system_prompt()
    assert "Output only the exact commands to type" in prompt


def test_reject_reused_llm_and_server_token() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        AppConfig.model_validate(
            {
                "source": {"url": "http://127.0.0.1:8080/stream"},
                "llm": {
                    "endpoint": "https://llm.example.com/v1/chat/completions",
                    "api_key": "same-secret",
                    "model": "test-model",
                },
                "server": {"bearer_token": "same-secret"},
            }
        )


def test_reject_invalid_urls() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "source": {"url": "rtsp://127.0.0.1:8554/stream"},
                "llm": {
                    "endpoint": "https://llm.example.com/v1/chat/completions",
                    "model": "test-model",
                },
            }
        )


def test_reject_invalid_crop_bounds() -> None:
    with pytest.raises(ValidationError, match="crop.left"):
        AppConfig.model_validate(
            {
                "source": {"url": "http://127.0.0.1:8080/stream"},
                "detection": {"crop": {"left": 0.7, "right": 0.3}},
                "llm": {
                    "endpoint": "https://llm.example.com/v1/chat/completions",
                    "model": "test-model",
                },
            }
        )


def test_system_prompt_append_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MJPEG_URL", "http://127.0.0.1:8080/stream")
    monkeypatch.setenv("LLM_ENDPOINT", "https://llm.example.com/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_SYSTEM_PROMPT_APPEND", "  Extra instruction at the end.  ")

    cfg = load_config(Path("configuration.yaml"), load_dotenv=False)
    prompt = cfg.llm.resolve_system_prompt()
    assert prompt == Path("system_prompt.txt").read_text().strip() + "\n\nExtra instruction at the end."


def test_nanokvm_uses_system_prompt_txt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NANOKVM_URL", "https://nanokvm.example.com")
    monkeypatch.setenv("LLM_ENDPOINT", "https://llm.example.com/v1/chat/completions")
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")
    monkeypatch.delenv("LLM_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("LLM_SYSTEM_PROMPT_APPEND", raising=False)

    cfg = load_config(Path("configuration.yaml"), load_dotenv=False)
    assert cfg.llm.system_prompt_file == "./system_prompt.txt"
    assert cfg.llm.resolve_system_prompt() == Path("system_prompt.txt").read_text().strip()


def test_reject_invalid_ignore_regions() -> None:
    with pytest.raises(ValidationError, match="ignore_regions"):
        AppConfig.model_validate(
            {
                "source": {"url": "http://127.0.0.1:8080/stream"},
                "detection": {"ignore_regions": [[0.8, 0.1, 0.2, 0.5]]},
                "llm": {
                    "endpoint": "https://llm.example.com/v1/chat/completions",
                    "model": "test-model",
                },
            }
        )


def test_milestone2_detection_defaults_loaded_from_configuration_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MJPEG_URL", "http://127.0.0.1:8080/stream")
    monkeypatch.setenv("LLM_ENDPOINT", "https://llm.example.com/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    cfg = load_config(Path("configuration.yaml"), load_dotenv=False)
    assert cfg.detection.scroll_continuation_enabled is True
    assert cfg.detection.scroll_continuation_window_seconds == 15.0
    assert cfg.detection.near_miss_buffer_size == 30
    assert cfg.detection.crop_before_ocr is True
    assert cfg.detection.visual_figure_confidence_boost == 0.25
    assert cfg.llm.text_only_fast_path is True
    assert cfg.llm.text_only_min_ocr_score == 0.84
    assert cfg.llm.fast_model is None
    assert cfg.llm.fallback_model is None
    assert cfg.llm.fallback_timeout_seconds is None
