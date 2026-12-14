"""Configuration loading, environment expansion, and Pydantic validation."""

from __future__ import annotations

import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_DURATION_PATTERN = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|μs|ms|s|m|h)")
_DURATION_UNITS = {
    "ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3,
    "s": 1, "m": 60, "h": 3600,
}
_DEFAULT_CAPTURE_INTERVAL = timedelta(milliseconds=250)


def load_dotenv_if_present(dotenv_path: str | Path = ".env") -> None:
    """Load key=value pairs from a .env file into os.environ without overwriting."""
    path = Path(dotenv_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def expand_env_vars(value: Any) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} placeholders in YAML data."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None:
                return env_val
            return default if default is not None else ""

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(item) for item in value]
    return value


class NanoKvmConfig(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    login_url: str
    username: str = ""
    password: SecretStr = SecretStr("")
    login_mode: Literal["encrypted", "plain"] = "encrypted"
    capture_interval: timedelta = _DEFAULT_CAPTURE_INTERVAL

    @model_validator(mode="after")
    def validate_capture_settings(self) -> NanoKvmConfig:
        if bool(self.username) != bool(self.password.get_secret_value()):
            raise ValueError("set both NANOKVM_USERNAME and NANOKVM_PASSWORD (or NANOKVM_PASSWORD_FILE)")
        if self.capture_interval <= timedelta(0):
            raise ValueError("CAPTURE_INTERVAL must be a positive duration such as 10s")
        return self


class SourceConfig(BaseModel):
    type: Literal["mjpeg"] = "mjpeg"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    nanokvm: NanoKvmConfig | None = None
    sample_interval: float | None = Field(default=None, gt=0)
    connect_timeout: float = Field(default=10.0, gt=0)
    read_timeout: float = Field(default=30.0, gt=0)
    reconnect: bool = True
    reconnect_delay: float = Field(default=1.0, gt=0)
    max_reconnect_delay: float = Field(default=30.0, gt=0)
    max_buffer_bytes: int = Field(default=10 * 1024 * 1024, gt=1024)
    max_queue_size: int = Field(default=8, ge=1, le=256)

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            raise ValueError("source.url must start with http:// or https://")
        return v


class CropConfig(BaseModel):
    """Normalized region-of-interest crop bounds (0.0 to 1.0) and JPEG compression."""

    left: float = Field(default=0.0, ge=0.0, lt=1.0)
    top: float = Field(default=0.0, ge=0.0, lt=1.0)
    right: float = Field(default=1.0, gt=0.0, le=1.0)
    bottom: float = Field(default=1.0, gt=0.0, le=1.0)
    max_dim: int | None = Field(default=1024, ge=128, le=4096)
    jpeg_quality: int = Field(default=75, ge=10, le=100)

    @model_validator(mode="after")
    def validate_bounds(self) -> CropConfig:
        if self.left >= self.right:
            raise ValueError("crop.left must be less than crop.right")
        if self.top >= self.bottom:
            raise ValueError("crop.top must be less than crop.bottom")
        return self


class UploadCropConfig(BaseModel):
    """Upload-specific crop, padding, resize, and encoding settings."""

    mode: Literal["inherit", "fixed", "content", "full"] = "inherit"
    left: float = Field(default=0.0, ge=0.0, lt=1.0)
    top: float = Field(default=0.0, ge=0.0, lt=1.0)
    right: float = Field(default=1.0, gt=0.0, le=1.0)
    bottom: float = Field(default=1.0, gt=0.0, le=1.0)
    padding: float = Field(default=0.04, ge=0.0, le=0.25)
    max_dim: int | None = Field(
        default=1280,
        ge=128,
        le=4096,
        validation_alias=AliasChoices("max_dim", "max_dimension"),
    )
    format: Literal["jpeg", "png"] = "jpeg"
    jpeg_quality: int = Field(default=75, ge=10, le=100)
    jpeg_optimize: bool = True
    fallback_to_wider: bool = True
    respect_ignore_regions: bool = False
    auto_strip_chrome: bool = True
    min_content_area_ratio: float = Field(default=0.005, gt=0.0, le=1.0)
    max_content_area_ratio: float = Field(default=0.92, gt=0.0, le=1.0)

    @property
    def max_dimension(self) -> int | None:
        return self.max_dim

    @model_validator(mode="after")
    def validate_bounds(self) -> UploadCropConfig:
        if self.left >= self.right:
            raise ValueError("upload_crop.left must be less than upload_crop.right")
        if self.top >= self.bottom:
            raise ValueError("upload_crop.top must be less than upload_crop.bottom")
        return self


class DetectionConfig(BaseModel):
    visual_change_detection: bool = True
    ocr_enabled: bool = True
    ocr_backend: Literal["hybrid", "rapidocr", "tesseract"] = "hybrid"
    ocr_threads: int = Field(default=4, ge=1, le=64)
    crop_before_ocr: bool = True
    visual_figure_confidence_boost: float = Field(default=0.25, ge=0.0, le=1.0)
    stability_check: bool = True
    deduplication: bool = True
    phash_threshold: int = Field(default=4, ge=0, le=64)
    near_identical_phash_threshold: int = Field(default=4, ge=0, le=64)
    visual_change_phash_threshold: int = Field(default=10, ge=0, le=64)
    ssim_threshold: float = Field(default=0.985, ge=0.0, le=1.0)
    stability_frames: int = Field(default=4, ge=1, le=20)
    settle_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    adaptive_settle: bool = True
    fast_settle_seconds: float = Field(default=0.45, ge=0.0, le=30.0)
    fast_settle_frames: int = Field(default=2, ge=1, le=20)
    scroll_motion_frames: int = Field(default=3, ge=1, le=20)
    retrigger_cooldown_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    text_detail_tile_pixels: int = Field(default=16, ge=1, le=1024)
    text_detail_min_tiles: int = Field(default=3, ge=1, le=256)
    hot_tile_masking: bool = True
    hot_tile_trigger_count: int = Field(default=3, ge=1, le=100)
    hot_tile_window_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    hot_tile_max_changed_fraction: float = Field(default=0.005, gt=0.0, le=1.0)
    hot_tile_max_tiles_per_frame: int = Field(default=3, ge=1, le=256)
    hot_tile_reset_changed_fraction: float = Field(default=0.02, gt=0.0, le=1.0)
    text_similarity_threshold: float = Field(default=92.0, ge=0.0, le=100.0)
    dedup_window_size: int = Field(default=50, ge=1, le=1000)
    min_question_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    min_text_length: int = Field(default=8, ge=1)
    skip_feedback_screens: bool = True
    scroll_continuation_enabled: bool = True
    scroll_continuation_window_seconds: float = Field(default=15.0, gt=0.0, le=300.0)
    near_miss_buffer_size: int = Field(default=30, ge=0, le=500)
    near_miss_dir: str | None = None
    ignore_regions: list[tuple[float, float, float, float]] = Field(default_factory=list)
    crop: CropConfig | None = None
    upload_crop: UploadCropConfig | None = None

    @field_validator("ignore_regions")
    @classmethod
    def validate_ignore_regions(
        cls, regions: list[tuple[float, float, float, float]]
    ) -> list[tuple[float, float, float, float]]:
        for idx, rect in enumerate(regions):
            if len(rect) != 4:
                raise ValueError(f"ignore_regions[{idx}] must have 4 coordinates [x1, y1, x2, y2]")
            x1, y1, x2, y2 = rect
            if not (0.0 <= x1 < x2 <= 1.0) or not (0.0 <= y1 < y2 <= 1.0):
                raise ValueError(
                    f"ignore_regions[{idx}] must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0"
                )
        return regions


class LLMConfig(BaseModel):
    endpoint: str
    api_key: SecretStr = Field(default=SecretStr(""))
    model: str
    system_prompt: str | None = None
    system_prompt_file: str | None = "./system_prompt.txt"
    system_prompt_append: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = True
    text_only_fast_path: bool = True
    text_only_min_ocr_score: float = Field(default=0.84, ge=0.0, le=1.0)
    fast_model: str | None = None
    fallback_model: str | None = None
    fallback_timeout_seconds: float | None = Field(default=None, gt=0.0)
    image_detail: Literal["auto", "low", "high"] | None = None
    prompt_cache_key: str | None = None
    timeout: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=0, ge=0, le=10)
    retry_backoff_base: float = Field(default=1.0, gt=0)
    max_concurrent_requests: int = Field(default=1, ge=1, le=16)
    rate_limit_backoff_base: float = Field(default=10.0, gt=0, le=60)

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            raise ValueError("llm.endpoint must start with http:// or https://")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("llm.model must not be empty")
        return v

    def resolve_system_prompt(self, base_dir: Path | None = None) -> str:
        """Return inline system_prompt or load it from system_prompt_file, with optional append."""
        base_prompt: str | None = None
        if self.system_prompt is not None and self.system_prompt.strip():
            base_prompt = self.system_prompt.strip()
        elif self.system_prompt_file:
            prompt_path = Path(self.system_prompt_file)
            if not prompt_path.is_absolute() and base_dir is not None:
                prompt_path = base_dir / prompt_path
            if prompt_path.is_file():
                content = prompt_path.read_text(encoding="utf-8").strip()
                if content:
                    base_prompt = content
                else:
                    raise ValueError(f"System prompt file is empty: {prompt_path}")
            else:
                raise ValueError(f"System prompt file not found: {prompt_path}")
        if base_prompt is None:
            raise ValueError("Either llm.system_prompt or llm.system_prompt_file must be configured")
        if self.system_prompt_append is not None and self.system_prompt_append.strip():
            return f"{base_prompt}\n\n{self.system_prompt_append.strip()}"
        return base_prompt


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    bearer_token: SecretStr = Field(default=SecretStr(""))


class StorageConfig(BaseModel):
    backend: Literal["memory"] = "memory"
    max_history: int = Field(default=100, ge=1, le=10000)


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class AppConfig(BaseModel):
    source: SourceConfig
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    llm: LLMConfig
    server: ServerConfig = Field(default_factory=ServerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def validate_separate_tokens(self) -> AppConfig:
        llm_key = self.llm.api_key.get_secret_value().strip()
        srv_tok = self.server.bearer_token.get_secret_value().strip()
        if llm_key and srv_tok and llm_key == srv_tok:
            raise ValueError(
                "server.bearer_token must be distinct from llm.api_key"
            )
        return self


def load_config(
    config_path: str | Path | None = None,
    *,
    load_dotenv: bool = True,
) -> AppConfig:
    """Load, expand, and validate application configuration from YAML."""
    if load_dotenv:
        load_dotenv_if_present()

    resolved_path = Path(
        config_path or os.environ.get("CONFIG_PATH", "configuration.yaml")
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    raw_data = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
    expanded = expand_env_vars(raw_data)
    nano_url = os.getenv("NANOKVM_URL")
    if nano_url:
        _configure_nanokvm(expanded, nano_url)

    llm = expanded.setdefault("llm", {})
    if not llm.get("endpoint") and (endpoint := os.getenv("LLM_ENDPOINT_URL")):
        llm["endpoint"] = endpoint
    if nano_url and not llm.get("model"):
        llm["model"] = "default"
    if os.getenv("LLM_API_KEY_FILE"):
        llm["api_key"] = SecretStr(_read_env_secret("LLM_API_KEY") or "")
    if prompt := os.getenv("LLM_SYSTEM_PROMPT"):
        llm["system_prompt"] = prompt
    if prompt_append := os.getenv("LLM_SYSTEM_PROMPT_APPEND"):
        llm["system_prompt_append"] = prompt_append
    config = AppConfig.model_validate(expanded)
    if nano_url:
        llm_url = urlsplit(config.llm.endpoint)
        if llm_url.scheme != "https" or not llm_url.hostname or llm_url.username is not None or llm_url.fragment:
            raise ValueError("LLM_ENDPOINT or LLM_ENDPOINT_URL must be an absolute HTTPS URL without credentials or a fragment")
        key = config.llm.api_key.get_secret_value()
        if not key or "\n" in key or "\r" in key:
            raise ValueError("set a single-line LLM_API_KEY or LLM_API_KEY_FILE")
    return config


def _configure_nanokvm(config: dict[str, Any], nano_url: str) -> None:
    base = urlsplit(nano_url)
    if (
        base.scheme not in ("http", "https")
        or not base.hostname
        or base.username is not None
        or base.query
        or base.fragment
    ):
        raise ValueError("NANOKVM_URL must be an HTTP(S) base URL without credentials, query, or fragment")
    base_url = urlunsplit(base).rstrip("/")
    source = config.setdefault("source", {})
    source["url"] = f"{base_url}/api/stream/mjpeg"
    source["nanokvm"] = NanoKvmConfig(
        login_url=f"{base_url}/api/auth/login",
        username=os.getenv("NANOKVM_USERNAME", ""),
        password=SecretStr(_read_env_secret("NANOKVM_PASSWORD") or ""),
        login_mode=os.getenv("NANOKVM_LOGIN_MODE") or "encrypted",
        capture_interval=_capture_interval(),
    )
    detection = config.get("detection", {})
    if "nanokvm_crop" in detection:
        detection["crop"] = detection.pop("nanokvm_crop")


def _read_env_secret(name: str) -> str | None:
    value, path = os.getenv(name), os.getenv(f"{name}_FILE")
    if not path:
        return value
    if value:
        raise ValueError(f"set only one of {name} and {name}_FILE")
    try:
        return Path(path).read_text(encoding="utf-8").removesuffix("\n").removesuffix("\r")
    except (OSError, UnicodeError):
        raise ValueError(f"cannot read {name}_FILE") from None


def _capture_interval() -> timedelta:
    raw = os.getenv("CAPTURE_INTERVAL")
    if not raw:
        return _DEFAULT_CAPTURE_INTERVAL
    raw = raw.removeprefix("+")
    parts = _DURATION_PATTERN.findall(raw)
    if not parts or "".join(value + unit for value, unit in parts) != raw:
        raise ValueError("CAPTURE_INTERVAL must be a positive duration such as 10s")
    try:
        return timedelta(seconds=sum(float(value) * _DURATION_UNITS[unit] for value, unit in parts))
    except OverflowError:
        raise ValueError("CAPTURE_INTERVAL is out of range") from None
