"""Local OCR engines backed by RapidOCR (PaddleOCR ONNX) or Tesseract."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import cv2
import numpy as np

if TYPE_CHECKING:
    from rapidocr import RapidOCR

logger = logging.getLogger(__name__)


def compute_weighted_ocr_score(
    lines: Sequence[str],
    scores: Sequence[float],
) -> float:
    """Compute character-length-weighted OCR confidence, ignoring noisy 1-2 char artifacts."""
    if not scores:
        return 0.0
    weighted_sum = 0.0
    total_weight = 0
    fallback_sum = 0.0
    fallback_weight = 0
    for idx, score in enumerate(scores):
        raw_line = lines[idx] if idx < len(lines) else ""
        stripped = raw_line.strip()
        char_len = len(stripped)
        weight = max(1, char_len)
        fallback_sum += score * weight
        fallback_weight += weight
        if char_len == 0:
            continue
        is_noisy_artifact = (
            char_len <= 2
            and score < 0.75
            and (char_len == 1 or not any(ch.isalnum() for ch in stripped))
        )
        if is_noisy_artifact:
            continue
        weighted_sum += score * char_len
        total_weight += char_len
    if total_weight > 0:
        return float(weighted_sum / total_weight)
    if fallback_weight > 0:
        return float(fallback_sum / fallback_weight)
    return float(sum(scores) / len(scores))


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Structured OCR output with recognized text, bounding boxes, and confidences."""

    text: str
    boxes: list[Any] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    mean_score: float = 0.0
    weighted_score: float | None = None

    def __post_init__(self) -> None:
        if self.weighted_score is None:
            if self.scores:
                lines = [ln for ln in self.text.splitlines() if ln.strip()]
                if len(lines) == len(self.scores):
                    computed = compute_weighted_ocr_score(lines, self.scores)
                else:
                    computed = float(sum(self.scores) / len(self.scores))
            else:
                computed = float(self.mean_score)
            object.__setattr__(self, "weighted_score", computed)


class OcrEngine(Protocol):
    """Protocol for pluggable local OCR implementations."""

    def extract_text(self, image: np.ndarray) -> str: ...


def extract_ocr_details(engine: OcrEngine, image: np.ndarray) -> OcrResult:
    """Extract structured OCR details when supported, falling back to plain text."""
    extract_fn = getattr(engine, "extract_details", None)
    if callable(extract_fn):
        details = extract_fn(image)
        if isinstance(details, OcrResult):
            return details
    text = engine.extract_text(image)
    return OcrResult(text=text, boxes=[], scores=[], mean_score=0.0)


class RapidOcrEngine:
    """CPU OCR using RapidOCR models via ONNX Runtime."""

    name: str = "rapidocr"

    def __init__(self, min_score: float = 0.5, *, threads: int = 4) -> None:
        self._min_score = min_score
        self._threads = min(threads, os.cpu_count() or 1)
        self._engine: RapidOCR | None = None

    def _get_engine(self) -> RapidOCR:
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR(params={
                "EngineConfig.onnxruntime.intra_op_num_threads": self._threads,
                "Global.use_cls": False,
                "Global.log_level": "warning",
                "Det.limit_type": "max",
                "Det.limit_side_len": 1600,
            })
        return self._engine

    def extract_details(self, image: np.ndarray) -> OcrResult:
        try:
            result = self._get_engine()(image, text_score=self._min_score)
        except Exception as exc:
            logger.warning("RapidOCR extraction failed: %s", exc)
            return OcrResult(text="", boxes=[], scores=[], mean_score=0.0)

        raw_txts = list(result.txts or ())
        raw_boxes = list(result.boxes) if result.boxes is not None else []
        raw_scores = [float(score) for score in (result.scores or ())]
        lines: list[str] = []
        boxes: list[Any] = []
        scores: list[float] = []
        for idx, raw_line in enumerate(raw_txts):
            line = str(raw_line).strip()
            if not line:
                continue
            lines.append(line)
            if idx < len(raw_boxes):
                boxes.append(raw_boxes[idx])
            if idx < len(raw_scores):
                scores.append(raw_scores[idx])
        text = "\n".join(lines)
        mean_score = float(sum(scores) / len(scores)) if scores else 0.0
        weighted_score = compute_weighted_ocr_score(lines, scores)
        return OcrResult(
            text=text,
            boxes=boxes,
            scores=scores,
            mean_score=mean_score,
            weighted_score=weighted_score,
        )

    def extract_text(self, image: np.ndarray) -> str:
        return self.extract_details(image).text


class TesseractOcrEngine:
    """Local OCR using Tesseract and OpenCV preprocessing."""

    name: str = "tesseract"

    def __init__(self, lang: str = "eng", psm: int = 6) -> None:
        self._lang = lang
        self._psm = psm
        self._warned_missing = False

    def is_available(self) -> bool:
        return shutil.which("tesseract") is not None

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Prepare BGR/grayscale image for Tesseract without destructive global thresholding."""
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image.copy()
        )
        # Tesseract expects dark text on a light background; invert dark-mode UIs.
        if float(np.median(gray)) < 127.0:
            gray = cv2.bitwise_not(gray)
        h, w = gray.shape[:2]
        if w < 1000:
            scale = 2.0 if w < 800 else min(2.0, 1200.0 / float(w))
            gray = cv2.resize(
                gray,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        min_val = int(gray.min())
        max_val = int(gray.max())
        if 10 < (max_val - min_val) < 200:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        return gray

    def extract_details(self, image: np.ndarray) -> OcrResult:
        if not self.is_available():
            if not self._warned_missing:
                logger.warning(
                    "Tesseract binary not found on PATH; OCR returning empty text."
                )
                self._warned_missing = True
            return OcrResult(text="", boxes=[], scores=[], mean_score=0.0)

        processed = self.preprocess(image)
        height, width = processed.shape
        # A binary grayscale image over stdin keeps the container filesystem read-only.
        image_bytes = f"P5\n{width} {height}\n255\n".encode("ascii") + processed.tobytes()
        try:
            result = subprocess.run(
                ["tesseract", "stdin", "stdout", "-l", self._lang, "--psm", str(self._psm)],
                input=image_bytes, capture_output=True, timeout=3, check=True,
            )
            text = result.stdout.decode("utf-8", errors="replace").strip()
            return OcrResult(text=text, boxes=[], scores=[], mean_score=0.0)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Tesseract extraction failed: %s", type(exc).__name__)
            return OcrResult(text="", boxes=[], scores=[], mean_score=0.0)

    def extract_text(self, image: np.ndarray) -> str:
        return self.extract_details(image).text


def create_ocr_engine(backend: str = "rapidocr", *, threads: int = 4) -> OcrEngine:
    """Instantiate the configured local OCR engine."""
    normalized = backend.strip().lower()
    if normalized == "rapidocr":
        return RapidOcrEngine(threads=threads)
    if normalized == "tesseract":
        return TesseractOcrEngine()
    raise ValueError(f"Unsupported OCR backend: {backend}")
