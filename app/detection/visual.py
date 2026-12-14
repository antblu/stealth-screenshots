"""Visual analysis: perceptual hashing (pHash) and structural similarity (SSIM)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from app.config import CropConfig, UploadCropConfig


@dataclass(frozen=True, slots=True)
class VisualFigureResult:
    """Result of non-text visual figure detection after masking OCR text boxes."""

    has_figure: bool
    figure_area_ratio: float
    max_contour_dims: tuple[int, int]
    detail: str = ""


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray | None:
    """Decode raw JPEG bytes into a BGR OpenCV image."""
    if not jpeg_bytes:
        return None
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def crop_image(
    image: np.ndarray,
    *,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> np.ndarray:
    """Crop a BGR/grayscale image using normalized [0.0, 1.0] coordinates."""
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(round(w * left))))
    x2 = max(x1 + 1, min(w, int(round(w * right))))
    y1 = max(0, min(h - 1, int(round(h * top))))
    y2 = max(y1 + 1, min(h, int(round(h * bottom))))
    return image[y1:y2, x1:x2]


def _region_pixel_bounds(
    width: int,
    height: int,
    region: tuple[float, float, float, float],
) -> tuple[int, int, int, int] | None:
    """Convert normalized [x1, y1, x2, y2] bounds into clamped pixel coordinates."""
    x1, y1, x2, y2 = region
    px1 = max(0, min(width, int(round(width * x1))))
    px2 = max(0, min(width, int(round(width * x2))))
    py1 = max(0, min(height, int(round(height * y1))))
    py2 = max(0, min(height, int(round(height * y2))))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def apply_ignore_regions(
    image: np.ndarray,
    ignore_regions: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Return a copy of image with normalized ignore_regions zeroed out."""
    if not ignore_regions:
        return image
    h, w = image.shape[:2]
    masked = image.copy()
    for region in ignore_regions:
        bounds = _region_pixel_bounds(w, h, region)
        if bounds is not None:
            px1, py1, px2, py2 = bounds
            masked[py1:py2, px1:px2] = 0
    return masked


def _remap_regions_to_crop(
    regions: Sequence[tuple[float, float, float, float]],
    crop: CropConfig,
) -> list[tuple[float, float, float, float]]:
    """Transform normalized full-frame regions into a CropConfig sub-frame."""
    cw = crop.right - crop.left
    ch = crop.bottom - crop.top
    remapped: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in regions:
        nx1 = max(0.0, min(1.0, (x1 - crop.left) / cw))
        ny1 = max(0.0, min(1.0, (y1 - crop.top) / ch))
        nx2 = max(0.0, min(1.0, (x2 - crop.left) / cw))
        ny2 = max(0.0, min(1.0, (y2 - crop.top) / ch))
        if nx2 > nx1 and ny2 > ny1:
            remapped.append((nx1, ny1, nx2, ny2))
    return remapped


def _downscale_if_needed(image: np.ndarray, max_dim: int | None) -> np.ndarray:
    """Resize image proportionally so its longest side does not exceed max_dim."""
    if max_dim is None:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_jpeg(
    image: np.ndarray,
    quality: int = 75,
    max_dim: int | None = None,
    optimize: bool = True,
) -> bytes:
    """Optionally downscale and encode an OpenCV image into JPEG bytes."""
    target = _downscale_if_needed(image, max_dim)
    ok, buf = cv2.imencode(
        ".jpg",
        target,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            quality,
            cv2.IMWRITE_JPEG_OPTIMIZE,
            1 if optimize else 0,
        ],
    )
    if not ok:
        raise ValueError("Failed to encode image as JPEG")
    return buf.tobytes()


def encode_png(
    image: np.ndarray,
    max_dim: int | None = None,
) -> bytes:
    """Optionally downscale and encode an OpenCV image into PNG bytes."""
    target = _downscale_if_needed(image, max_dim)
    ok, buf = cv2.imencode(".png", target)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return buf.tobytes()


def encode_image(
    image: np.ndarray,
    *,
    fmt: str = "jpeg",
    quality: int = 75,
    max_dim: int | None = None,
    optimize: bool = True,
) -> tuple[bytes, str]:
    """Encode an OpenCV image in the requested format and return (bytes, media_type)."""
    data, media_type, _, _ = encode_image_with_dimensions(
        image, fmt=fmt, quality=quality, max_dim=max_dim, optimize=optimize
    )
    return data, media_type


def encode_image_with_dimensions(
    image: np.ndarray,
    *,
    fmt: str = "jpeg",
    quality: int = 75,
    max_dim: int | None = None,
    optimize: bool = True,
) -> tuple[bytes, str, int, int]:
    """Encode an OpenCV image and return (bytes, media_type, width, height)."""
    target = _downscale_if_needed(image, max_dim)
    h, w = target.shape[:2]
    normalized = fmt.strip().lower()
    if normalized == "png":
        return encode_png(target, max_dim=None), "image/png", w, h
    if normalized in ("jpg", "jpeg"):
        return (
            encode_jpeg(target, quality=quality, max_dim=None, optimize=optimize),
            "image/jpeg",
            w,
            h,
        )
    raise ValueError(f"Unsupported image format: {fmt}")


def _estimate_interior_bg_color(
    small: np.ndarray,
    excluded_mask: np.ndarray,
) -> np.ndarray | int:
    """Estimate page body background color from interior regions outside chrome strips."""
    sh, sw = small.shape[:2]
    y1 = max(0, min(sh - 1, int(round(sh * 0.10))))
    y2 = max(y1 + 1, min(sh, int(round(sh * 0.92))))
    margin_w = max(2, sw // 32)

    left_slice = small[y1:y2:2, :margin_w]
    left_mask = excluded_mask[y1:y2:2, :margin_w]
    right_slice = small[y1:y2:2, sw - margin_w :]
    right_mask = excluded_mask[y1:y2:2, sw - margin_w :]

    left_valid = left_slice[~left_mask]
    right_valid = right_slice[~right_mask]

    if left_valid.size > 0 and right_valid.size > 0:
        left_med = np.median(left_valid, axis=0).astype(np.int16)
        right_med = np.median(right_valid, axis=0).astype(np.int16)
        if int(np.max(np.abs(left_med - right_med))) <= 12:
            combined = np.concatenate([left_valid, right_valid], axis=0)
            return np.median(combined, axis=0).astype(np.int16)

    interior_slice = small[y1:y2:4, ::4]
    interior_mask = excluded_mask[y1:y2:4, ::4]
    interior_valid = interior_slice[~interior_mask]
    if interior_valid.size > 0:
        return np.median(interior_valid, axis=0).astype(np.int16)

    border_pixels = np.concatenate(
        [small[0, :], small[-1, :], small[:, 0], small[:, -1]],
        axis=0,
    )
    return np.median(border_pixels, axis=0).astype(np.int16)


def _scan_chrome_edge_depth(
    strip: np.ndarray,
    diff: np.ndarray,
    bg_color: np.ndarray | int,
    *,
    axis: int,
    reverse: bool,
    min_clean_run: int = 4,
) -> int:
    """Scan inward from an outer edge and return stripped pixel depth, or 0 if clean."""
    length = strip.shape[axis]
    if length <= 0:
        return 0
    reduce_axis = 1 - axis
    line_frac = np.mean(diff > 8, axis=reduce_axis)
    if strip.ndim == 3:
        line_med = np.median(strip, axis=reduce_axis).astype(np.int16)
        line_med_diff = np.max(np.abs(line_med - bg_color), axis=1)
    else:
        line_med = np.median(strip, axis=reduce_axis).astype(np.int16)
        line_med_diff = np.abs(line_med - int(bg_color))
    is_chrome = (line_frac >= 0.50) | (line_med_diff > 8)

    indices = range(length - 1, -1, -1) if reverse else range(length)
    clean_run = 0
    last_chrome_step = -1
    for step, idx in enumerate(indices):
        if bool(is_chrome[idx]):
            last_chrome_step = step
            clean_run = 0
        else:
            clean_run += 1
            if clean_run >= min_clean_run:
                break

    if last_chrome_step < 0:
        return 0
    # Add 1px on the downsampled mask to prevent INTER_AREA/JPEG border bleed.
    return min(length, last_chrome_step + 2)


def _is_chrome_strip(
    small: np.ndarray,
    region: tuple[float, float, float, float],
    bounds: tuple[int, int, int, int],
    bg_color: np.ndarray | int,
) -> bool:
    """Return True if an edge-touching strip looks like persistent OS/browser chrome."""
    x1, y1, x2, y2 = region
    if not (x1 <= 0.01 or y1 <= 0.01 or x2 >= 0.99 or y2 >= 0.99):
        return False
    px1, py1, px2, py2 = bounds
    strip = small[py1:py2, px1:px2]
    if strip.size == 0:
        return False

    if strip.ndim == 3:
        diff = np.max(np.abs(strip.astype(np.int16) - bg_color), axis=2)
        strip_med = np.median(strip.reshape(-1, strip.shape[2]), axis=0).astype(np.int16)
        med_diff = int(np.max(np.abs(strip_med - bg_color)))
    else:
        diff = np.abs(strip.astype(np.int16) - int(bg_color))
        med_diff = int(abs(float(np.median(strip)) - int(bg_color)))

    pixel_frac = float(np.mean(diff > 8))
    col_frac = float(np.mean(np.mean(diff > 8, axis=0) >= 0.50))
    return pixel_frac >= 0.50 or col_frac >= 0.75 or med_diff > 8


def _detect_chrome_strip_bounds(
    small: np.ndarray,
    region: tuple[float, float, float, float],
    bounds: tuple[int, int, int, int],
    bg_color: np.ndarray | int,
) -> tuple[int, int, int, int] | None:
    """Return exact pixel bounds of detected edge chrome within candidate bounds."""
    x1, y1, x2, y2 = region
    if not (x1 <= 0.01 or y1 <= 0.01 or x2 >= 0.99 or y2 >= 0.99):
        return None
    px1, py1, px2, py2 = bounds
    strip = small[py1:py2, px1:px2]
    if strip.size == 0:
        return None

    if strip.ndim == 3:
        diff = np.max(np.abs(strip.astype(np.int16) - bg_color), axis=2)
    else:
        diff = np.abs(strip.astype(np.int16) - int(bg_color))

    if x1 <= 0.01 and x2 >= 0.99 and y1 <= 0.01 and y2 < 0.99:
        depth = _scan_chrome_edge_depth(strip, diff, bg_color, axis=0, reverse=False)
        return (px1, py1, px2, py1 + depth) if depth > 0 else None
    if x1 <= 0.01 and x2 >= 0.99 and y2 >= 0.99 and y1 > 0.01:
        depth = _scan_chrome_edge_depth(strip, diff, bg_color, axis=0, reverse=True)
        return (px1, py2 - depth, px2, py2) if depth > 0 else None
    if y1 <= 0.01 and y2 >= 0.99 and x1 <= 0.01 and x2 < 0.99:
        depth = _scan_chrome_edge_depth(strip, diff, bg_color, axis=1, reverse=False)
        return (px1, py1, px1 + depth, py2) if depth > 0 else None
    if y1 <= 0.01 and y2 >= 0.99 and x2 >= 0.99 and x1 > 0.01:
        depth = _scan_chrome_edge_depth(strip, diff, bg_color, axis=1, reverse=True)
        return (px2 - depth, py1, px2, py2) if depth > 0 else None

    return bounds if _is_chrome_strip(small, region, bounds, bg_color) else None


def detect_content_bounds(
    image: np.ndarray,
    *,
    padding: float = 0.04,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.92,
    ignore_regions: Sequence[tuple[float, float, float, float]] = (),
    chrome_regions: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[float, float, float, float] | None:
    """Detect foreground content bounds (text, options, diagrams) on light or dark backgrounds.

    Returns normalized (left, top, right, bottom) or None if a reliable crop
    cannot be established.
    """
    if image.size == 0:
        return None
    h, w = image.shape[:2]
    if h < 16 or w < 16:
        return None

    # Downsample moderately while preserving thin small-text and diagram strokes.
    scale = min(1.0, 960.0 / float(max(h, w)))
    small = (
        cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image
    )
    sh, sw = small.shape[:2]

    left_clamp = 0.0
    top_clamp = 0.0
    right_clamp = 1.0
    bottom_clamp = 1.0

    def _update_edge_clamps(
        region: tuple[float, float, float, float],
        px_bounds: tuple[int, int, int, int],
    ) -> None:
        nonlocal left_clamp, top_clamp, right_clamp, bottom_clamp
        rx1, ry1, rx2, ry2 = region
        sx1, sy1, sx2, sy2 = px_bounds
        if rx1 <= 0.01 and rx2 >= 0.99:
            if ry1 <= 0.01 and ry2 < 0.99:
                top_clamp = max(top_clamp, sy2 / float(sh))
            elif ry2 >= 0.99 and ry1 > 0.01:
                bottom_clamp = min(bottom_clamp, sy1 / float(sh))
        if ry1 <= 0.01 and ry2 >= 0.99:
            if rx1 <= 0.01 and rx2 < 0.99:
                left_clamp = max(left_clamp, sx2 / float(sw))
            elif rx2 >= 0.99 and rx1 > 0.01:
                right_clamp = min(right_clamp, sx1 / float(sw))

    ignored_mask = np.zeros((sh, sw), dtype=bool)
    for region in ignore_regions:
        bounds = _region_pixel_bounds(sw, sh, region)
        if bounds is not None:
            px1, py1, px2, py2 = bounds
            ignored_mask[py1:py2, px1:px2] = True
            _update_edge_clamps(region, bounds)

    if chrome_regions:
        candidate_mask = ignored_mask.copy()
        chrome_bounds: list[tuple[tuple[float, float, float, float], tuple[int, int, int, int]]] = []
        for region in chrome_regions:
            bounds = _region_pixel_bounds(sw, sh, region)
            if bounds is not None:
                px1, py1, px2, py2 = bounds
                candidate_mask[py1:py2, px1:px2] = True
                chrome_bounds.append((region, bounds))
        bg_color = _estimate_interior_bg_color(small, candidate_mask)
        for region, bounds in chrome_bounds:
            stripped = _detect_chrome_strip_bounds(small, region, bounds, bg_color)
            if stripped is not None:
                sx1, sy1, sx2, sy2 = stripped
                ignored_mask[sy1:sy2, sx1:sx2] = True
                _update_edge_clamps(region, stripped)
    else:
        # Estimate background color from non-ignored outer border pixels (works for light & dark mode).
        border_pixels = np.concatenate(
            [small[0, :], small[-1, :], small[:, 0], small[:, -1]],
            axis=0,
        )
        border_ignored = np.concatenate(
            [ignored_mask[0, :], ignored_mask[-1, :], ignored_mask[:, 0], ignored_mask[:, -1]],
            axis=0,
        )
        valid_border = border_pixels[~border_ignored]
        bg_source = valid_border if valid_border.size > 0 else border_pixels
        bg_color = np.median(bg_source, axis=0).astype(np.int16)

    has_mask = bool(np.any(ignored_mask))
    if small.ndim == 3:
        diff = np.max(np.abs(small.astype(np.int16) - bg_color), axis=2)
    else:
        diff = np.abs(small.astype(np.int16) - int(bg_color))

    mask = (diff > 10).astype(np.uint8) * 255
    if has_mask:
        mask[ignored_mask] = 0
    kernel_w = max(7, int(round(sw * 0.03)))
    kernel_h = max(7, int(round(sh * 0.03)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if has_mask:
        closed[ignored_mask] = 0

    ys, xs = np.where(closed > 0)
    if xs.size == 0 or ys.size == 0:
        return None

    x1 = int(xs.min())
    x2 = int(xs.max()) + 1
    y1 = int(ys.min())
    y2 = int(ys.max()) + 1

    area_ratio = ((x2 - x1) * (y2 - y1)) / float(sw * sh)
    if area_ratio < min_area_ratio:
        return None
    if area_ratio > max_area_ratio:
        has_edge_clamp = (
            left_clamp > 0.0
            or top_clamp > 0.0
            or right_clamp < 1.0
            or bottom_clamp < 1.0
        )
        if has_edge_clamp and left_clamp < right_clamp and top_clamp < bottom_clamp:
            return (left_clamp, top_clamp, right_clamp, bottom_clamp)
        return None

    left = max(left_clamp, (x1 / float(sw)) - padding)
    top = max(top_clamp, (y1 / float(sh)) - padding)
    right = min(right_clamp, (x2 / float(sw)) + padding)
    bottom = min(bottom_clamp, (y2 / float(sh)) + padding)
    if left >= right or top >= bottom:
        return None
    return (left, top, right, bottom)


def crop_for_ocr(
    image: np.ndarray,
    *,
    padding: float = 0.04,
    ignore_regions: Sequence[tuple[float, float, float, float]] = (),
    chrome_regions: Sequence[tuple[float, float, float, float]] = (),
    max_dim: int | None = 1280,
) -> tuple[np.ndarray, tuple[float, float, float, float] | None]:
    """Crop a frame to detected content bounds (capped at max_dim) before OCR."""
    if image.size == 0:
        return image, None
    bounds = detect_content_bounds(
        image,
        padding=padding,
        ignore_regions=ignore_regions,
        chrome_regions=chrome_regions,
    )
    if bounds is None:
        return _downscale_if_needed(image, max_dim), None
    fh, fw = image.shape[:2]
    px_bounds = _region_pixel_bounds(fw, fh, bounds)
    if px_bounds is None:
        return _downscale_if_needed(image, max_dim), None
    px1, py1, px2, py2 = px_bounds
    cropped = image[py1:py2, px1:px2]
    return _downscale_if_needed(cropped, max_dim), bounds


def _ocr_box_to_rect(box: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Convert a polygon or 4-element box into clamped integer (x1, y1, x2, y2)."""
    arr = np.asarray(box, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
        x1 = int(np.floor(np.min(arr[:, 0])))
        y1 = int(np.floor(np.min(arr[:, 1])))
        x2 = int(np.ceil(np.max(arr[:, 0])))
        y2 = int(np.ceil(np.max(arr[:, 1])))
    elif arr.ndim == 1 and arr.size == 4:
        x1, y1, x2, y2 = (
            int(np.floor(arr[0])),
            int(np.floor(arr[1])),
            int(np.ceil(arr[2])),
            int(np.ceil(arr[3])),
        )
    else:
        return None
    x1 = max(0, min(width, x1 - 8))
    y1 = max(0, min(height, y1 - 6))
    x2 = max(0, min(width, x2 + 8))
    y2 = max(0, min(height, y2 + 6))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def detect_visual_figure(
    image: np.ndarray,
    ocr_boxes: Sequence[Any] = (),
) -> VisualFigureResult:
    """Detect contiguous non-text figures (graphs, diagrams, tables) after masking OCR text."""
    if image.size == 0:
        return VisualFigureResult(has_figure=False, figure_area_ratio=0.0, max_contour_dims=(0, 0))
    h, w = image.shape[:2]
    if h < 32 or w < 32:
        return VisualFigureResult(has_figure=False, figure_area_ratio=0.0, max_contour_dims=(0, 0))

    if image.ndim == 3:
        sampled = image[::4, ::4].reshape(-1, image.shape[2])
        bg_color = np.median(sampled, axis=0).astype(np.int16)
        diff = np.max(np.abs(image.astype(np.int16) - bg_color), axis=2)
    else:
        bg_scalar = int(np.median(image[::4, ::4]))
        diff = np.abs(image.astype(np.int16) - bg_scalar)

    fg_mask = (diff > 20).astype(np.uint8) * 255
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    ocr_rects: list[tuple[int, int, int, int]] = []
    for box in ocr_boxes:
        rect = _ocr_box_to_rect(box, w, h)
        if rect is not None:
            bx1, by1, bx2, by2 = rect
            fg_mask[by1:by2, bx1:bx2] = 0
            edges[by1:by2, bx1:bx2] = 0
            ocr_rects.append(rect)

    if int(np.count_nonzero(edges)) < 80 or int(np.count_nonzero(fg_mask)) < 100:
        return VisualFigureResult(has_figure=False, figure_area_ratio=0.0, max_contour_dims=(0, 0))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def _encloses_ocr_box(cx: int, cy: int, cw: int, ch: int) -> bool:
        for bx1, by1, bx2, by2 in ocr_rects:
            ix1 = max(cx, bx1)
            iy1 = max(cy, by1)
            ix2 = min(cx + cw, bx2)
            iy2 = min(cy + ch, by2)
            if ix2 > ix1 and iy2 > iy1:
                ocr_area = max(1, (bx2 - bx1) * (by2 - by1))
                if ((ix2 - ix1) * (iy2 - iy1)) >= 0.5 * ocr_area:
                    return True
        return False

    def _evaluate_candidate(
        cx: int, cy: int, cw: int, ch: int
    ) -> tuple[bool, bool, float]:
        """Return ``(accepted, encloses_ocr, interior_edge_density)`` for a bounding box."""
        box_area = cw * ch
        if cw < 40 or ch < 40 or box_area < 2500:
            return False, False, 0.0
        aspect = cw / float(ch)
        if aspect > 8.0 or aspect < 0.125:
            return False, False, 0.0
        if cw < 100 and ch < 100 and (cy <= 16 or (cy + ch) >= (h - 16)):
            return False, False, 0.0
        ink_pixels = int(np.count_nonzero(fg_mask[cy : cy + ch, cx : cx + cw]))
        if ink_pixels < 100:
            return False, False, 0.0
        if cw > 0.75 * w and ch > 0.75 * h and (ink_pixels / float(box_area)) < 0.02:
            return False, False, 0.0
        if cw >= 0.90 * w and ch <= 0.30 * h and (cy <= 2 or (cy + ch) >= (h - 2)):
            return False, False, 0.0

        encloses_ocr = _encloses_ocr_box(cx, cy, cw, ch)
        inset = min(7, max(4, min(cw, ch) // 6))
        ix1, iy1 = cx + inset, cy + inset
        ix2, iy2 = cx + cw - inset, cy + ch - inset
        if ix2 <= ix1 or iy2 <= iy1:
            return False, encloses_ocr, 0.0
        interior_area = (ix2 - ix1) * (iy2 - iy1)
        interior_edge_count = int(np.count_nonzero(edges[iy1:iy2, ix1:ix2]))
        interior_ink = int(np.count_nonzero(fg_mask[iy1:iy2, ix1:ix2]))
        interior_edge_density = interior_edge_count / float(interior_area)
        # Secondary safety guard against full-viewport card/page wrapper contours.
        if cw > 0.85 * w and ch > 0.85 * h and interior_edge_density <= 0.025:
            return False, encloses_ocr, interior_edge_density
        min_edges = 180 if encloses_ocr else 120
        min_ink = 180 if encloses_ocr else 100
        min_density = 0.006 if encloses_ocr else 0.003
        accepted = (
            interior_edge_count >= min_edges
            and interior_ink >= min_ink
            and interior_edge_density >= min_density
        )
        return accepted, encloses_ocr, interior_edge_density

    candidate_boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        if cw > 0.70 * w and ch > 0.55 * h:
            inset_x = min(12, max(6, cw // 40))
            inset_y = min(12, max(6, ch // 40))
            if (cw - 2 * inset_x) >= 40 and (ch - 2 * inset_y) >= 40:
                sub_roi = closed_edges[
                    cy + inset_y : cy + ch - inset_y,
                    cx + inset_x : cx + cw - inset_x,
                ]
                sub_contours, _ = cv2.findContours(
                    sub_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                sub_boxes: list[tuple[int, int, int, int]] = []
                for sub in sub_contours:
                    sx, sy, sw, sh = cv2.boundingRect(sub)
                    if sw >= 40 and sh >= 40:
                        sub_boxes.append((cx + inset_x + sx, cy + inset_y + sy, sw, sh))
                if sub_boxes:
                    candidate_boxes.extend(sub_boxes)
                    continue
        candidate_boxes.append((cx, cy, cw, ch))

    union_mask = np.zeros((h, w), dtype=np.uint8)
    max_dims = (0, 0)
    max_box_area = 0
    best_edge_density = 0.0
    for cx, cy, cw, ch in candidate_boxes:
        accepted, _, interior_edge_density = _evaluate_candidate(cx, cy, cw, ch)
        if not accepted:
            continue
        box_area = cw * ch
        union_mask[cy : cy + ch, cx : cx + cw] = 1
        if box_area > max_box_area:
            max_box_area = box_area
            max_dims = (cw, ch)
            best_edge_density = interior_edge_density

    area_ratio = float(np.count_nonzero(union_mask)) / float(w * h)
    detail = f"{max_dims[0]}x{max_dims[1]},int_edge={best_edge_density:.2f}" if max_box_area > 0 else ""
    return VisualFigureResult(
        has_figure=max_box_area > 0,
        figure_area_ratio=round(min(1.0, area_ratio), 4),
        max_contour_dims=max_dims,
        detail=detail,
    )


def prepare_upload_image(
    full_image: np.ndarray,
    *,
    detection_crop: CropConfig | None,
    upload_crop: UploadCropConfig | None,
    detection_image: np.ndarray | None = None,
    ignore_regions: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[bytes | None, str, bool]:
    """Prepare encoded upload image bytes from the exact accepted frame."""
    data, media_type, used_fallback, _, _ = prepare_upload_image_details(
        full_image,
        detection_crop=detection_crop,
        upload_crop=upload_crop,
        detection_image=detection_image,
        ignore_regions=ignore_regions,
    )
    return data, media_type, used_fallback


def prepare_upload_image_details(
    full_image: np.ndarray,
    *,
    detection_crop: CropConfig | None,
    upload_crop: UploadCropConfig | None,
    detection_image: np.ndarray | None = None,
    ignore_regions: Sequence[tuple[float, float, float, float]] = (),
    chrome_regions: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[bytes | None, str, bool, int, int]:
    """Prepare encoded upload image bytes and final (width, height) dimensions.

    Returns (encoded_bytes_or_none, media_type, used_wider_fallback, width, height).
    When both detection_crop and upload_crop are None (or mode='inherit' with
    detection_crop=None), returns (None, 'image/jpeg', False, full_w, full_h) so
    callers can forward the original frame bytes unchanged.
    """
    fh, fw = full_image.shape[:2]
    if upload_crop is None or upload_crop.mode == "inherit":
        if detection_crop is None:
            return None, "image/jpeg", False, fw, fh
        target = (
            detection_image
            if detection_image is not None
            else crop_image(
                full_image,
                left=detection_crop.left,
                top=detection_crop.top,
                right=detection_crop.right,
                bottom=detection_crop.bottom,
            )
        )
        fmt = upload_crop.format if upload_crop is not None else "jpeg"
        optimize = upload_crop.jpeg_optimize if upload_crop is not None else True
        quality = (
            upload_crop.jpeg_quality
            if upload_crop is not None
            else detection_crop.jpeg_quality
        )
        max_dim = (
            upload_crop.max_dim
            if upload_crop is not None
            else detection_crop.max_dim
        )
        data, media_type, w, h = encode_image_with_dimensions(
            target, fmt=fmt, quality=quality, max_dim=max_dim, optimize=optimize
        )
        return data, media_type, False, w, h

    if upload_crop.mode == "full":
        data, media_type, w, h = encode_image_with_dimensions(
            full_image,
            fmt=upload_crop.format,
            quality=upload_crop.jpeg_quality,
            max_dim=upload_crop.max_dim,
            optimize=upload_crop.jpeg_optimize,
        )
        return data, media_type, False, w, h

    if upload_crop.mode == "fixed":
        left = max(0.0, upload_crop.left - upload_crop.padding)
        top = max(0.0, upload_crop.top - upload_crop.padding)
        right = min(1.0, upload_crop.right + upload_crop.padding)
        bottom = min(1.0, upload_crop.bottom + upload_crop.padding)
        cropped = crop_image(full_image, left=left, top=top, right=right, bottom=bottom)
        data, media_type, w, h = encode_image_with_dimensions(
            cropped,
            fmt=upload_crop.format,
            quality=upload_crop.jpeg_quality,
            max_dim=upload_crop.max_dim,
            optimize=upload_crop.jpeg_optimize,
        )
        return data, media_type, False, w, h

    # mode == "content": apply detection_crop (if configured) and ignore_regions first.
    if detection_crop is not None:
        source_image = (
            detection_image
            if detection_image is not None
            else crop_image(
                full_image,
                left=detection_crop.left,
                top=detection_crop.top,
                right=detection_crop.right,
                bottom=detection_crop.bottom,
            )
        )
        effective_regions = _remap_regions_to_crop(ignore_regions, detection_crop)
        effective_chrome = _remap_regions_to_crop(chrome_regions, detection_crop)
    else:
        source_image = full_image
        effective_regions = list(ignore_regions)
        effective_chrome = list(chrome_regions)

    bounds = detect_content_bounds(
        source_image,
        padding=upload_crop.padding,
        min_area_ratio=upload_crop.min_content_area_ratio,
        max_area_ratio=upload_crop.max_content_area_ratio,
        ignore_regions=effective_regions,
        chrome_regions=effective_chrome,
    )
    used_fallback = False
    if bounds is not None:
        left, top, right, bottom = bounds
        target = crop_image(source_image, left=left, top=top, right=right, bottom=bottom)
    elif upload_crop.fallback_to_wider:
        used_fallback = True
        if detection_crop is not None:
            # Widen slightly around detection_crop so figures/edges stay visible.
            pad = max(upload_crop.padding, 0.04)
            target = crop_image(
                full_image,
                left=max(0.0, detection_crop.left - pad),
                top=max(0.0, detection_crop.top - pad),
                right=min(1.0, detection_crop.right + pad),
                bottom=min(1.0, detection_crop.bottom + pad),
            )
        else:
            target = source_image
    else:
        target = source_image

    data, media_type, w, h = encode_image_with_dimensions(
        target,
        fmt=upload_crop.format,
        quality=upload_crop.jpeg_quality,
        max_dim=upload_crop.max_dim,
        optimize=upload_crop.jpeg_optimize,
    )
    return data, media_type, used_fallback, w, h


def to_normalized_gray(image: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Convert BGR image to a fixed-size float32 grayscale array."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def compute_phash(image: np.ndarray) -> int:
    """Compute a 64-bit perceptual hash (DCT-based pHash) of an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8]
    # Exclude DC component (0, 0) when computing median
    ac = low_freq.flatten()[1:]
    median = float(np.median(ac))
    bits = (low_freq.flatten() > median).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_content_phash(
    full_image: np.ndarray,
    *,
    detection_crop: CropConfig | None = None,
    detection_image: np.ndarray | None = None,
    ignore_regions: Sequence[tuple[float, float, float, float]] = (),
    chrome_regions: Sequence[tuple[float, float, float, float]] = (),
    padding: float = 0.04,
) -> int:
    """Compute perceptual hash on the detected content bounds (falling back to full/masked frame)."""
    if detection_crop is not None:
        source = (
            detection_image
            if detection_image is not None
            else crop_image(
                full_image,
                left=detection_crop.left,
                top=detection_crop.top,
                right=detection_crop.right,
                bottom=detection_crop.bottom,
            )
        )
        effective_regions = _remap_regions_to_crop(ignore_regions, detection_crop)
        effective_chrome = _remap_regions_to_crop(chrome_regions, detection_crop)
    else:
        source = full_image
        effective_regions = list(ignore_regions)
        effective_chrome = list(chrome_regions)

    bounds = detect_content_bounds(
        source,
        padding=padding,
        ignore_regions=effective_regions,
        chrome_regions=effective_chrome,
    )
    if bounds is not None:
        left, top, right, bottom = bounds
        target = crop_image(source, left=left, top=top, right=right, bottom=bottom)
    elif effective_regions:
        target = apply_ignore_regions(source, effective_regions)
    else:
        target = source
    return compute_phash(target)


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit hashes."""
    return (h1 ^ h2).bit_count()


def compute_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two float32 grayscale images."""
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(
            gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA
        )

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray_b, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = numerator / np.maximum(denominator, 1e-12)
    score = float(np.mean(ssim_map))
    return max(0.0, min(1.0, score))


def compute_changed_fraction(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    *,
    pixel_delta: float = 15.0,
) -> float:
    """Return the fraction of pixels whose intensity changed by more than pixel_delta."""
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(
            gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA
        )
    diff = np.abs(gray_a - gray_b)
    return float(np.mean(diff > pixel_delta))


def changed_text_detail_tiles(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    *,
    pixel_threshold: float = 25.0,
    tile_pixel_count: int = 16,
    ignore_tiles: set[tuple[int, int]] | None = None,
) -> set[tuple[int, int]]:
    """Return (tile_row, tile_col) coordinates of 32x32 tiles exceeding tile_pixel_count."""
    changed = np.abs(gray_a - gray_b) > pixel_threshold
    height, width = changed.shape
    rows = height // 32
    cols = width // 32
    tiles = changed[: rows * 32, : cols * 32].reshape(rows, 32, cols, 32)
    counts = tiles.sum(axis=(1, 3))
    hit_rows, hit_cols = np.where(counts >= tile_pixel_count)
    coords = {(int(r), int(c)) for r, c in zip(hit_rows, hit_cols)}
    if ignore_tiles:
        coords.difference_update(ignore_tiles)
    return coords


def apply_ignore_tiles(
    gray: np.ndarray,
    ignore_tiles: set[tuple[int, int]],
    *,
    tile_size: int = 32,
) -> np.ndarray:
    """Return a copy of a grayscale array with ignored 32x32 tiles zeroed out."""
    if not ignore_tiles:
        return gray
    masked = gray.copy()
    h, w = masked.shape[:2]
    for row, col in ignore_tiles:
        y1 = max(0, min(h, row * tile_size))
        y2 = max(0, min(h, (row + 1) * tile_size))
        x1 = max(0, min(w, col * tile_size))
        x2 = max(0, min(w, (col + 1) * tile_size))
        if y2 > y1 and x2 > x1:
            masked[y1:y2, x1:x2] = 0.0
    return masked


def text_detail_changed(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    *,
    pixel_threshold: float = 25.0,
    tile_pixel_count: int = 16,
    min_changed_tiles: int = 4,
    ignore_tiles: set[tuple[int, int]] | None = None,
) -> bool:
    """Detect localized text/figure changes across 32x32 tiles while ignoring masked/jitter tiles."""
    coords = changed_text_detail_tiles(
        gray_a,
        gray_b,
        pixel_threshold=pixel_threshold,
        tile_pixel_count=tile_pixel_count,
        ignore_tiles=ignore_tiles,
    )
    return len(coords) >= min_changed_tiles


def frames_similar(
    phash_a: int,
    phash_b: int,
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    *,
    phash_threshold: int = 4,
    ssim_threshold: float = 0.985,
    max_changed_fraction: float = 0.008,
) -> bool:
    """Return True if two frames are visually similar within configured thresholds."""
    if hamming_distance(phash_a, phash_b) > phash_threshold:
        return False
    if np.array_equal(gray_a, gray_b):
        return True
    if compute_changed_fraction(gray_a, gray_b) > max_changed_fraction:
        return False
    return compute_ssim(gray_a, gray_b) >= ssim_threshold
