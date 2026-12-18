"""Feature extraction pipelines: raw-pixel baseline vs. multi-part OpenCV features."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

from src.config import OPENCV_IMAGE_SIZE, RAW_IMAGE_SIZE

FeatureMode = Literal["raw_pixels", "opencv_features"]

_MORPH_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _extract_hog_features(
    gray: np.ndarray,
    cell_size: int = 16,
    nbins: int = 9,
) -> np.ndarray:
    """Compute a 2x2-block-normalized HOG descriptor using OpenCV Sobel gradients."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)

    h, w = gray.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    cell_hists = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)

    bin_indices = np.clip((angle / (180.0 / nbins)).astype(np.int32), 0, nbins - 1)
    for cy in range(n_cells_y):
        y0, y1 = cy * cell_size, (cy + 1) * cell_size
        for cx in range(n_cells_x):
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            cell_bins = bin_indices[y0:y1, x0:x1].ravel()
            cell_mag = mag[y0:y1, x0:x1].ravel()
            cell_hists[cy, cx] = np.bincount(
                cell_bins, weights=cell_mag, minlength=nbins
            )

    blocks: list[np.ndarray] = []
    for by in range(n_cells_y - 1):
        for bx in range(n_cells_x - 1):
            block = cell_hists[by : by + 2, bx : bx + 2].ravel()
            norm = float(np.sqrt(np.sum(block**2) + 1e-6))
            blocks.append(block / norm)

    return np.concatenate(blocks).astype(np.float32)


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image from disk in BGR format."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def extract_raw_pixels(image_bgr: np.ndarray) -> np.ndarray:
    """Baseline extractor: resize to a small grayscale grid and flatten."""
    resized = cv2.resize(image_bgr, RAW_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return (gray.astype(np.float32) / 255.0).ravel()


def _compute_foreground_mask(gray: np.ndarray) -> np.ndarray:
    """Segment the hand from light or dark backgrounds via Otsu thresholding."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    border_pixels = np.concatenate(
        [blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]]
    )
    thresh_flag = (
        cv2.THRESH_BINARY_INV if float(border_pixels.mean()) > 127.0 else cv2.THRESH_BINARY
    )
    _, mask = cv2.threshold(blurred, 0, 255, thresh_flag | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL, iterations=1)
    return mask


def _extract_contour_geometry(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[tuple[int, int]]]:
    """Compute geometric descriptors from the largest foreground contour."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = float(mask.shape[0] * mask.shape[1])
    if not contours:
        return np.zeros(13, dtype=np.float32), None, None, []

    largest = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest))
    if contour_area < 0.01 * total_area:
        return np.zeros(13, dtype=np.float32), None, None, []

    _, _, w, h = cv2.boundingRect(largest)
    perimeter = float(cv2.arcLength(largest, closed=True))
    hull_points = cv2.convexHull(largest, returnPoints=True)
    hull_area = float(cv2.contourArea(hull_points))

    area_ratio = contour_area / total_area
    aspect_ratio = float(w) / max(float(h), 1.0)
    extent = contour_area / max(float(w * h), 1.0)
    solidity = contour_area / max(hull_area, 1.0)
    perimeter_ratio = perimeter / (4.0 * float(mask.shape[0]))

    defect_points: list[tuple[int, int]] = []
    if len(largest) >= 4:
        try:
            hull_indices = cv2.convexHull(largest, returnPoints=False)
            defects = cv2.convexityDefects(largest, hull_indices)
            if defects is not None:
                contour_pts = largest.reshape(-1, 2)
                for row in defects.reshape(-1, 4):
                    _, _, far_idx, depth_fixed = row
                    # OpenCV stores defect depth scaled by 256.
                    if depth_fixed / 256.0 > 6.0:
                        fx, fy = contour_pts[int(far_idx)]
                        defect_points.append((int(fx), int(fy)))
        except cv2.error:
            defect_points = []

    defect_score = float(len(defect_points)) / 10.0

    moments = cv2.moments(largest)
    hu = cv2.HuMoments(moments).ravel()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    shape_vec = np.concatenate(
        [
            np.array(
                [
                    area_ratio,
                    aspect_ratio,
                    extent,
                    solidity,
                    perimeter_ratio,
                    defect_score,
                ],
                dtype=np.float32,
            ),
            hu_log.astype(np.float32),
        ]
    )
    return shape_vec, largest, hull_points, defect_points


def _extract_hsv_histogram(resized_bgr: np.ndarray) -> np.ndarray:
    """Compute compact L1-normalized Hue and Saturation histograms."""
    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
    h_norm = h_hist / max(float(h_hist.sum()), 1.0)
    s_norm = s_hist / max(float(s_hist.sum()), 1.0)
    return np.concatenate([h_norm, s_norm]).astype(np.float32)


def extract_opencv_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract HOG + contour/convex-hull geometry + HSV histogram features."""
    resized = cv2.resize(image_bgr, OPENCV_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    hog_vec = _extract_hog_features(gray)
    mask = _compute_foreground_mask(gray)
    shape_vec, _, _, _ = _extract_contour_geometry(mask)
    hsv_vec = _extract_hsv_histogram(resized)

    return np.concatenate([hog_vec, shape_vec, hsv_vec])


def get_extractor(mode: FeatureMode) -> Callable[[np.ndarray], np.ndarray]:
    """Return the feature extraction function for the given mode."""
    extractors: dict[FeatureMode, Callable[[np.ndarray], np.ndarray]] = {
        "raw_pixels": extract_raw_pixels,
        "opencv_features": extract_opencv_features,
    }
    if mode not in extractors:
        raise ValueError(f"Unknown feature mode '{mode}'. Choose from {list(extractors)}")
    return extractors[mode]


def build_feature_matrix(
    image_paths: list[Path],
    mode: FeatureMode,
) -> np.ndarray:
    """Load images and stack extracted feature vectors into a 2D array."""
    extractor = get_extractor(mode)
    rows = [extractor(load_image_bgr(path)) for path in image_paths]
    return np.vstack(rows)


def visualize_feature_steps(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Return intermediate OpenCV images (RGB/gray) for educational inspection."""
    resized = cv2.resize(image_bgr, OPENCV_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=60, threshold2=150)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_vis = np.clip(grad_mag / max(float(grad_mag.max()), 1.0) * 255.0, 0, 255).astype(
        np.uint8
    )

    mask = _compute_foreground_mask(gray)
    _, largest, hull_points, defect_points = _extract_contour_geometry(mask)

    overlay = resized.copy()
    if largest is not None:
        cv2.drawContours(overlay, [largest], -1, (0, 200, 0), 2)
    if hull_points is not None:
        cv2.drawContours(overlay, [hull_points], -1, (255, 120, 0), 2)
    for fx, fy in defect_points:
        cv2.circle(overlay, (fx, fy), 4, (0, 0, 255), -1)

    return {
        "original": cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
        "edges": edges,
        "gradients": grad_vis,
        "mask": mask,
        "contour_hull": cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
    }
