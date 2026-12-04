from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ForegroundProfile:
    min_area: int = 500
    max_area: int = 500_000
    median_diameter: float = 50.0
    invert: bool = True
    blur_sigma: float = 0.0
    morph_kernel_size: int = 7

    def save(self, path: Path | str) -> None:
        d = asdict(self)
        d["invert"] = bool(d["invert"])
        d["min_area"] = int(d["min_area"])
        d["max_area"] = int(d["max_area"])
        d["median_diameter"] = float(d["median_diameter"])
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> ForegroundProfile:
        with open(path) as f:
            return cls(**json.load(f))


@dataclass
class ForegroundResult:
    bboxes: list[tuple[int, int, int, int]]
    mask: np.ndarray
    areas: list[float]
    n_instances: int


def detect_foreground(
    image: np.ndarray,
    profile: ForegroundProfile,
) -> ForegroundResult:
    gray = _to_grayscale(image)

    if profile.blur_sigma > 0:
        gray = _illumination_correct(gray, profile.blur_sigma)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if profile.invert:
        binary = cv2.bitwise_not(binary)

    binary = _apply_morphology(binary, profile.morph_kernel_size)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    bboxes = []
    areas = []

    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < profile.min_area or area > profile.max_area:
            continue

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        bboxes.append((x, y, x + w, y + h))
        areas.append(float(area))

    filtered_mask = np.zeros_like(binary)
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if profile.min_area <= area <= profile.max_area:
            filtered_mask[labels == i] = 255

    return ForegroundResult(
        bboxes=bboxes,
        mask=filtered_mask,
        areas=areas,
        n_instances=len(bboxes),
    )


def auto_calibrate_profile(
    image_paths: list[Path],
    n_samples: int = 50,
    invert: bool | None = None,
    morph_kernel_size: int = 7,
) -> ForegroundProfile:
    rng = np.random.RandomState(42)
    n_samples = min(n_samples, len(image_paths))
    indices = rng.choice(len(image_paths), size=n_samples, replace=False)
    sampled_paths = [image_paths[i] for i in indices]

    if invert is None:
        invert = _auto_detect_invert(sampled_paths, morph_kernel_size)
        logger.info(f"Auto-detected invert={invert}")

    all_diameters: list[float] = []

    for path in sampled_paths:
        img = cv2.imread(str(path))
        if img is None:
            logger.warning(f"Cannot read image: {path}")
            continue

        gray = _to_grayscale(img)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if invert:
            binary = cv2.bitwise_not(binary)

        binary = _apply_morphology(binary, morph_kernel_size)

        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 100:
                continue
            diameter = 2.0 * math.sqrt(area / math.pi)
            all_diameters.append(diameter)

    if not all_diameters:
        logger.warning("No foreground components found. Using defaults.")
        return ForegroundProfile(
            invert=invert,
            morph_kernel_size=morph_kernel_size,
        )

    diameters = np.array(all_diameters)

    q25 = np.percentile(diameters, 25)
    q50 = np.percentile(diameters, 50)
    q75 = np.percentile(diameters, 75)
    iqr = q75 - q25

    lower_fence = max(q25 - 1.5 * iqr, 5.0)
    upper_fence = q75 + 1.5 * iqr

    real_diameters = diameters[(diameters >= lower_fence) & (diameters <= upper_fence)]

    if len(real_diameters) < 10:
        real_diameters = diameters

    p5 = np.percentile(real_diameters, 5)
    p50 = np.percentile(real_diameters, 50)
    p95 = np.percentile(real_diameters, 95)

    min_area = int(math.pi * (p5 / 2) ** 2)
    max_area = int(math.pi * (p95 / 2) ** 2)

    min_area = max(min_area, 100)

    profile = ForegroundProfile(
        min_area=min_area,
        max_area=max_area,
        median_diameter=float(p50),
        invert=invert,
        blur_sigma=0.0,
        morph_kernel_size=morph_kernel_size,
    )

    logger.info(
        f"Calibrated profile: diameter p5={p5:.0f} p50={p50:.0f} p95={p95:.0f}, "
        f"area [{min_area}, {max_area}], {len(all_diameters)} raw / "
        f"{len(real_diameters)} filtered components from {n_samples} images"
    )
    return profile


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image[:, :, 0]


def _illumination_correct(gray: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return gray
    ksize = int(sigma * 6) | 1
    bg = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    corrected = gray.astype(np.float32) - bg.astype(np.float32) + 128.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _apply_morphology(binary: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def _auto_detect_invert(
    image_paths: list[Path],
    morph_kernel_size: int,
) -> bool:
    fg_fractions_normal = []
    fg_fractions_inverted = []

    for path in image_paths[:10]:
        img = cv2.imread(str(path))
        if img is None:
            continue

        gray = _to_grayscale(img)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        binary_clean = _apply_morphology(binary, morph_kernel_size)
        inverted_clean = _apply_morphology(
            cv2.bitwise_not(binary), morph_kernel_size
        )

        total = binary_clean.size
        fg_fractions_normal.append(np.count_nonzero(binary_clean) / total)
        fg_fractions_inverted.append(np.count_nonzero(inverted_clean) / total)

    if not fg_fractions_normal:
        return True

    mean_normal = np.mean(fg_fractions_normal)
    mean_inverted = np.mean(fg_fractions_inverted)

    def score(frac: float) -> float:
        if frac < 0.01 or frac > 0.50:
            return abs(frac - 0.20)
        return 0.0

    return score(mean_inverted) < score(mean_normal)
