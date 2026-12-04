from __future__ import annotations

import numpy as np
from PIL import Image

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


def _gaussian_bg(chan: np.ndarray, sigma: float) -> np.ndarray:
    ksize = int(sigma * 6) | 1
    if _HAS_CV2:
        return cv2.GaussianBlur(chan, (ksize, ksize), sigma)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(chan, sigma=sigma)


def flatfield_correct(pil_img: Image.Image, sigma_frac: float = 1.0 / 8,
                      lo_pct: float = 1.0, hi_pct: float = 99.0) -> Image.Image:
    arr = np.asarray(pil_img).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    sigma = max(arr.shape[0], arr.shape[1]) * sigma_frac
    out = np.empty_like(arr)
    for c in range(arr.shape[2]):
        bg = _gaussian_bg(arr[..., c], sigma)
        out[..., c] = arr[..., c] / np.maximum(bg, 1e-3)
    lo = float(np.percentile(out, lo_pct))
    hi = float(np.percentile(out, hi_pct))
    out = np.clip((out - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
    return Image.fromarray(out.astype(np.uint8))
