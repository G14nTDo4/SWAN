"""Fast, dependency-free tissue segmentation for H&E/IHC WSIs.

Produces a compact uint8 binary mask at thumbnail resolution (~0.05-0.15s per slide),
removing white glass background, dark scanner borders, and optional pen-mark artifacts,
without requiring GeoPandas, Shapely, or GPU segmentation checkpoints.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class TissueSegConfig:
    thumb_max_dim: int = 1024
    blur_ksize: int = 7
    close_ksize: int = 11
    open_ksize: int = 5
    min_sat_threshold: int = 15
    min_val_threshold: int = 22        # suppress pure black scanner borders
    max_gray_tissue: int = 235         # suppress pure white glass
    min_component_area_px: int = 250   # remove tiny dust specks at thumbnail scale
    remove_pen_marks: bool = True      # filter blue/green marker artifacts


@dataclass
class TissueMask:
    """Binary tissue mask (0 or 1 uint8) mapped to level-0 slide coordinates."""

    mask: np.ndarray               # shape (H_m, W_m), uint8 values in {0, 1}
    slide_dims: Tuple[int, int]    # (width, height) at level 0

    @property
    def mask_dims(self) -> Tuple[int, int]:
        return (int(self.mask.shape[1]), int(self.mask.shape[0]))

    @property
    def scale_x(self) -> float:
        return self.slide_dims[0] / max(1, self.mask.shape[1])

    @property
    def scale_y(self) -> float:
        return self.slide_dims[1] / max(1, self.mask.shape[0])

    @property
    def tissue_fraction(self) -> float:
        return float(self.mask.mean())

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        Image.fromarray((self.mask * 255).astype(np.uint8)).save(path, format="PNG")

    @classmethod
    def load(cls, path: str, slide_dims: Tuple[int, int]) -> "TissueMask":
        arr = np.array(Image.open(path).convert("L"))
        return cls(mask=(arr > 127).astype(np.uint8), slide_dims=slide_dims)


class FastTissueSegmenter:
    """HSV + Grayscale + Otsu morphological tissue segmenter (~50-120ms/slide on CPU)."""

    def __init__(self, config: TissueSegConfig | None = None):
        self.config = config or TissueSegConfig()

    def segment_thumbnail(
        self,
        thumbnail: Image.Image,
        slide_dims: Tuple[int, int],
    ) -> TissueMask:
        cfg = self.config
        rgb = np.asarray(thumbnail.convert("RGB"))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        # 1. Saturation-based Otsu threshold (captures pink/purple H&E & brown DAB cleanly)
        k = cfg.blur_ksize if cfg.blur_ksize % 2 == 1 else cfg.blur_ksize + 1
        s_blur = cv2.GaussianBlur(s_ch, (k, k), 0)
        otsu_t, sat_mask = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if otsu_t < cfg.min_sat_threshold:
            sat_mask = (s_blur >= cfg.min_sat_threshold).astype(np.uint8) * 255

        # 2. Complement with non-white grayscale check (helps faintly stained pale tissue)
        g_blur = cv2.GaussianBlur(gray, (k, k), 0)
        dark_tissue = ((g_blur < cfg.max_gray_tissue) & (s_blur >= max(8, cfg.min_sat_threshold // 2))).astype(np.uint8) * 255
        mask = cv2.bitwise_or(sat_mask, dark_tissue)

        # 3. Remove dark/black slide borders & scan artifacts
        mask[v_ch < cfg.min_val_threshold] = 0

        # 4. Optionally suppress bright green/blue marker pen annotations (OpenCV H in [0, 179])
        if cfg.remove_pen_marks:
            green_pen = (h_ch >= 35) & (h_ch <= 95) & (s_ch > 70)
            blue_pen = (h_ch >= 96) & (h_ch <= 130) & (s_ch > 90) & (v_ch < 210)
            mask[green_pen | blue_pen] = 0

        # 5. Morphological cleanup
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

        # 6. Connected-component area filtering
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
        clean = np.zeros_like(mask, dtype=np.uint8)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= cfg.min_component_area_px:
                clean[labels == lbl] = 1

        # Fallback if aggressive filtering emptied the mask
        if clean.sum() == 0:
            clean = (mask > 0).astype(np.uint8)
        if clean.sum() == 0:
            clean = (gray < cfg.max_gray_tissue).astype(np.uint8)

        return TissueMask(mask=clean, slide_dims=slide_dims)
