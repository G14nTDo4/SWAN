"""Unified Native WSI Environment with fast integral-image patching and cross-agent caching."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from pathagents.core.types import ROI
from pathagents.encoders.registry import BaseVisionEncoder
from pathagents.wsi.patcher import IntegralGridPatcher
from pathagents.wsi.reader import BackendType, BaseWSIReader, open_wsi
from pathagents.wsi.segmenter import FastTissueSegmenter, TissueMask, TissueSegConfig


@dataclass
class SlideEnvConfig:
    cache_dir: str = "outputs/cache/slides"
    wsi_backend: BackendType = "auto"   # "auto" | "openslide" | "pyvips" | "image"
    min_tissue_proportion: float = 0.15
    read_workers: int = 8
    default_mpp_fallback: float = 0.25
    remove_pen_marks: bool = True
    seg_thumb_dim: int = 1024


@dataclass
class PatchGrid:
    """Cached multi-scale patch coordinates and optional embeddings for a WSI."""

    slide_id: str
    mag: float
    patch_size: int
    level0_patch_size: int
    coords: np.ndarray                         # shape (N, 2) int64 level-0 (x, y)
    patch_ids: List[str]
    embeddings: Optional[np.ndarray] = None    # shape (N, D) float32 L2-normalized
    tissue_ratios: Optional[np.ndarray] = None # shape (N,) float32 in [0, 1]

    def __len__(self) -> int:
        return len(self.patch_ids)

    def to_roi(self, idx: int, score: Optional[float] = None, label: str = "") -> ROI:
        x, y = int(self.coords[idx, 0]), int(self.coords[idx, 1])
        return ROI(
            x=x,
            y=y,
            w=int(self.level0_patch_size),
            h=int(self.level0_patch_size),
            magnification=float(self.mag),
            patch_id=self.patch_ids[idx],
            score=score,
            label=label,
        )


class SlideEnv:
    """Self-contained, zero-TRIDENT WSI environment shared across all pathology agents.

    Responsibilities:
      1. Fast multi-backend WSI reading (thread-pooled OpenSlide / PyVips / Image) & MPP normalization.
      2. Dependency-free CPU tissue segmentation (~50-120ms) cached as compact PNG masks.
      3. O(1) integral-image vectorized multi-scale patch grid extraction (~1-3ms even at 20x).
      4. Shared disk+memory patch embedding cache across agents (PathAgent/PathNavigate/BEACON).
      5. On-demand true-resolution high-magnification ROI reading & sub-patch zooming.
    """

    def __init__(
        self,
        slide_path: str,
        slide_id: Optional[str] = None,
        config: Optional[SlideEnvConfig] = None,
    ):
        self.config = config or SlideEnvConfig()
        self.slide_path = slide_path
        self.slide_id = slide_id or os.path.splitext(os.path.basename(slide_path))[0]
        self.slide_cache_dir = os.path.join(self.config.cache_dir, self.slide_id)
        os.makedirs(self.slide_cache_dir, exist_ok=True)

        self.reader: BaseWSIReader = open_wsi(
            slide_path,
            backend=self.config.wsi_backend,
            default_mpp=self.config.default_mpp_fallback,
        )
        self.width, self.height = int(self.reader.width), int(self.reader.height)
        self.mag = float(self.reader.mag)
        self.mpp = float(self.reader.mpp)

        self._segmenter = FastTissueSegmenter(
            TissueSegConfig(
                thumb_max_dim=self.config.seg_thumb_dim,
                remove_pen_marks=self.config.remove_pen_marks,
            )
        )
        self._tissue_mask: Optional[TissueMask] = None
        self._grid_cache: Dict[Tuple[float, int, int], PatchGrid] = {}
        self._embed_cache: Dict[Tuple[str, float, int], PatchGrid] = {}

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "SlideEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    @property
    def full_slide_roi(self) -> ROI:
        return ROI(
            x=0,
            y=0,
            w=self.width,
            h=self.height,
            magnification=1.0,
            patch_id="full_thumbnail",
            label="thumbnail",
        )

    def get_thumbnail_aspect(self, max_dim: int = 1024) -> Image.Image:
        """Aspect-ratio-preserving RGB thumbnail (cached on disk)."""
        cache_path = os.path.join(self.slide_cache_dir, f"thumb_aspect_{max_dim}.jpg")
        if os.path.exists(cache_path):
            return Image.open(cache_path).convert("RGB")

        thumb = self.reader.get_thumbnail((max_dim, max_dim)).convert("RGB")
        thumb.save(cache_path, format="JPEG", quality=92)
        return thumb

    def get_thumbnail(self, size: int = 1024, resize_mode: str = "letterbox") -> Image.Image:
        """Return a square (size x size) thumbnail for direct VLM baseline inference."""
        cache_path = os.path.join(self.slide_cache_dir, f"thumb_{resize_mode}_{size}.jpg")
        if os.path.exists(cache_path):
            return Image.open(cache_path).convert("RGB")

        aspect_thumb = self.get_thumbnail_aspect(max_dim=size)
        if resize_mode == "stretch":
            out = aspect_thumb.resize((size, size), Image.Resampling.LANCZOS)
        else:
            canvas = Image.new("RGB", (size, size), (255, 255, 255))
            ox = (size - aspect_thumb.width) // 2
            oy = (size - aspect_thumb.height) // 2
            canvas.paste(aspect_thumb, (ox, oy))
            out = canvas
        out.save(cache_path, format="JPEG", quality=92)
        return out

    def get_tissue_mask(self) -> TissueMask:
        """Load or compute compact binary tissue mask (~50-120ms cold, ~1ms cached)."""
        if self._tissue_mask is not None:
            return self._tissue_mask

        mask_path = os.path.join(self.slide_cache_dir, f"tissue_mask_{self.config.seg_thumb_dim}.png")
        if os.path.exists(mask_path):
            self._tissue_mask = TissueMask.load(mask_path, (self.width, self.height))
            return self._tissue_mask

        thumb = self.get_thumbnail_aspect(max_dim=self.config.seg_thumb_dim)
        tmask = self._segmenter.segment_thumbnail(thumb, (self.width, self.height))
        try:
            tmask.save(mask_path)
        except Exception:
            pass
        self._tissue_mask = tmask
        return tmask

    def get_patch_grid(
        self,
        mag: float = 5.0,
        patch_size: int = 512,
        overlap: int = 0,
        min_tissue_proportion: Optional[float] = None,
    ) -> PatchGrid:
        """Get cached tissue patch coordinates at target magnification via O(1) integral image."""
        key = (float(mag), int(patch_size), int(overlap))
        if key in self._grid_cache:
            return self._grid_cache[key]

        thresh = (
            self.config.min_tissue_proportion
            if min_tissue_proportion is None
            else float(min_tissue_proportion)
        )
        ov_tag = f"_ov{overlap}" if overlap else ""
        cache_path = os.path.join(
            self.slide_cache_dir, f"grid_native_mag{int(round(mag))}_ps{patch_size}{ov_tag}.npz"
        )

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            coords = data["coords"].astype(np.int64)
            level0_ps = int(data["level0_patch_size"])
            ratios = data["tissue_ratios"].astype(np.float32) if "tissue_ratios" in data else None
        else:
            tmask = self.get_tissue_mask()
            pcoords = IntegralGridPatcher.extract_coords(
                self.reader,
                tmask,
                target_mag=float(mag),
                patch_size=int(patch_size),
                overlap=int(overlap),
                min_tissue_proportion=thresh,
            )
            coords = pcoords.coords
            level0_ps = pcoords.level0_patch_size
            ratios = pcoords.tissue_ratios
            np.savez_compressed(
                cache_path,
                coords=coords,
                tissue_ratios=ratios,
                level0_patch_size=level0_ps,
            )

        patch_ids = [f"{int(x)}_{int(y)}" for x, y in coords]
        grid = PatchGrid(
            slide_id=self.slide_id,
            mag=float(mag),
            patch_size=int(patch_size),
            level0_patch_size=level0_ps,
            coords=coords,
            patch_ids=patch_ids,
            tissue_ratios=ratios,
        )
        self._grid_cache[key] = grid
        return grid

    def read_patch(
        self,
        x: int,
        y: int,
        mag: float = 5.0,
        patch_size: int = 512,
    ) -> Image.Image:
        """Read a single patch at exact target magnification and pixel size."""
        return self.reader.read_patch(int(x), int(y), mag=mag, patch_size=patch_size, read_as="pil")  # type: ignore[return-value]

    def read_roi(self, roi: ROI, out_size: int = 512) -> Image.Image:
        """Read an ROI object at its target magnification and resize to out_size."""
        return self.read_patch(roi.x, roi.y, mag=roi.magnification, patch_size=out_size)

    def read_centered_roi(
        self,
        center_roi: ROI,
        target_mag: float = 20.0,
        out_size: int = 512,
        *,
        score: Optional[float] = None,
        label: str = "",
        patch_id: Optional[str] = None,
    ) -> Tuple[Image.Image, ROI]:
        """Read a patch at `target_mag` centered on `center_roi` (clamped within slide bounds)."""
        mag = min(float(target_mag), self.mag)
        cx, cy = center_roi.center
        l0_sz = max(1, int(round(out_size * self.mag / mag)))
        hx = max(0, min(self.width - l0_sz, cx - l0_sz // 2))
        hy = max(0, min(self.height - l0_sz, cy - l0_sz // 2))
        roi = ROI(
            x=int(hx),
            y=int(hy),
            w=int(l0_sz),
            h=int(l0_sz),
            magnification=mag,
            patch_id=patch_id or f"{hx}_{hy}_m{int(round(mag))}",
            score=center_roi.score if score is None else score,
            label=label or center_roi.label,
        )
        img = self.read_patch(roi.x, roi.y, mag=mag, patch_size=out_size)
        return img, roi

    def read_patches_batch(
        self,
        coords: List[Tuple[int, int]],
        mag: float = 5.0,
        patch_size: int = 512,
    ) -> List[Image.Image]:
        """Read a batch of patches concurrently with thread-local handle pooling and spatial ordering."""
        return IntegralGridPatcher.read_patches_batch(  # type: ignore[return-value]
            self.reader,
            coords,
            mag=mag,
            patch_size=patch_size,
            num_workers=self.config.read_workers,
            read_as="pil",
        )

    def read_sub_patches(
        self,
        parent_roi: ROI,
        target_mag: float = 20.0,
        out_size: int = 512,
        max_sub_patches: int = 16,
    ) -> List[Tuple[Image.Image, ROI]]:
        """Zoom into a parent ROI at true higher magnification by tiling its footprint."""
        target_mag = max(float(target_mag), float(parent_roi.magnification) * 2.0)
        target_mag = min(target_mag, self.mag)
        sub_l0 = max(1, int(round(out_size * self.mag / target_mag)))

        nx = max(1, int(round(parent_roi.w / sub_l0)))
        ny = max(1, int(round(parent_roi.h / sub_l0)))

        sub_coords: List[Tuple[int, int]] = []
        for r in range(ny):
            for c in range(nx):
                sx = parent_roi.x + c * sub_l0
                sy = parent_roi.y + r * sub_l0
                if sx < self.width and sy < self.height:
                    sub_coords.append((sx, sy))

        if not sub_coords:
            sub_coords = [(parent_roi.x, parent_roi.y)]

        if len(sub_coords) > max_sub_patches:
            stride = max(1, len(sub_coords) // max_sub_patches)
            sub_coords = sub_coords[::stride][:max_sub_patches]

        imgs = self.read_patches_batch(sub_coords, mag=target_mag, patch_size=out_size)
        results: List[Tuple[Image.Image, ROI]] = []
        for (sx, sy), img in zip(sub_coords, imgs):
            roi = ROI(
                x=int(sx),
                y=int(sy),
                w=sub_l0,
                h=sub_l0,
                magnification=float(target_mag),
                patch_id=f"{sx}_{sy}_m{int(round(target_mag))}",
                label=f"zoom_{int(round(target_mag))}x",
            )
            results.append((img, roi))
        return results

    def get_patch_embeddings(
        self,
        encoder: BaseVisionEncoder,
        mag: float = 5.0,
        patch_size: int = 512,
        encode_batch_size: int = 64,
    ) -> PatchGrid:
        """Return PatchGrid populated with cached L2-normalized embeddings (shared across agents)."""
        key = (encoder.name, float(mag), int(patch_size))
        if key in self._embed_cache:
            return self._embed_cache[key]

        grid = self.get_patch_grid(mag=mag, patch_size=patch_size)
        cache_path = os.path.join(
            self.slide_cache_dir,
            f"feats_native_{encoder.name}_mag{int(round(mag))}_ps{patch_size}.npz",
        )

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            cached_coords = data["coords"]
            if cached_coords.shape == grid.coords.shape and np.array_equal(cached_coords, grid.coords):
                embeddings = data["embeddings"].astype(np.float32)
                populated = PatchGrid(
                    slide_id=grid.slide_id,
                    mag=grid.mag,
                    patch_size=grid.patch_size,
                    level0_patch_size=grid.level0_patch_size,
                    coords=grid.coords,
                    patch_ids=grid.patch_ids,
                    embeddings=embeddings,
                    tissue_ratios=grid.tissue_ratios,
                )
                self._embed_cache[key] = populated
                return populated

        coord_tuples = [(int(x), int(y)) for x, y in grid.coords]
        read_ps = min(patch_size, 256)
        eff_mag = float(mag) * (read_ps / float(patch_size))
        images = self.read_patches_batch(coord_tuples, mag=eff_mag, patch_size=read_ps)
        embeddings = encoder.encode_images(images, batch_size=encode_batch_size)

        np.savez_compressed(
            cache_path,
            coords=grid.coords,
            embeddings=embeddings,
            level0_patch_size=grid.level0_patch_size,
        )

        populated = PatchGrid(
            slide_id=grid.slide_id,
            mag=grid.mag,
            patch_size=grid.patch_size,
            level0_patch_size=grid.level0_patch_size,
            coords=grid.coords,
            patch_ids=grid.patch_ids,
            embeddings=embeddings,
            tissue_ratios=grid.tissue_ratios,
        )
        self._embed_cache[key] = populated
        return populated
