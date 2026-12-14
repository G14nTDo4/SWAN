#!/usr/bin/env python3
"""Head-to-head speed & consistency benchmark: Native WSI Engine (OpenSlide / PyVips) vs TRIDENT.

Measures on real TCGA .svs slides:
  1. Slide open + metadata + 1024px thumbnail
  2. Tissue segmentation
  3. Multi-scale tissue coordinate extraction (5x and 20x!)
  4. Multi-threaded batch patch reading (5x full slide + random 20x ROIs)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pathagents.datasets import load_wsi_vqa_samples
from pathagents.wsi import FastTissueSegmenter, IntegralGridPatcher, open_wsi


def bench_native(slide_path: str, backend: str = "openslide", workers: int = 8):
    t0 = time.perf_counter()
    with open_wsi(slide_path, backend=backend) as reader:
        thumb = reader.get_thumbnail((1024, 1024))
        t_open_thumb = time.perf_counter() - t0

        t1 = time.perf_counter()
        seg = FastTissueSegmenter()
        tmask = seg.segment_thumbnail(thumb, reader.dimensions)
        t_seg = time.perf_counter() - t1

        t2 = time.perf_counter()
        grid5 = IntegralGridPatcher.extract_coords(
            reader, tmask, target_mag=5.0, patch_size=512, min_tissue_proportion=0.15
        )
        t_coords5 = time.perf_counter() - t2

        t3 = time.perf_counter()
        grid20 = IntegralGridPatcher.extract_coords(
            reader, tmask, target_mag=20.0, patch_size=256, min_tissue_proportion=0.15
        )
        t_coords20 = time.perf_counter() - t3

        coords5 = [(int(x), int(y)) for x, y in grid5.coords]
        t4 = time.perf_counter()
        imgs5 = IntegralGridPatcher.read_patches_batch(
            reader, coords5, mag=5.0, patch_size=256, num_workers=workers, read_as="pil"
        )
        t_read5 = time.perf_counter() - t4

        # Sample up to 64 tiles at 20x (256x256)
        step = max(1, len(grid20) // 64)
        coords20 = [(int(x), int(y)) for x, y in grid20.coords[::step][:64]]
        t5 = time.perf_counter()
        imgs20 = IntegralGridPatcher.read_patches_batch(
            reader, coords20, mag=20.0, patch_size=256, num_workers=workers, read_as="pil"
        )
        t_read20 = time.perf_counter() - t5

    return {
        "open_thumb_ms": t_open_thumb * 1000,
        "seg_ms": t_seg * 1000,
        "coords5_ms": t_coords5 * 1000,
        "coords20_ms": t_coords20 * 1000,
        "read5_ms": t_read5 * 1000,
        "read20_64_ms": t_read20 * 1000,
        "n5": len(imgs5),
        "n20": len(grid20),
        "n20_read": len(imgs20),
    }


def bench_trident(slide_path: str, workers: int = 8, trident_dir: str = ""):
    if trident_dir and trident_dir not in sys.path:
        sys.path.insert(0, trident_dir)
    from trident.IO import mask_to_gdf
    from trident.wsi_objects.WSIFactory import load_wsi

    t0 = time.perf_counter()
    try:
        wsi = load_wsi(slide_path, lazy_init=False)
    except Exception:
        wsi = load_wsi(slide_path, lazy_init=False, mpp=0.25)

    max_dim = 1024
    if wsi.width >= wsi.height:
        tw, th = max_dim, max(1, int(round(max_dim * wsi.height / wsi.width)))
    else:
        th, tw = max_dim, max(1, int(round(max_dim * wsi.width / wsi.height)))
    thumb = wsi.get_thumbnail((tw, th)).convert("RGB")
    t_open_thumb = time.perf_counter() - t0

    t1 = time.perf_counter()
    rgb = np.array(thumb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_blur = cv2.GaussianBlur(hsv[:, :, 1], (7, 7), 0)
    _, mask = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[hsv[:, :, 2] < 20] = 0
    scale = 0.5 * (wsi.width / tw + wsi.height / th)
    gdf = mask_to_gdf(mask=mask, max_nb_holes=0, min_contour_area=300, pixel_size=wsi.mpp, contour_scale=scale)
    t_seg = time.perf_counter() - t1

    t2 = time.perf_counter()
    p5 = wsi.create_patcher(patch_size=512, src_mag=int(round(wsi.mag)), dst_mag=5, mask=gdf, coords_only=True, threshold=0.15)
    coords5 = [(int(x), int(y)) for x, y in p5]
    t_coords5 = time.perf_counter() - t2

    t3 = time.perf_counter()
    p20 = wsi.create_patcher(patch_size=256, src_mag=int(round(wsi.mag)), dst_mag=20, mask=gdf, coords_only=True, threshold=0.15)
    coords20_all = [(int(x), int(y)) for x, y in p20]
    t_coords20 = time.perf_counter() - t3

    def _trident_read(xy, mag, ps):
        ds = max(1.0, float(wsi.mag) / float(mag))
        lvl, cds = wsi.get_best_level_and_custom_downsample(ds)
        rw = max(1, int(round(ps * cds)))
        rh = max(1, int(round(ps * cds)))
        im = wsi.read_region(xy, lvl, (rw, rh), read_as="pil").convert("RGB")
        if im.size != (ps, ps):
            im = im.resize((ps, ps))
        return im

    t4 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        imgs5 = list(ex.map(lambda xy: _trident_read(xy, 5.0, 256), coords5))
    t_read5 = time.perf_counter() - t4

    step = max(1, len(coords20_all) // 64)
    coords20 = coords20_all[::step][:64]
    t5 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        imgs20 = list(ex.map(lambda xy: _trident_read(xy, 20.0, 256), coords20))
    t_read20 = time.perf_counter() - t5

    if hasattr(wsi, "release"):
        wsi.release()

    return {
        "open_thumb_ms": t_open_thumb * 1000,
        "seg_ms": t_seg * 1000,
        "coords5_ms": t_coords5 * 1000,
        "coords20_ms": t_coords20 * 1000,
        "read5_ms": t_read5 * 1000,
        "read20_64_ms": t_read20 * 1000,
        "n5": len(imgs5),
        "n20": len(coords20_all),
        "n20_read": len(imgs20),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slide-dir", default=os.environ.get("WSI_SLIDE_DIR", "/path/to/TCGA/slides"))
    parser.add_argument("--trident-dir", default=os.environ.get("TRIDENT_ROOT", ""))
    parser.add_argument("--num-slides", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    samples = load_wsi_vqa_samples(
        os.path.join(ROOT, "configs", "datasets", "wsi_vqa_mini30.json"),
        slide_dir=args.slide_dir,
    )
    slides = []
    seen = set()
    for s in samples:
        if s.slide_id not in seen:
            seen.add(s.slide_id)
            slides.append((s.slide_id, s.slide_path))
        if len(slides) >= args.num_slides:
            break

    engines = [
        ("TRIDENT (OpenSlide + GeoPandas)", lambda p: bench_trident(p, args.workers, args.trident_dir)),
        ("OpenSlide Backend (Pooled + Integral)", lambda p: bench_native(p, "openslide", args.workers)),
        ("PyVips Backend (Integral)", lambda p: bench_native(p, "pyvips", args.workers)),
    ]

    # Warm OS page cache slightly on first slide? Better: run all engines per slide so cache is fair,
    # and run TRIDENT first, then Native, then re-verify reverse order or average over slides.
    totals = {name: [] for name, _ in engines}
    for idx, (sid, spath) in enumerate(slides, 1):
        print(f"\nSlide [{idx}/{len(slides)}] {sid[:32]}")
        for name, fn in engines:
            res = fn(spath)
            totals[name].append(res)
            total_ms = (
                res["open_thumb_ms"]
                + res["seg_ms"]
                + res["coords5_ms"]
                + res["coords20_ms"]
                + res["read5_ms"]
                + res["read20_64_ms"]
            )
            print(
                f"  {name:38s} | open+thumb={res['open_thumb_ms']:6.1f}ms | seg={res['seg_ms']:6.1f}ms | "
                f"5x_grid={res['coords5_ms']:5.1f}ms ({res['n5']:3d}) | "
                f"20x_grid={res['coords20_ms']:7.1f}ms ({res['n20']:5d}) | "
                f"read5x={res['read5_ms']:6.1f}ms | read20x(64)={res['read20_64_ms']:6.1f}ms | "
                f"TOTAL={total_ms:7.1f}ms"
            )

    print("\n" + "=" * 110)
    print(f"AVERAGE OVER {len(slides)} TCGA SLIDES (workers={args.workers})")
    print("=" * 110)
    print(
        f"| {'Engine':36s} | {'Open+Thumb':>10s} | {'TissueSeg':>9s} | {'5x Grid':>8s} | "
        f"{'20x Grid':>9s} | {'Read 5x':>8s} | {'Read 20x(64)':>12s} | {'Total':>9s} |"
    )
    print("|" + "-" * 38 + "|" + "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 10 + "|" + "-" * 14 + "|" + "-" * 11 + "|")
    for name, _ in engines:
        rows = totals[name]
        avg = lambda k: float(np.mean([r[k] for r in rows]))
        tot = avg("open_thumb_ms") + avg("seg_ms") + avg("coords5_ms") + avg("coords20_ms") + avg("read5_ms") + avg("read20_64_ms")
        print(
            f"| {name:36s} | {avg('open_thumb_ms'):8.1f}ms | {avg('seg_ms'):7.1f}ms | {avg('coords5_ms'):6.1f}ms | "
            f"{avg('coords20_ms'):7.1f}ms | {avg('read5_ms'):6.1f}ms | {avg('read20_64_ms'):10.1f}ms | {tot:7.1f}ms |"
        )


if __name__ == "__main__":
    main()
