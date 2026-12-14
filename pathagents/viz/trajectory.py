"""Trajectory visualization: overlay visited ROIs and step numbers onto WSI thumbnails."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


_STAGE_COLORS = [
    "#E63946",  # red
    "#1D3557",  # navy
    "#2A9D8F",  # teal
    "#F4A261",  # orange
    "#7B2CBF",  # purple
    "#264653",  # slate
]


def render_trajectory_overlay(
    thumbnail: Image.Image,
    slide_dims: Tuple[int, int],
    result_dict: Dict[str, Any],
    save_path: str,
) -> str:
    """Draw all ROIs visited by an agent on top of the aspect-preserved WSI thumbnail."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    w0, h0 = slide_dims
    tw, th = thumbnail.size
    sx = tw / max(1, w0)
    sy = th / max(1, h0)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=140)
    ax.imshow(thumbnail)
    ax.axis("off")

    trajectory = result_dict.get("trajectory", [])
    box_idx = 0
    for step_rec in trajectory:
        step_num = step_rec.get("step", 0)
        color = _STAGE_COLORS[step_num % len(_STAGE_COLORS)]
        for roi in step_rec.get("rois", []):
            rx = roi["x"] * sx
            ry = roi["y"] * sy
            rw = max(4.0, roi["w"] * sx)
            rh = max(4.0, roi["h"] * sy)
            # Skip full-slide bounding box for cleaner view, just draw subtle border
            is_full = roi["w"] >= 0.95 * w0 and roi["h"] >= 0.95 * h0
            lw = 1.5 if is_full else 2.2
            ls = "--" if is_full else "-"
            rect = patches.Rectangle(
                (rx, ry),
                rw,
                rh,
                linewidth=lw,
                linestyle=ls,
                edgecolor=color,
                facecolor="none",
            )
            ax.add_patch(rect)
            if not is_full:
                box_idx += 1
                tag = f"S{step_num}#{box_idx} ({int(roi.get('magnification', 0))}x)"
                ax.text(
                    rx + 2,
                    max(10, ry - 3),
                    tag,
                    color="white",
                    fontsize=7,
                    fontweight="bold",
                    bbox=dict(facecolor=color, alpha=0.82, pad=1.2, edgecolor="none"),
                )

    status = "CORRECT" if result_dict.get("is_correct") else "WRONG"
    q_short = str(result_dict.get("question", ""))[:85]
    pred_short = str(result_dict.get("pred_answer", ""))[:50]
    gt_short = str(result_dict.get("ground_truth", ""))[:50]
    usage = result_dict.get("usage", {})
    title = (
        f"[{result_dict.get('agent_name')}] {status} | "
        f"Pred: {pred_short} | GT: {gt_short}\n"
        f"Q: {q_short}\n"
        f"Steps={result_dict.get('num_steps', 0)}, ROIs={result_dict.get('num_visited_rois', 0)}, "
        f"Imgs={usage.get('num_images', 0)}, Toks={usage.get('total_tokens', 0)}, "
        f"Time={usage.get('wall_time_sec', 0.0):.1f}s"
    )
    ax.set_title(title, fontsize=9, loc="left", pad=8)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def render_multi_agent_comparison(
    thumbnail: Image.Image,
    slide_dims: Tuple[int, int],
    agent_results: List[Dict[str, Any]],
    save_path: str,
) -> str:
    """Side-by-side ROI trajectory comparison across multiple agents for the same VQA sample."""
    if not agent_results:
        return save_path
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    n = len(agent_results)
    w0, h0 = slide_dims
    tw, th = thumbnail.size
    sx = tw / max(1, w0)
    sy = th / max(1, h0)

    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 6.2), dpi=140)
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, agent_results):
        ax.imshow(thumbnail)
        ax.axis("off")
        box_idx = 0
        for step_rec in res.get("trajectory", []):
            step_num = step_rec.get("step", 0)
            color = _STAGE_COLORS[step_num % len(_STAGE_COLORS)]
            for roi in step_rec.get("rois", []):
                rx = roi["x"] * sx
                ry = roi["y"] * sy
                rw = max(4.0, roi["w"] * sx)
                rh = max(4.0, roi["h"] * sy)
                is_full = roi["w"] >= 0.95 * w0 and roi["h"] >= 0.95 * h0
                rect = patches.Rectangle(
                    (rx, ry),
                    rw,
                    rh,
                    linewidth=1.5 if is_full else 2.0,
                    linestyle="--" if is_full else "-",
                    edgecolor=color,
                    facecolor="none",
                )
                ax.add_patch(rect)
                if not is_full:
                    box_idx += 1
                    ax.text(
                        rx + 2,
                        max(10, ry - 3),
                        f"{box_idx}",
                        color="white",
                        fontsize=7,
                        fontweight="bold",
                        bbox=dict(facecolor=color, alpha=0.8, pad=1.0, edgecolor="none"),
                    )
        status = "OK" if res.get("is_correct") else "X"
        usage = res.get("usage", {})
        ax.set_title(
            f"{res.get('agent_name')} [{status}]\n"
            f"Pred: {str(res.get('pred_answer', ''))[:32]}\n"
            f"ROIs={res.get('num_visited_rois', 0)} | Imgs={usage.get('num_images', 0)} | "
            f"T={usage.get('wall_time_sec', 0.0):.1f}s",
            fontsize=8.5,
        )

    sample_q = str(agent_results[0].get("question", ""))[:110]
    sample_gt = str(agent_results[0].get("ground_truth", ""))[:60]
    fig.suptitle(f"Q: {sample_q}  (GT: {sample_gt})", fontsize=10, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
