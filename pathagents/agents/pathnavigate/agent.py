"""PathNavigate (arXiv:2605.23559) implementation in the unified framework.

Core Scan-Search-Readout workflow:
  1. Surprise-Guided Global Scan (5x) with Online YaadMemory:
       - A lightweight 2-layer MLP with Huber loss computes per-patch gradient-norm surprise
         in spatial row-major scan order, with adaptive threshold calibration and weight decay.
       - Results are cached per slide (Shared Slide Memory) so multiple questions on the same
         WSI reuse the surprise field with zero recomputation.
  2. NMS Abnormal-Region Pool + Query-Conditioned Relevance Reranking:
       - 2D local-maxima NMS with question-type adaptive spatial min_distance builds an
         abnormal-region pool.
       - PLIP question-patch similarity is combined with normalized surprise:
         score = alpha * r_norm + (1 - alpha) * s_norm.
  3. Multi-Scale Readout & Reflection:
       - High-magnification ROIs (20x, or 10x for macro questions) are read directly via SlideEnv,
         perceived by the VLM, sanitized against low-mag hallucination, and adjudicated across
         reflection rounds with global surprise-field context.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import PatchGrid, SlideEnv


class YaadMemory(nn.Module):
    """Online test-time surprise memory from PathNavigate (MLP + Huber gradient norm)."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 2,
        lr: float = 0.05,
        huber_delta: float = 1.0,
        forget_alpha: float = 0.999,
        grad_clip: float = 5.0,
        warmup_steps: int = 50,
        threshold_std_scale: float = 1.0,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = input_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_d, out_d))
            if i < num_layers - 1:
                layers.append(nn.GELU())
        self.memory_mlp = nn.Sequential(*layers)

        self.lr = lr
        self.huber_delta = huber_delta
        self.forget_alpha = forget_alpha
        self.grad_clip = grad_clip
        self.warmup_steps = warmup_steps
        self.threshold_std_scale = threshold_std_scale

        self.surprise_threshold: Optional[float] = None
        self.surprise_history: List[float] = []
        self.step_count: int = 0

    def compute_and_update(self, feature: torch.Tensor) -> float:
        feature = feature.detach()
        self.step_count += 1
        self.memory_mlp.zero_grad()
        pred = self.memory_mlp(feature)
        loss = F.huber_loss(pred, feature, delta=self.huber_delta, reduction="mean")
        loss.backward()

        grad_sq = 0.0
        for p in self.memory_mlp.parameters():
            if p.grad is not None:
                grad_sq += float(p.grad.data.norm(2).item() ** 2)
        surprise = grad_sq ** 0.5
        self.surprise_history.append(surprise)

        if self.surprise_threshold is None and self.step_count >= self.warmup_steps:
            arr = np.array(self.surprise_history[: self.warmup_steps], dtype=np.float64)
            self.surprise_threshold = float(arr.mean() + self.threshold_std_scale * arr.std())

        if self.surprise_threshold is None or surprise > self.surprise_threshold:
            with torch.no_grad():
                for p in self.memory_mlp.parameters():
                    if p.grad is not None:
                        g = p.grad.data
                        gn = g.norm(2)
                        if gn > self.grad_clip:
                            g = g * (self.grad_clip / gn)
                        p.data -= self.lr * g
        else:
            with torch.no_grad():
                for p in self.memory_mlp.parameters():
                    p.data.mul_(self.forget_alpha)

        return surprise

    def get_stats(self) -> Dict[str, Any]:
        if not self.surprise_history:
            return {"count": 0, "high_surprise_ratio": 0.0}
        arr = np.array(self.surprise_history, dtype=np.float64)
        high = int((arr > self.surprise_threshold).sum()) if self.surprise_threshold is not None else 0
        return {
            "count": len(arr),
            "threshold": self.surprise_threshold,
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "max": float(arr.max()),
            "high_surprise_ratio": float(high / max(1, len(arr))),
        }


_MACRO_KW = (
    "multifocal",
    "overall extent",
    "tumor extent",
    "whole-lesion",
    "gross border",
    "margin layout",
    "distribution",
)

_LOWMAG_FORBIDDEN = (
    r"\b\d+\.?\d*\s*(cm|mm)\b",
    r"\bt[1-4]\s*n[0-3]\s*m[0-1x]",
    r"\b(ER|PR|HER2|Ki-?67)\s*(positive|negative|[0-3]\+)",
)


def _sanitize_lowmag_text(text: str, mag: float) -> str:
    if mag > 10.0:
        return text
    out = text
    changed = False
    for pat in _LOWMAG_FORBIDDEN:
        if re.search(pat, out, flags=re.IGNORECASE):
            changed = True
            out = re.sub(pat, "[not assessable at low-mag]", out, flags=re.IGNORECASE)
    if changed:
        out += " [Note: exact staging/measurements/IHC omitted at low magnification.]"
    return out


def _compute_surprise_scan(
    grid: PatchGrid,
    *,
    seed: int = 42,
    lr: float = 0.05,
    warmup: int = 50,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int], Dict[str, Any]]:
    """Run deterministic row-major YaadMemory surprise scan over 5x embeddings."""
    n = len(grid)
    feats = grid.embeddings
    assert feats is not None

    torch.manual_seed(seed)
    dim = int(feats.shape[1])
    yaad = YaadMemory(
        input_dim=dim,
        hidden_dim=dim,
        num_layers=2,
        lr=lr,
        warmup_steps=min(warmup, max(5, n // 2)),
    ).to(device)

    order = sorted(range(n), key=lambda i: (int(grid.coords[i, 1]), int(grid.coords[i, 0])))
    scores = np.zeros(n, dtype=np.float32)

    for idx in order:
        f_t = torch.tensor(feats[idx], dtype=torch.float32, device=device)
        f_t = F.normalize(f_t, p=2, dim=0)
        scores[idx] = float(yaad.compute_and_update(f_t))

    xs = grid.coords[:, 0]
    ys = grid.coords[:, 1]
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    step = max(1, int(grid.level0_patch_size))

    H = max(1, (y_max - y_min) // step + 1)
    W = max(1, (x_max - x_min) // step + 1)
    heatmap = np.zeros((H, W), dtype=np.float32)
    for i in range(n):
        c = min(W - 1, max(0, (int(xs[i]) - x_min) // step))
        r = min(H - 1, max(0, (int(ys[i]) - y_min) // step))
        if scores[i] > heatmap[r, c]:
            heatmap[r, c] = scores[i]

    return scores, heatmap, (x_min, y_min, step), yaad.get_stats()


def _nms_pool_indices(
    grid: PatchGrid,
    scores: np.ndarray,
    heatmap: np.ndarray,
    grid_meta: Tuple[int, int, int],
    *,
    pool_k: int,
    nms_window: int = 3,
    min_distance: float = 0.0,
) -> List[int]:
    """Select spatially diverse high-surprise patch indices via 2D NMS."""
    nonzero = heatmap[heatmap > 0]
    if nonzero.size == 0:
        return np.argsort(-scores)[:pool_k].tolist()

    thresh = float(np.percentile(nonzero, 40))
    local_max = maximum_filter(heatmap, size=nms_window)
    is_peak = (heatmap == local_max) & (heatmap >= thresh)
    peak_rs, peak_cs = np.where(is_peak)

    x_min, y_min, step = grid_meta
    # Map each grid cell back to best patch index
    cell_to_idx: Dict[Tuple[int, int], int] = {}
    for i in range(len(grid)):
        c = min(heatmap.shape[1] - 1, max(0, (int(grid.coords[i, 0]) - x_min) // step))
        r = min(heatmap.shape[0] - 1, max(0, (int(grid.coords[i, 1]) - y_min) // step))
        prev = cell_to_idx.get((r, c))
        if prev is None or scores[i] > scores[prev]:
            cell_to_idx[(r, c)] = i

    peak_indices = []
    for r, c in zip(peak_rs.tolist(), peak_cs.tolist()):
        if (r, c) in cell_to_idx:
            peak_indices.append(cell_to_idx[(r, c)])
    peak_indices.sort(key=lambda i: float(scores[i]), reverse=True)

    selected: List[int] = []
    for idx in peak_indices:
        if len(selected) >= pool_k:
            break
        px, py = float(grid.coords[idx, 0]), float(grid.coords[idx, 1])
        if min_distance > 0 and selected:
            if any(
                ((px - float(grid.coords[s, 0])) ** 2 + (py - float(grid.coords[s, 1])) ** 2) ** 0.5
                < min_distance
                for s in selected
            ):
                continue
        selected.append(idx)

    # Top up from remaining highest-surprise patches if NMS returned fewer than pool_k
    if len(selected) < min(pool_k, len(grid)):
        sel_set = set(selected)
        for idx in np.argsort(-scores).tolist():
            if idx not in sel_set:
                selected.append(idx)
                sel_set.add(idx)
                if len(selected) >= min(pool_k, len(grid)):
                    break

    return selected


@register_agent("pathnavigate")
class PathNavigateAgent(BasePathologyAgent):
    name = "pathnavigate"
    requires_encoder = True

    # Shared Slide Memory across questions on the same slide_id
    _shared_surprise_cache: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[int, int, int], Dict[str, Any]]] = {}
    _surprise_lock = threading.Lock()

    def _adjudicate_round(
        self,
        global_summary: str,
        evidence_lines: List[str],
        sample: VQASample,
        is_final_round: bool,
    ) -> Dict[str, Any]:
        choices_str = format_choices_block(sample.choices)
        ev_block = "\n".join(evidence_lines)
        if is_final_round:
            sys_p = (
                "You are an expert pathology adjudicator.\n"
                "Synthesize the global slide memory summary and all high-magnification ROI findings "
                "to select the single best answer.\n"
                "If choices are provided, 'answer' MUST match one of the choices verbatim.\n"
                'Output ONLY JSON: {"answer": "...", "sufficient": "Yes", "explanation": "..."}'
            )
        else:
            sys_p = (
                "You are an expert pathology adjudicator.\n"
                "Review the global slide summary and high-magnification ROI evidence collected so far.\n"
                "Decide whether evidence is sufficient to answer confidently, or if more abnormal ROIs "
                "from the surprise pool should be inspected.\n"
                "If choices are provided, 'answer' MUST match one of the choices verbatim.\n"
                'Output ONLY JSON: {"answer": "...", "sufficient": "Yes" or "No", "explanation": "..."}'
            )

        usr_p = (
            f"{global_summary}\n"
            f"Question: {sample.question}{choices_str}\n\n"
            f"--- ROI Evidence ---\n{ev_block}\n--- End Evidence ---\n\n"
            "Return ONLY JSON."
        )
        raw, parsed = self.executor.chat_json(system_prompt=sys_p, user_prompt=usr_p, max_tokens=512, retries=1)
        if not parsed:
            return {
                "answer": raw.strip().splitlines()[0] if raw.strip() else "Unknown",
                "sufficient": "Yes" if is_final_round else "No",
                "explanation": raw.strip(),
                "raw": raw,
            }
        return {
            "answer": str(parsed.get("answer", "")).strip(),
            "sufficient": str(parsed.get("sufficient", "Yes" if is_final_round else "No")).strip(),
            "explanation": str(parsed.get("explanation", "")).strip(),
            "raw": raw,
        }

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        if self.encoder is None or not self.encoder.supports_text:
            raise RuntimeError("PathNavigate requires a text-capable vision encoder (e.g., PLIP).")

        base_mag = float(self.config.get("base_mag", 5.0))
        patch_size = int(self.config.get("patch_size", 512))
        primary_mag = float(self.config.get("vlm_magnification", 20.0))
        query_alpha = float(self.config.get("query_alpha", 0.5))
        surprise_candidates = int(self.config.get("surprise_candidates", 12))
        max_rounds = int(self.config.get("max_reflection_rounds", 2))
        patches_per_round = int(self.config.get("patches_per_round", 3))
        perceptor_img_size = int(self.config.get("perceptor_image_size", 512))
        yaad_lr = float(self.config.get("yaad_lr", 0.05))
        yaad_warmup = int(self.config.get("yaad_warmup", 50))
        seed = int(self.config.get("seed", 42))

        grid = env.get_patch_embeddings(self.encoder, mag=base_mag, patch_size=patch_size)
        feats = grid.embeddings
        n_total = len(grid)
        if n_total == 0 or feats is None:
            raise RuntimeError(f"Empty patch grid for slide {env.slide_id}")

        # Step 1: Surprise-Guided Scan (Shared Slide Memory cache)
        cache_key = f"{env.slide_id}_{self.encoder.name}_{int(base_mag)}_{patch_size}"
        with PathNavigateAgent._surprise_lock:
            if cache_key in PathNavigateAgent._shared_surprise_cache:
                scores, heatmap, grid_meta, yaad_stats = PathNavigateAgent._shared_surprise_cache[cache_key]
                cache_hit = True
            else:
                scores, heatmap, grid_meta, yaad_stats = _compute_surprise_scan(
                    grid, seed=seed, lr=yaad_lr, warmup=yaad_warmup, device="cpu"
                )
                PathNavigateAgent._shared_surprise_cache[cache_key] = (scores, heatmap, grid_meta, yaad_stats)
                cache_hit = False

        # Step 2: NMS Abnormal-Region Pool + Query-Conditioned Reranking
        if sample.question_type == "morphology":
            min_dist = float(grid.level0_patch_size)
        elif sample.question_type == "clinical":
            min_dist = float(grid.level0_patch_size) * 2.5
        else:
            min_dist = float(grid.level0_patch_size) * 1.5

        pool_k = max(surprise_candidates, patches_per_round * max_rounds)
        pool_indices = _nms_pool_indices(
            grid, scores, heatmap, grid_meta, pool_k=pool_k, nms_window=3, min_distance=min_dist
        )

        # Query-conditioned PLIP relevance fused with normalized surprise score
        q_emb = self.encoder.encode_texts([sample.question])[0]
        rel_scores = feats[pool_indices] @ q_emb
        s_vals = scores[pool_indices]

        s_norm = (s_vals - s_vals.min()) / max(1e-6, float(s_vals.max() - s_vals.min()))
        r_norm = (rel_scores - rel_scores.min()) / max(1e-6, float(rel_scores.max() - rel_scores.min()))
        combined = query_alpha * r_norm + (1.0 - query_alpha) * s_norm

        ranked_order = np.argsort(-combined).tolist()
        ranked_pool = [(pool_indices[j], float(combined[j]), float(s_vals[j]), float(rel_scores[j])) for j in ranked_order]

        high_ratio = float(yaad_stats.get("high_surprise_ratio", 0.0))
        hetero = "highly heterogeneous" if high_ratio > 0.3 else ("moderately heterogeneous" if high_ratio > 0.1 else "mostly homogeneous")
        global_summary = (
            f"[Slide Surprise Memory] Scanned {n_total} regions at {base_mag:.0f}x; "
            f"tissue is {hetero} ({high_ratio * 100:.0f}% high-surprise); "
            f"selected {len(ranked_pool)} abnormal candidates for query-guided inspection."
        )

        # Determine readout magnification (macro questions start at 10x, micro at 20x)
        ql = sample.question.lower()
        target_mag = 10.0 if any(k in ql for k in _MACRO_KW) else min(primary_mag, env.mag)

        trajectory: List[StepRecord] = []
        visited_rois: List[ROI] = []
        evidence_lines: List[str] = []
        adjudication = None
        cursor = 0

        for round_idx in range(1, max_rounds + 1):
            batch = ranked_pool[cursor : cursor + patches_per_round]
            cursor += len(batch)
            if not batch:
                break

            round_rois: List[ROI] = []
            for p_idx, comb_s, surp_s, rel_s in batch:
                base_roi = grid.to_roi(p_idx, score=comb_s, label=f"nav_r{round_idx}")
                img, hi_roi = env.read_centered_roi(
                    base_roi,
                    target_mag=target_mag,
                    out_size=perceptor_img_size,
                    score=comb_s,
                    label=f"surp={surp_s:.2f},rel={rel_s:.2f}",
                )
                desc = self.perceive_patch(img, hi_roi, sample, image_size=perceptor_img_size)
                desc = _sanitize_lowmag_text(desc, target_mag)

                evidence_lines.append(
                    f"- [Surprise={surp_s:.3f}, Rel={rel_s:.3f}, Coord=({hi_roi.x},{hi_roi.y}), {target_mag:.0f}x] {desc}"
                )
                round_rois.append(hi_roi)
                visited_rois.append(hi_roi)

            is_final = (round_idx == max_rounds) or (cursor >= len(ranked_pool))
            adjudication = self._adjudicate_round(global_summary, evidence_lines, sample, is_final_round=is_final)
            suff = adjudication.get("sufficient", "").strip().lower() == "yes"

            trajectory.append(
                StepRecord(
                    step=round_idx,
                    stage="surprise_readout",
                    action="conclude" if (suff or is_final) else "reflect_more",
                    rois=round_rois,
                    query=sample.question,
                    observation="\n".join(evidence_lines[-len(round_rois) :])[:600],
                    thought=adjudication.get("explanation", "")[:500],
                    extra={
                        "surprise_cache_hit": cache_hit,
                        "high_surprise_ratio": high_ratio,
                        "readout_mag": target_mag,
                    },
                )
            )
            if suff or is_final:
                break

        if adjudication is None:
            adjudication = {"answer": "Unknown", "explanation": "No abnormal regions retrieved.", "raw": ""}

        return {
            "pred_answer": adjudication["answer"],
            "explanation": adjudication["explanation"],
            "trajectory": trajectory,
            "visited_rois": visited_rois,
            "raw_output": adjudication.get("raw", ""),
            "metadata": {
                "surprise_cache_hit": cache_hit,
                "yaad_stats": yaad_stats,
                "readout_mag": target_mag,
                "total_5x_patches": n_total,
            },
        }
