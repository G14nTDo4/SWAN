"""BEACON (arXiv:2608.05757) implementation in the unified framework.

Beyond Relevance: Bayesian Evidence Acquisition for Agentic Whole-Slide Image Reasoning.
Core 4-stage Bayesian loop:
  Stage 1 (Coarse Candidate Retrieval):
      Retrieve top-M unvisited patches matching the current retrieval query via PLIP.
  Stage 2 (Belief Construction):
      Compute normalized per-patch hypothesis support matrix R(p, y) over candidate choices
      and aggregate posterior/prior belief distribution pi(y).
  Stage 3 (Bayesian EIG Acquisition):
      Score each candidate patch by Expected Information Gain:
        EIG(p) = H(pi) - [b_p * H(P(.|p=+)) + (1 - b_p) * H(P(.|p=-))]
      Select top-B maximally informative (non-redundant) patches.
  Stage 4 (Perceptor + Evidence Controller):
      Describe selected top-B patches with VLM Perceptor; Evidence Controller decides
      `sufficient` (conclude) | `zoom` (inspect top high-mag sub-patch -> conclude) |
      `continue` (emit `missing_info` as next retrieval query).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv


def _entropy_rows(P: np.ndarray) -> np.ndarray:
    eps = 1e-12
    safe_p = np.clip(P, eps, 1.0)
    return -np.sum(P * np.log(safe_p), axis=-1)


def compute_eig(R_mat: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Exact Expected Information Gain from BEACON (arXiv:2608.05757)."""
    eps = 1e-12
    b = R_mat @ pi
    h_prior = float(_entropy_rows(pi[None, :])[0])

    pos = R_mat * pi[None, :]
    pos_sum = pos.sum(axis=1, keepdims=True)
    pos_norm = np.where(pos_sum > eps, pos / np.maximum(pos_sum, eps), pi[None, :])
    h_pos = _entropy_rows(pos_norm)

    neg = (1.0 - R_mat) * pi[None, :]
    neg_sum = neg.sum(axis=1, keepdims=True)
    neg_norm = np.where(neg_sum > eps, neg / np.maximum(neg_sum, eps), pi[None, :])
    h_neg = _entropy_rows(neg_norm)

    eig = h_prior - (b * h_pos + (1.0 - b) * h_neg)
    return np.maximum(eig, 0.0)


def normalize_R_matrix(raw_scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Row-normalize support matrix R of shape (M, K) into valid probabilities."""
    M, K = raw_scores.shape
    vals = np.maximum(raw_scores.astype(np.float64), 0.0)
    row_sums = vals.sum(axis=1, keepdims=True)
    uniform = np.full((M, K), 1.0 / max(1, K), dtype=np.float64)
    normed = np.where(row_sums > eps, vals / np.maximum(row_sums, eps), uniform)
    return np.clip(normed, eps, 1.0 - eps)


def aggregate_prior_from_R(R_mat: np.ndarray) -> np.ndarray:
    """Aggregate candidate support rows into a normalized belief vector pi(y)."""
    if R_mat.size == 0:
        return np.array([], dtype=np.float64)
    means = R_mat.mean(axis=0)
    total = float(means.sum())
    if total <= 1e-12:
        return np.full(R_mat.shape[1], 1.0 / R_mat.shape[1], dtype=np.float64)
    return means / total


def select_top_b_by_eig(
    candidate_indices: List[int],
    R_mat: np.ndarray,
    pi: np.ndarray,
    batch_size: int,
) -> List[tuple[int, float]]:
    """Return top-B (patch_index, eig_score) pairs maximizing Expected Information Gain."""
    if not candidate_indices or batch_size <= 0 or pi.size == 0:
        return []
    eig = compute_eig(R_mat, pi)
    b = min(int(batch_size), len(candidate_indices))
    order = np.argsort(-eig)[:b]
    return [(candidate_indices[int(i)], float(eig[int(i)])) for i in order]


@register_agent("beacon")
class BeaconAgent(BasePathologyAgent):
    name = "beacon"
    requires_encoder = True

    def _evidence_control(
        self,
        evidence_text: str,
        belief_dict: Dict[str, float],
        sample: VQASample,
    ) -> Dict[str, Any]:
        choices_str = format_choices_block(sample.choices)
        belief_str = ", ".join(f"{k}: {v:.2f}" for k, v in belief_dict.items())

        # Step A: Reason with current evidence & belief state
        sys_a = (
            "You are an expert AI pathology evidence controller.\n"
            "Based on the acquired patch descriptions and current Bayesian belief over hypotheses, "
            "reason step-by-step to predict the answer.\n"
            'Output ONLY JSON: {"answer": "...", "thinking_steps": "..."}'
        )
        usr_a = (
            f"Current Hypothesis Belief: [{belief_str}]\n"
            f"--- Acquired Patch Evidence ---\n{evidence_text}\n--- End ---\n"
            f"Question: {sample.question}{choices_str}\n"
            "Return JSON with 'answer' and 'thinking_steps'."
        )
        raw_a, parsed_a = self.executor.chat_json(system_prompt=sys_a, user_prompt=usr_a, max_tokens=512)
        if not parsed_a:
            parsed_a = {"answer": "Uncertain", "thinking_steps": raw_a}

        # Step B: Sufficiency check
        sys_b = (
            "You are an expert AI pathology evidence controller.\n"
            "Judge whether the acquired visual evidence is sufficient to confidently resolve diagnostic "
            "uncertainty and support the predicted answer.\n"
            'Output ONLY JSON: {"sufficient": "Yes" or "No"}'
        )
        usr_b = (
            f"Evidence:\n{evidence_text}\n\n"
            f"Question: {sample.question}{choices_str}\n"
            f"Predicted answer: {parsed_a.get('answer')}\n"
            f"Reasoning: {parsed_a.get('thinking_steps')}\n\n"
            'Return ONLY JSON: {"sufficient": "Yes" or "No"}.'
        )
        _, parsed_b = self.executor.chat_json(system_prompt=sys_b, user_prompt=usr_b, max_tokens=128)
        suff = str((parsed_b or {}).get("sufficient", "No")).strip().lower()
        if suff == "yes":
            return {
                "answer": parsed_a.get("answer", ""),
                "thinking_steps": parsed_a.get("thinking_steps", ""),
                "sufficient": "Yes",
                "zoom_recommendation": "No",
            }

        # Step C: Missing evidence / Zoom decision
        sys_c = (
            "You are an expert AI pathology evidence controller.\n"
            "Current evidence is insufficient to discriminate between competing hypotheses.\n"
            "Specify what discriminative visual clue is missing and whether zooming in helps.\n"
            "Output ONLY JSON:\n"
            '{"missing_info": "short discriminative visual feature phrase", '
            '"zoom_recommendation": "Yes" or "No", '
            '"recommended_zoom_level": 10 or 20, '
            '"zoom_reason": "brief reason"}'
        )
        usr_c = (
            f"Evidence:\n{evidence_text}\n\n"
            f"Question: {sample.question}{choices_str}\n"
            f"Hypothesis Belief: [{belief_str}]\n"
            "Return JSON only."
        )
        _, parsed_c = self.executor.chat_json(system_prompt=sys_c, user_prompt=usr_c, max_tokens=256)
        parsed_c = parsed_c or {}
        return {
            "answer": parsed_a.get("answer", ""),
            "thinking_steps": parsed_a.get("thinking_steps", ""),
            "sufficient": "No",
            "missing_info": str(parsed_c.get("missing_info", sample.question)).strip() or sample.question,
            "zoom_recommendation": str(parsed_c.get("zoom_recommendation", "No")).strip(),
            "zoom_level": parsed_c.get("recommended_zoom_level", 20),
            "zoom_reason": str(parsed_c.get("zoom_reason", "")).strip(),
        }

    @staticmethod
    def _format_evidence(descriptions: Dict[str, str], rois: List[ROI], mag: float) -> str:
        lines = [f"[Magnification: {mag:.0f}x]"]
        for r in rois:
            desc = descriptions.get(r.patch_id, "")
            if desc:
                eig_tag = f", EIG={r.score:.4f}" if r.score is not None else ""
                lines.append(f"- Patch ({r.x}, {r.y}) [{r.magnification:.0f}x{eig_tag}]: {desc}")
        return "\n".join(lines)

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        if self.encoder is None or not self.encoder.supports_text:
            raise RuntimeError("BEACON requires a text-capable vision encoder (e.g., PLIP).")

        base_mag = float(self.config.get("base_mag", 5.0))
        patch_size = int(self.config.get("patch_size", 512))
        top_m = int(self.config.get("plip_top_k", 24))
        batch_b = int(self.config.get("patches_per_round", 3))
        max_rounds = int(self.config.get("max_rounds", 3))
        belief_temp = float(self.config.get("belief_temperature", 0.07))
        perceptor_img_size = int(self.config.get("perceptor_image_size", 512))

        grid = env.get_patch_embeddings(self.encoder, mag=base_mag, patch_size=patch_size)
        feats = grid.embeddings
        n_total = len(grid)
        if n_total == 0 or feats is None:
            raise RuntimeError(f"Empty patch grid for slide {env.slide_id}")

        choices = sample.choices if sample.choices else ["present", "absent"]
        # Pre-encode hypothesis texts once per question for fast zero-precompute belief matrix R(p, y)
        hyp_prompts = [
            f"Histopathology tissue showing {c}. Context: {sample.question}" for c in choices
        ]
        hyp_embs = self.encoder.encode_texts(hyp_prompts)  # (K, D)
        q_emb = self.encoder.encode_texts([sample.question])[0]

        remaining_indices = list(range(n_total))
        accumulated_rois: List[ROI] = []
        descriptions: Dict[str, str] = {}
        trajectory: List[StepRecord] = []

        retrieval_query = sample.question
        current_mag = base_mag
        final_synth = None
        last_belief_dict: Dict[str, float] = {c: 1.0 / len(choices) for c in choices}

        for round_idx in range(1, max_rounds + 1):
            if not remaining_indices:
                break

            # Stage 1: Coarse Candidate Retrieval (top-M)
            rq_emb = self.encoder.encode_texts([retrieval_query])[0]
            rem_feats = feats[remaining_indices]
            sims = rem_feats @ rq_emb
            m_eff = min(top_m, len(remaining_indices))
            top_local = np.argsort(-sims)[:m_eff].tolist()
            cand_indices = [remaining_indices[j] for j in top_local]
            cand_feats = feats[cand_indices]  # (M, D)

            # Stage 2: Belief Construction -> R(p, y) & pi(y)
            logits = (cand_feats @ hyp_embs.T) / max(1e-4, belief_temp)
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            R_mat = normalize_R_matrix(probs)
            pi = aggregate_prior_from_R(R_mat)
            last_belief_dict = {c: round(float(pi[j]), 4) for j, c in enumerate(choices)}

            # Stage 3: Bayesian EIG Acquisition (top-B)
            picked = select_top_b_by_eig(cand_indices, R_mat, pi, batch_size=batch_b)
            if not picked:
                break

            picked_set = {idx for idx, _ in picked}
            remaining_indices = [idx for idx in remaining_indices if idx not in picked_set]

            round_rois: List[ROI] = []
            for p_idx, eig_val in picked:
                roi = grid.to_roi(p_idx, score=eig_val, label=f"eig_r{round_idx}")
                img = env.read_patch(roi.x, roi.y, mag=base_mag, patch_size=perceptor_img_size)
                descriptions[roi.patch_id] = self.perceive_patch(
                    img, roi, sample, image_size=perceptor_img_size
                )
                round_rois.append(roi)
                accumulated_rois.append(roi)

            # Stage 4: Evidence Control
            round_ev_text = self._format_evidence(descriptions, round_rois, current_mag)
            ctrl_res = self._evidence_control(round_ev_text, last_belief_dict, sample)

            can_now = str(ctrl_res.get("sufficient", "")).strip().lower() == "yes"
            can_zoom = str(ctrl_res.get("zoom_recommendation", "")).strip().lower() == "yes"

            if can_now:
                all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
                final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
                trajectory.append(
                    StepRecord(
                        step=round_idx,
                        stage="beacon_control",
                        action="conclude",
                        rois=round_rois,
                        query=retrieval_query,
                        observation=round_ev_text[:600],
                        thought=str(ctrl_res.get("thinking_steps", ""))[:500],
                        extra={"belief": last_belief_dict, "evaluation": ctrl_res},
                    )
                )
                break

            if can_zoom:
                try:
                    target_mag = float(ctrl_res.get("zoom_level", 20))
                except (ValueError, TypeError):
                    target_mag = 20.0
                if target_mag <= base_mag:
                    target_mag = min(env.mag, base_mag * 4.0)
                target_mag = min(target_mag, env.mag)

                picked_idxs = [idx for idx, _ in picked]
                p_sims = feats[picked_idxs] @ q_emb
                top2_local = np.argsort(-p_sims)[: min(2, len(round_rois))].tolist()

                sub_candidates = []
                for li in top2_local:
                    sub_candidates.extend(
                        env.read_sub_patches(
                            round_rois[li],
                            target_mag=target_mag,
                            out_size=perceptor_img_size,
                            max_sub_patches=8,
                        )
                    )

                zoom_rois: List[ROI] = []
                if sub_candidates:
                    sub_imgs = [im for im, _ in sub_candidates]
                    sub_embs = self.encoder.encode_images(sub_imgs, batch_size=16)
                    # Pick zoomed sub-patch by EIG against current belief pi!
                    sub_logits = (sub_embs @ hyp_embs.T) / max(1e-4, belief_temp)
                    sub_logits = sub_logits - sub_logits.max(axis=1, keepdims=True)
                    sub_R = normalize_R_matrix(np.exp(sub_logits))
                    sub_eig = compute_eig(sub_R, pi)
                    best_sub_idx = int(np.argmax(sub_eig))
                    best_img, best_roi = sub_candidates[best_sub_idx]
                    best_roi.score = float(sub_eig[best_sub_idx])

                    descriptions[best_roi.patch_id] = self.perceive_patch(
                        best_img, best_roi, sample, image_size=perceptor_img_size
                    )
                    accumulated_rois.append(best_roi)
                    zoom_rois.append(best_roi)
                    current_mag = target_mag

                all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
                final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
                trajectory.append(
                    StepRecord(
                        step=round_idx,
                        stage="beacon_zoom",
                        action="zoom_and_conclude",
                        rois=round_rois + zoom_rois,
                        query=str(ctrl_res.get("zoom_reason", retrieval_query)),
                        observation=descriptions.get(zoom_rois[0].patch_id, "")[:500] if zoom_rois else "",
                        thought=str(ctrl_res.get("thinking_steps", ""))[:500],
                        extra={"belief": last_belief_dict, "zoom_mag": target_mag},
                    )
                )
                break

            next_query = str(ctrl_res.get("missing_info", sample.question)).strip() or sample.question
            trajectory.append(
                StepRecord(
                    step=round_idx,
                    stage="beacon_acquire",
                    action="continue_acquisition",
                    rois=round_rois,
                    query=retrieval_query,
                    observation=round_ev_text[:500],
                    thought=str(ctrl_res.get("thinking_steps", ""))[:500],
                    extra={"belief": last_belief_dict, "next_query": next_query},
                )
            )
            retrieval_query = next_query

        if final_synth is None:
            all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
            final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
            trajectory.append(
                StepRecord(
                    step=len(trajectory) + 1,
                    stage="fallback_synthesis",
                    action="conclude",
                    rois=[],
                    query=retrieval_query,
                    observation="Max rounds reached; synthesizing acquired EIG evidence.",
                    thought=final_synth.get("explanation", "")[:500],
                    extra={"belief": last_belief_dict},
                )
            )

        return {
            "pred_answer": final_synth["answer"],
            "explanation": final_synth["explanation"],
            "trajectory": trajectory,
            "visited_rois": accumulated_rois,
            "raw_output": final_synth.get("raw", ""),
            "metadata": {
                "final_belief": last_belief_dict,
                "base_mag": base_mag,
                "final_mag": current_mag,
                "total_5x_patches": n_total,
            },
        }
