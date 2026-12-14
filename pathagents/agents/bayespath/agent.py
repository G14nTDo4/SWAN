"""BayesPath (arXiv:2611.33935) implementation in the unified framework.

Reliability-Aware Bayesian Reasoning for Whole-Slide Pathology Agents (Scan -> Look -> Weigh -> Decide):
  1. Scan:
      Survey slide via 5x patch embeddings (CONCH/PLIP) + thumbnail to form an initial
      calibrated prior belief b_0(y) over candidate diagnoses and estimate the global answer
      bias profile q_bar(y).
  2. Look:
      Actively select the next maximally discriminative, non-redundant high-magnification ROI
      targeting the top-2 competing hypotheses (y_1, y_2) under current belief b_{t-1}(y).
      Perceptor VLM examines the 20x patch and outputs calibrated per-hypothesis likelihoods
      q_t(y) and observation reliability r_t.
  3. Weigh (Reliability-Aware Bayesian Belief Update):
      - Answer-bias correction: debias observation likelihood by global answer prior q_bar(y).
      - Correlation discounting: discount effective weight w_t = r_t * (1 - gamma * rho_t) where
        rho_t is max cosine similarity to already-visited patches, preventing correlated/redundant
        observations from stacking as false independent evidence.
      - Label-free confusion modeling: smooth likelihood via semantic confusion matrix C_{y,y'}
        derived from hypothesis text embedding similarity.
      - Explicit Bayes update: b_t(y) proportional to b_{t-1}(y) * L_t(y)^{w_t}.
  4. Decide:
      Stop early when max_y b_t(y) >= conf_threshold (or budget T reached), returning the MAP
      hypothesis along with calibrated uncertainty (entropy & deferral flag) and full belief trail.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.json_utils import match_choice
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv


def _shannon_entropy(p: np.ndarray) -> float:
    safe = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(safe * np.log(safe)))


def build_confusion_matrix(hyp_embs: np.ndarray, confusion_alpha: float = 0.15, temp: float = 0.2) -> np.ndarray:
    """Construct a label-free diagnostic confusion matrix C (K x K) from hypothesis embeddings."""
    K = hyp_embs.shape[0]
    if K <= 1:
        return np.ones((K, K), dtype=np.float64)
    sim = (hyp_embs @ hyp_embs.T).astype(np.float64)
    np.fill_diagonal(sim, -1e9)
    logits = sim / max(1e-4, temp)
    logits = logits - logits.max(axis=1, keepdims=True)
    off_diag = np.exp(logits)
    off_diag = off_diag / np.maximum(off_diag.sum(axis=1, keepdims=True), 1e-12)
    C = (1.0 - confusion_alpha) * np.eye(K, dtype=np.float64) + confusion_alpha * off_diag
    return C


def reliability_aware_bayes_update(
    prior: np.ndarray,
    obs_probs: np.ndarray,
    answer_bias: np.ndarray,
    confusion_mat: np.ndarray,
    *,
    reliability: float = 0.8,
    max_corr: float = 0.0,
    corr_discount_gamma: float = 0.7,
    bias_beta: float = 0.5,
    min_weight: float = 0.15,
) -> Tuple[np.ndarray, float]:
    """Perform one reliability-aware, debiased, correlation-discounted Bayesian belief update."""
    eps = 1e-8
    K = prior.shape[0]
    q = np.clip(obs_probs.astype(np.float64), eps, 1.0)
    q = q / q.sum()

    # 1. Correct model answer bias: q_debias(y) ~ q(y) / q_bar(y)^beta
    bias = np.clip(answer_bias.astype(np.float64), eps, 1.0)
    bias = bias / bias.sum()
    q_debias = q / np.power(bias, bias_beta)
    q_debias = q_debias / np.maximum(q_debias.sum(), eps)

    # 2. Label-free confusion smoothing: L(y) = sum_{y'} C[y, y'] * q_debias(y')
    likelihood = confusion_mat @ q_debias
    likelihood = np.clip(likelihood, eps, 1.0)
    likelihood = likelihood / np.maximum(likelihood.sum(), eps)

    # 3. Correlation & reliability discounting: w_t = r_t * (1 - gamma * rho_t)
    rho = max(0.0, min(1.0, float(max_corr)))
    r = max(0.05, min(1.0, float(reliability)))
    eff_weight = max(min_weight, r * (1.0 - corr_discount_gamma * rho))

    # 4. Tempered Bayesian posterior update
    log_post = np.log(np.clip(prior.astype(np.float64), eps, 1.0)) + eff_weight * np.log(likelihood)
    log_post = log_post - np.max(log_post)
    post = np.exp(log_post)
    post = post / np.maximum(post.sum(), eps)
    if not np.all(np.isfinite(post)):
        post = np.full(K, 1.0 / max(1, K), dtype=np.float64)
    return post, float(eff_weight)


@register_agent("bayespath")
class BayesPathAgent(BasePathologyAgent):
    """Reliability-Aware Bayesian Reasoning Agent (Scan-Look-Weigh-Decide, arXiv:2611.33935)."""

    name = "bayespath"
    requires_encoder = True

    def _perceive_and_score_patch(
        self,
        image: Any,
        roi: ROI,
        sample: VQASample,
        competing_pair: Tuple[str, str],
        *,
        image_size: int = 512,
    ) -> Tuple[str, np.ndarray, float]:
        """Look step: Perceptor describes patch; Executor maps observation to calibrated likelihoods."""
        choices = sample.choices
        K = len(choices)
        choices_str = format_choices_block(choices)

        # Visual perception via Perceptor VLM (focused on discriminating top-2 competing hypotheses)
        sys_v = (
            "You are a surgical pathologist inspecting a high-magnification histopathology ROI to discriminate "
            f"between competing hypotheses: '{competing_pair[0]}' vs '{competing_pair[1]}'.\n"
            "Describe concrete observable morphological evidence (3-4 sentences) and rate how informative / clear "
            "this tissue field is (reliability 0.0-1.0; low if artifact/blank/non-diagnostic)."
        )
        usr_v = (
            f"ROI ({roi.x}, {roi.y}) @ {roi.magnification:.0f}x\n"
            f"Question: {sample.question}{choices_str}\n"
            "Describe the visible pathology findings and whether they favor any option."
        )
        obs_text = self.perceptor.chat(
            system_prompt=sys_v,
            user_prompt=usr_v,
            images=[image],
            max_tokens=320,
            max_image_size=image_size,
        )

        # Structured likelihood & reliability extraction via Executor LLM
        opt_labels = [chr(ord("A") + i) for i in range(K)]
        sys_w = (
            "You are a Bayesian clinical evidence weigher.\n"
            "Given a single ROI pathology observation, estimate the relative likelihood probability (summing to 1.0) "
            "for each option letter and the observation reliability (0.0-1.0, where <0.3 means non-diagnostic/unclear).\n"
            f"Option letters: {opt_labels}\n"
            'Output ONLY JSON: {"probs": {"A": 0.6, "B": 0.2, ...}, "reliability": 0.8, "best_option": "A"}'
        )
        usr_w = (
            f"Question: {sample.question}{choices_str}\n\n"
            f"ROI Observation ({roi.magnification:.0f}x):\n{obs_text}\n\n"
            "Return JSON only."
        )
        _, parsed = self.executor.chat_json(system_prompt=sys_w, user_prompt=usr_w, max_tokens=256, retries=1)

        probs = np.full(K, 1.0 / max(1, K), dtype=np.float64)
        reliability = 0.65

        if parsed:
            try:
                reliability = float(parsed.get("reliability", 0.65))
            except (TypeError, ValueError):
                reliability = 0.65
            raw_probs = parsed.get("probs")
            if isinstance(raw_probs, dict) and raw_probs:
                extracted = np.zeros(K, dtype=np.float64)
                for i, (lbl, choice) in enumerate(zip(opt_labels, choices)):
                    val = raw_probs.get(lbl, raw_probs.get(lbl.lower(), raw_probs.get(choice, 0.0)))
                    try:
                        extracted[i] = max(0.0, float(val))
                    except (TypeError, ValueError):
                        extracted[i] = 0.0
                if extracted.sum() > 1e-6:
                    probs = extracted / extracted.sum()
            elif parsed.get("best_option"):
                _, b_idx = match_choice(str(parsed["best_option"]), choices)
                if b_idx is not None:
                    probs = np.full(K, 0.15 / max(1, K - 1), dtype=np.float64)
                    probs[b_idx] = 0.85

        # Prevent overconfident 0/1 extremes in single-patch observations
        probs = 0.90 * probs + 0.10 * (1.0 / max(1, K))
        probs = probs / probs.sum()
        reliability = max(0.1, min(1.0, reliability))
        return obs_text, probs, reliability

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        if self.encoder is None or not self.encoder.supports_text:
            raise RuntimeError("BayesPath requires a text-capable vision encoder (e.g., CONCH or PLIP).")

        base_mag = float(self.config.get("base_mag", 5.0))
        patch_size = int(self.config.get("patch_size", 512))
        look_mag = float(self.config.get("look_mag", 20.0))
        max_steps = int(self.config.get("max_steps", 4))
        conf_threshold = float(self.config.get("conf_threshold", 0.82))
        defer_entropy_ratio = float(self.config.get("defer_entropy_ratio", 0.85))
        corr_gamma = float(self.config.get("corr_discount_gamma", 0.7))
        bias_beta = float(self.config.get("bias_beta", 0.5))
        confusion_alpha = float(self.config.get("confusion_alpha", 0.15))
        prior_temp = float(self.config.get("prior_temperature", 0.08))
        perceptor_img_size = int(self.config.get("perceptor_image_size", 512))

        grid = env.get_patch_embeddings(self.encoder, mag=base_mag, patch_size=patch_size)
        feats = grid.embeddings
        n_total = len(grid)
        if n_total == 0 or feats is None:
            raise RuntimeError(f"Empty patch grid for slide {env.slide_id}")

        choices = sample.choices if sample.choices else ["present", "absent"]
        K = len(choices)

        # ---- Stage 1: SCAN (global hypothesis matrix, prior belief b_0, answer bias q_bar, confusion C) ----
        hyp_prompts = [f"Histopathology image showing {c} ({sample.question})" for c in choices]
        hyp_embs = self.encoder.encode_texts(hyp_prompts)  # (K, D)
        confusion_mat = build_confusion_matrix(hyp_embs, confusion_alpha=confusion_alpha)

        # Patch-to-hypothesis probability matrix across whole slide
        logits = (feats @ hyp_embs.T).astype(np.float64) / max(1e-4, prior_temp)
        logits = logits - logits.max(axis=1, keepdims=True)
        patch_probs = np.exp(logits)
        patch_probs = patch_probs / np.maximum(patch_probs.sum(axis=1, keepdims=True), 1e-12)

        # Estimate global answer bias profile q_bar(y) across all tissue patches
        answer_bias = patch_probs.mean(axis=0)
        answer_bias = answer_bias / np.maximum(answer_bias.sum(), 1e-12)

        # Smooth global prior b_0(y): blend top-quantile slide signal with uniform prior
        top_q = max(1, min(10, n_total))
        top_signal = np.sort(patch_probs, axis=0)[-top_q:].mean(axis=0)
        top_signal = top_signal / np.maximum(top_signal.sum(), 1e-12)
        belief = 0.5 * top_signal + 0.5 * np.full(K, 1.0 / K, dtype=np.float64)
        belief = belief / belief.sum()

        # Optional lightweight thumbnail scan update (low weight so high-mag ROIs dominate)
        thumb = env.get_thumbnail(size=1024, resize_mode="letterbox")
        top2_init = np.argsort(-belief)[: min(2, K)]
        pair_init = (choices[int(top2_init[0])], choices[int(top2_init[-1])])
        thumb_obs, thumb_probs, thumb_rel = self._perceive_and_score_patch(
            thumb, env.full_slide_roi, sample, pair_init, image_size=1024
        )
        belief, w_thumb = reliability_aware_bayes_update(
            belief,
            thumb_probs,
            answer_bias,
            confusion_mat,
            reliability=thumb_rel * 0.6,
            max_corr=0.0,
            corr_discount_gamma=corr_gamma,
            bias_beta=bias_beta,
        )

        visited_indices: List[int] = []
        visited_rois: List[ROI] = [env.full_slide_roi]
        evidence_trail: List[str] = [
            f"[Scan Thumbnail | rel={thumb_rel:.2f}, w={w_thumb:.2f}] {thumb_obs}"
        ]
        belief_history: List[Dict[str, float]] = [
            {c: round(float(belief[i]), 4) for i, c in enumerate(choices)}
        ]
        trajectory: List[StepRecord] = [
            StepRecord(
                step=1,
                stage="scan",
                action="prior_scan",
                rois=[env.full_slide_roi],
                query=sample.question,
                observation=thumb_obs[:450],
                thought=f"Initial belief={belief_history[-1]}, H={_shannon_entropy(belief):.3f}",
                extra={"belief": belief_history[-1], "entropy": round(_shannon_entropy(belief), 4)},
            )
        ]

        target_hi_mag = min(look_mag, env.mag)

        # ---- Stage 2 & 3 & 4: Iterative LOOK -> WEIGH -> DECIDE ----
        for step in range(2, max_steps + 1):
            if float(np.max(belief)) >= conf_threshold and len(visited_indices) >= 1:
                break

            remaining = [i for i in range(n_total) if i not in visited_indices]
            if not remaining:
                break

            # Active discriminative selection targeting top-2 competing hypotheses (y1, y2)
            top2 = np.argsort(-belief)[: min(2, K)]
            y1, y2 = int(top2[0]), int(top2[-1])
            discrim = np.abs(patch_probs[remaining, y1] - patch_probs[remaining, y2])
            relevance = 0.5 * (patch_probs[remaining, y1] + patch_probs[remaining, y2])

            # Novelty penalty against already-visited patch embeddings
            if visited_indices:
                vis_feats = feats[visited_indices]  # (V, D)
                corrs = np.max(np.clip(feats[remaining] @ vis_feats.T, 0.0, 1.0), axis=1)
            else:
                corrs = np.zeros(len(remaining), dtype=np.float32)

            acq_score = (0.65 * discrim + 0.35 * relevance) * (1.0 - 0.5 * corrs)
            best_local = int(np.argmax(acq_score))
            p_idx = remaining[best_local]
            max_corr = float(corrs[best_local])
            visited_indices.append(p_idx)

            base_roi = grid.to_roi(p_idx, score=float(acq_score[best_local]), label=f"bp_s{step}")
            hi_img, hi_roi = env.read_centered_roi(
                base_roi,
                target_mag=target_hi_mag,
                out_size=perceptor_img_size,
                score=float(acq_score[best_local]),
                label=f"s{step}_corr={max_corr:.2f}",
            )
            visited_rois.append(hi_roi)

            # Look
            obs_text, obs_probs, obs_rel = self._perceive_and_score_patch(
                hi_img, hi_roi, sample, (choices[y1], choices[y2]), image_size=perceptor_img_size
            )

            # Weigh (Reliability-Aware Bayesian Update)
            belief, eff_w = reliability_aware_bayes_update(
                belief,
                obs_probs,
                answer_bias,
                confusion_mat,
                reliability=obs_rel,
                max_corr=max_corr,
                corr_discount_gamma=corr_gamma,
                bias_beta=bias_beta,
            )

            b_dict = {c: round(float(belief[i]), 4) for i, c in enumerate(choices)}
            belief_history.append(b_dict)
            ent = _shannon_entropy(belief)
            evidence_trail.append(
                f"[Step {step} @ ({hi_roi.x},{hi_roi.y}) {target_hi_mag:.0f}x | "
                f"rel={obs_rel:.2f}, corr={max_corr:.2f}, w={eff_w:.2f}] {obs_text}"
            )

            stop_now = float(np.max(belief)) >= conf_threshold
            trajectory.append(
                StepRecord(
                    step=step,
                    stage="look_and_weigh",
                    action="decide_early" if stop_now else "update_belief",
                    rois=[hi_roi],
                    query=f"discriminate '{choices[y1]}' vs '{choices[y2]}'",
                    observation=obs_text[:450],
                    thought=f"w={eff_w:.2f} (rel={obs_rel:.2f}, corr={max_corr:.2f}) -> belief={b_dict}, H={ent:.3f}",
                    extra={
                        "belief": b_dict,
                        "reliability": round(obs_rel, 3),
                        "max_corr": round(max_corr, 3),
                        "eff_weight": round(eff_w, 3),
                        "entropy": round(ent, 4),
                    },
                )
            )
            if stop_now:
                break

        # ---- Stage 4: DECIDE (Calibrated MAP Decision + Uncertainty/Deferral Metadata) ----
        best_idx = int(np.argmax(belief))
        pred_answer = choices[best_idx]
        max_entropy = float(np.log(max(2, K)))
        final_entropy = _shannon_entropy(belief)
        norm_entropy = final_entropy / max(1e-6, max_entropy)
        defer_flag = norm_entropy >= defer_entropy_ratio

        explanation = (
            f"BayesPath MAP='{pred_answer}' (p={belief[best_idx]:.3f}, H_norm={norm_entropy:.2f}, "
            f"defer={defer_flag}). Final belief={belief_history[-1]}. "
            f"Evidence trail: {' | '.join(t[:140] for t in evidence_trail[-2:])}"
        )

        return {
            "pred_answer": pred_answer,
            "explanation": explanation,
            "trajectory": trajectory,
            "visited_rois": visited_rois,
            "raw_output": str(belief_history[-1]),
            "metadata": {
                "final_belief": belief_history[-1],
                "belief_history": belief_history,
                "final_entropy": round(final_entropy, 4),
                "normalized_entropy": round(norm_entropy, 4),
                "defer_to_pathologist": defer_flag,
                "answer_bias": {c: round(float(answer_bias[i]), 4) for i, c in enumerate(choices)},
            },
        }
