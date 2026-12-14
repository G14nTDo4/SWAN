"""PathAgent (ECCV / arXiv:2511.17052) implementation in the unified framework.

Core workflow:
  1. Navigator (PLIP/CLIP) retrieves initial top-K tissue patches at coarse magnification (5x).
  2. Perceptor (VLM) generates question-guided morphological descriptions for selected patches.
  3. Executor (LLM/VLM) runs a 3-step reasoning chain:
       - Step A: Preliminary answer & CoT reasoning.
       - Step B: Self-reflection on evidence sufficiency.
       - Step C: If insufficient, propose `missing_info` and whether to `zoom` to higher magnification.
  4. Action branches:
       - Conclude: synthesize accumulated evidence -> final answer.
       - Zoom: split top-2 patches from current round into true higher-mag sub-patches via SlideEnv,
               select most relevant sub-patch via Navigator, inspect with Perceptor -> final answer.
       - Explore: retrieve new unvisited patches matching `missing_info` -> next iteration.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv


@register_agent("pathagent")
class PathAgent(BasePathologyAgent):
    name = "pathagent"
    requires_encoder = True

    def _executor_reflect(
        self,
        evidence_text: str,
        sample: VQASample,
    ) -> Dict[str, Any]:
        choices_str = format_choices_block(sample.choices)

        # Step A: Preliminary reasoning
        sys_a = (
            "You are an expert AI pathology assistant.\n"
            "Based on the patch descriptions, reason step-by-step to propose a preliminary answer.\n"
            'Output ONLY a JSON object: {"answer": "...", "thinking_steps": "..."}'
        )
        usr_a = (
            f"--- Patch Descriptions ---\n{evidence_text}\n--- End ---\n"
            f"Question: {sample.question}{choices_str}\n"
            "Return JSON with 'answer' and 'thinking_steps'."
        )
        raw_a, parsed_a = self.executor.chat_json(system_prompt=sys_a, user_prompt=usr_a, max_tokens=512)
        if not parsed_a:
            parsed_a = {"answer": "Uncertain", "thinking_steps": raw_a}

        # Step B: Sufficiency self-reflection
        sys_b = (
            "You are an expert AI pathology assistant.\n"
            "Judge whether the current patch descriptions are sufficient to confidently support the answer.\n"
            'Output ONLY a JSON object: {"sufficient": "Yes" or "No"}'
        )
        usr_b = (
            f"Descriptions:\n{evidence_text}\n\n"
            f"Question: {sample.question}{choices_str}\n"
            f"Preliminary answer: {parsed_a.get('answer')}\n"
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

        # Step C: Missing information & adaptive zoom recommendation
        sys_c = (
            "You are an expert AI pathology assistant.\n"
            "Since the current evidence is insufficient, specify what visual feature is missing and "
            "whether zooming in to higher magnification would help.\n"
            "Output ONLY a JSON object:\n"
            '{"missing_info": "short pathology phrase", '
            '"zoom_recommendation": "Yes" or "No", '
            '"recommended_zoom_level": 10 or 20, '
            '"zoom_reason": "brief reason"}'
        )
        usr_c = (
            f"Descriptions:\n{evidence_text}\n\n"
            f"Question: {sample.question}{choices_str}\n"
            f"Preliminary answer: {parsed_a.get('answer')}\n"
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
                lines.append(f"- Patch ({r.x}, {r.y}) [{r.magnification:.0f}x]: {desc}")
        return "\n".join(lines)

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        if self.encoder is None or not self.encoder.supports_text:
            raise RuntimeError("PathAgent requires a text-capable vision encoder (e.g., PLIP).")

        base_mag = float(self.config.get("base_mag", 5.0))
        patch_size = int(self.config.get("patch_size", 512))
        max_rounds = int(self.config.get("max_rounds", 3))
        init_ratio = float(self.config.get("initial_sample_ratio", 0.10))
        replenish_ratio = float(self.config.get("replenish_ratio", 0.05))
        max_patches_per_round = int(self.config.get("patches_per_round", 3))
        perceptor_img_size = int(self.config.get("perceptor_image_size", 512))

        grid = env.get_patch_embeddings(self.encoder, mag=base_mag, patch_size=patch_size)
        feats = grid.embeddings
        n_total = len(grid)
        if n_total == 0 or feats is None:
            raise RuntimeError(f"Empty patch grid for slide {env.slide_id}")

        # Initial Navigator retrieval
        q_emb = self.encoder.encode_texts([sample.question])[0]
        sims = feats @ q_emb
        k_init = max(1, min(max_patches_per_round, max(2, int(round(n_total * init_ratio)))))
        init_indices = np.argsort(-sims)[:k_init].tolist()

        visited_set = set(init_indices)
        current_indices = list(init_indices)
        accumulated_rois: List[ROI] = []
        descriptions: Dict[str, str] = {}
        trajectory: List[StepRecord] = []

        current_mag = base_mag
        final_synth = None

        for round_idx in range(1, max_rounds + 1):
            if not current_indices:
                break

            round_rois = [
                grid.to_roi(i, score=float(sims[i]), label=f"r{round_idx}")
                for i in current_indices[:max_patches_per_round]
            ]

            # Perceptor describes each selected patch
            for roi in round_rois:
                if roi.patch_id not in descriptions:
                    img = env.read_patch(roi.x, roi.y, mag=base_mag, patch_size=perceptor_img_size)
                    descriptions[roi.patch_id] = self.perceive_patch(
                        img, roi, sample, image_size=perceptor_img_size
                    )
                accumulated_rois.append(roi)

            round_ev_text = self._format_evidence(descriptions, round_rois, current_mag)
            eval_res = self._executor_reflect(round_ev_text, sample)

            can_now = str(eval_res.get("sufficient", "")).strip().lower() == "yes"
            can_zoom = str(eval_res.get("zoom_recommendation", "")).strip().lower() == "yes"

            if can_now:
                all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
                final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
                trajectory.append(
                    StepRecord(
                        step=round_idx,
                        stage="executor_reflect",
                        action="conclude",
                        rois=round_rois,
                        query=sample.question,
                        observation=round_ev_text[:600],
                        thought=str(eval_res.get("thinking_steps", ""))[:500],
                        extra={"evaluation": eval_res},
                    )
                )
                break

            if can_zoom:
                try:
                    target_mag = float(eval_res.get("zoom_level", 20))
                except (ValueError, TypeError):
                    target_mag = 20.0
                if target_mag <= base_mag:
                    target_mag = min(env.mag, base_mag * 4.0)
                target_mag = min(target_mag, env.mag)

                # Rank current round patches by question similarity and zoom top-2
                cur_feats = np.stack([feats[i] for i in current_indices[:max_patches_per_round]], axis=0)
                cur_sims = cur_feats @ q_emb
                top2_local = np.argsort(-cur_sims)[: min(2, len(round_rois))].tolist()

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
                    sub_sims = sub_embs @ q_emb
                    best_sub_idx = int(np.argmax(sub_sims))
                    best_img, best_roi = sub_candidates[best_sub_idx]
                    best_roi.score = float(sub_sims[best_sub_idx])

                    zoom_desc = self.perceive_patch(
                        best_img, best_roi, sample, image_size=perceptor_img_size
                    )
                    descriptions[best_roi.patch_id] = zoom_desc
                    accumulated_rois.append(best_roi)
                    zoom_rois.append(best_roi)
                    current_mag = target_mag

                all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
                final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
                trajectory.append(
                    StepRecord(
                        step=round_idx,
                        stage="executor_zoom",
                        action="zoom_and_conclude",
                        rois=round_rois + zoom_rois,
                        query=str(eval_res.get("zoom_reason", sample.question)),
                        observation=descriptions.get(zoom_rois[0].patch_id, "")[:500] if zoom_rois else "",
                        thought=str(eval_res.get("thinking_steps", ""))[:500],
                        extra={"evaluation": eval_res, "zoom_mag": target_mag},
                    )
                )
                break

            # Action: Explore additional patches for missing_info
            missing_info = str(eval_res.get("missing_info", sample.question)).strip() or sample.question
            trajectory.append(
                StepRecord(
                    step=round_idx,
                    stage="executor_explore",
                    action="explore",
                    rois=round_rois,
                    query=missing_info,
                    observation=round_ev_text[:500],
                    thought=str(eval_res.get("thinking_steps", ""))[:500],
                    extra={"evaluation": eval_res},
                )
            )

            remaining = [i for i in range(n_total) if i not in visited_set]
            if not remaining:
                break
            m_emb = self.encoder.encode_texts([missing_info])[0]
            rem_sims = feats[remaining] @ m_emb
            k_add = max(1, min(max_patches_per_round, max(2, int(round(n_total * replenish_ratio)))))
            top_rem = np.argsort(-rem_sims)[:k_add].tolist()
            current_indices = [remaining[j] for j in top_rem]
            for idx in current_indices:
                sims[idx] = float(feats[idx] @ m_emb)
                visited_set.add(idx)

        if final_synth is None:
            all_ev_text = self._format_evidence(descriptions, accumulated_rois, current_mag)
            final_synth = self.synthesize_final_answer(all_ev_text, sample, magnification=current_mag)
            trajectory.append(
                StepRecord(
                    step=len(trajectory) + 1,
                    stage="fallback_synthesis",
                    action="conclude",
                    rois=[],
                    query=sample.question,
                    observation="Max rounds reached; synthesizing accumulated evidence.",
                    thought=final_synth.get("explanation", "")[:500],
                )
            )

        return {
            "pred_answer": final_synth["answer"],
            "explanation": final_synth["explanation"],
            "trajectory": trajectory,
            "visited_rois": accumulated_rois,
            "raw_output": final_synth.get("raw", ""),
            "metadata": {
                "base_mag": base_mag,
                "final_mag": current_mag,
                "total_5x_patches": n_total,
            },
        }
