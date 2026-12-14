"""Baseline Agent: Direct single-turn VLM inference on a 1024x1024 WSI thumbnail."""

from __future__ import annotations

from typing import Any, Dict

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.types import StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv


@register_agent("baseline")
class ThumbnailBaselineAgent(BasePathologyAgent):
    """Zero-shot single-pass VLM baseline using a 1024x1024 whole-slide thumbnail."""

    name = "baseline"

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        thumb_size = int(self.config.get("thumbnail_size", 1024))
        resize_mode = str(self.config.get("resize_mode", "letterbox"))
        max_tokens = int(self.config.get("max_tokens", 512))

        thumb = env.get_thumbnail(size=thumb_size, resize_mode=resize_mode)
        full_roi = env.full_slide_roi

        system_prompt = (
            "You are an expert surgical pathologist analyzing a whole-slide histopathology image (WSI) thumbnail. "
            "Answer the multiple-choice question based on the visual appearance of the tissue.\n"
            "Rules:\n"
            "1. If choices are provided, 'answer' MUST match one of the given choices verbatim.\n"
            "2. Provide a concise pathological rationale in 'explanation'.\n"
            'Respond strictly as JSON: {"answer": "...", "explanation": "..."}'
        )
        choices_str = format_choices_block(sample.choices)
        user_prompt = (
            f"Question: {sample.question}{choices_str}\n\n"
            f"The attached image is a {thumb_size}x{thumb_size} overview thumbnail of the WSI. "
            "Return ONLY a JSON object with keys 'answer' and 'explanation'."
        )

        raw, parsed = self.vlm.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=[thumb],
            max_tokens=max_tokens,
            max_image_size=thumb_size,
            retries=1,
        )

        if parsed and parsed.get("answer"):
            pred = str(parsed["answer"]).strip()
            explanation = str(parsed.get("explanation", "")).strip()
        else:
            pred = raw.strip().splitlines()[0] if raw.strip() else "Unknown"
            explanation = raw.strip()

        step = StepRecord(
            step=1,
            stage="thumbnail_inference",
            action="conclude",
            rois=[full_roi],
            query=sample.question,
            observation=f"Direct VLM inference on {thumb_size}x{thumb_size} thumbnail ({resize_mode}).",
            thought=explanation,
        )

        return {
            "pred_answer": pred,
            "explanation": explanation,
            "trajectory": [step],
            "visited_rois": [full_roi],
            "raw_output": raw,
            "metadata": {"thumbnail_size": thumb_size, "resize_mode": resize_mode},
        }
