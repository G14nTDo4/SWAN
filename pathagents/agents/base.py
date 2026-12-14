"""Base class and shared pathology prompt helpers with Perceptor / Executor separation."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from PIL import Image

from pathagents.core.json_utils import evaluate_prediction
from pathagents.core.types import AgentResult, ROI, StepRecord, UsageStats, VQASample
from pathagents.encoders.registry import BaseVisionEncoder
from pathagents.env.slide_env import SlideEnv
from pathagents.llm.vllm_client import VLMClient


def format_choices_block(choices: List[str]) -> str:
    if not choices:
        return ""
    lines = [f"  {chr(ord('A') + i)}. {c}" for i, c in enumerate(choices)]
    return "\nChoices:\n" + "\n".join(lines)


class BasePathologyAgent(ABC):
    """Unified interface implemented by every training-free pathology agent.

    Supports both:
      - Unified single-VLM mode (`executor_vlm=None`: both visual perception and reasoning use `vlm`), and
      - Decoupled Perceptor / Executor mode (e.g. `Patho-R1-7B` as `perceptor` + `Qwen3-14B` as `executor`).
    """

    name: str = "base"
    requires_encoder: bool = False

    def __init__(
        self,
        vlm: VLMClient,
        encoder: Optional[BaseVisionEncoder] = None,
        config: Optional[Dict[str, Any]] = None,
        executor_vlm: Optional[VLMClient] = None,
    ):
        self.vlm = vlm
        self.perceptor = vlm
        self.executor = executor_vlm if executor_vlm is not None else vlm
        self.encoder = encoder
        self.config: Dict[str, Any] = dict(config or {})

    @abstractmethod
    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        """Algorithm-specific execution returning pred_answer, explanation, trajectory, visited_rois."""

    def run(self, env: SlideEnv, sample: VQASample) -> AgentResult:
        """Standardized runner wrapper with automatic usage metering across both Perceptor & Executor."""
        usage = UsageStats()
        self.perceptor.bind_usage(usage)
        if self.executor is not self.perceptor:
            self.executor.bind_usage(usage)
        t0 = time.perf_counter()
        try:
            out = self._solve(env, sample)
        finally:
            usage.wall_time_sec = time.perf_counter() - t0
            self.perceptor.bind_usage(None)
            if self.executor is not self.perceptor:
                self.executor.bind_usage(None)

        raw_pred = str(out.get("pred_answer", "")).strip()
        explanation = str(out.get("explanation", "")).strip()
        trajectory: List[StepRecord] = list(out.get("trajectory", []))
        visited_rois: List[ROI] = list(out.get("visited_rois", []))
        raw_output = str(out.get("raw_output", ""))
        extra_meta = dict(out.get("metadata", {}))
        extra_meta.setdefault("question_type", sample.question_type)
        extra_meta.setdefault("perceptor_model", self.perceptor.config.model)
        extra_meta.setdefault("executor_model", self.executor.config.model)

        matched_pred, pred_idx, is_correct = evaluate_prediction(
            raw_pred, sample.ground_truth, sample.choices
        )

        return AgentResult(
            sample_id=sample.sample_id,
            slide_id=sample.slide_id,
            agent_name=self.name,
            question=sample.question,
            choices=sample.choices,
            ground_truth=sample.ground_truth,
            pred_answer=matched_pred,
            pred_choice_idx=pred_idx,
            is_correct=is_correct if sample.ground_truth else None,
            explanation=explanation,
            trajectory=trajectory,
            visited_rois=visited_rois,
            usage=usage,
            raw_output=raw_output,
            metadata=extra_meta,
        )

    # ---- Shared VLM perception / LLM synthesis primitives ----

    def perceive_patch(
        self,
        image: Image.Image,
        roi: ROI,
        sample: VQASample,
        *,
        max_tokens: int = 384,
        image_size: int = 512,
    ) -> str:
        """Question-guided morphological description of a single pathology patch (uses Perceptor VLM)."""
        choices_str = format_choices_block(sample.choices)
        system_prompt = (
            "You are an expert histopathology visual perception assistant. "
            "Carefully examine the provided H&E histopathology image patch and describe concrete, "
            "directly observable morphological features relevant to the diagnostic question "
            "(architecture, cell atypia, nuclear pleomorphism, mitoses, necrosis, stromal reaction, "
            "in-situ vs invasive pattern, inflammatory infiltrate). "
            "Be concise (3-5 sentences), objective, and do not fabricate unobservable clinical facts."
        )
        user_prompt = (
            f"Patch Location: ({roi.x}, {roi.y}) | Magnification: {roi.magnification:.0f}x\n"
            f"Question: {sample.question}{choices_str}\n\n"
            "Describe the key histopathological features visible in this patch that inform the question."
        )
        return self.perceptor.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=[image],
            max_tokens=max_tokens,
            max_image_size=image_size,
        )

    def synthesize_final_answer(
        self,
        evidence_text: str,
        sample: VQASample,
        *,
        magnification: Optional[float] = None,
        max_tokens: int = 512,
    ) -> Dict[str, str]:
        """Slide-level diagnostic answer synthesis from accumulated patch evidence (uses Executor LLM)."""
        mag_tag = f"[Slide-level Context | Magnification={magnification:.0f}x]\n" if magnification else ""
        system_prompt = (
            f"{mag_tag}"
            "You are an expert slide-level pathology assistant. "
            "Based on the accumulated multi-region histopathological observations, determine the most "
            "accurate slide-level answer to the question.\n"
            "Rules:\n"
            "1. If choices are provided, 'answer' MUST match one of the provided choices verbatim.\n"
            "2. Keep 'answer' concise and directly responsive to the question.\n"
            "3. Provide a clear, evidence-grounded 'explanation' referencing key patch findings.\n"
            'Respond strictly as JSON: {"answer": "...", "explanation": "..."}'
        )
        choices_str = format_choices_block(sample.choices)
        user_prompt = (
            f"Question: {sample.question}{choices_str}\n\n"
            f"--- Accumulated Pathology Evidence ---\n{evidence_text}\n--- End Evidence ---\n\n"
            "Return ONLY a JSON object with keys 'answer' and 'explanation'."
        )
        raw, parsed = self.executor.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            retries=1,
        )
        if parsed and parsed.get("answer"):
            return {
                "answer": str(parsed["answer"]).strip(),
                "explanation": str(parsed.get("explanation", "")).strip(),
                "raw": raw,
            }
        return {
            "answer": raw.strip().splitlines()[0] if raw.strip() else "Unknown",
            "explanation": raw.strip(),
            "raw": raw,
        }
