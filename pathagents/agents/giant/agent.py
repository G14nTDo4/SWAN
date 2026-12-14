"""GIANT (Gigapixel Image Agent for Navigating Tissue) in the unified framework.

Pure vision-driven iterative navigation without requiring precomputed patch embeddings:
  1. Generate a WSI thumbnail overlaid with 4x4 evenly spaced red AXIS GUIDES labeled
     with absolute Level-0 pixel coordinates.
  2. Multi-turn navigation loop (Steps 1 .. T):
       - VLM inspects the current view (thumbnail -> iteratively zoomed crops) and emits a
         structured JSON action:
           * `crop`:   {"action": "crop", "x": int, "y": int, "width": int, "height": int, "reasoning": "..."}
           * `conch`:  {"action": "conch", "hypotheses": [...], "reasoning": "..."}  (optional ablation when encoder available)
           * `answer`: {"action": "answer", "answer": "...", "reasoning": "..."}
       - Invalid coordinates trigger explicit geometry error feedback (or safe clamp fallback).
       - Crops are extracted at true native pyramid resolution via `SlideEnv.reader`.
  3. Final-step enforcement guarantees a valid MCQ/free-form answer within budget T.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv
from pathagents.wsi.reader import _resize_rgb


def _format_coord(val: int) -> str:
    if val >= 1000:
        return f"{val // 1000}k" if val % 1000 == 0 else f"{val / 1000:.1f}k"
    return str(val)


def draw_axis_guides(
    thumbnail: Image.Image,
    slide_dims: Tuple[int, int],
    *,
    num_guides: int = 4,
) -> Image.Image:
    """Overlay semi-transparent red Level-0 coordinate axis guides on the thumbnail (GIANT Sec 4.1)."""
    base = thumbnail.convert("RGBA")
    tw, th = base.size
    sw, sh = slide_dims

    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    scale_x = sw / max(1, tw)
    scale_y = sh / max(1, th)
    step_x = tw / (num_guides + 1)
    step_y = th / (num_guides + 1)

    line_color = (220, 30, 30, 175)
    bg_color = (180, 20, 20, 210)
    txt_color = (255, 255, 255, 255)

    for i in range(1, num_guides + 1):
        # Vertical guide
        gx = int(round(step_x * i))
        l0_x = int(round(gx * scale_x))
        draw.line([(gx, 0), (gx, th)], fill=line_color, width=2)
        lbl_x = _format_coord(l0_x)
        bx0 = max(0, gx - 22)
        draw.rectangle([(bx0, 2), (min(tw, bx0 + 46), 18)], fill=bg_color)
        draw.text((bx0 + 3, 4), lbl_x, fill=txt_color, font=font)

        # Horizontal guide
        gy = int(round(step_y * i))
        l0_y = int(round(gy * scale_y))
        draw.line([(0, gy), (tw, gy)], fill=line_color, width=2)
        lbl_y = _format_coord(l0_y)
        by0 = max(0, gy - 8)
        draw.rectangle([(2, by0), (50, min(th, by0 + 16))], fill=bg_color)
        draw.text((5, by0 + 2), lbl_y, fill=txt_color, font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _crop_level0_region(
    env: SlideEnv,
    x: int,
    y: int,
    w: int,
    h: int,
    out_size: int = 512,
) -> Tuple[Image.Image, float]:
    """Read an arbitrary Level-0 bounding box at optimal pyramid resolution and resize to fit out_size."""
    target_ds = max(1.0, max(w, h) / max(1, out_size))
    lvl, custom_ds = env.reader.get_best_level_and_downsample(target_ds)
    lvl_ds = env.reader.level_downsamples[lvl]
    read_w = max(1, int(round(w / lvl_ds)))
    read_h = max(1, int(round(h / lvl_ds)))

    arr = env.reader.read_region((int(x), int(y)), lvl, (read_w, read_h), read_as="numpy")
    # Preserve aspect ratio within out_size x out_size
    if max(read_w, read_h) > out_size:
        scale = out_size / float(max(read_w, read_h))
        dst_w = max(1, int(round(read_w * scale)))
        dst_h = max(1, int(round(read_h * scale)))
        arr = _resize_rgb(arr, (dst_w, dst_h))

    approx_mag = max(1.0, min(env.mag, env.mag / target_ds))
    return Image.fromarray(arr), approx_mag


@register_agent("giant")
class GIANTAgent(BasePathologyAgent):
    """Pure visual iterative zoom-in agent (Gigapixel Image Agent for Navigating Tissue)."""

    name = "giant"
    requires_encoder = False

    def _validate_and_clamp_bbox(
        self,
        raw_x: Any,
        raw_y: Any,
        raw_w: Any,
        raw_h: Any,
        sw: int,
        sh: int,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[str]]:
        try:
            x = int(round(float(raw_x)))
            y = int(round(float(raw_y)))
            w = int(round(float(raw_w)))
            h = int(round(float(raw_h)))
        except (TypeError, ValueError):
            return None, "x, y, width, height must be numeric Level-0 pixel values."

        if w <= 0 or h <= 0:
            return None, f"width ({w}) and height ({h}) must be strictly positive."

        # Gracefully detect if model emitted normalized [0, 1] or [0, 1000] coords
        if 0 <= x <= 1 and 0 <= y <= 1 and w <= 1 and h <= 1:
            return None, "Coordinates look normalized [0,1]. Provide ABSOLUTE Level-0 pixels from the red axis guides."

        # Clamp slight overshoots while rejecting completely out-of-bounds requests
        if x >= sw or y >= sh or x + w <= 0 or y + h <= 0:
            return None, f"Region ({x},{y},{w},{h}) is outside slide bounds ({sw}x{sh})."

        x = max(0, min(x, sw - 256))
        y = max(0, min(y, sh - 256))
        w = max(256, min(w, sw - x))
        h = max(256, min(h, sh - y))
        return (x, y, w, h), None

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        max_steps = int(self.config.get("max_steps", 4))
        thumb_size = int(self.config.get("thumbnail_size", 1024))
        crop_size = int(self.config.get("crop_size", 512))
        num_guides = int(self.config.get("num_guides", 4))
        min_crops = int(self.config.get("min_crops_before_answer", 1))
        enable_conch = bool(self.config.get("enable_conch", False)) and (
            self.encoder is not None and self.encoder.supports_text
        )

        sw, sh = env.width, env.height
        raw_thumb = env.get_thumbnail_aspect(max_dim=thumb_size)
        guided_thumb = draw_axis_guides(raw_thumb, (sw, sh), num_guides=num_guides)

        choices_str = format_choices_block(sample.choices)
        conch_doc = (
            '3. {"action": "conch", "hypotheses": ["diag1", "diag2"], "reasoning": "..."} - '
            "Score candidate text hypotheses against the current visual field using CONCH.\n"
            if enable_conch
            else ""
        )
        system_prompt = (
            "You are GIANT (Gigapixel Image Agent for Navigating Tissue), an expert computational pathologist.\n"
            f"Slide Level-0 dimensions: width={sw}, height={sh} pixels (native {env.mag:.0f}x).\n"
            "The initial thumbnail has red AXIS GUIDES labeled with ABSOLUTE Level-0 pixel coordinates.\n\n"
            "AVAILABLE JSON ACTIONS (output ONLY one valid JSON object per turn):\n"
            '1. {"action": "crop", "x": <int>, "y": <int>, "width": <int>, "height": <int>, "reasoning": "<string>"}\n'
            "   Zoom into a specific Level-0 region (e.g., width=4096..16384 for 5x-20x architectural/cellular view).\n"
            '2. {"action": "answer", "answer": "<string>", "reasoning": "<string>"}\n'
            "   Provide your final slide-level answer. If choices are given, 'answer' MUST match one choice verbatim.\n"
            f"{conch_doc}\n"
            "CONSTRAINTS:\n"
            "- Thumbnail is low-resolution; zoom into suspicious tissue regions to inspect cellular morphology.\n"
            "- Stay strictly within Level-0 bounds: 0 <= x < width, 0 <= y < height.\n"
            "- On your FINAL step, you MUST emit action='answer'."
        )

        init_prompt = (
            f"Question: {sample.question}{choices_str}\n\n"
            f"Navigation Budget: Step 1 of {max_steps}. You have at most {max_steps - 1} crops remaining.\n"
            "Examine the guided thumbnail, identify the most informative tissue ROI, and output your JSON action."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": self.perceptor.build_multimodal_user_content(
                    init_prompt, images=[guided_thumb], max_image_size=thumb_size
                ),
            },
        ]

        trajectory: List[StepRecord] = []
        visited_rois: List[ROI] = [env.full_slide_roi]
        current_view_img: Image.Image = raw_thumb
        crops_done = 0
        final_answer: Optional[str] = None
        final_reason: str = ""
        last_raw: str = ""

        for step in range(1, max_steps + 1):
            is_final = step == max_steps
            new_imgs = 1 if step == 1 else (1 if isinstance(messages[-1].get("content"), list) else 0)
            raw, parsed = self.perceptor.chat_messages_json(
                messages,
                max_tokens=512,
                retries=1,
                new_images_count=new_imgs,
            )
            last_raw = raw
            parsed = parsed or {}
            action = str(parsed.get("action", "")).strip().lower()
            reasoning = str(parsed.get("reasoning", "")).strip()

            # Fallback inference if model returned {"answer": ...} without "action"
            if not action:
                if "x" in parsed and "y" in parsed and not is_final:
                    action = "crop"
                elif "answer" in parsed:
                    action = "answer"

            # Enforce at least min_crops zoom-ins when not on final step
            if action == "answer" and crops_done < min_crops and not is_final:
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"You must inspect at least {min_crops} high-resolution tissue crop(s) before answering. "
                            f"Step {step}/{max_steps}: please output action='crop' with Level-0 (x, y, width, height)."
                        ),
                    }
                )
                continue

            if action == "answer" or is_final:
                ans = str(parsed.get("answer", "")).strip()
                if not ans:
                    # Force explicit answer extraction via Executor LLM if final turn didn't return 'answer'
                    summary_txt = "\n".join(
                        f"Step {s.step} ({s.action}): {s.thought}" for s in trajectory
                    ) + f"\nFinal VLM output: {raw}"
                    synth = self.synthesize_final_answer(summary_txt, sample)
                    ans = synth["answer"]
                    reasoning = synth["explanation"]
                final_answer = ans
                final_reason = reasoning or raw
                trajectory.append(
                    StepRecord(
                        step=step,
                        stage="giant_conclude",
                        action="answer",
                        rois=[],
                        query=sample.question,
                        observation=f"Concluded after {crops_done} visual zoom crop(s).",
                        thought=final_reason[:500],
                    )
                )
                break

            if action == "conch" and enable_conch and self.encoder is not None:
                hyps = parsed.get("hypotheses") or sample.choices
                if isinstance(hyps, str):
                    hyps = [hyps]
                hyps = [str(h) for h in hyps][:8]
                img_emb = self.encoder.encode_images([current_view_img])[0]
                txt_embs = self.encoder.encode_texts(hyps)
                scores = (txt_embs @ img_emb).tolist()
                score_str = ", ".join(f"{h}: {sc:.3f}" for h, sc in zip(hyps, scores))

                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"CONCH similarity scores on current view: [{score_str}].\n"
                            f"Navigation Budget: Step {step + 1} of {max_steps}. "
                            + ("This is your FINAL step; output action='answer'." if step + 1 == max_steps else "Choose next action ('crop' or 'answer').")
                        ),
                    }
                )
                trajectory.append(
                    StepRecord(
                        step=step,
                        stage="giant_conch",
                        action="conch",
                        rois=[],
                        query=", ".join(hyps),
                        observation=score_str,
                        thought=reasoning[:500],
                    )
                )
                continue

            if action == "crop":
                bbox, err = self._validate_and_clamp_bbox(
                    parsed.get("x"), parsed.get("y"), parsed.get("width"), parsed.get("height"), sw, sh
                )
                if bbox is None:
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Invalid crop coordinates: {err}\n"
                                f"Slide bounds: width={sw}, height={sh}. "
                                + (
                                    "This is your FINAL step; output action='answer' now."
                                    if step + 1 == max_steps
                                    else "Please provide valid Level-0 integers for x, y, width, height."
                                )
                            ),
                        }
                    )
                    trajectory.append(
                        StepRecord(
                            step=step,
                            stage="giant_error",
                            action="invalid_crop",
                            rois=[],
                            query=sample.question,
                            observation=str(err),
                            thought=reasoning[:500],
                        )
                    )
                    continue

                cx, cy, cw, ch = bbox
                crop_img, approx_mag = _crop_level0_region(env, cx, cy, cw, ch, out_size=crop_size)
                current_view_img = crop_img
                crops_done += 1

                roi = ROI(
                    x=cx,
                    y=cy,
                    w=cw,
                    h=ch,
                    magnification=approx_mag,
                    patch_id=f"giant_{step}_{cx}_{cy}",
                    label=f"crop_{crops_done}",
                )
                visited_rois.append(roi)
                trajectory.append(
                    StepRecord(
                        step=step,
                        stage="giant_crop",
                        action="crop",
                        rois=[roi],
                        query=sample.question,
                        observation=f"Cropped Level-0 box ({cx}, {cy}, {cw}, {ch}) at ~{approx_mag:.1f}x.",
                        thought=reasoning[:500],
                    )
                )

                next_step = step + 1
                rem_crops = max(0, max_steps - next_step)
                if next_step == max_steps:
                    follow_text = (
                        f"Cropped region: x={cx}, y={cy}, width={cw}, height={ch} (~{approx_mag:.1f}x).\n"
                        f"Navigation Budget: Step {next_step} of {max_steps}. This is your FINAL step.\n"
                        f"Question: {sample.question}{choices_str}\n"
                        "You MUST now output action='answer' with your final decision and reasoning."
                    )
                else:
                    follow_text = (
                        f"Cropped region: x={cx}, y={cy}, width={cw}, height={ch} (~{approx_mag:.1f}x).\n"
                        f"Navigation Budget: Step {next_step} of {max_steps}. {rem_crops} crop(s) remaining.\n"
                        f"Question: {sample.question}{choices_str}\n"
                        "Analyze the high-resolution cellular features in this crop, then output action='crop' "
                        "to zoom further/elsewhere or action='answer' if confident."
                    )

                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": self.perceptor.build_multimodal_user_content(
                            follow_text, images=[crop_img], max_image_size=crop_size
                        ),
                    }
                )
            else:
                # Unrecognized output: prompt for valid action
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            'Unrecognized action. Respond ONLY with JSON using action="crop" or action="answer". '
                            + ("This is your FINAL step, so you MUST use action='answer'." if step + 1 == max_steps else "")
                        ),
                    }
                )

        if final_answer is None:
            summary_txt = "\n".join(
                f"Step {s.step} ({s.action}): {s.observation} | {s.thought}" for s in trajectory
            )
            synth = self.synthesize_final_answer(summary_txt, sample)
            final_answer = synth["answer"]
            final_reason = synth["explanation"]

        return {
            "pred_answer": final_answer,
            "explanation": final_reason,
            "trajectory": trajectory,
            "visited_rois": visited_rois,
            "raw_output": last_raw,
            "metadata": {
                "crops_done": crops_done,
                "enable_conch": enable_conch,
                "max_steps": max_steps,
            },
        }
