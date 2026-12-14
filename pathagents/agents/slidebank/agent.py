"""SlideBank (arXiv:2609.00342, WACV) implementation in the unified framework.

A Persistent Hierarchical Evidence Bank for Consistent Whole-Slide Reasoning:
  Stage 1 (Question-Independent Persistent Bank Construction — cached per slide_id):
      M_s = (G_s, A_s, P_s, S_s, Omega)
      - Global Record G_s: slide morphometrics (tissue area, Feret diameter / principal axis in mm,
        coarse tissue composition across tumor/necrosis/stroma/adipose/other) + global summary.
      - Category-Aware Anchor & Multi-Scale Patch Sampling (A_s, P_s): selects diagnostically
        diverse anchor tiles at 5x and extracts complementary 10x architectural + 20x cellular views.
      - Visual-Textual Observations + QC: Perceptor VLM produces morphological descriptions with
        confidence & quality flags; low-confidence / artifact patches are filtered out.
      - Pathology Signal Grounding (S_s): Executor LLM normalizes anchor observations into a
        standardized pathology signal vocabulary (status in {present, absent, unknown}, confidence,
        supporting patches & level-0 coordinates).
  Stage 2 (Online Question-to-Concept Routing & Cross-Level Consensus):
      - Deterministic router psi(q, O) maps question + options to top-n clinical concepts and
        associated pathology signals K_q.
      - Retrieves highest-support anchors & multi-scale patches from persistent bank M_s.
      - Independent branch predictions across Global (G), Anchor (A), and Patch (P) levels.
      - Level-weighted consensus: F(o|q) = lam_G * v_G + lam_A * v_A + lam_P * v_P (0.2, 0.4, 0.4).
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pathagents.agents.base import BasePathologyAgent, format_choices_block
from pathagents.agents.registry import register_agent
from pathagents.core.json_utils import match_choice
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv

# Clinical concept -> pathology signals ontology (Omega)
CONCEPT_ONTOLOGY: Dict[str, List[str]] = {
    "tumor_diagnosis_subtype": [
        "invasive_growth",
        "in_situ_component",
        "glandular_tubule_architecture",
        "lobular_single_file_pattern",
        "solid_nested_growth",
        "mucinous_or_medullary_features",
    ],
    "histological_grading": [
        "nuclear_pleomorphism",
        "mitotic_activity",
        "glandular_tubule_architecture",
        "high_nuclear_grade",
    ],
    "necrosis_and_stroma": [
        "tumor_necrosis",
        "stromal_desmoplasia",
        "lymphocytic_infiltrate",
        "fibrous_or_adipose_tissue",
    ],
    "extent_size_stage": [
        "tumor_extent_macro",
        "invasive_growth",
        "margin_involvement",
        "lymphovascular_invasion",
    ],
    "biomarker_and_clinical": [
        "high_nuclear_grade",
        "mitotic_activity",
        "lymphocytic_infiltrate",
        "glandular_tubule_architecture",
        "tumor_necrosis",
    ],
}

ALL_SIGNALS: List[str] = sorted({sig for sigs in CONCEPT_ONTOLOGY.values() for sig in sigs})

_CONCEPT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "tumor_diagnosis_subtype": (
        "diagnosis",
        "type",
        "subtype",
        "carcinoma",
        "ductal",
        "lobular",
        "in situ",
        "in-situ",
        "dcis",
        "histologic",
        "histological",
        "benign",
        "malignant",
    ),
    "histological_grading": (
        "grade",
        "nottingham",
        "nhg",
        "nuclear",
        "differentiation",
        "pleomorphism",
        "mitotic",
        "mitosis",
        "tubule",
        "score",
    ),
    "necrosis_and_stroma": (
        "necrosis",
        "stroma",
        "fibrous",
        "adipose",
        "fat",
        "inflammation",
        "lymphocyte",
        "infiltrate",
        "calcification",
    ),
    "extent_size_stage": (
        "size",
        "cm",
        "mm",
        "stage",
        "t1",
        "t2",
        "t3",
        "t4",
        "margin",
        "extent",
        "lymph node",
        "metastasis",
        "invasion",
        "multifocal",
    ),
    "biomarker_and_clinical": (
        "er",
        "pr",
        "estrogen",
        "progesterone",
        "her2",
        "receptor",
        "ki-67",
        "hormone",
        "triple negative",
        "luminal",
        "prognosis",
        "treatment",
        "surgery",
    ),
}

_COARSE_TISSUE_PROMPTS = [
    ("tumor", "Histopathology patch of invasive malignant carcinoma tumor cells with dense atypical nuclei"),
    ("necrosis", "Histopathology patch showing tumor necrosis, cellular debris, and apoptotic breakdown"),
    ("stroma", "Histopathology patch of fibrous connective tissue stroma and collagen"),
    ("adipose", "Histopathology patch of benign adipose fat tissue with clear adipocytes"),
    ("other", "Histopathology patch of normal benign ducts, lymphocytes, or mixed background tissue"),
]


def route_question_to_concepts(
    question: str,
    choices: List[str],
    top_n: int = 3,
) -> Tuple[List[str], List[str]]:
    """Deterministic lexical router psi(q, O) returning top-n concepts and union of target signals."""
    blob = (question + " " + " ".join(choices)).lower()
    scored: List[Tuple[int, str]] = []
    for concept, kws in _CONCEPT_KEYWORDS.items():
        hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b" if len(kw) <= 3 else re.escape(kw), blob))
        scored.append((hits, concept))
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected = [c for h, c in scored if h > 0][:top_n]
    if len(selected) < min(top_n, len(CONCEPT_ONTOLOGY)):
        for _, c in scored:
            if c not in selected:
                selected.append(c)
            if len(selected) >= min(top_n, len(CONCEPT_ONTOLOGY)):
                break

    signals: List[str] = []
    for c in selected:
        for sig in CONCEPT_ONTOLOGY.get(c, []):
            if sig not in signals:
                signals.append(sig)
    return selected, signals


def _compute_morphometrics(env: SlideEnv) -> Dict[str, Any]:
    """Estimate slide-level tissue coverage, principal axis, and Feret diameter in mm from tissue mask."""
    tmask = env.get_tissue_mask()
    mask_u8 = (tmask.mask > 0).astype(np.uint8)
    tissue_pct = round(float(mask_u8.mean()) * 100.0, 2)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_feret_mm = 0.0
    principal_axis_mm = 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        w_m, h_m = rect[1]
        mm_per_mask_px = 0.5 * (tmask.scale_x + tmask.scale_y) * env.mpp / 1000.0
        principal_axis_mm = round(max(w_m, h_m) * mm_per_mask_px, 2)
        max_feret_mm = round(((w_m ** 2 + h_m ** 2) ** 0.5) * mm_per_mask_px, 2)

    return {
        "slide_width_px": env.width,
        "slide_height_px": env.height,
        "native_mag": env.mag,
        "mpp": env.mpp,
        "tissue_coverage_pct": tissue_pct,
        "principal_axis_mm": principal_axis_mm,
        "max_feret_mm": max_feret_mm,
    }


@register_agent("slidebank")
class SlideBankAgent(BasePathologyAgent):
    """Persistent Hierarchical Evidence Bank agent (SlideBank, WACV / arXiv:2609.00342)."""

    name = "slidebank"
    requires_encoder = False  # Works with PLIP/CONCH for coarse triage, or falls back to tissue-density triage
    optional_encoder = True

    _bank_mem_cache: Dict[str, Dict[str, Any]] = {}
    _bank_lock = threading.Lock()

    def _select_category_aware_anchors(
        self,
        env: SlideEnv,
        num_anchors: int,
        base_mag: float,
        patch_size: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Coarse category-aware tile triage across {tumor, necrosis, stroma, adipose, other}."""
        if self.encoder is not None and self.encoder.supports_text:
            grid = env.get_patch_embeddings(self.encoder, mag=base_mag, patch_size=patch_size)
            feats = grid.embeddings
            assert feats is not None
            class_names = [c for c, _ in _COARSE_TISSUE_PROMPTS]
            class_embs = self.encoder.encode_texts([p for _, p in _COARSE_TISSUE_PROMPTS])
            sim_mat = feats @ class_embs.T  # (N, 5)
            pred_cls = np.argmax(sim_mat, axis=1)
            max_sim = np.max(sim_mat, axis=1)
            ratios = grid.tissue_ratios if grid.tissue_ratios is not None else np.ones(len(grid), dtype=np.float32)

            # Composition statistics
            comp = {
                cname: round(float(np.mean(pred_cls == ci)) * 100.0, 1)
                for ci, cname in enumerate(class_names)
            }

            # Category-aware budget: allocate ~60% to tumor/necrosis, remainder to stroma/other
            chosen: List[Tuple[int, str, float]] = []
            used = set()
            tumor_budget = max(1, int(round(num_anchors * 0.6)))
            for target_ci in (0, 1, 2, 4, 3):  # priority: tumor, necrosis, stroma, other, adipose
                idxs = np.where(pred_cls == target_ci)[0]
                if idxs.size == 0:
                    continue
                priority = max_sim[idxs] * (0.5 + 0.5 * ratios[idxs])
                order = idxs[np.argsort(-priority)]
                quota = tumor_budget if target_ci == 0 else 1
                added = 0
                for idx in order.tolist():
                    if len(chosen) >= num_anchors:
                        break
                    if idx in used:
                        continue
                    # Spatial diversity check
                    x, y = int(grid.coords[idx, 0]), int(grid.coords[idx, 1])
                    if any(
                        ((x - int(grid.coords[u, 0])) ** 2 + (y - int(grid.coords[u, 1])) ** 2) ** 0.5
                        < grid.level0_patch_size * 1.2
                        for u in used
                    ):
                        continue
                    used.add(idx)
                    chosen.append((idx, class_names[target_ci], float(priority[np.where(idxs == idx)[0][0]])))
                    added += 1
                    if added >= quota:
                        break

            # Fill any remaining slots with highest tumor-similarity tiles
            if len(chosen) < min(num_anchors, len(grid)):
                for idx in np.argsort(-sim_mat[:, 0]).tolist():
                    if idx not in used:
                        used.add(idx)
                        chosen.append((idx, class_names[int(pred_cls[idx])], float(sim_mat[idx, 0])))
                        if len(chosen) >= min(num_anchors, len(grid)):
                            break

            anchors = []
            for rank, (idx, cat, score) in enumerate(chosen):
                roi = grid.to_roi(idx, score=score, label=cat)
                anchors.append(
                    {
                        "anchor_id": f"a{rank + 1}",
                        "category": cat,
                        "priority_score": round(score, 4),
                        "roi": roi.to_dict(),
                    }
                )
            return anchors, comp

        # Zero-encoder fallback: sample spatially spread highest-tissue-density tiles
        grid = env.get_patch_grid(mag=base_mag, patch_size=patch_size)
        ratios = grid.tissue_ratios if grid.tissue_ratios is not None else np.ones(len(grid), dtype=np.float32)
        order = np.argsort(-ratios).tolist()
        chosen_idxs: List[int] = []
        for idx in order:
            x, y = int(grid.coords[idx, 0]), int(grid.coords[idx, 1])
            if any(
                ((x - int(grid.coords[u, 0])) ** 2 + (y - int(grid.coords[u, 1])) ** 2) ** 0.5
                < grid.level0_patch_size * 1.5
                for u in chosen_idxs
            ):
                continue
            chosen_idxs.append(idx)
            if len(chosen_idxs) >= num_anchors:
                break
        anchors = [
            {
                "anchor_id": f"a{rank + 1}",
                "category": "tissue",
                "priority_score": round(float(ratios[idx]), 4),
                "roi": grid.to_roi(idx, score=float(ratios[idx]), label="tissue").to_dict(),
            }
            for rank, idx in enumerate(chosen_idxs)
        ]
        return anchors, {"tissue": 100.0}

    def _build_or_load_bank(self, env: SlideEnv) -> Tuple[Dict[str, Any], bool]:
        """Build or load the persistent hierarchical evidence bank M_s for this slide."""
        num_anchors = int(self.config.get("num_anchors", 4))
        base_mag = float(self.config.get("base_mag", 5.0))
        patch_size = int(self.config.get("patch_size", 512))
        perceptor_img_size = int(self.config.get("perceptor_image_size", 512))
        qc_min_conf = float(self.config.get("qc_min_confidence", 0.35))
        enc_tag = self.encoder.name if self.encoder is not None else "noenc"
        perc_tag = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.perceptor.config.model)

        bank_key = f"{env.slide_id}_{perc_tag}_{enc_tag}_a{num_anchors}"
        bank_path = os.path.join(env.slide_cache_dir, f"slidebank_{perc_tag}_{enc_tag}_a{num_anchors}.json")

        with SlideBankAgent._bank_lock:
            if bank_key in SlideBankAgent._bank_mem_cache:
                return SlideBankAgent._bank_mem_cache[bank_key], True
            if os.path.exists(bank_path):
                with open(bank_path, "r", encoding="utf-8") as f:
                    bank = json.load(f)
                SlideBankAgent._bank_mem_cache[bank_key] = bank
                return bank, True

        # ---- Stage 1: Question-Independent Bank Construction ----
        morphometrics = _compute_morphometrics(env)
        anchors_meta, tissue_comp = self._select_category_aware_anchors(
            env, num_anchors=num_anchors, base_mag=base_mag, patch_size=patch_size
        )

        # Global survey summary from thumbnail
        thumb = env.get_thumbnail(size=1024, resize_mode="letterbox")
        g_sys = (
            "You are a surgical pathologist performing a question-independent global survey of a WSI thumbnail. "
            "Summarize gross tissue architecture, cellularity, staining heterogeneity, suspected lesion extent, "
            "and overall appearance in 3-4 concise sentences."
        )
        g_usr = (
            f"Morphometrics: tissue_coverage={morphometrics['tissue_coverage_pct']}%, "
            f"principal_axis={morphometrics['principal_axis_mm']} mm, "
            f"max_feret={morphometrics['max_feret_mm']} mm, "
            f"coarse_composition={tissue_comp}.\n"
            "Provide a concise global morphological survey."
        )
        global_summary = self.perceptor.chat(
            system_prompt=g_sys,
            user_prompt=g_usr,
            images=[thumb],
            max_tokens=256,
            max_image_size=1024,
        )

        # Multi-scale visual-textual observations for each anchor (10x architecture + 20x cellular)
        anchors_records: List[Dict[str, Any]] = []
        signal_records: List[Dict[str, Any]] = []

        obs_sys = (
            "You are a pathology VLM generating a question-independent morphological observation of a tissue field.\n"
            "Inspect architecture, nuclear atypia, pleomorphism, mitoses, tubule formation, necrosis, stroma, "
            "and inflammation. Also report self-confidence (0.0-1.0) and whether image quality is valid.\n"
            'Respond strictly as JSON: {"description": "...", "confidence": 0.85, "valid": true}'
        )

        sig_sys = (
            "You are a pathology signal grounding module. Convert the anchor's multi-scale morphological "
            "descriptions into standardized pathology signals from this exact vocabulary:\n"
            f"{ALL_SIGNALS}\n"
            "For each relevant signal observable in the text, output status ('present', 'absent', or 'unknown') "
            "and confidence (0.0-1.0).\n"
            'Respond strictly as JSON: {"signals": [{"name": "...", "status": "present|absent|unknown", "confidence": 0.8}]}'
        )

        scales = [min(10.0, env.mag), min(20.0, env.mag)]
        for a_meta in anchors_meta:
            aroi_d = a_meta["roi"]
            anchor_roi = ROI(
                x=int(aroi_d["x"]),
                y=int(aroi_d["y"]),
                w=int(aroi_d["w"]),
                h=int(aroi_d["h"]),
                magnification=float(aroi_d.get("magnification", base_mag)),
                patch_id=str(aroi_d.get("patch_id", a_meta["anchor_id"])),
                score=aroi_d.get("score"),
                label=a_meta["anchor_id"],
            )

            patches_for_anchor: List[Dict[str, Any]] = []
            for s_idx, mag in enumerate(scales):
                patch_id = f"{a_meta['anchor_id']}_p{s_idx + 1}_{int(mag)}x"
                img, hi_roi = env.read_centered_roi(
                    anchor_roi,
                    target_mag=mag,
                    out_size=perceptor_img_size,
                    patch_id=patch_id,
                )
                scale_role = "architectural" if mag <= 10.0 else "cellular"

                raw_obs, parsed_obs = self.perceptor.chat_json(
                    system_prompt=obs_sys,
                    user_prompt=(
                        f"Anchor {a_meta['anchor_id']} (coarse class: {a_meta['category']}) | "
                        f"Magnification: {hi_roi.magnification:.0f}x ({scale_role} view) | Coord: ({hi_roi.x}, {hi_roi.y}).\n"
                        "Return JSON with 'description', 'confidence', and 'valid'."
                    ),
                    images=[img],
                    max_tokens=256,
                    max_image_size=perceptor_img_size,
                    retries=1,
                )
                if parsed_obs:
                    desc = str(parsed_obs.get("description", raw_obs)).strip()
                    try:
                        conf = float(parsed_obs.get("confidence", 0.75))
                    except (TypeError, ValueError):
                        conf = 0.75
                    valid = bool(parsed_obs.get("valid", True))
                else:
                    desc = raw_obs.strip()
                    conf = 0.65
                    valid = True

                if valid and conf >= qc_min_conf and desc:
                    patches_for_anchor.append(
                        {
                            "patch_id": hi_roi.patch_id,
                            "x": hi_roi.x,
                            "y": hi_roi.y,
                            "w": hi_roi.w,
                            "h": hi_roi.h,
                            "magnification": hi_roi.magnification,
                            "confidence": round(conf, 3),
                            "description": desc,
                        }
                    )

            if not patches_for_anchor:
                continue

            anchor_desc = " | ".join(
                f"[{p['magnification']:.0f}x, conf={p['confidence']:.2f}] {p['description']}"
                for p in patches_for_anchor
            )
            anchors_records.append(
                {
                    "anchor_id": a_meta["anchor_id"],
                    "category": a_meta["category"],
                    "roi": aroi_d,
                    "summary": anchor_desc,
                    "patches": patches_for_anchor,
                }
            )

            # Ground anchor observations into structured pathology signals via Executor LLM
            _, parsed_sig = self.executor.chat_json(
                system_prompt=sig_sys,
                user_prompt=f"Anchor {a_meta['anchor_id']} Observations:\n{anchor_desc}\n\nReturn JSON.",
                max_tokens=384,
                retries=1,
            )
            raw_sigs = (parsed_sig or {}).get("signals", [])
            if isinstance(raw_sigs, list):
                for s_item in raw_sigs:
                    if not isinstance(s_item, dict):
                        continue
                    sname = str(s_item.get("name", "")).strip()
                    if sname not in ALL_SIGNALS:
                        continue
                    status = str(s_item.get("status", "unknown")).strip().lower()
                    if status not in {"present", "absent", "unknown"}:
                        status = "unknown"
                    try:
                        sconf = float(s_item.get("confidence", 0.6))
                    except (TypeError, ValueError):
                        sconf = 0.6
                    signal_records.append(
                        {
                            "anchor_id": a_meta["anchor_id"],
                            "signal": sname,
                            "status": status,
                            "confidence": round(max(0.0, min(1.0, sconf)), 3),
                            "supporting_patch_ids": [p["patch_id"] for p in patches_for_anchor],
                        }
                    )

        bank = {
            "slide_id": env.slide_id,
            "global_record": {
                "morphometrics": morphometrics,
                "tissue_composition": tissue_comp,
                "summary": global_summary,
            },
            "anchors": anchors_records,
            "signals": signal_records,
        }

        with SlideBankAgent._bank_lock:
            SlideBankAgent._bank_mem_cache[bank_key] = bank
            try:
                tmp = bank_path + f".tmp.{os.getpid()}.{threading.get_ident()}"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(bank, f, indent=2, ensure_ascii=False)
                os.replace(tmp, bank_path)
            except Exception:
                pass

        return bank, False

    def _branch_predict(
        self,
        branch_name: str,
        evidence_text: str,
        sample: VQASample,
        image: Optional[Any] = None,
    ) -> Tuple[str, float, str]:
        """Predict answer choice and confidence for one hierarchical branch (G, A, or P)."""
        choices_str = format_choices_block(sample.choices)
        sys_p = (
            f"You are a pathology reasoning module evaluating the {branch_name}-level branch of SlideBank.\n"
            "Based strictly on the provided evidence, select the single best option and estimate confidence (0.0-1.0).\n"
            "If choices are given, 'answer' MUST match one choice verbatim.\n"
            'Respond strictly as JSON: {"answer": "...", "confidence": 0.75, "explanation": "..."}'
        )
        usr_p = (
            f"Question: {sample.question}{choices_str}\n\n"
            f"--- {branch_name.upper()} Evidence ---\n{evidence_text}\n--- End ---\n"
            "Return JSON only."
        )
        client = self.perceptor if image is not None else self.executor
        raw, parsed = client.chat_json(
            system_prompt=sys_p,
            user_prompt=usr_p,
            images=[image] if image is not None else None,
            max_tokens=256,
            max_image_size=1024 if branch_name == "global" else 512,
            retries=1,
        )
        if parsed and parsed.get("answer"):
            ans = str(parsed["answer"]).strip()
            try:
                conf = float(parsed.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            expl = str(parsed.get("explanation", "")).strip()
        else:
            ans = raw.strip().splitlines()[0] if raw.strip() else "Unknown"
            conf = 0.4
            expl = raw.strip()
        conf = max(0.05, min(1.0, conf))
        if sample.choices:
            ans, _ = match_choice(ans, sample.choices)
        return ans, conf, expl

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        lam_g = float(self.config.get("lambda_global", 0.2))
        lam_a = float(self.config.get("lambda_anchor", 0.4))
        lam_p = float(self.config.get("lambda_patch", 0.4))
        top_n_concepts = int(self.config.get("top_n_concepts", 3))
        top_m_anchors = int(self.config.get("top_m_anchors", 3))

        # Stage 1: Persistent Evidence Bank (cached across repeated queries on same slide)
        bank, bank_hit = self._build_or_load_bank(env)

        # Stage 2: Question-to-Concept Routing & Signal-Guided Retrieval
        routed_concepts, target_signals = route_question_to_concepts(
            sample.question, sample.choices, top_n=top_n_concepts
        )
        target_sig_set = set(target_signals)

        # Score anchors by matched pathology signals (prefer 'present' > 'absent' > 'unknown')
        status_weight = {"present": 2.0, "absent": 0.8, "unknown": 0.2}
        anchor_sig_score: Dict[str, float] = {}
        matched_signals_by_anchor: Dict[str, List[str]] = {}
        for srec in bank.get("signals", []):
            if srec["signal"] in target_sig_set:
                aid = srec["anchor_id"]
                w = status_weight.get(srec["status"], 0.2) * float(srec.get("confidence", 0.5))
                anchor_sig_score[aid] = anchor_sig_score.get(aid, 0.0) + w
                matched_signals_by_anchor.setdefault(aid, []).append(
                    f"{srec['signal']}={srec['status']}({srec['confidence']:.2f})"
                )

        all_anchors = bank.get("anchors", [])
        ranked_anchors = sorted(
            all_anchors,
            key=lambda a: (anchor_sig_score.get(a["anchor_id"], 0.0), a.get("roi", {}).get("score") or 0.0),
            reverse=True,
        )[:top_m_anchors]

        # Collect linked ROIs for visualization
        visited_rois: List[ROI] = []
        for a in ranked_anchors:
            for p in a.get("patches", []):
                visited_rois.append(
                    ROI(
                        x=int(p["x"]),
                        y=int(p["y"]),
                        w=int(p["w"]),
                        h=int(p["h"]),
                        magnification=float(p["magnification"]),
                        patch_id=p["patch_id"],
                        score=float(p.get("confidence", 0.7)),
                        label=a["anchor_id"],
                    )
                )

        # Stage 3: Evidence-Conditioned Branch Predictions (G, A, P)
        choices = sample.choices
        option_scores: Dict[str, float] = {c: 0.0 for c in choices}
        branch_details: Dict[str, Any] = {}

        # Global branch G (uses thumbnail + global morphometrics)
        g_rec = bank["global_record"]
        g_text = (
            f"Morphometrics: {g_rec['morphometrics']}\n"
            f"Coarse tissue composition: {g_rec['tissue_composition']}\n"
            f"Global Survey: {g_rec['summary']}"
        )
        thumb = env.get_thumbnail(size=1024, resize_mode="letterbox")
        g_ans, g_conf, g_expl = self._branch_predict("global", g_text, sample, image=thumb)
        branch_details["global"] = {"answer": g_ans, "confidence": g_conf, "explanation": g_expl}
        if choices:
            # Distribute soft probability around predicted global choice
            rem_prob = (1.0 - g_conf) / max(1, len(choices) - 1)
            for c in choices:
                v_g = g_conf if c == g_ans else rem_prob
                option_scores[c] += lam_g * v_g

        # Anchor branch A (regional multi-scale summaries + grounded pathology signals)
        a_preds: List[Tuple[str, float, str]] = []
        for a in ranked_anchors:
            sigs = ", ".join(matched_signals_by_anchor.get(a["anchor_id"], [])) or "none explicitly tagged"
            a_text = (
                f"Anchor {a['anchor_id']} (class={a['category']}) | Grounded Signals: [{sigs}]\n"
                f"Multi-scale observations: {a['summary']}"
            )
            ans, conf, expl = self._branch_predict("anchor", a_text, sample)
            a_preds.append((ans, conf, expl))
        if a_preds and choices:
            # Confidence-weighted majority vote across top anchors (Eq. 9)
            a_preds.sort(key=lambda t: t[1], reverse=True)
            for ans, _, _ in a_preds:
                if ans in option_scores:
                    option_scores[ans] += lam_a * (1.0 / len(a_preds))
        branch_details["anchor"] = [{"answer": a, "confidence": c} for a, c, _ in a_preds]

        # Patch branch P (finest cellular-level 20x patch views from retrieved anchors)
        p_preds: List[Tuple[str, float, str]] = []
        for a in ranked_anchors:
            patches = sorted(a.get("patches", []), key=lambda p: (-float(p["magnification"]), -float(p["confidence"])))
            if not patches:
                continue
            top_p = patches[0]
            p_text = (
                f"Patch {top_p['patch_id']} @ ({top_p['x']}, {top_p['y']}) [{top_p['magnification']:.0f}x]:\n"
                f"{top_p['description']}"
            )
            ans, conf, expl = self._branch_predict("patch", p_text, sample)
            p_preds.append((ans, conf, expl))
        if p_preds and choices:
            p_preds.sort(key=lambda t: t[1], reverse=True)
            for ans, _, _ in p_preds:
                if ans in option_scores:
                    option_scores[ans] += lam_p * (1.0 / len(p_preds))
        branch_details["patch"] = [{"answer": a, "confidence": c} for a, c, _ in p_preds]

        # Level-Weighted Cross-Level Consensus (Eq. 11-12)
        if choices:
            best_opt = max(choices, key=lambda c: option_scores[c])
            consensus_str = ", ".join(f"{c}: {option_scores[c]:.3f}" for c in choices)
        else:
            best_opt = p_preds[0][0] if p_preds else (a_preds[0][0] if a_preds else g_ans)
            consensus_str = f"global={g_ans}"

        explanation = (
            f"SlideBank cross-level consensus ({'bank cache hit' if bank_hit else 'bank constructed'}). "
            f"Routed concepts={routed_concepts}; scores=[{consensus_str}]. "
            f"Global rationale: {g_expl}"
        )

        trajectory = [
            StepRecord(
                step=1,
                stage="slidebank_route",
                action="retrieve_bank",
                rois=visited_rois,
                query=f"concepts={routed_concepts}",
                observation=f"Bank {'reused' if bank_hit else 'built'} ({len(all_anchors)} anchors); retrieved {len(ranked_anchors)} anchors.",
                thought=f"Target signals: {target_signals[:6]}",
                extra={"bank_cache_hit": bank_hit, "routed_concepts": routed_concepts},
            ),
            StepRecord(
                step=2,
                stage="slidebank_consensus",
                action="conclude",
                rois=[],
                query=sample.question,
                observation=consensus_str,
                thought=explanation[:500],
                extra={"branch_details": branch_details, "consensus_scores": option_scores},
            ),
        ]

        return {
            "pred_answer": best_opt,
            "explanation": explanation,
            "trajectory": trajectory,
            "visited_rois": visited_rois or [env.full_slide_roi],
            "raw_output": consensus_str,
            "metadata": {
                "bank_cache_hit": bank_hit,
                "num_bank_anchors": len(all_anchors),
                "routed_concepts": routed_concepts,
                "branch_details": branch_details,
                "consensus_scores": option_scores,
            },
        }
