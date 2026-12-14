"""WSI-VQA dataset loader, TCGA slide resolver, and reproducible mini-subset builder."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

from pathagents.core.types import VQASample
from pathagents.datasets.registry import register_dataset

DEFAULT_WSI_VQA_TEST = os.environ.get("WSI_VQA_TEST", "/path/to/WsiVQA_test.json")
DEFAULT_SLIDE_DIR = os.environ.get("WSI_SLIDE_DIR", "/path/to/TCGA/slides")

_MORPHOLOGY_KW = (
    "diagnosis",
    "type",
    "grade",
    "differentiation",
    "in-situ",
    "in situ",
    "invasion",
    "carcinoma",
    "tumor type",
    "histologic",
    "histological",
    "subtype",
    "morphology",
)
_CLINICAL_KW = (
    "size",
    "stage",
    "margin",
    "lymph node",
    "metastasis",
    "receptor",
    "her2",
    "ki-67",
    "prognosis",
    "survival",
    "vital",
    "er ",
    "pr ",
)


def infer_question_type(question: str) -> str:
    ql = question.lower()
    if any(kw in ql for kw in _MORPHOLOGY_KW):
        return "morphology"
    if any(kw in ql for kw in _CLINICAL_KW):
        return "clinical"
    return "other"


def build_slide_index(slide_dir: str) -> Dict[str, List[str]]:
    """Index local WSI files by full stem and 12-char TCGA patient prefix."""
    index: Dict[str, List[str]] = defaultdict(list)
    if not os.path.isdir(slide_dir):
        return index
    valid_exts = {".svs", ".ndpi", ".tif", ".tiff", ".mrxs"}
    for fname in sorted(os.listdir(slide_dir)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in valid_exts:
            continue
        full_path = os.path.join(slide_dir, fname)
        index[stem].append(full_path)
        prefix12 = stem[:12]
        index[prefix12].append(full_path)
        prefix23 = stem[:23]
        index[prefix23].append(full_path)
    return index


def resolve_slide_path(slide_id: str, slide_index: Dict[str, List[str]]) -> Optional[str]:
    """Resolve a WSI-VQA patient/slide ID to a local .svs file (preferring DX1)."""
    candidates = slide_index.get(slide_id) or slide_index.get(slide_id[:12])
    if not candidates:
        return None
    dx1 = [p for p in candidates if "-DX1." in os.path.basename(p) or "-DX1_" in os.path.basename(p)]
    if dx1:
        return sorted(dx1)[0]
    return sorted(candidates)[0]


def make_sample_id(slide_id: str, question: str, idx: int) -> str:
    q_hash = hashlib.md5(question.strip().encode("utf-8")).hexdigest()[:8]
    return f"{slide_id}_{idx:04d}_{q_hash}"


@register_dataset("wsi_vqa")
def load_wsi_vqa_samples(
    questions_file: str = DEFAULT_WSI_VQA_TEST,
    slide_dir: str = DEFAULT_SLIDE_DIR,
    max_samples: Optional[int] = None,
) -> List[VQASample]:
    """Load WSI-VQA entries that have a matching local slide file."""
    with open(questions_file, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    slide_index = build_slide_index(slide_dir)
    samples: List[VQASample] = []

    for idx, item in enumerate(raw_items):
        # Support both raw WsiVQA_test.json format and our saved subset format (portable or absolute)
        if "sample_id" in item and ("slide_path" in item or "slide_id" in item):
            resolved_path: Optional[str] = None
            raw_sp = item.get("slide_path")
            if raw_sp and os.path.exists(raw_sp):
                resolved_path = raw_sp
            if resolved_path is None and item.get("slide_filename"):
                cand_p = os.path.join(slide_dir, item["slide_filename"])
                if os.path.exists(cand_p):
                    resolved_path = cand_p
            if resolved_path is None:
                sid = str(item.get("slide_id", "")).strip()
                pid = str(item.get("metadata", {}).get("patient_id", "")).strip()
                resolved_path = resolve_slide_path(sid, slide_index) or (
                    resolve_slide_path(pid, slide_index) if pid else None
                )
            if resolved_path is None:
                continue
            samples.append(
                VQASample(
                    sample_id=item["sample_id"],
                    slide_id=item["slide_id"],
                    slide_path=resolved_path,
                    question=item["question"],
                    choices=list(item.get("choices", [])),
                    ground_truth=str(item.get("ground_truth", "")),
                    question_type=item.get("question_type") or infer_question_type(item["question"]),
                    metadata=dict(item.get("metadata", {})),
                )
            )
            continue

        raw_id = str(item.get("Id", "")).strip()
        question = str(item.get("Question", "")).strip()
        choices = [str(c).strip() for c in item.get("Choice", []) if str(c).strip()]
        answer = str(item.get("Answer", "")).strip()

        slide_path = resolve_slide_path(raw_id, slide_index)
        if slide_path is None:
            continue

        full_slide_id = os.path.splitext(os.path.basename(slide_path))[0]
        samples.append(
            VQASample(
                sample_id=make_sample_id(raw_id, question, idx),
                slide_id=full_slide_id,
                slide_path=slide_path,
                question=question,
                choices=choices,
                ground_truth=answer,
                question_type=infer_question_type(question),
                metadata={"patient_id": raw_id, "source_index": idx},
            )
        )

    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    return samples


def build_wsi_vqa_subset(
    output_path: str,
    *,
    num_samples: int = 30,
    seed: int = 42,
    max_per_slide: int = 3,
    questions_file: str = DEFAULT_WSI_VQA_TEST,
    slide_dir: str = DEFAULT_SLIDE_DIR,
) -> List[VQASample]:
    """Create a reproducible, diverse subset of WSI-VQA covering multiple slides & question types."""
    all_samples = load_wsi_vqa_samples(questions_file=questions_file, slide_dir=slide_dir)
    if not all_samples:
        raise RuntimeError(
            f"No WSI-VQA samples matched local slides in {slide_dir} from {questions_file}"
        )

    rng = random.Random(seed)
    by_type: Dict[str, List[VQASample]] = defaultdict(list)
    for s in all_samples:
        if len(s.choices) >= 2:
            by_type[s.question_type].append(s)

    for qtype in by_type:
        rng.shuffle(by_type[qtype])

    selected: List[VQASample] = []
    slide_counts: Dict[str, int] = defaultdict(int)
    used_ids = set()

    # Round-robin across question types while capping questions per slide for diversity
    type_order = [t for t in ("morphology", "clinical", "other") if by_type.get(t)]
    cursors = {t: 0 for t in type_order}

    while len(selected) < num_samples:
        progressed = False
        for t in type_order:
            if len(selected) >= num_samples:
                break
            pool = by_type[t]
            while cursors[t] < len(pool):
                cand = pool[cursors[t]]
                cursors[t] += 1
                if cand.sample_id in used_ids:
                    continue
                if slide_counts[cand.slide_id] >= max_per_slide:
                    continue
                selected.append(cand)
                used_ids.add(cand.sample_id)
                slide_counts[cand.slide_id] += 1
                progressed = True
                break
        if not progressed:
            break

    # If still short, relax max_per_slide
    if len(selected) < num_samples:
        remaining = [s for s in all_samples if s.sample_id not in used_ids and len(s.choices) >= 2]
        rng.shuffle(remaining)
        selected.extend(remaining[: num_samples - len(selected)])

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    portable_rows = []
    for s in selected:
        d = s.to_dict()
        d["slide_filename"] = os.path.basename(d.pop("slide_path"))
        portable_rows.append(d)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(portable_rows, f, indent=2, ensure_ascii=False)

    return selected
