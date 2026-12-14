"""Robust JSON extraction and MCQ choice matching utilities."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning tags if emitted by Qwen3 / reasoning models."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def parse_json_loose(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from LLM output, tolerating code fences and surrounding prose."""
    if not text:
        return None

    cleaned = strip_thinking(text)

    # 1. Direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2. Markdown ```json ... ``` blocks
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    # 3. Balanced brace scan from the end (most models put final JSON last)
    decoder = json.JSONDecoder()
    candidates = []
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    candidates.append(obj)
            except Exception:
                continue
    if candidates:
        return candidates[-1]

    return None


def _norm_text(s: str) -> str:
    s = str(s or "").strip().lower()
    s = re.sub(r"^[a-d][\)\.\:\s]+", "", s)
    s = re.sub(r"[^a-z0-9\.\+\-\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def match_choice(
    pred: str,
    choices: List[str],
) -> Tuple[str, Optional[int]]:
    """Map a free-form model prediction onto the closest choice in `choices`."""
    if not choices:
        return str(pred or "").strip(), None

    raw = strip_thinking(str(pred or "")).strip()
    if not raw:
        return choices[0], 0

    # Exact match (case-insensitive)
    raw_low = raw.lower().strip().rstrip(".")
    for i, c in enumerate(choices):
        if raw_low == c.lower().strip().rstrip("."):
            return c, i

    # Letter prefix match: "A", "B)", "Option C", etc.
    letter_m = re.match(r"^(?:option\s*)?([a-d])(?:[\)\.\:\s]|$)", raw, flags=re.IGNORECASE)
    if letter_m:
        idx = ord(letter_m.group(1).upper()) - ord("A")
        if 0 <= idx < len(choices):
            # Only trust single-letter or prefix if the rest isn't contradicting another option
            if len(raw) <= 3 or raw.lower().startswith(f"option {letter_m.group(1).lower()}"):
                return choices[idx], idx

    # Normalized exact or substring match
    norm_pred = _norm_text(raw)
    norm_choices = [_norm_text(c) for c in choices]

    for i, nc in enumerate(norm_choices):
        if nc and norm_pred == nc:
            return choices[i], i

    # Substring containment (prefer longest matching option)
    contained = []
    for i, nc in enumerate(norm_choices):
        if nc and (nc in norm_pred or (len(norm_pred) >= 3 and norm_pred in nc)):
            contained.append((len(nc), i))
    if contained:
        contained.sort(reverse=True)
        best_i = contained[0][1]
        return choices[best_i], best_i

    # Token Jaccard + SequenceMatcher fallback
    pred_tokens = set(norm_pred.split())
    best_score = -1.0
    best_idx = 0
    for i, nc in enumerate(norm_choices):
        c_tokens = set(nc.split())
        jaccard = len(pred_tokens & c_tokens) / max(1, len(pred_tokens | c_tokens))
        seq = SequenceMatcher(None, norm_pred, nc).ratio()
        score = 0.5 * jaccard + 0.5 * seq
        if score > best_score:
            best_score = score
            best_idx = i

    return choices[best_idx], best_idx


def evaluate_prediction(
    pred_answer: str,
    ground_truth: str,
    choices: List[str],
) -> Tuple[str, Optional[int], bool]:
    """Normalize prediction against choices and check exact correctness against ground_truth."""
    if choices:
        matched_pred, pred_idx = match_choice(pred_answer, choices)
        matched_gt, gt_idx = match_choice(ground_truth, choices)
        is_correct = (pred_idx is not None and gt_idx is not None and pred_idx == gt_idx) or (
            _norm_text(matched_pred) == _norm_text(matched_gt)
        )
        return matched_pred, pred_idx, bool(is_correct)

    is_correct = _norm_text(pred_answer) == _norm_text(ground_truth)
    return pred_answer.strip(), None, bool(is_correct)
