"""Unified evaluation metrics (accuracy + efficiency) and cross-agent comparison tables."""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List


def compute_agent_summary(agent_name: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "agent": agent_name,
            "num_samples": 0,
            "accuracy": 0.0,
            "correct": 0,
            "avg_steps": 0.0,
            "avg_rois": 0.0,
            "avg_images": 0.0,
            "avg_vlm_calls": 0.0,
            "avg_llm_calls": 0.0,
            "avg_total_tokens": 0.0,
            "avg_wall_time_sec": 0.0,
            "by_qtype": {},
        }

    correct = sum(1 for r in records if r.get("is_correct"))
    by_qtype_acc: Dict[str, List[int]] = defaultdict(list)
    for r in records:
        qt = r.get("metadata", {}).get("question_type", "unknown")
        by_qtype_acc[qt].append(1 if r.get("is_correct") else 0)

    def _avg(vals: List[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    summary = {
        "agent": agent_name,
        "num_samples": n,
        "correct": correct,
        "accuracy": round(100.0 * correct / n, 2),
        "avg_steps": round(_avg([r.get("num_steps", 0) for r in records]), 2),
        "avg_rois": round(_avg([r.get("num_visited_rois", 0) for r in records]), 2),
        "avg_images": round(_avg([r.get("usage", {}).get("num_images", 0) for r in records]), 2),
        "avg_vlm_calls": round(_avg([r.get("usage", {}).get("vlm_calls", 0) for r in records]), 2),
        "avg_llm_calls": round(_avg([r.get("usage", {}).get("llm_calls", 0) for r in records]), 2),
        "avg_total_tokens": round(_avg([r.get("usage", {}).get("total_tokens", 0) for r in records]), 1),
        "avg_wall_time_sec": round(_avg([r.get("usage", {}).get("wall_time_sec", 0.0) for r in records]), 2),
        "by_qtype": {
            qt: {
                "n": len(vals),
                "correct": sum(vals),
                "accuracy": round(100.0 * sum(vals) / len(vals), 2),
            }
            for qt, vals in sorted(by_qtype_acc.items())
        },
    }
    return summary


def format_comparison_markdown(summaries: List[Dict[str, Any]]) -> str:
    headers = [
        "Agent",
        "N",
        "Correct",
        "Acc (%)",
        "Avg Steps",
        "Avg ROIs",
        "Avg Images",
        "Avg VLM Calls",
        "Avg LLM Calls",
        "Avg Tokens",
        "Avg Time (s)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for s in summaries:
        row = [
            f"`{s['agent']}`",
            str(s["num_samples"]),
            str(s["correct"]),
            f"{s['accuracy']:.2f}",
            f"{s['avg_steps']:.2f}",
            f"{s['avg_rois']:.2f}",
            f"{s['avg_images']:.2f}",
            f"{s['avg_vlm_calls']:.2f}",
            f"{s['avg_llm_calls']:.2f}",
            f"{s['avg_total_tokens']:.1f}",
            f"{s['avg_wall_time_sec']:.2f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def save_comparison_reports(summaries: List[Dict[str, Any]], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, "comparison_summary.md")
    csv_path = os.path.join(out_dir, "comparison_summary.csv")
    json_path = os.path.join(out_dir, "comparison_summary.json")

    md = format_comparison_markdown(summaries)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Pathology Agent Benchmark Comparison\n\n" + md + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "agent",
        "num_samples",
        "correct",
        "accuracy",
        "avg_steps",
        "avg_rois",
        "avg_images",
        "avg_vlm_calls",
        "avg_llm_calls",
        "avg_total_tokens",
        "avg_wall_time_sec",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k) for k in fieldnames})

    return {"markdown": md_path, "csv": csv_path, "json": json_path}
