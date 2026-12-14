#!/usr/bin/env python3
"""Build a reproducible 30-question WSI-VQA mini subset aligned with local TCGA slides."""

import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pathagents.datasets.wsi_vqa import DEFAULT_SLIDE_DIR, DEFAULT_WSI_VQA_TEST, build_wsi_vqa_subset


def main():
    parser = argparse.ArgumentParser(description="Build WSI-VQA mini subset.")
    parser.add_argument("--questions-file", default=DEFAULT_WSI_VQA_TEST)
    parser.add_argument("--slide-dir", default=DEFAULT_SLIDE_DIR)
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--max-per-slide", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT, "configs", "datasets", "wsi_vqa_mini30.json"),
    )
    args = parser.parse_args()

    subset = build_wsi_vqa_subset(
        output_path=args.output,
        num_samples=args.num_samples,
        seed=args.seed,
        max_per_slide=args.max_per_slide,
        questions_file=args.questions_file,
        slide_dir=args.slide_dir,
    )
    qtype_counts = Counter(s.question_type for s in subset)
    unique_slides = len({s.slide_id for s in subset})
    print(f"Saved {len(subset)} WSI-VQA samples to: {args.output}")
    print(f"Unique slides: {unique_slides} | Question types: {dict(qtype_counts)}")


if __name__ == "__main__":
    main()
