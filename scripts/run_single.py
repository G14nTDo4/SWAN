#!/usr/bin/env python3
"""Run a single WSI-VQA sample through one or more agents and export trajectory visualizations."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pathagents.agents import create_agent, list_agents
from pathagents.core.runtime import (
    agents_need_encoder,
    build_encoder_from_config,
    build_vlm_clients,
    load_dataset_from_config,
    load_yaml_config,
    resolve_path,
)
from pathagents.datasets import list_datasets
from pathagents.encoders import list_encoders
from pathagents.env import SlideEnv, SlideEnvConfig
from pathagents.viz import render_multi_agent_comparison, render_trajectory_overlay


def main():
    parser = argparse.ArgumentParser(description="Debug a single WSI-VQA sample across agents.")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "benchmark.yaml"))
    parser.add_argument("--profile", default=None, help="Model profile in benchmark.yaml (e.g., qwen3_vl_32b, qwen3_vl_4b, pathor1_qwen3_14b)")
    parser.add_argument("--agents", default="baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath", help=f"Available: {list_agents()}")
    parser.add_argument("--encoder", default=None, help=f"Encoder profile name (e.g. plip, conch). Registered: {list_encoders()}")
    parser.add_argument("--dataset", default=None, help=f"Registered dataset loader. Available: {list_datasets()}")
    parser.add_argument("--budget", default="unified", choices=["unified", "paper_default"])
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--vlm-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--executor-url", default=None)
    parser.add_argument("--executor-model", default=None)
    parser.add_argument("--encoder-device", default=None)
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "outputs", "single_debug"))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    perceptor, executor = build_vlm_clients(
        cfg,
        root=ROOT,
        profile_name=args.profile,
        vlm_url=args.vlm_url,
        model=args.model,
        executor_url=args.executor_url,
        executor_model=args.executor_model,
    )
    agent_names = [a.strip() for a in args.agents.split(",") if a.strip()]

    encoder = None
    if agents_need_encoder(agent_names, cfg["budgets"][args.budget]):
        encoder = build_encoder_from_config(cfg, encoder_key=args.encoder, device_override=args.encoder_device)
        print(f"[Encoder] Loaded '{encoder.name}' on {getattr(encoder, 'device', 'cpu')}")

    samples, _ = load_dataset_from_config(cfg, root=ROOT, dataset_loader=args.dataset)
    sample = samples[args.sample_idx]
    exec_label = executor.config.model if executor else f"{perceptor.config.model} (shared)"
    print(f"[Models] Perceptor={perceptor.config.model} | Executor={exec_label}")
    print(f"Sample [{args.sample_idx}]: {sample.sample_id} | Slide: {sample.slide_id}")
    print(f"Q: {sample.question}")
    print(f"Choices: {sample.choices}")
    print(f"GT: {sample.ground_truth}\n")

    env_cfg = dict(cfg["slide_env"])
    env_cfg["cache_dir"] = resolve_path(env_cfg["cache_dir"], ROOT)
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    with SlideEnv(sample.slide_path, slide_id=sample.slide_id, config=SlideEnvConfig(**env_cfg)) as env:
        thumb = env.get_thumbnail_aspect(max_dim=1024)
        for name in agent_names:
            agent_cfg = cfg["budgets"][args.budget].get(name, {})
            agent = create_agent(name, vlm=perceptor, executor_vlm=executor, encoder=encoder, config=agent_cfg)
            res = agent.run(env, sample)
            res_d = res.to_dict()
            results.append(res_d)

            print(
                f"[{name:12s}] pred='{res.pred_answer}' | correct={res.is_correct} | "
                f"steps={len(res.trajectory)} rois={len(res.visited_rois)} "
                f"imgs={res.usage.num_images} toks={res.usage.total_tokens} "
                f"time={res.usage.wall_time_sec:.2f}s"
            )
            with open(os.path.join(args.out_dir, f"{sample.sample_id}_{name}.json"), "w", encoding="utf-8") as f:
                json.dump(res_d, f, indent=2, ensure_ascii=False)
            render_trajectory_overlay(
                thumb,
                (env.width, env.height),
                res_d,
                os.path.join(args.out_dir, f"{sample.sample_id}_{name}.png"),
            )

        render_multi_agent_comparison(
            thumb,
            (env.width, env.height),
            results,
            os.path.join(args.out_dir, f"{sample.sample_id}_comparison.png"),
        )
    print(f"\nSaved debug outputs and visualizations to: {args.out_dir}")


if __name__ == "__main__":
    main()
