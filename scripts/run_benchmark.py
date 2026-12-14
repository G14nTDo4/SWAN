#!/usr/bin/env python3
"""Unified Benchmark Runner: run all registered pathology agents with dual-model & multi-encoder support."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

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
from pathagents.eval import compute_agent_summary, format_comparison_markdown, save_comparison_reports
from pathagents.viz import render_multi_agent_comparison, render_trajectory_overlay


def _load_jsonl(path: str) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "sample_id" in obj:
                    records[obj["sample_id"]] = obj
            except Exception:
                continue
    return records


def _append_jsonl(path: str, obj: Dict[str, Any], lock: threading.Lock) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def main():
    parser = argparse.ArgumentParser(description="Run unified training-free pathology agent benchmark.")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "benchmark.yaml"))
    parser.add_argument(
        "--profile",
        default=None,
        help="Model profile in benchmark.yaml (qwen3_vl_32b | qwen3_vl_4b | pathor1_qwen3_14b)",
    )
    parser.add_argument(
        "--agents",
        default="baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath",
        help=f"Comma-separated agent names. Available: {list_agents()}",
    )
    parser.add_argument("--encoder", default=None, help=f"Encoder key (plip | conch). Registered: {list_encoders()}")
    parser.add_argument("--dataset", default=None, help=f"Registered dataset loader. Available: {list_datasets()}")
    parser.add_argument("--budget", default="unified", choices=["unified", "paper_default"])
    parser.add_argument("--questions-file", default=None)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples in dataset file.")
    parser.add_argument("--vlm-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--executor-url", default=None)
    parser.add_argument("--executor-model", default=None)
    parser.add_argument("--encoder-device", default=None)
    parser.add_argument("--run-name", default="wsi_vqa_mini30_unified")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent sample workers against vLLM.")
    parser.add_argument("--viz-count", type=int, default=6, help="Number of samples to export trajectory PNGs.")
    parser.add_argument("--no-resume", action="store_true")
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
    perc_models = perceptor.health_check()
    print(f"[Perceptor vLLM] {perceptor.config.base_url} | Model={perceptor.config.model} | Served={perc_models}", flush=True)
    if executor is not None:
        exec_models = executor.health_check()
        print(f"[Executor  vLLM] {executor.config.base_url} | Model={executor.config.model} | Served={exec_models}", flush=True)

    agent_names = [a.strip() for a in args.agents.split(",") if a.strip()]
    encoder = None
    if agents_need_encoder(agent_names, cfg["budgets"][args.budget]):
        t_enc = time.perf_counter()
        encoder = build_encoder_from_config(cfg, encoder_key=args.encoder, device_override=args.encoder_device)
        print(
            f"[Encoder] Loaded '{encoder.name}' on {getattr(encoder, 'device', 'cpu')} "
            f"in {time.perf_counter() - t_enc:.2f}s",
            flush=True,
        )

    samples, ds_source = load_dataset_from_config(
        cfg,
        root=ROOT,
        dataset_loader=args.dataset,
        questions_file=args.questions_file,
        max_samples=args.max_samples if args.max_samples > 0 else None,
    )
    print(f"[Dataset] Loaded {len(samples)} samples from {ds_source} | workers={args.workers}", flush=True)

    run_dir = os.path.join(ROOT, "outputs", "runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    env_cfg_d = dict(cfg["slide_env"])
    env_cfg_d["cache_dir"] = resolve_path(env_cfg_d["cache_dir"], ROOT)
    env_cfg = SlideEnvConfig(**env_cfg_d)

    agents = {
        name: create_agent(
            name,
            vlm=perceptor,
            executor_vlm=executor,
            encoder=encoder,
            config=cfg["budgets"][args.budget].get(name, {}),
        )
        for name in agent_names
    }

    existing_by_agent: Dict[str, Dict[str, Dict[str, Any]]] = {}
    jsonl_paths: Dict[str, str] = {}
    for name in agent_names:
        p = os.path.join(run_dir, f"{name}_results.jsonl")
        jsonl_paths[name] = p
        if args.no_resume and os.path.exists(p):
            os.remove(p)
        existing_by_agent[name] = {} if args.no_resume else _load_jsonl(p)
        if existing_by_agent[name]:
            print(f"[Resume] {name}: {len(existing_by_agent[name])}/{len(samples)} already completed.", flush=True)

    io_lock = threading.Lock()
    print_lock = threading.Lock()
    t_start = time.perf_counter()

    def _run_sample(idx_sample):
        s_idx, s = idx_sample
        all_done = all(s.sample_id in existing_by_agent[name] for name in agent_names)
        if all_done:
            return s_idx, s, [existing_by_agent[name][s.sample_id] for name in agent_names]

        out_dicts = []
        with SlideEnv(s.slide_path, slide_id=s.slide_id, config=env_cfg) as env:
            for name in agent_names:
                with io_lock:
                    cached_rec = existing_by_agent[name].get(s.sample_id)
                if cached_rec is not None:
                    out_dicts.append(cached_rec)
                    continue

                res = agents[name].run(env, s)
                res_d = res.to_dict()
                with io_lock:
                    existing_by_agent[name][s.sample_id] = res_d
                _append_jsonl(jsonl_paths[name], res_d, io_lock)
                out_dicts.append(res_d)

                status = "OK" if res_d["is_correct"] else "WRONG"
                u = res_d["usage"]
                with print_lock:
                    print(
                        f"  [{s_idx + 1:2d}/{len(samples)}] [{name:12s}] {status:5s} | "
                        f"pred='{res_d['pred_answer'][:28]}' (gt='{s.ground_truth[:24]}') | "
                        f"steps={res_d['num_steps']} rois={res_d['num_visited_rois']} "
                        f"imgs={u['num_images']} toks={u['total_tokens']} time={u['wall_time_sec']:.1f}s",
                        flush=True,
                    )
        return s_idx, s, out_dicts

    indexed_samples = list(enumerate(samples))
    if args.workers <= 1:
        for item in indexed_samples:
            _run_sample(item)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_sample, item) for item in indexed_samples]
            for fut in as_completed(futs):
                fut.result()

    # Export multi-agent trajectory visualizations sequentially
    viz_dir = os.path.join(run_dir, "visualizations")
    viz_targets = samples[: min(args.viz_count, len(samples))]
    for s in viz_targets:
        sample_agent_dicts = [
            existing_by_agent[name][s.sample_id]
            for name in agent_names
            if s.sample_id in existing_by_agent[name]
        ]
        if not sample_agent_dicts:
            continue
        with SlideEnv(s.slide_path, slide_id=s.slide_id, config=env_cfg) as env:
            thumb = env.get_thumbnail_aspect(max_dim=1024)
            render_multi_agent_comparison(
                thumb,
                (env.width, env.height),
                sample_agent_dicts,
                os.path.join(viz_dir, f"{s.sample_id}_compare.png"),
            )
            for res_d in sample_agent_dicts:
                render_trajectory_overlay(
                    thumb,
                    (env.width, env.height),
                    res_d,
                    os.path.join(viz_dir, f"{s.sample_id}_{res_d['agent_name']}.png"),
                )

    sample_id_order = [s.sample_id for s in samples]
    summaries = []
    for name in agent_names:
        ordered = [existing_by_agent[name][sid] for sid in sample_id_order if sid in existing_by_agent[name]]
        summaries.append(compute_agent_summary(name, ordered))

    report_paths = save_comparison_reports(summaries, run_dir)
    md_table = format_comparison_markdown(summaries)
    print("\n" + "=" * 88)
    print(f"Benchmark Completed in {time.perf_counter() - t_start:.1f}s | Run dir: {run_dir}")
    print("=" * 88)
    print(md_table)
    print("\nSaved reports:", report_paths, flush=True)


if __name__ == "__main__":
    main()
