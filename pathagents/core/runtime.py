"""Shared runtime helpers for config loading, VLM/encoder instantiation, and dataset loading."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from pathagents.agents.registry import get_agent_cls
from pathagents.core.types import VQASample
from pathagents.datasets.registry import DATASET_REGISTRY, load_dataset
from pathagents.encoders import BaseVisionEncoder, create_encoder
from pathagents.llm import VLMClient, VLMConfig


def resolve_path(path: str, root: str) -> str:
    """Resolve a potentially relative path against the repository root."""
    return path if os.path.isabs(path) else os.path.join(root, path)


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_vlm_clients(
    cfg: Dict[str, Any],
    *,
    root: str,
    profile_name: Optional[str] = None,
    vlm_url: Optional[str] = None,
    model: Optional[str] = None,
    executor_url: Optional[str] = None,
    executor_model: Optional[str] = None,
) -> Tuple[VLMClient, Optional[VLMClient]]:
    """Build Perceptor (and optional separate Executor) VLMClient instances from benchmark config."""
    pname = profile_name or cfg.get("default_profile", "qwen3_vl_32b")
    profile = cfg["model_profiles"][pname]

    perc_d = dict(profile["perceptor"])
    if vlm_url:
        perc_d["base_url"] = vlm_url
    if model:
        perc_d["model"] = model
    if perc_d.get("cache_dir"):
        perc_d["cache_dir"] = resolve_path(perc_d["cache_dir"], root)
    perceptor = VLMClient(VLMConfig(**perc_d))

    executor: Optional[VLMClient] = None
    if profile.get("executor") or executor_url or executor_model:
        exec_d = dict(profile.get("executor") or perc_d)
        if executor_url:
            exec_d["base_url"] = executor_url
        if executor_model:
            exec_d["model"] = executor_model
        if exec_d.get("cache_dir"):
            exec_d["cache_dir"] = resolve_path(exec_d["cache_dir"], root)
        executor = VLMClient(VLMConfig(**exec_d))

    return perceptor, executor


def agents_need_encoder(
    agent_names: Sequence[str],
    budget_cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    """Determine whether any requested agent requires or benefits from a vision encoder."""
    budget_cfg = budget_cfg or {}
    for name in agent_names:
        cls = get_agent_cls(name)
        if getattr(cls, "requires_encoder", False) or getattr(cls, "optional_encoder", False):
            return True
        if name == "giant" and budget_cfg.get("giant", {}).get("enable_conch", False):
            return True
    return False


def build_encoder_from_config(
    cfg: Dict[str, Any],
    *,
    encoder_key: Optional[str] = None,
    device_override: Optional[str] = None,
) -> BaseVisionEncoder:
    """Instantiate a registered vision/vision-language encoder from config."""
    key = encoder_key or cfg.get("default_encoder", "plip")
    enc_cfg = dict(cfg["encoders"][key])
    if device_override:
        enc_cfg["device"] = device_override
    enc_name = enc_cfg.pop("name")
    return create_encoder(enc_name, **enc_cfg)


def load_dataset_from_config(
    cfg: Dict[str, Any],
    *,
    root: str,
    dataset_loader: Optional[str] = None,
    questions_file: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Tuple[List[VQASample], str]:
    """Load VQA samples through the unified dataset registry."""
    ds_cfg = dict(cfg["dataset"])
    loader = (
        dataset_loader
        or ds_cfg.pop("loader", None)
        or (ds_cfg["name"] if ds_cfg.get("name") in DATASET_REGISTRY else "wsi_vqa")
    )
    ds_cfg.pop("name", None)

    q_raw = questions_file or ds_cfg.get("questions_file")
    if q_raw:
        ds_cfg["questions_file"] = resolve_path(q_raw, root)
    if max_samples is not None and max_samples > 0:
        ds_cfg["max_samples"] = max_samples

    samples = load_dataset(loader, **ds_cfg)
    return samples, str(ds_cfg.get("questions_file", loader))
