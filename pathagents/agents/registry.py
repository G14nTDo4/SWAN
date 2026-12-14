"""Agent Registry: load any training-free pathology agent via a single unified API."""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from pathagents.agents.base import BasePathologyAgent
from pathagents.core.registry import Registry
from pathagents.encoders.registry import BaseVisionEncoder
from pathagents.llm.vllm_client import VLMClient

AGENT_REGISTRY: Registry[Type[BasePathologyAgent]] = Registry("agent", set_attr="name")

register_agent = AGENT_REGISTRY.register
get_agent_cls = AGENT_REGISTRY.get
list_agents = AGENT_REGISTRY.list


def create_agent(
    name: str,
    *,
    vlm: VLMClient,
    executor_vlm: Optional[VLMClient] = None,
    encoder: Optional[BaseVisionEncoder] = None,
    config: Optional[Dict[str, Any]] = None,
) -> BasePathologyAgent:
    return AGENT_REGISTRY.create(
        name,
        vlm=vlm,
        executor_vlm=executor_vlm,
        encoder=encoder,
        config=config,
    )
