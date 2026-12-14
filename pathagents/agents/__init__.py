"""Expose all registered training-free pathology agents."""

from pathagents.agents.base import BasePathologyAgent
from pathagents.agents.registry import AGENT_REGISTRY, create_agent, get_agent_cls, list_agents, register_agent

# Import agent implementations to populate the global registry
from pathagents.agents import baseline  # noqa: F401
from pathagents.agents.pathagent import agent as _pathagent  # noqa: F401
from pathagents.agents.pathnavigate import agent as _pathnavigate  # noqa: F401
from pathagents.agents.beacon import agent as _beacon  # noqa: F401
from pathagents.agents.slidebank import agent as _slidebank  # noqa: F401
from pathagents.agents.giant import agent as _giant  # noqa: F401
from pathagents.agents.bayespath import agent as _bayespath  # noqa: F401

__all__ = [
    "AGENT_REGISTRY",
    "BasePathologyAgent",
    "register_agent",
    "get_agent_cls",
    "create_agent",
    "list_agents",
]
