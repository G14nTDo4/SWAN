"""Dataset Registry: load any pathology VQA/benchmark dataset via a single unified API."""

from __future__ import annotations

from typing import Callable, List

from pathagents.core.registry import Registry
from pathagents.core.types import VQASample

DATASET_REGISTRY: Registry[Callable[..., List[VQASample]]] = Registry("dataset")

register_dataset = DATASET_REGISTRY.register
get_dataset_loader = DATASET_REGISTRY.get
list_datasets = DATASET_REGISTRY.list


def load_dataset(name: str, **kwargs) -> List[VQASample]:
    """Instantiate and run a registered dataset loader returning List[VQASample]."""
    return DATASET_REGISTRY.create(name, **kwargs)
