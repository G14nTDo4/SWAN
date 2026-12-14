"""Unified Vision / Vision-Language Encoder Registry (PLIP, CONCH, timm foundation models)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Type

import numpy as np
from PIL import Image

from pathagents.core.registry import Registry


class BaseVisionEncoder(ABC):
    """Common interface for patch/text embeddings shared across agents."""

    name: str = "base"
    embed_dim: int = 512
    supports_text: bool = False

    @abstractmethod
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        raise NotImplementedError(f"Encoder '{self.name}' does not support text encoding.")


ENCODER_REGISTRY: Registry[Type[BaseVisionEncoder]] = Registry("encoder", set_attr="name")

register_encoder = ENCODER_REGISTRY.register
get_encoder_cls = ENCODER_REGISTRY.get
list_encoders = ENCODER_REGISTRY.list


def create_encoder(name: str, **kwargs) -> BaseVisionEncoder:
    return ENCODER_REGISTRY.create(name, **kwargs)
