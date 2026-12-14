"""PLIP vision-language encoder backed by local HuggingFace CLIP checkpoint."""

from __future__ import annotations

import os
import threading
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder


DEFAULT_PLIP_CKPT = os.environ.get("PLIP_CKPT", "vinid/plip")


@register_encoder("plip")
class PLIPEncoder(BaseVisionEncoder):
    """Pathology Language-Image Pretraining (PLIP) encoder for image/text retrieval."""

    name = "plip"
    embed_dim = 512
    supports_text = True

    def __init__(self, ckpt_path: str = DEFAULT_PLIP_CKPT, device: str = "cuda:0"):
        self.ckpt_path = ckpt_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(ckpt_path)
        self.model = CLIPModel.from_pretrained(ckpt_path).to(self.device).eval()
        self.embed_dim = int(getattr(self.model.config, "projection_dim", 512))
        self._lock = threading.Lock()

    @staticmethod
    def _unwrap_tensor(out) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out[0]

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(images), batch_size):
                batch = [img.convert("RGB") for img in images[i : i + batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                emb = self._unwrap_tensor(self.model.get_image_features(**inputs))
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inputs = self.processor(
                    text=batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                emb = self._unwrap_tensor(self.model.get_text_features(**inputs))
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)
