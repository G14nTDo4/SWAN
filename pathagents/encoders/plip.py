"""HuggingFace CLIP vision-language encoders (PLIP, PathGen-CLIP-L, and generic HF CLIP)."""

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
DEFAULT_PATHGEN_CLIP_L_CKPT = os.environ.get(
    "PATHGEN_CLIP_L_CKPT", "jamessyx/pathgenclip-vit-large-patch14-hf"
)


@register_encoder("hf_clip")
class HFCLIPEncoder(BaseVisionEncoder):
    """Generic HuggingFace CLIP vision-language encoder supporting image and text retrieval."""

    name = "hf_clip"
    embed_dim = 512
    supports_text = True

    def __init__(self, ckpt_path: str = DEFAULT_PLIP_CKPT, device: str = "cuda:0"):
        self.ckpt_path = ckpt_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(ckpt_path)
        self.model = CLIPModel.from_pretrained(ckpt_path).to(self.device).eval()
        self.embed_dim = int(getattr(self.model.config, "projection_dim", self.embed_dim))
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


@register_encoder("plip")
class PLIPEncoder(HFCLIPEncoder):
    """Pathology Language-Image Pretraining (PLIP) vision-language encoder (512-dim)."""

    name = "plip"
    embed_dim = 512
    supports_text = True

    def __init__(self, ckpt_path: str = DEFAULT_PLIP_CKPT, device: str = "cuda:0"):
        super().__init__(ckpt_path=ckpt_path, device=device)


@register_encoder("pathgen_clip_l")
class PathGenCLIPLargeEncoder(HFCLIPEncoder):
    """PathGen-CLIP-L (ViT-L/14-336) pathology vision-language encoder (768-dim)."""

    name = "pathgen_clip_l"
    embed_dim = 768
    supports_text = True

    def __init__(self, ckpt_path: str = DEFAULT_PATHGEN_CLIP_L_CKPT, device: str = "cuda:0"):
        super().__init__(ckpt_path=ckpt_path, device=device)
