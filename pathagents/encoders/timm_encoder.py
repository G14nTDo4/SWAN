"""Native timm-based pathology patch encoder (replaces TRIDENT encoder adapter with zero TRIDENT dependency)."""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import create_transform, resolve_model_data_config

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder


@register_encoder("timm")
class TimmVisionEncoder(BaseVisionEncoder):
    """Load any timm-compatible pathology foundation model (e.g. UNI, Virchow, Phikon, ResNet) natively."""

    supports_text = False

    def __init__(
        self,
        model_name: str = "vit_large_patch16_224",
        ckpt_path: Optional[str] = None,
        device: str = "cuda:0",
        img_size: Optional[int] = None,
        use_bf16: bool = True,
    ):
        self.name = f"timm_{model_name.replace('/', '_')}"
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.use_bf16 = bool(use_bf16 and self.device.startswith("cuda"))

        kwargs = {"pretrained": ckpt_path is None, "num_classes": 0}
        if img_size is not None:
            kwargs["img_size"] = img_size
        self.model = timm.create_model(model_name, **kwargs)
        if ckpt_path:
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state, strict=False)
        self.model = self.model.to(self.device).eval()

        data_cfg = resolve_model_data_config(self.model)
        if img_size is not None:
            data_cfg["input_size"] = (3, img_size, img_size)
        self.transforms = create_transform(**data_cfg, is_training=False)
        self.embed_dim = int(getattr(self.model, "num_features", 768))
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(images), batch_size):
                batch = torch.stack(
                    [self.transforms(img.convert("RGB")) for img in images[i : i + batch_size]],
                    dim=0,
                ).to(self.device)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.use_bf16,
                ):
                    emb = self.model(batch)
                if emb.ndim > 2:
                    emb = emb.mean(dim=1)
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        out = np.concatenate(feats, axis=0).astype(np.float32)
        self.embed_dim = out.shape[1]
        return out
