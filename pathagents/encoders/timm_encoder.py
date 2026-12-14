"""timm-based pathology patch encoders: generic `timm`, Prov-GigaPath, Virchow v1, and Virchow2."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import create_transform, resolve_model_data_config

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder

DEFAULT_GIGAPATH_CKPT = os.environ.get("GIGAPATH_CKPT", "")
DEFAULT_VIRCHOW_CKPT = os.environ.get("VIRCHOW_CKPT", "")
DEFAULT_VIRCHOW2_CKPT = os.environ.get("VIRCHOW2_CKPT", "")


def _load_state_dict_file(ckpt_path: str) -> Dict[str, Any]:
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(ckpt_path, device="cpu")
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


def _resolve_checkpoint_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        for fname in ("model.safetensors", "pytorch_model.bin"):
            cand = os.path.join(path, fname)
            if os.path.isfile(cand):
                return cand
    return None


@register_encoder("timm")
class TimmVisionEncoder(BaseVisionEncoder):
    """Load any timm-compatible pathology vision encoder (e.g., UNI, Virchow, GigaPath, Phikon)."""

    supports_text = False

    def __init__(
        self,
        model_name: str = "vit_large_patch16_224",
        ckpt_path: Optional[str] = None,
        device: str = "cuda:0",
        img_size: Optional[int] = None,
        use_bf16: bool = True,
        model_kwargs: Optional[Dict[str, Any]] = None,
        data_cfg_override: Optional[Dict[str, Any]] = None,
        pooling: str = "default",
        encoder_name: Optional[str] = None,
    ):
        self.name = encoder_name or f"timm_{model_name.replace('/', '_').replace(':', '_')}"
        self.model_name = model_name
        self.pooling = pooling
        self.device = device if torch.cuda.is_available() else "cpu"
        self.use_bf16 = bool(use_bf16 and self.device.startswith("cuda"))

        resolved_ckpt = _resolve_checkpoint_file(ckpt_path)
        kwargs: Dict[str, Any] = {
            "pretrained": resolved_ckpt is None and not ckpt_path,
            "num_classes": 0,
        }
        if img_size is not None:
            kwargs["img_size"] = img_size
        if model_kwargs:
            kwargs.update(model_kwargs)

        self.model = timm.create_model(model_name, **kwargs)
        if resolved_ckpt:
            state = _load_state_dict_file(resolved_ckpt)
            self.model.load_state_dict(state, strict=True)
        elif ckpt_path:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        self.model = self.model.to(self.device).eval()

        data_cfg = resolve_model_data_config(self.model)
        if img_size is not None:
            data_cfg["input_size"] = (3, img_size, img_size)
        if data_cfg_override:
            data_cfg.update(data_cfg_override)
        self.transforms = create_transform(**data_cfg, is_training=False)

        base_dim = int(getattr(self.model, "num_features", 768))
        self.embed_dim = base_dim * 2 if pooling.startswith("cls_mean_patch") else base_dim
        self._lock = threading.Lock()

    def _pool_output(self, emb: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls_mean_patch" and emb.ndim == 3:
            return torch.cat([emb[:, 0], emb[:, 1:].mean(dim=1)], dim=-1)
        if self.pooling == "cls_mean_patch_reg4" and emb.ndim == 3:
            return torch.cat([emb[:, 0], emb[:, 5:].mean(dim=1)], dim=-1)
        if emb.ndim > 2:
            return emb.mean(dim=1)
        return emb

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
                    emb = self._pool_output(self.model(batch))
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        out = np.concatenate(feats, axis=0).astype(np.float32)
        self.embed_dim = out.shape[1]
        return out


_IMAGENET_224_CFG: Dict[str, Any] = {
    "input_size": (3, 224, 224),
    "interpolation": "bicubic",
    "crop_pct": 1.0,
    "mean": (0.485, 0.456, 0.406),
    "std": (0.229, 0.224, 0.225),
}


@register_encoder("gigapath")
class ProvGigaPathEncoder(TimmVisionEncoder):
    """Prov-GigaPath tile encoder (1536-dim, ViT-G/16, 224x224 input)."""

    name = "gigapath"
    embed_dim = 1536
    supports_text = False

    def __init__(
        self,
        ckpt_path: Optional[str] = DEFAULT_GIGAPATH_CKPT or None,
        device: str = "cuda:0",
        use_bf16: bool = True,
    ):
        resolved = _resolve_checkpoint_file(ckpt_path)
        if resolved:
            super().__init__(
                model_name="vit_giant_patch14_dinov2",
                ckpt_path=resolved,
                device=device,
                img_size=224,
                use_bf16=use_bf16,
                model_kwargs={
                    "in_chans": 3,
                    "patch_size": 16,
                    "embed_dim": 1536,
                    "depth": 40,
                    "num_heads": 24,
                    "init_values": 1e-5,
                    "mlp_ratio": 5.33334,
                    "global_pool": "token",
                },
                data_cfg_override=_IMAGENET_224_CFG,
                encoder_name="gigapath",
            )
        else:
            super().__init__(
                model_name="hf_hub:prov-gigapath/prov-gigapath",
                ckpt_path=None,
                device=device,
                use_bf16=use_bf16,
                encoder_name="gigapath",
            )


@register_encoder("virchow")
class VirchowEncoder(TimmVisionEncoder):
    """Paige Virchow v1 patch encoder (2560-dim = CLS + mean patch tokens)."""

    name = "virchow"
    embed_dim = 2560
    supports_text = False

    def __init__(
        self,
        ckpt_path: Optional[str] = DEFAULT_VIRCHOW_CKPT or None,
        device: str = "cuda:0",
        use_bf16: bool = True,
    ):
        from timm.layers import SwiGLUPacked

        resolved = _resolve_checkpoint_file(ckpt_path)
        if resolved:
            super().__init__(
                model_name="vit_huge_patch14_224",
                ckpt_path=resolved,
                device=device,
                img_size=224,
                use_bf16=use_bf16,
                model_kwargs={
                    "mlp_layer": SwiGLUPacked,
                    "act_layer": torch.nn.SiLU,
                    "init_values": 1e-5,
                    "mlp_ratio": 5.3375,
                    "global_pool": "",
                    "dynamic_img_size": True,
                },
                data_cfg_override=_IMAGENET_224_CFG,
                pooling="cls_mean_patch",
                encoder_name="virchow",
            )
        else:
            super().__init__(
                model_name="hf-hub:paige-ai/Virchow",
                ckpt_path=None,
                device=device,
                use_bf16=use_bf16,
                model_kwargs={"mlp_layer": SwiGLUPacked, "act_layer": torch.nn.SiLU},
                pooling="cls_mean_patch",
                encoder_name="virchow",
            )


@register_encoder("virchow2")
class Virchow2Encoder(TimmVisionEncoder):
    """Paige Virchow2 patch encoder (2560-dim = CLS + mean patch tokens skipping 4 register tokens)."""

    name = "virchow2"
    embed_dim = 2560
    supports_text = False

    def __init__(
        self,
        ckpt_path: Optional[str] = DEFAULT_VIRCHOW2_CKPT or None,
        device: str = "cuda:0",
        use_bf16: bool = True,
    ):
        from timm.layers import SwiGLUPacked

        resolved = _resolve_checkpoint_file(ckpt_path)
        if resolved:
            super().__init__(
                model_name="vit_huge_patch14_224",
                ckpt_path=resolved,
                device=device,
                img_size=224,
                use_bf16=use_bf16,
                model_kwargs={
                    "mlp_layer": SwiGLUPacked,
                    "act_layer": torch.nn.SiLU,
                    "init_values": 1e-5,
                    "reg_tokens": 4,
                    "mlp_ratio": 5.3375,
                    "global_pool": "",
                    "dynamic_img_size": True,
                },
                data_cfg_override=_IMAGENET_224_CFG,
                pooling="cls_mean_patch_reg4",
                encoder_name="virchow2",
            )
        else:
            super().__init__(
                model_name="hf-hub:paige-ai/Virchow2",
                ckpt_path=None,
                device=device,
                use_bf16=use_bf16,
                model_kwargs={"mlp_layer": SwiGLUPacked, "act_layer": torch.nn.SiLU},
                pooling="cls_mean_patch_reg4",
                encoder_name="virchow2",
            )
