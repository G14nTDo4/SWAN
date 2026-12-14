"""CONCH v1 (vision-language, 512-dim) and CONCH v1.5 (vision, 768-dim) encoders."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder

DEFAULT_CONCH_ROOT = os.environ.get("CONCH_ROOT", "/path/to/CONCH")
DEFAULT_CONCH_CKPT = os.environ.get("CONCH_CKPT", "/path/to/CONCH/ckpt/pytorch_model.bin")
DEFAULT_TITAN_PATH = os.environ.get("TITAN_CKPT", "MahmoodLab/TITAN")


@register_encoder("conch")
class CONCHEncoder(BaseVisionEncoder):
    """CONCH v1 (CONtrastive learning from Captions for Histopathology) vision-language encoder."""

    name = "conch"
    embed_dim = 512
    supports_text = True

    def __init__(
        self,
        ckpt_path: str = DEFAULT_CONCH_CKPT,
        conch_root: str = DEFAULT_CONCH_ROOT,
        model_cfg: str = "conch_ViT-B-16",
        device: str = "cuda:0",
    ):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"CONCH checkpoint not found: {ckpt_path}")
        if os.path.isdir(conch_root) and conch_root not in sys.path:
            sys.path.insert(0, conch_root)

        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

        self.ckpt_path = ckpt_path
        self.conch_root = conch_root
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = create_model_from_pretrained(
            model_cfg, checkpoint_path=ckpt_path
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = get_tokenizer()
        self._tokenize = tokenize
        self.embed_dim = 512
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(images), batch_size):
                batch = torch.stack(
                    [self.preprocess(img.convert("RGB")) for img in images[i : i + batch_size]],
                    dim=0,
                ).to(self.device)
                emb = self.model.encode_image(batch, proj_contrast=True, normalize=True)
                feats.append(emb.float().cpu().numpy())
        out = np.concatenate(feats, axis=0).astype(np.float32)
        self.embed_dim = out.shape[1]
        return out

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                tokens = self._tokenize(texts=batch, tokenizer=self.tokenizer).to(self.device)
                emb = self.model.encode_text(tokens)
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        out = np.concatenate(feats, axis=0).astype(np.float32)
        self.embed_dim = out.shape[1]
        return out


@register_encoder("conch_v15")
class CONCHv15Encoder(BaseVisionEncoder):
    """CONCH v1.5 vision patch encoder (768-dim, 448x448 input) distributed with MahmoodLab/TITAN."""

    name = "conch_v15"
    embed_dim = 768
    supports_text = False

    def __init__(
        self,
        titan_path: str = DEFAULT_TITAN_PATH,
        ckpt_path: Optional[str] = None,
        device: str = "cuda:0",
        use_bf16: bool = True,
    ):
        self.titan_path = titan_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.use_bf16 = bool(use_bf16 and self.device.startswith("cuda"))

        local_bin = ckpt_path or (
            os.path.join(titan_path, "conch_v1_5_pytorch_model.bin")
            if os.path.isdir(titan_path)
            else None
        )
        local_py = (
            os.path.join(titan_path, "conch_v1_5.py") if os.path.isdir(titan_path) else None
        )

        if local_bin and os.path.isfile(local_bin) and local_py and os.path.isfile(local_py):
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(titan_path, trust_remote_code=True)
            conch_cfg = cfg.conch_config
            spec = importlib.util.spec_from_file_location("_swan_conch_v15_mod", local_py)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            trunk = mod.VisionTransformer(
                patch_size=conch_cfg.patch_size,
                embed_dim=conch_cfg.context_dim,
                depth=conch_cfg.depth,
                num_heads=conch_cfg.num_heads,
                mlp_ratio=conch_cfg.mlp_ratio,
                qkv_bias=conch_cfg.qkv_bias,
                init_values=conch_cfg.init_values,
            )
            pooler = mod.AttentionalPooler(
                d_model=conch_cfg.embed_dim,
                context_dim=conch_cfg.context_dim,
                n_queries=conch_cfg.pooler_n_queries_contrast,
            )
            self.model = mod.EncoderWithAttentionalPooler(
                encoder=trunk,
                attn_pooler_contrast=pooler,
                embed_dim=conch_cfg.embed_dim,
            )
            state_dict = torch.load(local_bin, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=True)
            self.preprocess = T.Compose(
                [
                    T.Resize(448, interpolation=T.InterpolationMode.BILINEAR),
                    T.CenterCrop(448),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ]
            )
        else:
            from transformers import AutoModel

            titan = AutoModel.from_pretrained(titan_path, trust_remote_code=True)
            self.model, self.preprocess = titan.return_conch()

        self.model = self.model.to(self.device).eval()
        self.embed_dim = 768
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        feats = []
        with self._lock:
            for i in range(0, len(images), batch_size):
                batch = torch.stack(
                    [self.preprocess(img.convert("RGB")) for img in images[i : i + batch_size]],
                    dim=0,
                ).to(self.device)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.use_bf16,
                ):
                    emb = self.model(batch)
                emb = F.normalize(emb.float(), dim=-1)
                feats.append(emb.cpu().numpy())
        out = np.concatenate(feats, axis=0).astype(np.float32)
        self.embed_dim = out.shape[1]
        return out
