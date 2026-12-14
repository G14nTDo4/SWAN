"""CONCH v1 vision-language encoder backed by local CONCH repository & checkpoint."""

from __future__ import annotations

import os
import sys
import threading
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder

DEFAULT_CONCH_ROOT = os.environ.get("CONCH_ROOT", "/path/to/CONCH")
DEFAULT_CONCH_CKPT = os.environ.get("CONCH_CKPT", "/path/to/CONCH/ckpt/pytorch_model.bin")


@register_encoder("conch")
class CONCHEncoder(BaseVisionEncoder):
    """CONCH (CONtrastive learning from Captions for Histopathology) vision-language encoder."""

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
