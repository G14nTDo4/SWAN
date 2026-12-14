"""Unified OpenAI-compatible VLM/LLM client targeting local vLLM servers (single & multi-turn)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from openai import OpenAI
from PIL import Image

from pathagents.core.json_utils import parse_json_loose
from pathagents.core.types import UsageStats


@dataclass
class VLMConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen3-VL-32B-Instruct"
    api_key: str = "EMPTY"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    timeout: float = 180.0
    max_retries: int = 3
    image_format: str = "JPEG"
    jpeg_quality: int = 90
    max_image_size: Optional[int] = None
    cache_dir: Optional[str] = None
    enable_thinking: bool = False


def encode_pil_to_data_url(
    image: Image.Image,
    *,
    max_size: Optional[int] = None,
    image_format: str = "JPEG",
    jpeg_quality: int = 90,
) -> str:
    """Convert PIL Image to base64 data URL with optional resizing."""
    img = image.convert("RGB")
    if max_size is not None and max(img.size) > max_size:
        img = img.copy()
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    fmt = image_format.upper()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _count_images_in_messages(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += 1
    return total


class VLMClient:
    """Thin, metered, cache-aware OpenAI-compatible client for local vLLM (single- & multi-turn)."""

    def __init__(self, config: VLMConfig):
        self.config = config
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
        )
        self._local = threading.local()
        if config.cache_dir:
            os.makedirs(config.cache_dir, exist_ok=True)

    @property
    def _active_usage(self) -> Optional[UsageStats]:
        return getattr(self._local, "usage", None)

    def bind_usage(self, usage: Optional[UsageStats]) -> None:
        self._local.usage = usage

    def health_check(self) -> List[str]:
        """Return list of served model IDs from the vLLM endpoint."""
        models = self.client.models.list()
        return [m.id for m in models.data]

    def _cache_path(self, payload: Dict[str, Any]) -> Optional[str]:
        if not self.config.cache_dir:
            return None
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return os.path.join(self.config.cache_dir, f"{digest}.json")

    def build_multimodal_user_content(
        self,
        text: str,
        images: Optional[List[Image.Image]] = None,
        *,
        max_image_size: Optional[int] = None,
    ) -> Union[str, List[Dict[str, Any]]]:
        if not images:
            return text
        eff_size = max_image_size if max_image_size is not None else self.config.max_image_size
        content: List[Dict[str, Any]] = []
        for img in images:
            data_url = encode_pil_to_data_url(
                img,
                max_size=eff_size,
                image_format=self.config.image_format,
                jpeg_quality=self.config.jpeg_quality,
            )
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({"type": "text", "text": text})
        return content

    def chat_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
        new_images_count: Optional[int] = None,
    ) -> str:
        """Execute a multi-turn text or multimodal chat completion against local vLLM."""
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens
        num_images = new_images_count if new_images_count is not None else _count_images_in_messages(messages)

        extra_body: Dict[str, Any] = {}
        # Only pass enable_thinking=False for Qwen3 family models that support it cleanly
        model_low = self.config.model.lower()
        if not self.config.enable_thinking and "qwen3" in model_low:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}

        cache_payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temp,
            "top_p": self.config.top_p,
            "max_tokens": max_tok,
            "extra_body": extra_body,
        }
        cache_file = self._cache_path(cache_payload) if use_cache else None
        if cache_file and os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if self._active_usage is not None:
                self._active_usage.add_call(
                    num_images=num_images,
                    prompt_tokens=cached.get("prompt_tokens", 0),
                    completion_tokens=cached.get("completion_tokens", 0),
                    latency_sec=0.0,
                    cached=True,
                )
            return str(cached.get("text", ""))

        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    temperature=temp,
                    top_p=self.config.top_p,
                    max_tokens=max_tok,
                    extra_body=extra_body or None,
                )
                latency = time.perf_counter() - t0
                text = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

                if self._active_usage is not None:
                    self._active_usage.add_call(
                        num_images=num_images,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        latency_sec=latency,
                        cached=False,
                    )

                if cache_file:
                    tmp_path = cache_file + f".tmp.{os.getpid()}.{threading.get_ident()}"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "text": text,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "latency_sec": latency,
                            },
                            f,
                            ensure_ascii=False,
                        )
                    os.replace(tmp_path, cache_file)

                return text
            except Exception as err:
                last_err = err
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
                else:
                    raise RuntimeError(
                        f"vLLM chat failed ({self.config.model} @ {self.config.base_url}) "
                        f"after {self.config.max_retries} attempts: {last_err}"
                    ) from last_err

        raise RuntimeError(f"vLLM chat failed: {last_err}")

    def chat(
        self,
        *,
        system_prompt: Optional[str] = None,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_image_size: Optional[int] = None,
        use_cache: bool = True,
    ) -> str:
        """Execute a single-turn text or multimodal chat completion against local vLLM."""
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": self.build_multimodal_user_content(
                    user_prompt, images=images, max_image_size=max_image_size
                ),
            }
        )
        return self.chat_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=use_cache,
            new_images_count=len(images) if images else 0,
        )

    def chat_json(
        self,
        *,
        system_prompt: Optional[str] = None,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_image_size: Optional[int] = None,
        retries: int = 1,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Call chat() and parse a JSON dictionary, retrying once with a stricter reminder if needed."""
        raw = self.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=images,
            temperature=temperature,
            max_tokens=max_tokens,
            max_image_size=max_image_size,
        )
        parsed = parse_json_loose(raw)
        if parsed is not None or retries <= 0:
            return raw, parsed

        retry_prompt = (
            user_prompt
            + "\n\nIMPORTANT: Return ONLY a single valid JSON object with no markdown fences or extra commentary."
        )
        raw2 = self.chat(
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
            images=images,
            temperature=0.0,
            max_tokens=max_tokens,
            max_image_size=max_image_size,
            use_cache=False,
        )
        return raw2, parse_json_loose(raw2)

    def chat_messages_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: int = 1,
        new_images_count: Optional[int] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Multi-turn variant of chat_json()."""
        raw = self.chat_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            new_images_count=new_images_count,
        )
        parsed = parse_json_loose(raw)
        if parsed is not None or retries <= 0:
            return raw, parsed

        retry_msgs = list(messages) + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": "IMPORTANT: Your previous response was not valid JSON. Return ONLY a single valid JSON object matching the requested schema.",
            },
        ]
        raw2 = self.chat_messages(
            retry_msgs,
            temperature=0.0,
            max_tokens=max_tokens,
            use_cache=False,
            new_images_count=0,
        )
        return raw2, parse_json_loose(raw2)
