# SWAN Customization Guide (Quick Start)

Extend **SWAN** (`pathagents`) with custom **Agents**, **Encoders**, **VLM/LLM Backbones**, **Datasets**, or **WSI Readers** through unified registries and YAML configs.

---

## 1. Framework Overview & Cheat Sheet

Every component talks through clean interfaces and a single generic `Registry` (`pathagents/core/registry.py`):

```mermaid
flowchart LR
    D["Dataset (@register_dataset)"] --> A
    W["WSI Reader (@register_wsi_reader)"] --> E["SlideEnv"]
    C["Encoder (@register_encoder)"] --> E
    E --> A["Agent (@register_agent)"]
    V["VLM / LLM (benchmark.yaml)"] --> A
    A --> R["AgentResult / Eval & Viz"]
```

| What you want to add | Decorator / Config | Base Class / Return | Register Import In | Run / Verify |
| :--- | :--- | :--- | :--- | :--- |
| **New Agent** | `@register_agent("name")` | `BasePathologyAgent` | `pathagents/agents/__init__.py` | `--agents name` |
| **New Encoder** | `@register_encoder("name")` | `BaseVisionEncoder` | `pathagents/encoders/__init__.py` | `--encoder name` |
| **New VLM / LLM** | `configs/benchmark.yaml` | YAML config | — | `--profile name` |
| **New Dataset** | `@register_dataset("name")` | `List[VQASample]` | `pathagents/datasets/__init__.py` | `--dataset name` |
| **New WSI Reader** | `@register_wsi_reader("name")` | `BaseWSIReader` | `pathagents/wsi/__init__.py` | `wsi_backend: "name"` |

All four code registries share the same API: `@register_<kind>("name")`, `list_<kind>s()`, `get_<kind>_cls("name")`, and `create_<kind>("name", ...)` (or `load_dataset` / `open_wsi`).

---

## 2. Recipe 1: Add a Custom Pathology Agent

### Step 1 — Create `pathagents/agents/my_agent/agent.py`

Subclass `BasePathologyAgent` and implement `_solve(env, sample)`. Timing, token/image metering, and MCQ matching are handled automatically by `BasePathologyAgent.run()`.

```python
from __future__ import annotations
from typing import Any, Dict, List
import numpy as np

from pathagents.agents.base import BasePathologyAgent
from pathagents.agents.registry import register_agent
from pathagents.core.types import ROI, StepRecord, VQASample
from pathagents.env.slide_env import SlideEnv


@register_agent("my_agent")
class MyPathologyAgent(BasePathologyAgent):
    requires_encoder = True  # Set False if your agent only uses thumbnails/VLM

    def _solve(self, env: SlideEnv, sample: VQASample) -> Dict[str, Any]:
        top_k = int(self.config.get("top_k", 3))

        # 1. Get cached 5x tissue patch embeddings (shared across all agents)
        grid = env.get_patch_embeddings(self.encoder, mag=5.0, patch_size=512)
        q_emb = self.encoder.encode_texts([sample.question])[0]
        top_idxs = np.argsort(-(grid.embeddings @ q_emb))[:top_k].tolist()

        # 2. Zoom to 20x centered on each selected patch & perceive with VLM
        evidence: List[str] = []
        visited_rois: List[ROI] = []
        for idx in top_idxs:
            img, hi_roi = env.read_centered_roi(grid.to_roi(idx), target_mag=20.0, out_size=512)
            desc = self.perceive_patch(img, hi_roi, sample)  # Uses self.perceptor
            evidence.append(f"- [({hi_roi.x},{hi_roi.y}) 20x] {desc}")
            visited_rois.append(hi_roi)

        # 3. Synthesize final slide-level answer (uses self.executor)
        out = self.synthesize_final_answer("\n".join(evidence), sample, magnification=20.0)
        return {
            "pred_answer": out["answer"],
            "explanation": out["explanation"],
            "visited_rois": visited_rois,
            "trajectory": [
                StepRecord(step=1, stage="retrieve_and_read", action="conclude", rois=visited_rois)
            ],
        }
```

> **Perceptor vs. Executor**: Send image calls to `self.perceptor` and text-only reasoning to `self.executor`. In single-VLM profiles they point to the same model automatically; in dual-model profiles (e.g. `Patho-R1-7B` + `Qwen3-14B`) they route to separate servers automatically.

**Handy `SlideEnv` methods you can call inside `_solve()`:**

| Method | What it does |
| :--- | :--- |
| `env.get_thumbnail(size=1024)` | Cached square RGB thumbnail for overview inference |
| `env.get_patch_embeddings(encoder, mag=5.0, patch_size=512)` | Cached tissue grid + L2-normalized patch embeddings |
| `env.read_centered_roi(roi, target_mag=20.0, out_size=512)` | High-mag crop centered on a coarse ROI (bounds-safe) |
| `env.read_sub_patches(parent_roi, target_mag=20.0)` | Tile a parent ROI into higher-magnification sub-patches |
| `env.read_patches_batch(coords, mag=5.0, patch_size=512)` | Multi-threaded batch patch reader |

### Step 2 — Import it in `pathagents/agents/__init__.py`

```python
from pathagents.agents.my_agent import agent as _my_agent  # noqa: F401
```

### Step 3 — (Optional) Add budget defaults in `configs/benchmark.yaml` & run

```yaml
budgets:
  unified:
    my_agent:
      top_k: 4
```

```bash
python scripts/run_single.py --profile qwen3_vl_4b --encoder conch --agents my_agent --sample-idx 0
```

---

## 3. Recipe 2: Add a Custom Vision / VLM Encoder

### Step 1 — Create `pathagents/encoders/my_encoder.py`

Return **L2-normalized `float32`** NumPy arrays of shape `(N, D)`. Implement `encode_texts` if `supports_text = True`.

```python
from __future__ import annotations
from typing import List
import numpy as np
from PIL import Image

from pathagents.encoders.registry import BaseVisionEncoder, register_encoder


@register_encoder("my_encoder")
class MyEncoder(BaseVisionEncoder):
    embed_dim = 512
    supports_text = True  # False for vision-only encoders (e.g., UNI / Virchow)

    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        self.device = device
        # Load your model / tokenizer here

    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        feats = ...  # shape (len(images), embed_dim), float32
        feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        return feats.astype(np.float32)

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        feats = ...  # shape (len(texts), embed_dim), float32
        feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        return feats.astype(np.float32)
```

### Step 2 — Import in `pathagents/encoders/__init__.py` & add to `configs/benchmark.yaml`

```python
from pathagents.encoders import conch, plip, timm_encoder, my_encoder  # noqa: F401
```

```yaml
encoders:
  my_encoder:
    name: "my_encoder"
    ckpt_path: "/path/to/weights.bin"
    device: "cuda:0"
```

> **Tip**: Any `timm`-compatible backbone (UNI, Virchow, Phikon, ResNet) can be configured directly in YAML using `name: "timm"` with `model_name` and `ckpt_path`.

---

## 4. Recipe 3: Add a Custom VLM / LLM Backbone (YAML Config)

`VLMClient` talks to any OpenAI-compatible endpoint (local **vLLM**, SGLang, Ollama, or cloud API). Just add a profile to `configs/benchmark.yaml`:

```yaml
model_profiles:
  my_dual_setup:
    perceptor:
      base_url: "http://127.0.0.1:8000/v1"
      model: "My-Pathology-VLM"
      api_key: "EMPTY"
      temperature: 0.0
      max_tokens: 768
      cache_dir: "outputs/cache/vlm"
    executor: null  # Set a second server block here to separate reasoning LLM from VLM
```

Run immediately with `--profile my_dual_setup`.

---

## 5. Recipe 4: Add a Custom Dataset

### Step 1 — Create `pathagents/datasets/my_dataset.py`

Return a `List[VQASample]`. Leave `choices=[]` for open-ended VQA or supply a list of strings for multiple-choice benchmarks.

```python
from __future__ import annotations
import json
from typing import List, Optional

from pathagents.core.types import VQASample
from pathagents.datasets.registry import register_dataset


@register_dataset("my_dataset")
def load_my_dataset(
    questions_file: str,
    slide_dir: str = "",
    max_samples: Optional[int] = None,
) -> List[VQASample]:
    with open(questions_file, "r", encoding="utf-8") as f:
        rows = json.load(f)
    samples = [
        VQASample(
            sample_id=row["id"],
            slide_id=row["slide_id"],
            slide_path=row["slide_path"],
            question=row["question"],
            choices=row.get("choices", []),
            ground_truth=row.get("answer", ""),
            question_type=row.get("type", "morphology"),
        )
        for row in rows
    ]
    return samples[:max_samples] if max_samples else samples
```

### Step 2 — Import in `pathagents/datasets/__init__.py` & run

```python
from pathagents.datasets import my_dataset  # noqa: F401
```

```bash
python scripts/run_benchmark.py --dataset my_dataset --questions-file path/to/data.json
```

---

## 6. Recipe 5: Add a Custom WSI Reader

Need a specialized format (e.g., DICOM-WSI, Zarr, Bio-Formats)? Subclass `BaseWSIReader` and register it with `@register_wsi_reader("my_reader")`:

```python
from __future__ import annotations
from typing import Tuple, Union
import numpy as np
from PIL import Image

from pathagents.wsi.reader import BaseWSIReader, ReadMode, register_wsi_reader


@register_wsi_reader("my_reader")
class MyWSIReader(BaseWSIReader):
    def __init__(self, slide_path: str, mpp=None, default_mpp: float = 0.25):
        super().__init__(slide_path, mpp=mpp, default_mpp=default_mpp)
        # Populate self.width, self.height, self.level_count,
        # self.level_dimensions, self.level_downsamples, self.mpp, self.mag

    def read_region(
        self, location: Tuple[int, int], level: int, size: Tuple[int, int], read_as: ReadMode = "pil"
    ) -> Union[Image.Image, np.ndarray]:
        rgb = ...  # (H, W, 3) uint8 RGB array
        return rgb if read_as == "numpy" else Image.fromarray(rgb)

    def get_thumbnail(self, max_size: Tuple[int, int]) -> Image.Image:
        ...

    def close(self) -> None:
        ...
```

Import it in `pathagents/wsi/__init__.py`, then set `slide_env.wsi_backend: "my_reader"` in `configs/benchmark.yaml` (or call `open_wsi(path, backend="my_reader")`).

---

## 7. Extending Metrics & Visualization

- **Custom Metrics**: Edit `compute_agent_summary()` in `pathagents/eval/metrics.py`—every agent's per-sample JSONL record already contains `pred_answer`, `ground_truth`, `is_correct`, `trajectory`, `visited_rois`, `usage`, and custom `metadata`.
- **Custom Trajectory Plots**: Edit `render_trajectory_overlay()` or `render_multi_agent_comparison()` in `pathagents/viz/trajectory.py` (reads the exact same `AgentResult.to_dict()` schema).

---

## 8. Quick Verification

Run the built-in smoke test after adding any module:

```bash
python tests/test_framework.py
python scripts/run_single.py --help   # Confirm your new agent/encoder/dataset appears in Available list
```
