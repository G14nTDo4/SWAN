<p align="center">
  <img src="docs/assets/swan_logo.png" alt="SWAN: Standardized WSI Agent Nexus" width="640" />
</p>


<h3 align="center">One framework to run, compare, and extend training-free pathology agents</h3>

<p align="center">
  <a href="https://github.com/G14nTDo4/SWAN/stargazers"><img src="https://img.shields.io/github/stars/G14nTDo4/SWAN?style=flat-square&logo=github&color=D6337C" alt="GitHub stars" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-7B2D9E?style=flat-square" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.9+-1B2A41?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Inference-local_vLLM-1B2A41?style=flat-square" alt="Local vLLM inference" />
  <a href="docs/CUSTOMIZATION_GUIDE.md"><img src="https://img.shields.io/badge/PRs-welcome-D6337C?style=flat-square" alt="PRs welcome" /></a>
</p>


<p align="center">
  <a href="#-quick-start">🚀 Quick Start</a> •
  <a href="#-included-methods">🤖 Methods</a> •
  <a href="#-supported-encoders">🔬 Encoders</a> •
  <a href="#-benchmark-results">📊 Results</a> •
  <a href="#-extend-swan">🧩 Extend</a> •
  <a href="#-citation">📝 Citation</a>
</p>


---

Pathology agents are hard to compare because each one ships with its own slide reader, encoder, VLM, and budget. **SWAN** (Python package: `pathagents`) runs them on the same whole-slide image (WSI) engine, encoders, and local vLLM backends.

SWAN overview: shared components feed six agents and a baseline, which produce comparable outputs.



## ✨ Highlights

- 🤖 **6 agents + 1 baseline** behind a single command-line interface.
- ⚖️ **Shared settings:** the same reader, encoder, model profile, and budget preset for every method.
- ⚡ **Fast patching:** 20x grid extraction takes about 5 ms per slide, using an integral image.
- 🖥️ **Runs locally:** the 4B profile fits on a single 24 GB GPU.
- 🧩 **Extensible:** add agents, encoders, datasets, and slide readers through registries.
- 🗺️ **Trajectory export:** see which regions each agent visited.

## 📰 News

- **2026-12-14**: Initial release of SWAN, with 7 methods and 7 named encoders.

## 🤖 Included Methods

| Registry Name  | Method             | Core Idea                                     |                          Reference                           | Encoder  |
| :------------- | :----------------- | :-------------------------------------------- | :----------------------------------------------------------: | :------: |
| `baseline`     | Thumbnail Baseline | Single pass over the slide thumbnail          |                              —                               |    No    |
| `giant`        | *GIANT*            | Iterative cropping guided by the VLM          |          [arXiv](https://arxiv.org/abs/2511.19652)           | Optional |
| `pathagent`    | *PathAgent*        | Navigate, perceive, then reflect and zoom     |        [ECCV 2026](https://arxiv.org/abs/2511.17052)         | Required |
| `pathnavigate` | *PathNavigate*     | Surprise-guided scan, search, and readout     |       [NeurIPS 2026](https://arxiv.org/abs/2605.23559)       | Required |
| `beacon`       | *BEACON*           | Picks patches by expected information gain    |          [arXiv](https://arxiv.org/abs/2608.05757)           | Required |
| `slidebank`    | *SlideBank*        | Reusable hierarchical evidence bank per slide |        [WACV 2027](https://arxiv.org/abs/2609.00342)         | Optional |
| `bayespath`    | *BayesPath*        | Reliability-aware Bayesian belief updates     |          [arXiv](https://arxiv.org/abs/2611.33935)           | Required |

> [!NOTE]
> These are implementations within the SWAN framework, and results may differ from the original papers. If you use a method, please also cite its paper. Corrections from the original authors are very welcome!

## 🧠 Model Profiles

| Profile (`--profile`) | Perceptor             | Executor   | GPUs in `serve_vllm.sh` |
| :-------------------- | :-------------------- | :--------- | :---------------------: |
| `qwen3_vl_4b`         | Qwen3-VL-4B-Instruct  | Same model |            1            |
| `pathor1_qwen3_14b`   | Patho-R1-7B           | Qwen3-14B  |            3            |
| `qwen3_vl_32b`        | Qwen3-VL-32B-Instruct | Same model |            4            |

## 🔬 Supported Encoders

<details>
<summary><b>Show all encoders</b> (PLIP, CONCH, PathGen-CLIP-L, CONCHv1.5, Prov-GigaPath, Virchow, Virchow2, ...)</summary>


<br>

SWAN loads patch and vision-language encoders via `create_encoder` (`pathagents/encoders/`). Gated models on HuggingFace require access requests.

| Patch Encoder      |    Modality     |  Dim   | Args                             | Link                                                         |                           License                            |
| :----------------- | :-------------: | :----: | :------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------: |
| **PLIP**           | Vision-Language |  512   | `--encoder plip`                 | [vinid/plip](https://huggingface.co/vinid/plip)              |                           Research                           |
| **CONCH**          | Vision-Language |  512   | `--encoder conch`                | [MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH)  | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **PathGen-CLIP-L** | Vision-Language |  768   | `--encoder pathgen_clip_l`       | [jamessyx/PathGen-CLIP-L](https://huggingface.co/jamessyx/pathgenclip-vit-large-patch14-hf) |  [CC-BY-2.0](https://creativecommons.org/licenses/by/2.0/)   |
| **CONCHv1.5**      |     Vision      |  768   | `--encoder conch_v15`            | [MahmoodLab/TITAN](https://huggingface.co/MahmoodLab/TITAN)  | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **Prov-GigaPath**  |     Vision      |  1536  | `--encoder gigapath`             | [prov-gigapath/prov-gigapath](https://huggingface.co/prov-gigapath/prov-gigapath) | 🔒 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)  |
| **Virchow**        |     Vision      |  2560  | `--encoder virchow`              | [paige-ai/Virchow](https://huggingface.co/paige-ai/Virchow)  | 🔒 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)  |
| **Virchow2**       |     Vision      |  2560  | `--encoder virchow2`             | [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **HF CLIP**        | Vision-Language | Custom | `create_encoder("hf_clip", ...)` | [transformers](https://huggingface.co/docs/transformers/model_doc/clip) |                        Model-specific                        |
| **timm**           |     Vision      | Custom | `create_encoder("timm", ...)`    | [timm](https://github.com/huggingface/pytorch-image-models)  |                        Model-specific                        |

</details>

## 📦 Installation

```bash
git clone https://github.com/G14nTDo4/SWAN.git
cd SWAN

conda create -n swan python=3.10 -y
conda activate swan

# System WSI libraries (Ubuntu/Debian)
sudo apt-get install -y libopenslide0 libvips

# Install core package (Python >= 3.9) and optional PyVips / vLLM
pip install -e .
pip install pyvips vllm
```

Update local slide/encoder paths in `configs/benchmark.yaml` (and model paths via `MODEL_PATH` / `PERC_MODEL` / `EXEC_MODEL` for `scripts/serve_vllm.sh`), then verify with `python tests/test_framework.py`.

## 🚀 Quick Start

### 1️⃣ Start Local vLLM Server(s)

```bash
# Single-GPU lightweight mode (Qwen3-VL-4B-Instruct on GPU 0)
bash scripts/serve_vllm.sh qwen3_vl_4b

# Decoupled Perceptor / Executor mode (Patho-R1-7B on GPU 0 + Qwen3-14B on GPUs 1,2)
bash scripts/serve_vllm.sh pathor1_qwen3_14b

# Strong unified 4-GPU mode (Qwen3-VL-32B-Instruct on GPUs 0-3)
bash scripts/serve_vllm.sh qwen3_vl_32b
```

### 2️⃣ Run Single-Sample Debug Across All 7 Methods (with CONCH)

```bash
python scripts/run_single.py \
  --profile qwen3_vl_4b \
  --encoder conch \
  --agents baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath \
  --sample-idx 0
```

### 3️⃣ Run Full Unified Benchmark

```bash
python scripts/run_benchmark.py \
  --profile pathor1_qwen3_14b \
  --encoder conch \
  --agents baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath \
  --budget unified \
  --workers 4 \
  --run-name wsi_vqa_mini30_pathor1_qwen14b_conch
```

## 📊 Benchmark Results

### 🎯 WSI-VQA subset

> [!IMPORTANT]
> These are early results on only **30 questions** ([wsi_vqa_mini30](configs/datasets/WSI_VQA_MINI30.md), 26 TCGA-BRCA slides), so one question is worth 3.33 points. Rankings change with the backbone and should not be read as conclusive.

Both tables use the `CONCH` encoder and `budget=unified`, with 10 questions per type: **Morph** (morphology), **Clin** (clinical), and **Other**.

**`Patho-R1-7B` + `Qwen3-14B`** (the baseline uses `Patho-R1-7B` only)

| Agent          |  Acc (%)  | Morph (%) | Clin (%) | Other (%) | Steps | Images |  Tokens  | Time (s) |
| :------------- | :-------: | :-------: | :------: | :-------: | :---: | :----: | :------: | :------: |
| `pathagent`    | **53.33** |   70.0    | **60.0** |   30.0    | 1.03  |  3.10  | 4,389.3  |  17.18   |
| `bayespath`    | **53.33** |   50.0    |   50.0   | **60.0**  | 3.63  |  3.63  | 5,027.5  |  33.81   |
| `pathnavigate` |   50.00   |   50.0    |   50.0   |   50.0    | 1.10  |  3.30  | 3,135.7  |  14.76   |
| `beacon`       |   50.00   |   50.0    |   50.0   |   50.0    | 1.10  |  3.43  | 5,104.9  |  17.83   |
| `giant`        |   46.67   |   60.0    |   40.0   |   40.0    | 1.73  |  1.73  | 12,120.1 |  17.48   |
| `slidebank`    |   43.33   | **80.0**  |   20.0   |   30.0    | 2.00  | 10.53  | 16,096.3 |  81.16   |
| `baseline`     |   43.33   |   60.0    | **60.0** |   10.0    | 1.00  |  1.00  | 1,697.6  |   3.90   |

**`Qwen3-VL-4B-Instruct`**

| Agent          |  Acc (%)  | Morph (%) | Clin (%) | Other (%) | Steps | Images |  Tokens  | Time (s) |
| :------------- | :-------: | :-------: | :------: | :-------: | :---: | :----: | :------: | :------: |
| `baseline`     | **40.00** |   40.0    |   30.0   | **50.0**  | 1.00  |  1.00  | 1,307.1  |   1.86   |
| `slidebank`    | **40.00** | **50.0**  |   30.0   |   40.0    | 2.00  |  8.50  | 11,378.7 |  42.64   |
| `pathnavigate` |   36.67   |   30.0    |   30.0   | **50.0**  | 1.20  |  3.60  | 3,036.9  |   9.62   |
| `beacon`       |   36.67   | **50.0**  |   10.0   | **50.0**  | 1.03  |  3.30  | 4,440.4  |  10.08   |
| `giant`        |   36.67   |   30.0    | **50.0** |   30.0    | 3.20  |  3.20  | 5,725.5  |   6.19   |
| `bayespath`    |   33.33   |   40.0    |   30.0   |   30.0    | 3.63  |  3.63  | 4,461.8  |  13.36   |
| `pathagent`    |   30.00   |   20.0    |   30.0   |   40.0    | 1.23  |  3.67  | 4,838.6  |  12.15   |

### ⚡ WSI I/O and patching vs. TRIDENT

Milliseconds, averaged over 5 TCGA `.svs` slides at 40x, with 8 threads:

| Engine               | Open+Thumb |   Seg    | 5x Grid | 20x Grid |   5x Read   | 20x (64)  |  **Total**   | **Speedup** |
| :------------------- | :--------: | :------: | :-----: | :------: | :---------: | :-------: | :----------: | :---------: |
| TRIDENT              |   722.5    |   44.2   |  146.4  | 6,433.9  |   2,408.9   |  1,090.3  | **10,846.1** |    1.00×    |
| **SWAN (OpenSlide)** |   575.8    | **27.8** |   2.8   | **4.2**  | **2,033.5** |   955.6   | **3,599.6**  |  **3.01×**  |
| **SWAN (PyVips)**    | **332.1**  |   44.1   | **1.7** |   4.9    |   2,096.0   | **557.3** | **3,036.0**  |  **3.57×**  |

Most of the gain comes from 20x grid extraction. Without that step, the speedup is 1.23× (OpenSlide) and 1.46× (PyVips). Reproduce it with `scripts/benchmark_wsi_engine.py`.

📄 More details are in the [full benchmark report](docs/PROJECT_REVIEW_REPORT.md).

## 🧩 Extend SWAN

| I want to add... | Use                                       |
| :--------------- | :---------------------------------------- |
| 🤖 An agent       | `@register_agent("name")`                 |
| 🔬 An encoder     | `@register_encoder("name")`               |
| 📚 A dataset      | `@register_dataset("name")`               |
| 🩻 A slide reader | `@register_wsi_reader("name")`            |
| 🧠 A VLM or LLM   | A new profile in `configs/benchmark.yaml` |

The [Customization Guide](docs/CUSTOMIZATION_GUIDE.md) has step-by-step recipes. Found a bug, or want your method included? [Open an issue](https://github.com/G14nTDo4/SWAN/issues) or send a pull request.

## 📝 Citation

If you find SWAN useful in your research, please consider citing:

```bibtex
@inproceedings{chen2026pathagent,
  title={Toward Interpretable Analysis of Whole-slide Pathology Images via Large Language Model-based Agentic Reasoning},
  author={Jingyun Chen and Linghan Cai and Zhikang Wang and Yi Huang and Songhan Jiang and Shenjin Huang and Hongpeng Wang and Yongbing Zhang},
  booktitle={European Conference on Computer Vision},
  year={2026},
  organization={Springer}
}
```

## 🤝 Contact and Collaboration

Interested in collaborating, or have ideas for extending SWAN? Please open an issue or submit a pull request, or contact Jingyun Chen(03chenjingyun@gmail.com) and Linghan Cai(ceilinghans@gmail.com).

## 📜 License

SWAN is released under the [Apache License 2.0](LICENSE). Model and encoder weights keep their own licenses.

<p align="center">⭐ If SWAN helps your research, a star helps others find it.</p>
