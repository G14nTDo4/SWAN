<p align="center">
  <img src="docs/assets/swan_logo.png" alt="SWAN: Standardized WSI Agent Nexus" width="640" />
</p>

# SWAN: Standardized WSI Agent Nexus

A unified research and benchmarking framework for **training-free whole-slide image (WSI) pathology agents** (Python package: `pathagents`), built on a multi-backend **PyVips / OpenSlide WSI engine** (`pathagents.wsi`), **PLIP / CONCH / timm encoders**, and **local vLLM inference** supporting unified or decoupled Perceptor/Executor setups.

## Included Training-Free Pathology Agents (7 Methods)

| Registry Name | Method | Reference | Encoder Required |
| :--- | :--- | :---: | :---: |
| `baseline` | Thumbnail Baseline | — | No |
| `giant` | *GIANT* | [arXiv:2511.19652](https://arxiv.org/abs/2511.19652) | Optional |
| `pathagent` | *PathAgent* | ECCV 2026 | Yes (`plip`/`conch`) |
| `pathnavigate` | *PathNavigate* | NeurIPS 2026 | Yes (`plip`/`conch`) |
| `beacon` | *BEACON* | [arXiv:2608.05757](https://arxiv.org/abs/2608.05757) | Yes (`plip`/`conch`) |
| `slidebank` | *SlideBank* | WACV 2027 | Optional (`plip`/`conch`) |
| `bayespath` | *BayesPath* | [arXiv:2611.33935](https://arxiv.org/abs/2611.33935) | Yes (`plip`/`conch`) |

## Supported Model Profiles

- **Model Profiles** (`--profile`, `configs/benchmark.yaml`): `qwen3_vl_4b` (`Qwen3-VL-4B-Instruct`), `pathor1_qwen3_14b` (`Patho-R1-7B` + `Qwen3-14B`), `qwen3_vl_32b` (`Qwen3-VL-32B-Instruct`).

## Supported Encoders

SWAN loads patch and vision-language encoders via `create_encoder` (`pathagents/encoders/`). Gated models on HuggingFace require access requests.

| Patch Encoder | Modality | Dim | Args | Link | License |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **PLIP** | Vision-Language | 512 | `--encoder plip` | [vinid/plip](https://huggingface.co/vinid/plip) | Research |
| **CONCH** | Vision-Language | 512 | `--encoder conch` | [MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH) | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **PathGen-CLIP-L** | Vision-Language | 768 | `--encoder pathgen_clip_l` | [jamessyx/PathGen-CLIP-L](https://huggingface.co/jamessyx/pathgenclip-vit-large-patch14-hf) | [CC-BY-2.0](https://creativecommons.org/licenses/by/2.0/) |
| **CONCHv1.5** | Vision | 768 | `--encoder conch_v15` | [MahmoodLab/TITAN](https://huggingface.co/MahmoodLab/TITAN) | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **Prov-GigaPath** | Vision | 1536 | `--encoder gigapath` | [prov-gigapath/prov-gigapath](https://huggingface.co/prov-gigapath/prov-gigapath) | 🔒 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| **Virchow** | Vision | 2560 | `--encoder virchow` | [paige-ai/Virchow](https://huggingface.co/paige-ai/Virchow) | 🔒 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| **Virchow2** | Vision | 2560 | `--encoder virchow2` | [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) | 🔒 [CC-BY-NC-ND-4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **HF CLIP** | Vision-Language | Custom | `create_encoder("hf_clip", ...)` | [transformers](https://huggingface.co/docs/transformers/model_doc/clip) | Model-specific |
| **timm** | Vision | Custom | `create_encoder("timm", ...)` | [timm](https://github.com/huggingface/pytorch-image-models) | Model-specific |

## Installation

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

## Quick Start

### 1. Start Local vLLM Server(s)
```bash
# Single-GPU lightweight mode (Qwen3-VL-4B-Instruct on GPU 0)
bash scripts/serve_vllm.sh qwen3_vl_4b

# Decoupled Perceptor / Executor mode (Patho-R1-7B on GPU 0 + Qwen3-14B on GPUs 1,2)
bash scripts/serve_vllm.sh pathor1_qwen3_14b

# Strong unified 4-GPU mode (Qwen3-VL-32B-Instruct on GPUs 0-3)
bash scripts/serve_vllm.sh qwen3_vl_32b
```

### 2. Run Single-Sample Debug Across All 7 Agents (with CONCH)
```bash
python scripts/run_single.py \
  --profile qwen3_vl_4b \
  --encoder conch \
  --agents baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath \
  --sample-idx 0
```

### 3. Run Full Unified Benchmark
```bash
python scripts/run_benchmark.py \
  --profile pathor1_qwen3_14b \
  --encoder conch \
  --agents baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath \
  --budget unified \
  --workers 4 \
  --run-name wsi_vqa_mini30_pathor1_qwen14b_conch
```

## Benchmark Results

### 1. WSI I/O & Patching Throughput vs. TRIDENT (ms; 5 × 40x TCGA `.svs`, 8 threads)

| Engine | Open+Thumb | Seg | 5x Grid | 20x Grid | 5x Read | 20x (64) | **Total** | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TRIDENT | 722.5 | 44.2 | 146.4 | 6,433.9 | 2,408.9 | 1,090.3 | **10,846.1** | 1.00× |
| **SWAN (OpenSlide)** | 575.8 | **27.8** | 2.8 | **4.2** | **2,033.5** | 955.6 | **3,599.6** | **3.01×** |
| **SWAN (PyVips)** | **332.1** | 44.1 | **1.7** | 4.9 | 2,096.0 | **557.3** | **3,036.0** | **3.57×** |

### 2. WSI-VQA Partial Subset Results (`Patho-R1-7B` + `Qwen3-14B` + `CONCH`)

> Evaluated on the 30-question partial subset [wsi_vqa_mini30](configs/datasets/WSI_VQA_MINI30.md) (26 TCGA-BRCA slides, `seed=42`, `budget=unified`): **Morph** (10: diagnosis/subtype/grading/invasion), **Clin** (10: size/stage/margins/metastasis/biomarkers), **Other** (10: microcalcifications/procedures/report details). `baseline` runs single-pass 1024×1024 thumbnail inference with `Patho-R1-7B`.

| Agent | Acc (%) | Morph (%) | Clin (%) | Other (%) | Steps | Images | Tokens | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pathagent` | **53.33** | 70.0 | **60.0** | 30.0 | 1.03 | 3.10 | 4,389.3 | 17.18 |
| `bayespath` | **53.33** | 50.0 | 50.0 | **60.0** | 3.63 | 3.63 | 5,027.5 | 33.81 |
| `pathnavigate` | 50.00 | 50.0 | 50.0 | 50.0 | 1.10 | 3.30 | 3,135.7 | 14.76 |
| `beacon` | 50.00 | 50.0 | 50.0 | 50.0 | 1.10 | 3.43 | 5,104.9 | 17.83 |
| `giant` | 46.67 | 60.0 | 40.0 | 40.0 | 1.73 | 1.73 | 12,120.1 | 17.48 |
| `slidebank` | 43.33 | **80.0** | 20.0 | 30.0 | 2.00 | 10.53 | 16,096.3 | 81.16 |
| `baseline` | 43.33 | 60.0 | **60.0** | 10.0 | 1.00 | 1.00 | 1,697.6 | 3.90 |

## Documentation

- **Customization Guide**: [docs/CUSTOMIZATION_GUIDE.md](docs/CUSTOMIZATION_GUIDE.md) — recipes for custom Agents, Encoders, VLM/LLM profiles, Datasets, and WSI Readers.
- **Benchmark Report**: [docs/PROJECT_REVIEW_REPORT.md](docs/PROJECT_REVIEW_REPORT.md) — full subset files and 4B / decoupled profile results.

## Citation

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

## License

This project is licensed under the [Apache License 2.0](LICENSE).
