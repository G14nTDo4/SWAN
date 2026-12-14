# SWAN: Framework & Benchmark Report

**SWAN (Standardized WSI Agent Nexus)** is a unified local-first framework for running and benchmarking **training-free whole-slide image (WSI) pathology agents** under controlled WSI I/O, encoder, vLLM backbone, and budget settings.

---

## 1. Usage Overview

All components plug into shared registries (`pathagents/core/registry.py`) and are configured in `configs/benchmark.yaml`:

- **WSI I/O & Patching (`pathagents/wsi/` & `pathagents/env/`)**: Uses `PyVips` by default (falling back to thread-pooled `OpenSlide` or raster images) with CPU HSV/Otsu tissue segmentation and integral-image grid patching. Thumbnails, masks, 5x grids, and patch embeddings are cached per `slide_id` and reused across agents.
- **Encoders (`pathagents/encoders/`)**: Switch among `plip`, `conch`, or any `timm` backbone via `--encoder`.
- **Local vLLM (`pathagents/llm/`)**: Separates visual perception (`perceptor`) from text reasoning (`executor`). Select hardware profiles via `--profile`: `qwen3_vl_4b` (1×24 GB GPU), `pathor1_qwen3_14b` (`Patho-R1-7B` + `Qwen3-14B`), or `qwen3_vl_32b` (4×24 GB GPUs, TP=4).

```bash
# 1. Start local vLLM server(s) (set model paths via env vars)
bash scripts/serve_vllm.sh pathor1_qwen3_14b

# 2. Run benchmark across all 7 methods
python scripts/run_benchmark.py \
  --profile pathor1_qwen3_14b --encoder conch \
  --agents baseline,pathagent,pathnavigate,beacon,slidebank,giant,bayespath \
  --budget unified --workers 4 --run-name wsi_vqa_mini30_pathor1_qwen14b_conch
```

---

## 2. Included Methods (7 Agents)

| Registry Name | Method | Reference | Encoder |
| :--- | :--- | :---: | :---: |
| `baseline` | Thumbnail Baseline | — | No |
| `giant` | *GIANT* | arXiv:2511.19652 | Optional |
| `pathagent` | *PathAgent* | ECCV 2026 | Yes |
| `pathnavigate` | *PathNavigate* | NeurIPS 2026 | Yes |
| `beacon` | *BEACON* | arXiv:2608.05757 | Yes |
| `slidebank` | *SlideBank* | WACV 2027 | Optional |
| `bayespath` | *BayesPath* | arXiv:2611.33935 | Yes |

---

## 3. Benchmark Results

### 3.1 WSI I/O & Patching Throughput vs. TRIDENT (5 × 40x TCGA `.svs`, 8 threads)

| Engine | Open+Thumb | Tissue Seg | 5x Grid | 20x Grid | 5x Read | 20x Rand(64) | **Total** | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TRIDENT (OpenSlide+GeoPandas) | 722.5 ms | 44.2 ms | 146.4 ms | 6,433.9 ms | 2,408.9 ms | 1,090.3 ms | **10,846.1 ms** | 1.00× |
| **OpenSlide Backend** (pooled+integral) | 575.8 ms | **27.8 ms** | 2.8 ms | **4.2 ms** | **2,033.5 ms** | 955.6 ms | **3,599.6 ms** | **3.01×** |
| **PyVips Backend** (integral, default) | **332.1 ms** | 44.1 ms | **1.7 ms** | 4.9 ms | 2,096.0 ms | **557.3 ms** | **3,036.0 ms** | **3.57×** |

`OpenSlide` vs. `PyVips` 20x crops achieve **`MAD = 0.000`**; extracting 7,003 5x `CONCH` embeddings across 26 slides takes 163.2 s cold (6.3 s/slide) and ~0.02–0.05 s/slide warm.

### 3.2 WSI-VQA Partial Subset Benchmark (`wsi_vqa_mini30`)

> Evaluated on the 30-question partial subset [wsi_vqa_mini30](../configs/datasets/WSI_VQA_MINI30.md) ([JSON](../configs/datasets/wsi_vqa_mini30.json) | [CSV](../configs/datasets/wsi_vqa_mini30_list.csv); 26 TCGA-BRCA slides, `seed=42`, `budget=unified`): **Morph** (10: diagnosis/subtype/grading/invasion), **Clin** (10: size/stage/margins/metastasis/biomarkers), **Other** (10: microcalcifications/procedures/report details).

#### Table A: `Qwen3-VL-4B-Instruct` + `CONCH` (1 × RTX 3090)

| Agent | Overall Acc (%) | Morph (%) | Clin (%) | Other (%) | Steps | Images | Tokens | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | **40.00** (12/30) | 40.0 | 30.0 | **50.0** | 1.00 | 1.00 | 1,307.1 | 1.86 |
| `slidebank` | **40.00** (12/30) | **50.0** | 30.0 | 40.0 | 2.00 | 8.50 | 11,378.7 | 42.64 |
| `pathnavigate` | 36.67 (11/30) | 30.0 | 30.0 | **50.0** | 1.20 | 3.60 | 3,036.9 | 9.62 |
| `beacon` | 36.67 (11/30) | **50.0** | 10.0 | **50.0** | 1.03 | 3.30 | 4,440.4 | 10.08 |
| `giant` | 36.67 (11/30) | 30.0 | **50.0** | 30.0 | 3.20 | 3.20 | 5,725.5 | 6.19 |
| `bayespath` | 33.33 (10/30) | 40.0 | 30.0 | 30.0 | 3.63 | 3.63 | 4,461.8 | 13.36 |
| `pathagent` | 30.00 (9/30) | 20.0 | 30.0 | 40.0 | 1.23 | 3.67 | 4,838.6 | 12.15 |

#### Table B: `Patho-R1-7B` (Perceptor) + `Qwen3-14B` (Executor) + `CONCH`

> Note: `baseline` runs single-pass 1024×1024 thumbnail inference with `Patho-R1-7B`.

| Agent | Overall Acc (%) | Morph (%) | Clin (%) | Other (%) | Steps | Images | Tokens | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pathagent` | **53.33** (16/30) | 70.0 | **60.0** | 30.0 | 1.03 | 3.10 | 4,389.3 | 17.18 |
| `bayespath` | **53.33** (16/30) | 50.0 | 50.0 | **60.0** | 3.63 | 3.63 | 5,027.5 | 33.81 |
| `pathnavigate` | 50.00 (15/30) | 50.0 | 50.0 | 50.0 | 1.10 | 3.30 | 3,135.7 | 14.76 |
| `beacon` | 50.00 (15/30) | 50.0 | 50.0 | 50.0 | 1.10 | 3.43 | 5,104.9 | 17.83 |
| `giant` | 46.67 (14/30) | 60.0 | 40.0 | 40.0 | 1.73 | 1.73 | 12,120.1 | 17.48 |
| `slidebank` | 43.33 (13/30) | **80.0** | 20.0 | 30.0 | 2.00 | 10.53 | 16,096.3 | 81.16 |
| `baseline` | 43.33 (13/30) | 60.0 | **60.0** | 10.0 | 1.00 | 1.00 | 1,697.6 | 3.90 |
