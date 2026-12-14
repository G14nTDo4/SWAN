# WSI-VQA Mini-30 Partial-Subset Cross-Profile Benchmark Report (7 Agents × CONCH)

> **Scope**: Evaluated on the **30-question partial subset** (`wsi_vqa_mini30`, 26 TCGA-BRCA slides; `Morph=10`, `Clin=10`, `Other=10`, `seed=42`). Subset list: [WSI_VQA_MINI30.md](../../configs/datasets/WSI_VQA_MINI30.md) ([JSON](../../configs/datasets/wsi_vqa_mini30.json) | [CSV](../../configs/datasets/wsi_vqa_mini30_list.csv)).

Settings: `unified` budget, `PyVips` + integral-image WSI engine.

## 1. Profile A: `Qwen3-VL-4B-Instruct` (Single 24GB GPU) + `CONCH`

| Agent | Overall Acc (%) | Morph (%) | Clin (%) | Other (%) | Avg Steps | Avg Images | Avg Tokens | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | **40.00** (12/30) | 40.0 | 30.0 | **50.0** | 1.00 | 1.00 | 1,307.1 | 1.86 |
| `slidebank` | **40.00** (12/30) | **50.0** | 30.0 | 40.0 | 2.00 | 8.50 | 11,378.7 | 42.64 |
| `pathnavigate` | 36.67 (11/30) | 30.0 | 30.0 | **50.0** | 1.20 | 3.60 | 3,036.9 | 9.62 |
| `beacon` | 36.67 (11/30) | **50.0** | 10.0 | **50.0** | 1.03 | 3.30 | 4,440.4 | 10.08 |
| `giant` | 36.67 (11/30) | 30.0 | **50.0** | 30.0 | 3.20 | 3.20 | 5,725.5 | 6.19 |
| `bayespath` | 33.33 (10/30) | 40.0 | 30.0 | 30.0 | 3.63 | 3.63 | 4,461.8 | 13.36 |
| `pathagent` | 30.00 (9/30) | 20.0 | 30.0 | 40.0 | 1.23 | 3.67 | 4,838.6 | 12.15 |

## 2. Profile B: Decoupled `Patho-R1-7B` (Perceptor) + `Qwen3-14B` (Executor) + `CONCH`

> Note: `baseline` runs single-pass 1024×1024 thumbnail inference with `Patho-R1-7B`.

| Agent | Overall Acc (%) | Morph (%) | Clin (%) | Other (%) | Avg Steps | Avg Images | Avg Tokens | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pathagent` | **53.33** (16/30) | 70.0 | **60.0** | 30.0 | 1.03 | 3.10 | 4,389.3 | 17.18 |
| `bayespath` | **53.33** (16/30) | 50.0 | 50.0 | **60.0** | 3.63 | 3.63 | 5,027.5 | 33.81 |
| `pathnavigate` | 50.00 (15/30) | 50.0 | 50.0 | 50.0 | 1.10 | 3.30 | 3,135.7 | 14.76 |
| `beacon` | 50.00 (15/30) | 50.0 | 50.0 | 50.0 | 1.10 | 3.43 | 5,104.9 | 17.83 |
| `giant` | 46.67 (14/30) | 60.0 | 40.0 | 40.0 | 1.73 | 1.73 | 12,120.1 | 17.48 |
| `slidebank` | 43.33 (13/30) | **80.0** | 20.0 | 30.0 | 2.00 | 10.53 | 16,096.3 | 81.16 |
| `baseline` | 43.33 (13/30) | 60.0 | **60.0** | 10.0 | 1.00 | 1.00 | 1,697.6 | 3.90 |

## 3. Side-by-Side Overall & Morphology Gain (4B Unified vs Patho-R1-7B + Qwen3-14B Decoupled)

| Agent | 4B Overall | Decoupled Overall | Δ Overall | 4B Morph | Decoupled Morph | Δ Morph |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pathagent` | 30.00% | **53.33%** | **+23.33%** | 20.0% | 70.0% | **+50.0%** |
| `bayespath` | 33.33% | **53.33%** | **+20.00%** | 40.0% | 50.0% | +10.0% |
| `pathnavigate` | 36.67% | 50.00% | +13.33% | 30.0% | 50.0% | +20.0% |
| `beacon` | 36.67% | 50.00% | +13.33% | **50.0%** | 50.0% | 0.0% |
| `giant` | 36.67% | 46.67% | +10.00% | 30.0% | 60.0% | +30.0% |
| `slidebank` | **40.00%** | 43.33% | +3.33% | **50.0%** | **80.0%** | +30.0% |
| `baseline` | **40.00%** | 43.33% | +3.33% | 40.0% | 60.0% | +20.0% |
