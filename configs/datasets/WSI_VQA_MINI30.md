# WSI-VQA Mini-30 Subset List (`wsi_vqa_mini30`)

> **Scope**: All WSI-VQA benchmark results in this repository are evaluated on this **30-question partial subset** of the WSI-VQA test set.

## Subset Summary

- **Total Questions**: 30 (4-choice closed-set VQA)
- **Unique Slides / Patients**: 26 TCGA-BRCA `.svs` slides
- **Question Type Balance**: `morphology` = 10, `clinical` = 10, `other` = 10
- **Sampling Config**: Fixed `seed = 42`, `max_per_slide = 3` (reproducible via `scripts/build_wsi_vqa_subset.py`)
- **Machine-Readable Files**: [wsi_vqa_mini30.json](wsi_vqa_mini30.json) | [wsi_vqa_mini30_list.csv](wsi_vqa_mini30_list.csv)

## 1. Full 30-Question Sample List

| # | Sample ID | Patient ID | Type | Source Idx | Question | Ground Truth |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | `TCGA-E2-A15E_0267_ed38441a` | `TCGA-E2-A15E` | `morphology` | 267 | what is the grade of the invasive ductal carcinoma in the breast? | grade 3 |
| 2 | `TCGA-E2-A105_0226_a103fc71` | `TCGA-E2-A105` | `clinical` | 226 | what size was the stellate mass found in the breast? | 1.1 cm |
| 3 | `TCGA-AQ-A54N_0598_8f6c84a8` | `TCGA-AQ-A54N` | `other` | 598 | were any microcalcifications identified? | no |
| 4 | `TCGA-D8-A1JK_0442_8ab54ce1` | `TCGA-D8-A1JK` | `morphology` | 442 | what is the tumor grade of the breast? | nhg3 |
| 5 | `TCGA-B6-A0RO_0321_61b58f7c` | `TCGA-B6-A0RO` | `clinical` | 321 | what was the size of the mass in the medial portion of the specimen? | 3.5 cm |
| 6 | `TCGA-BH-A5IZ_0022_6ac8a1db` | `TCGA-BH-A5IZ` | `other` | 22 | what is the nottingham score for the tumor? | negative for invasive carcinoma |
| 7 | `TCGA-A2-A0CK_0450_b1bdcd49` | `TCGA-A2-A0CK` | `morphology` | 450 | what was the pre-operative diagnosis? | fibrous tissue |
| 8 | `TCGA-A8-A097_0651_84ed3bc1` | `TCGA-A8-A097` | `clinical` | 651 | what is the stage of the tumor? | stage t2 |
| 9 | `TCGA-A2-A0CZ_0587_49a0895b` | `TCGA-A2-A0CZ` | `other` | 587 | was her-2 positive or negative by immunohistochemistry? | negative |
| 10 | `TCGA-LL-A5YP_0171_710d81e3` | `TCGA-LL-A5YP` | `morphology` | 171 | what additional findings were noted apart from the carcinomas? | proliferative fibrocystic changes and neurofibromatosis |
| 11 | `TCGA-D8-A1JK_0441_e277699d` | `TCGA-D8-A1JK` | `clinical` | 441 | what was the reaction of the her2 protein test in the invasive cancerous cells? | negative reaction |
| 12 | `TCGA-A2-A0T6_0340_d7f83336` | `TCGA-A2-A0T6` | `other` | 340 | in which breast did the slide find a benign sentinel node? | left |
| 13 | `TCGA-A2-A3XU_0668_f64a0d01` | `TCGA-A2-A3XU` | `morphology` | 668 | what was the size of the infiltrative ductal carcinoma? | 4.6cm |
| 14 | `TCGA-EW-A1P7_0093_251bc8a4` | `TCGA-EW-A1P7` | `clinical` | 93 | what were the results of the tumor margin assessment? | negative |
| 15 | `TCGA-AN-A0XS_0359_884f5511` | `TCGA-AN-A0XS` | `other` | 359 | has any treatment been administered yet? | no |
| 16 | `TCGA-AQ-A54N_0595_4cbe928f` | `TCGA-AQ-A54N` | `morphology` | 595 | was lymphovascular invasion present? | no |
| 17 | `TCGA-C8-A3M7_0192_5a888a06` | `TCGA-C8-A3M7` | `clinical` | 192 | is there any information about the presence of distant metastasis? | no |
| 18 | `TCGA-C8-A1HJ_0539_ce221dda` | `TCGA-C8-A1HJ` | `other` | 539 | what is the performance scale of the patient? | pain |
| 19 | `TCGA-AN-A0XS_0360_d8471536` | `TCGA-AN-A0XS` | `morphology` | 360 | what type of carcinoma is the tumor? | infiltrative ductal carcinoma |
| 20 | `TCGA-OL-A5RX_0463_32efa933` | `TCGA-OL-A5RX` | `clinical` | 463 | were the excisional biopsy margins free of tumor? | yes |
| 21 | `TCGA-AO-A0J9_0432_3db232bb` | `TCGA-AO-A0J9` | `other` | 432 | which sections are included in the pathological slide? | nipple base, skin defect, and upper inner quadrant |
| 22 | `TCGA-BH-A0BV_0046_d26ed72e` | `TCGA-BH-A0BV` | `morphology` | 46 | what is the nottingham score of the infiltrating ductal carcinoma? | 7/9 |
| 23 | `TCGA-A2-A3XY_0470_9c5aa38c` | `TCGA-A2-A3XY` | `clinical` | 470 | what are the hormone receptors of the patient? | both estrogen and progesterone receptor negative |
| 24 | `TCGA-A2-A0T6_0342_4bfd6118` | `TCGA-A2-A0T6` | `other` | 342 | what was found in the breast? | invasive breast cancer |
| 25 | `TCGA-A2-A0EM_0639_f384f4b8` | `TCGA-A2-A0EM` | `morphology` | 639 | what is the size of the infiltrative ductal carcinoma? | 1cm, |
| 26 | `TCGA-BH-A202_0059_d28b659d` | `TCGA-BH-A202` | `clinical` | 59 | what was the pathologic stage? | pt4an0mx |
| 27 | `TCGA-AC-A2FF_0130_87396da5` | `TCGA-AC-A2FF` | `other` | 130 | what does the surgical slide provide information on? | tumor size and characteristics |
| 28 | `TCGA-B6-A0WV_0278_05bc7910` | `TCGA-B6-A0WV` | `morphology` | 278 | is there any vascular invasion identified in the biopsied sample? | yes |
| 29 | `TCGA-D8-A27M_0478_7de41e6a` | `TCGA-D8-A27M` | `clinical` | 478 | what is the size of the tumor? | 2.6 x 1.2 x 1.8 cm |
| 30 | `TCGA-A2-A1FW_0546_b69ca1ce` | `TCGA-A2-A1FW` | `other` | 546 | what surgical procedures did the patient undergo? | mastectomy and sentinel lymph node biopsy |

## 2. Unique TCGA Slide List (26 Slides)

| # | Patient ID | Slide Filename |
| :---: | :--- | :--- |
| 1 | `TCGA-A2-A0CK` | `TCGA-A2-A0CK-01Z-00-DX1.C3226BD1-11B0-4034-946A-BAB42958CE85.svs` |
| 2 | `TCGA-A2-A0CZ` | `TCGA-A2-A0CZ-01Z-00-DX1.A433A414-4F1B-4F99-8FD9-E64803F5E042.svs` |
| 3 | `TCGA-A2-A0EM` | `TCGA-A2-A0EM-01Z-00-DX1.305CF011-7451-4880-9A5D-AB4432CF53A5.svs` |
| 4 | `TCGA-A2-A0T6` | `TCGA-A2-A0T6-01Z-00-DX1.207A3883-5B41-40EB-95A1-D64C9610650B.svs` |
| 5 | `TCGA-A2-A1FW` | `TCGA-A2-A1FW-01Z-00-DX1.DC2BC5D7-E57B-444E-833F-9A1B6E11DE6D.svs` |
| 6 | `TCGA-A2-A3XU` | `TCGA-A2-A3XU-01Z-00-DX1.174A92D4-50B2-4A59-AD31-D5EC5BBF2F65.svs` |
| 7 | `TCGA-A2-A3XY` | `TCGA-A2-A3XY-01Z-00-DX1.E57FC9BF-411E-4028-AC10-8BCA5D0C8472.svs` |
| 8 | `TCGA-A8-A097` | `TCGA-A8-A097-01Z-00-DX1.4D06990E-E759-40F0-9106-59408CF350E5.svs` |
| 9 | `TCGA-AC-A2FF` | `TCGA-AC-A2FF-01Z-00-DX1.012DAC86-E05C-44FA-81C2-FE4C754F409C.svs` |
| 10 | `TCGA-AN-A0XS` | `TCGA-AN-A0XS-01Z-00-DX1.B4D4B73E-2912-4B2E-B18A-FBC35F8160D3.svs` |
| 11 | `TCGA-AO-A0J9` | `TCGA-AO-A0J9-01Z-00-DX1.E37C342B-9B6A-4BEE-B064-A82C3579CC66.svs` |
| 12 | `TCGA-AQ-A54N` | `TCGA-AQ-A54N-01Z-00-DX1.E53271E9-AFD2-4071-9B1E-CD05F63B8136.svs` |
| 13 | `TCGA-B6-A0RO` | `TCGA-B6-A0RO-01Z-00-DX1.3ADBFF05-92CE-41B5-BD49-CB3CE5B74CC9.svs` |
| 14 | `TCGA-B6-A0WV` | `TCGA-B6-A0WV-01Z-00-DX1.A8B9E114-A8CF-4389-B47C-2E1B842F7FF9.svs` |
| 15 | `TCGA-BH-A0BV` | `TCGA-BH-A0BV-01Z-00-DX1.3C9CD4F7-A001-430D-AA8D-80CAD61C344E.svs` |
| 16 | `TCGA-BH-A202` | `TCGA-BH-A202-01Z-00-DX1.8CECDB74-5E6F-4CE8-B52C-A89E574F38FB.svs` |
| 17 | `TCGA-BH-A5IZ` | `TCGA-BH-A5IZ-01Z-00-DX1.6C871030-82E1-463E-A67B-976A5F3DCDB2.svs` |
| 18 | `TCGA-C8-A1HJ` | `TCGA-C8-A1HJ-01Z-00-DX1.745159F1-85E7-4CC0-B088-E1CA91916FB8.svs` |
| 19 | `TCGA-C8-A3M7` | `TCGA-C8-A3M7-01Z-00-DX1.846C75F1-2E7E-44F7-B21F-C246141558FA.svs` |
| 20 | `TCGA-D8-A1JK` | `TCGA-D8-A1JK-01Z-00-DX1.3190C919-A403-460D-9F6C-D2AB5FD3FD05.svs` |
| 21 | `TCGA-D8-A27M` | `TCGA-D8-A27M-01Z-00-DX1.3020D223-2400-4A2D-8BFE-08A5B78FE13B.svs` |
| 22 | `TCGA-E2-A105` | `TCGA-E2-A105-01Z-00-DX1.192813F9-2D7B-40C7-88D9-BFA939D43FEE.svs` |
| 23 | `TCGA-E2-A15E` | `TCGA-E2-A15E-06Z-00-DX1.D394A007-91A2-4445-9B4A-1629EE684A51.svs` |
| 24 | `TCGA-EW-A1P7` | `TCGA-EW-A1P7-01Z-00-DX1.97575C9F-C318-45A5-A4B7-1A902B93FA3F.svs` |
| 25 | `TCGA-LL-A5YP` | `TCGA-LL-A5YP-01Z-00-DX1.ADA978DF-6625-4C4D-AE0C-F589B2BA4897.svs` |
| 26 | `TCGA-OL-A5RX` | `TCGA-OL-A5RX-01Z-00-DX1.15A0D4F4-2744-4D44-8883-27FF83D9C824.svs` |
