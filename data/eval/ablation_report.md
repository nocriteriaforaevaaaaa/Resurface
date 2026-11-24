# Q1 Journal Ablation & Robustness Evaluation Report

**Total Evaluated Queries**: 27

## Table 1: Progressive Architecture Ablation Study

| Model Variant | Overall Accuracy | Macro-F1 | Retrieval R@1 | Retrieval R@5 | False Positive Rate (FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1_phash_only` | **44.4%** | 0.426 | 70.0% | 80.0% | 0.0% |
| `M2_openclip_static` | **25.9%** | 0.137 | 70.0% | 85.0% | 0.0% |
| `M3_multiview_border_strip` | **25.9%** | 0.137 | 80.0% | 85.0% | 0.0% |
| `M4_dynamic_modality_mask` | **74.1%** | 0.747 | 75.0% | 90.0% | 0.0% |
| `M5_visil_spatiotemporal` | **81.5%** | 0.814 | 70.0% | 90.0% | 0.0% |
| `M6_resurface_full` | **81.5%** | 0.814 | 70.0% | 90.0% | 0.0% |

## Table 2: Robustness by Editing / Misinformation Perturbation Type

| Model Variant | `border` | `crop` | `hard_negative_distractor` | `recompress` | `wide` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1_phash_only` | 40.0% | 0.0% | 100.0% | 14.3% | 66.7% |
| `M2_openclip_static` | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| `M3_multiview_border_strip` | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| `M4_dynamic_modality_mask` | 60.0% | 80.0% | 100.0% | 57.1% | 66.7% |
| `M5_visil_spatiotemporal` | 80.0% | 80.0% | 100.0% | 71.4% | 66.7% |
| `M6_resurface_full` | 80.0% | 80.0% | 100.0% | 71.4% | 66.7% |
