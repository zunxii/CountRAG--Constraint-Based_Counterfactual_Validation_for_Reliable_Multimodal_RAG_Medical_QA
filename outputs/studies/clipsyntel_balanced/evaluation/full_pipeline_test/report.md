# CLIPSyntel full-pipeline test

Seed 42, 545 patient question/image pairs, 70 image groups, 18 symptom categories. The final fused Top-1 was correct on 495 queries and wrong on 50. Rates below give each image group equal weight. The test split was previously inspected.

## Retrieval

The saved cycle-trained LoRA is compared with the unadapted encoder. Mean fusion averages modality scores. Adaptive fusion uses the trained fusion checkpoint. Raw recall counts retrieved entries. Distinct recall collapses repeated category labels before truncating.

| Configuration | R@1 | Raw R@5 | Distinct R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| instance_base_text | 33.4% | 33.4% | 65.4% | 35.0% | 0.351 |
| instance_base_image | 82.9% | 88.6% | 97.1% | 94.3% | 0.862 |
| instance_base_mean_fusion | 74.3% | 85.6% | 97.9% | 92.8% | 0.803 |
| concept_base_text | 33.4% | 65.4% | 65.4% | 86.9% | 0.480 |
| concept_base_image | 78.6% | 97.1% | 97.1% | 98.6% | 0.865 |
| concept_base_mean_fusion | 75.9% | 98.6% | 98.6% | 98.6% | 0.846 |
| instance_lora_text | 60.2% | 60.2% | 94.1% | 64.0% | 0.620 |
| instance_lora_image | 77.1% | 88.6% | 97.1% | 94.3% | 0.835 |
| instance_lora_mean_fusion | 76.9% | 89.6% | 99.1% | 92.8% | 0.827 |
| concept_lora_text | 60.2% | 94.1% | 94.1% | 98.8% | 0.733 |
| concept_lora_image | 78.6% | 97.1% | 97.1% | 98.6% | 0.873 |
| concept_lora_mean_fusion | 78.0% | 99.4% | 99.4% | 100.0% | 0.864 |
| concept_lora_adaptive_fusion | 81.1% | 99.6% | 99.6% | 100.0% | 0.884 |
| instance_lora_adaptive_fusion | 81.4% | 89.9% | 99.6% | 92.2% | 0.854 |

## Counterfactual probing

| View | Mean JS (nats) | Mean Top-5 overlap | Correct to wrong (queries) | Wrong to correct (queries) |
|---|---:|---:|---:|---:|
| text_neutral | 0.1434 | 80.1% | 166 | 12 |
| image_neutral | 0.1670 | 76.6% | 159 | 12 |
| zero_text | 0.0428 | 83.8% | 16 | 15 |
| zero_image | 0.0945 | 81.3% | 116 | 8 |
| image_only | 0.0515 | 81.8% | 22 | 14 |
| text_only | 0.1083 | 74.1% | 117 | 5 |
| noise_0.01 | 0.0003 | 98.1% | 3 | 2 |
| noise_0.05 | 0.0226 | 91.3% | 18 | 5 |
| noise_0.1 | 0.1048 | 83.7% | 37 | 8 |

## Neutral references

Agreement with retrieval from the remaining modality alone.

| Fused input intervention | Top-1 agreement | Top-5 overlap | JS (nats) |
|---|---:|---:|---:|
| image_neutral | 67.3% | 72.6% | 0.1268 |
| text_neutral | 65.7% | 82.3% | 0.1042 |
| zero_image | 85.7% | 85.8% | 0.0181 |
| zero_text | 90.0% | 90.6% | 0.0113 |

## Reliability assessment

Gate inputs use the original Top-1 and its three training-time probes (neutral text, neutral image, noise 0.05). Matched recall compares points on the test ROC. Frozen decisions use a cutoff chosen on 35 separate calibration image groups. Counts are raw queries. The logistic ablation uses identical fitting data, scaling procedure and regularization.

| Gate | AUROC | Matched wrong caught 20% / 30% | Frozen 20% wrong caught / right flagged | Frozen 30% wrong caught / right flagged |
|---|---:|---:|---:|---:|
| maximum_probability | 0.8677 | 78.9% / 87.9% | 40 / 85 | 44 / 118 |
| probability_margin | 0.8813 | 84.2% / 87.9% | 40 / 59 | 44 / 106 |
| entropy | 0.8439 | 70.8% / 86.7% | 35 / 79 | 41 / 112 |
| previous_gate | 0.8636 | 67.5% / 88.4% | 26 / 44 | 35 / 92 |
| gate | 0.8413 | 76.3% / 91.5% | 37 / 75 | 37 / 75 |
| gate_with_rivals | 0.8679 | 86.8% / 88.6% | 36 / 57 | 45 / 119 |
| confidence_only_lr | 0.8741 | 84.1% / 87.9% | 40 / 65 | 44 / 113 |
| combined_lr | 0.8907 | 84.5% / 89.3% | 38 / 50 | 40 / 89 |
| combined_nn | 0.8639 | 82.3% / 87.9% | 33 / 44 | 44 / 111 |
| confidence_only_nn | 0.8597 | 80.3% / 87.4% | 37 / 79 | 43 / 119 |

The plain retriever passes every query. The frozen-point coverage and residual error can be read from `gates.csv` as one minus flagged_fraction and error_among_passes. Paired image-group bootstrap intervals for matched recall are in `summary.json`. Intervals for combined LR AUROC gains are in `auroc_comparison.csv`.

This evaluation uses one balanced split. The adapter comparison measures the full trained adapter. A separately trained LoRA without cycle loss would be needed to isolate the loss itself.

## What changed when logistic regression gained probe and rival features?

Frozen dev cutoffs on the same test queries. Each count compares combined LR with confidence-only LR.

| Target | Newly caught wrong | Previously caught wrong now passed | Newly flagged correct | Previously flagged correct now passed |
|---|---:|---:|---:|---:|
| 20% | 4 | 6 | 6 | 21 |
| 30% | 1 | 5 | 7 | 31 |

The existing adapter, fusion, concept and flat indexes, and probe-gate checkpoints were used for inference. The previously selected combined and confidence-only neural fits were reproduced on the saved out-of-fold training features. The two logistic fits used those same features. The resulting heads are saved in `combined_heads.pt` for subsequent runs.
