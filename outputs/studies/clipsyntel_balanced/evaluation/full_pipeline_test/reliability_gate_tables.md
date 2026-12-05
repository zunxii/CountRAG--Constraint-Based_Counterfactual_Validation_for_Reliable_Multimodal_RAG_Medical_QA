# CLIPSyntel reliability gate results

Previously inspected balanced seed-42 test split. 545 queries across 70 image groups. Fused retrieval returned 495 correct and 50 incorrect Top-1 predictions. All gates score the same hypotheses.

## Image-group-weighted ranking

| Method | AUROC | Average precision | Wrong caught at 20% matched false flags | Wrong caught at 30% |
|---|---:|---:|---:|---:|
| maximum_probability | 0.8677 | 0.5308 | 78.92% | 87.85% |
| probability_margin | 0.8813 | 0.5693 | 84.23% | 87.85% |
| entropy | 0.8439 | 0.4835 | 70.81% | 86.68% |
| previous_gate | 0.8636 | 0.5871 | 67.52% | 88.44% |
| gate | 0.8413 | 0.4916 | 76.29% | 91.55% |
| gate_with_rivals | 0.8679 | 0.5356 | 86.81% | 88.61% |
| confidence_only_lr | 0.8741 | 0.5319 | 84.07% | 87.85% |
| combined_lr | 0.8907 | 0.5705 | 84.55% | 89.32% |
| combined_nn | 0.8639 | 0.4983 | 82.30% | 87.85% |
| confidence_only_nn | 0.8597 | 0.5128 | 80.30% | 87.43% |

## Frozen 20% development target

Raw percentages count each query once. Weighted percentages give equal total weight to each image group. Coverage is the fraction passed. Residual error is measured among passed queries.

| Method | Wrong flagged / 50 | Right flagged / 495 | Weighted wrong flagged | Weighted right flagged | Weighted coverage | Weighted residual error |
|---|---:|---:|---:|---:|---:|---:|
| Plain retrieval | 0 (0%) | 0 (0%) | 0% | 0% | 100% | 18.91% |
| maximum_probability | 40 (80.0%) | 85 (17.2%) | 84.07% | 24.09% | 64.57% | 4.66% |
| probability_margin | 40 (80.0%) | 59 (11.9%) | 83.54% | 17.52% | 70.00% | 4.45% |
| entropy | 35 (70.0%) | 79 (16.0%) | 72.32% | 23.96% | 66.90% | 7.82% |
| previous_gate | 26 (52.0%) | 44 (8.9%) | 61.67% | 14.60% | 76.50% | 9.47% |
| gate | 37 (74.0%) | 75 (15.2%) | 83.85% | 21.31% | 66.87% | 4.57% |
| gate_with_rivals | 36 (72.0%) | 57 (11.5%) | 69.49% | 17.34% | 72.80% | 7.92% |
| confidence_only_lr | 40 (80.0%) | 65 (13.1%) | 84.07% | 20.35% | 67.60% | 4.45% |
| combined_lr | 38 (76.0%) | 50 (10.1%) | 83.17% | 13.59% | 73.26% | 4.34% |
| combined_nn | 33 (66.0%) | 44 (8.9%) | 69.48% | 14.53% | 75.08% | 7.69% |
| confidence_only_nn | 37 (74.0%) | 79 (16.0%) | 80.30% | 23.49% | 65.77% | 5.66% |

## Frozen 30% development target

Raw percentages count each query once. Weighted percentages give equal total weight to each image group. Coverage is the fraction passed. Residual error is measured among passed queries.

| Method | Wrong flagged / 50 | Right flagged / 495 | Weighted wrong flagged | Weighted right flagged | Weighted coverage | Weighted residual error |
|---|---:|---:|---:|---:|---:|---:|
| Plain retrieval | 0 (0%) | 0 (0%) | 0% | 0% | 100% | 18.91% |
| maximum_probability | 44 (88.0%) | 118 (23.8%) | 87.85% | 30.06% | 59.01% | 3.89% |
| probability_margin | 44 (88.0%) | 106 (21.4%) | 87.85% | 28.25% | 60.48% | 3.80% |
| entropy | 41 (82.0%) | 112 (22.6%) | 86.26% | 29.48% | 59.79% | 4.35% |
| previous_gate | 35 (70.0%) | 92 (18.6%) | 77.72% | 24.08% | 65.78% | 6.40% |
| gate | 37 (74.0%) | 75 (15.2%) | 83.85% | 21.31% | 66.87% | 4.57% |
| gate_with_rivals | 45 (90.0%) | 119 (24.0%) | 88.61% | 30.00% | 58.92% | 3.66% |
| confidence_only_lr | 44 (88.0%) | 113 (22.8%) | 87.85% | 29.00% | 59.87% | 3.84% |
| combined_lr | 40 (80.0%) | 89 (18.0%) | 84.55% | 24.05% | 64.51% | 4.53% |
| combined_nn | 44 (88.0%) | 111 (22.4%) | 87.85% | 29.05% | 59.83% | 3.84% |
| confidence_only_nn | 43 (86.0%) | 119 (24.0%) | 87.43% | 30.89% | 58.42% | 4.07% |

## Paired matched-recall gains

Gain in percentage points with 95% intervals from resampling image groups.

| Target | Comparator | Method | Gain (pp) | 95% interval (pp) |
|---|---|---|---:|---:|
| 20% | probability_margin | maximum_probability | -5.30 | [-12.81, +3.30] |
| 20% | probability_margin | entropy | -13.42 | [-36.48, +3.92] |
| 20% | probability_margin | previous_gate | -16.71 | [-38.71, +15.68] |
| 20% | probability_margin | gate | -7.94 | [-32.16, +6.50] |
| 20% | probability_margin | gate_with_rivals | +2.59 | [-27.31, +8.91] |
| 20% | probability_margin | confidence_only_lr | -0.15 | [-6.63, +10.35] |
| 20% | probability_margin | combined_lr | +0.32 | [-6.31, +16.08] |
| 20% | probability_margin | combined_nn | -1.93 | [-21.29, +6.52] |
| 20% | probability_margin | confidence_only_nn | -3.93 | [-29.61, +1.85] |
| 20% | confidence_only_lr | combined_lr | +0.47 | [-7.05, +11.68] |
| 30% | probability_margin | maximum_probability | +0.00 | [-4.62, +5.22] |
| 30% | probability_margin | entropy | -1.18 | [-25.14, +7.16] |
| 30% | probability_margin | previous_gate | +0.58 | [-25.70, +20.10] |
| 30% | probability_margin | gate | +3.69 | [-7.50, +11.82] |
| 30% | probability_margin | gate_with_rivals | +0.76 | [-1.90, +11.56] |
| 30% | probability_margin | confidence_only_lr | +0.00 | [-2.30, +2.89] |
| 30% | probability_margin | combined_lr | +1.47 | [-4.15, +13.00] |
| 30% | probability_margin | combined_nn | +0.00 | [-8.22, +5.90] |
| 30% | probability_margin | confidence_only_nn | -0.42 | [-7.13, +5.25] |
| 30% | confidence_only_lr | combined_lr | +1.47 | [-4.24, +12.95] |
