| model | decision | acc | macro-F1 | bAcc | QWK | S1 rec | S2 rec | crit under |
|---|---|---|---|---|---|---|---|---|
| Majority class | argmax | 0.538 | 0.140 | 0.200 | 0.000 | 0.000 | 0.000 | 1.000 |
| Majority class | +LA | 0.538 | 0.140 | 0.200 | 0.000 | 0.000 | 0.000 | 1.000 |
| Vitals only (LightGBM) | argmax | 0.613 | 0.370 | 0.369 | 0.460 | 0.627 | 0.378 | 0.533 |
| Vitals only (LightGBM) | +LA | 0.551 | 0.407 | 0.426 | 0.410 | 0.669 | 0.516 | 0.395 |
| Text only (TF-IDF + LR) | argmax | 0.670 | 0.395 | 0.366 | 0.518 | 0.204 | 0.590 | 0.372 |
| Text only (TF-IDF + LR) | +LA | 0.649 | 0.481 | 0.486 | 0.567 | 0.340 | 0.607 | 0.322 |
| Text + vitals (LightGBM) | argmax | 0.707 | 0.510 | 0.477 | 0.640 | 0.629 | 0.618 | 0.314 |
| Text + vitals (LightGBM) | +LA | 0.700 | 0.547 | 0.537 | 0.658 | 0.677 | 0.644 | 0.281 |
| Text + vitals (LightGBM, $\sqrt{w}$) | argmax | 0.685 | 0.552 | 0.565 | 0.658 | 0.712 | 0.655 | 0.262 |
| Text + vitals (LightGBM, $\sqrt{w}$) | +LA | 0.685 | 0.552 | 0.565 | 0.658 | 0.712 | 0.655 | 0.262 |

### CRC (fusion_la_full_probs_english, final)
| alpha | crit miss | flag rate | PPV | acc |
|---|---|---|---|---|
| 0.01 | 0.0081 | 0.881 | 0.440 | 0.334 |
| 0.02 | 0.0163 | 0.828 | 0.465 | 0.396 |
| 0.05 | 0.0419 | 0.725 | 0.516 | 0.496 |
| 0.10 | 0.0867 | 0.609 | 0.586 | 0.585 |

### CRC (fusion_la_full_probs_mixed, final)
| alpha | crit miss | flag rate | PPV | acc |
|---|---|---|---|---|
| 0.01 | 0.0074 | 0.909 | 0.427 | 0.296 |
| 0.02 | 0.0156 | 0.874 | 0.440 | 0.341 |
| 0.05 | 0.0444 | 0.768 | 0.487 | 0.448 |
| 0.10 | 0.0887 | 0.650 | 0.548 | 0.545 |
