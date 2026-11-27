| model | decision | acc | macro-F1 | bAcc | QWK | S1 rec | S2 rec | crit under |
|---|---|---|---|---|---|---|---|---|
| Majority class | argmax | 0.539 | 0.140 | 0.200 | 0.000 | 0.000 | 0.000 | 1.000 |
| Majority class | +LA | 0.539 | 0.140 | 0.200 | 0.000 | 0.000 | 0.000 | 1.000 |
| Vitals only (LightGBM) | argmax | 0.611 | 0.366 | 0.365 | 0.453 | 0.610 | 0.380 | 0.530 |
| Vitals only (LightGBM) | +LA | 0.546 | 0.405 | 0.440 | 0.409 | 0.650 | 0.513 | 0.394 |
| Text only (TF-IDF + LR) | argmax | 0.668 | 0.400 | 0.368 | 0.512 | 0.204 | 0.584 | 0.380 |
| Text only (TF-IDF + LR) | +LA | 0.646 | 0.495 | 0.497 | 0.562 | 0.337 | 0.599 | 0.331 |
| Text + vitals (LightGBM) | argmax | 0.705 | 0.501 | 0.470 | 0.636 | 0.619 | 0.608 | 0.323 |
| Text + vitals (LightGBM) | +LA | 0.698 | 0.557 | 0.548 | 0.656 | 0.675 | 0.634 | 0.288 |
| Text + vitals (LightGBM, $\sqrt{w}$) | argmax | 0.684 | 0.555 | 0.569 | 0.658 | 0.715 | 0.648 | 0.267 |
| Text + vitals (LightGBM, $\sqrt{w}$) | +LA | 0.684 | 0.555 | 0.569 | 0.658 | 0.715 | 0.648 | 0.267 |

### CRC (fusion_lgbm_sqrtw, dev)
| alpha | crit miss | flag rate | PPV | acc |
|---|---|---|---|---|
| 0.01 | 0.0085 | 0.885 | 0.436 | 0.355 |
| 0.02 | 0.0170 | 0.835 | 0.458 | 0.408 |
| 0.05 | 0.0439 | 0.725 | 0.513 | 0.512 |
| 0.10 | 0.0877 | 0.609 | 0.583 | 0.607 |
