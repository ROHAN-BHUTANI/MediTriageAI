## Table 1. Main results (test set; mean ± sd over seeds; bootstrap = patient-grouped, 1000 resamples, seed-averaged)

| Model | Seeds | Urgency macro-F1 [95% CI] | Urgency weighted-F1 | Critical (ESI1) recall [95% CI] | Under-triage (High/Crit -> Low/Med) | Specialist macro-F1 [95% CI] | Specialist weighted-F1 | Urg ECE raw/temp-scaled | ms/1000 |
|---|---|---|---|---|---|---|---|---|---|
| Text only (MLP) | 3 | 0.485 ± 0.002  [0.465, 0.508] | 0.660 ± 0.008 | 0.130 ± 0.004  [0.080, 0.192] | 0.505 ± 0.007 | 0.340 ± 0.008  [0.321, 0.358] | 0.348 ± 0.014 | 0.057/0.022 | 17 |
| Vitals/structured only (MLP) | 3 | 0.433 ± 0.006  [0.415, 0.450] | 0.631 ± 0.002 | 0.324 ± 0.090  [0.254, 0.392] | 0.585 ± 0.029 | 0.148 ± 0.008  [0.139, 0.157] | 0.299 ± 0.007 | 0.111/0.031 | 12 |
| Concatenation fusion | 3 | 0.559 ± 0.003  [0.542, 0.578] | 0.702 ± 0.004 | 0.444 ± 0.049  [0.372, 0.524] | 0.477 ± 0.016 | 0.361 ± 0.005  [0.340, 0.376] | 0.386 ± 0.010 | 0.022/0.012 | 16 |
| Concat, urgency-only (single-task) | 3 | 0.558 ± 0.005  [0.539, 0.577] | 0.696 ± 0.012 | 0.368 ± 0.034  [0.299, 0.442] | 0.468 ± 0.041 | 0.030 ± 0.014  [0.028, 0.033] | 0.047 ± 0.047 | 0.031/0.016 | 7 |
| Concat, specialist-only (single-task) | 3 | 0.157 ± 0.038  [0.153, 0.161] | 0.220 ± 0.102 | 0.277 ± 0.240  [0.239, 0.318] | 0.260 ± 0.133 | 0.365 ± 0.004  [0.345, 0.383] | 0.385 ± 0.005 | 0.118/0.069 | 7 |
| Gated fusion (no mask, no aug.) | 3 | 0.564 ± 0.006  [0.547, 0.583] | 0.697 ± 0.009 | 0.446 ± 0.031  [0.372, 0.527] | 0.450 ± 0.029 | 0.362 ± 0.012  [0.341, 0.379] | 0.386 ± 0.009 | 0.037/0.019 | 10 |
| Gated + missing indicators | 3 | 0.565 ± 0.005  [0.547, 0.584] | 0.707 ± 0.003 | 0.441 ± 0.034  [0.366, 0.518] | 0.479 ± 0.015 | 0.368 ± 0.007  [0.347, 0.386] | 0.390 ± 0.008 | 0.035/0.015 | 9 |
| Gated + mask augmentation only | 3 | 0.553 ± 0.008  [0.536, 0.572] | 0.703 ± 0.001 | 0.390 ± 0.092  [0.321, 0.469] | 0.442 ± 0.019 | 0.374 ± 0.013  [0.352, 0.393] | 0.388 ± 0.016 | 0.039/0.015 | 9 |
| Concat + indicators + augmentation | 3 | 0.568 ± 0.006  [0.550, 0.587] | 0.702 ± 0.007 | 0.395 ± 0.066  [0.324, 0.469] | 0.447 ± 0.050 | 0.368 ± 0.004  [0.347, 0.386] | 0.386 ± 0.009 | 0.030/0.013 | 7 |
| Gated + indicators + augmentation (candidate) | 3 | 0.562 ± 0.003  [0.545, 0.581] | 0.706 ± 0.002 | 0.404 ± 0.076  [0.333, 0.486] | 0.477 ± 0.024 | 0.376 ± 0.007  [0.354, 0.394] | 0.389 ± 0.019 | 0.034/0.013 | 8 |
| Candidate, urgency-only | 3 | 0.566 ± 0.006  [0.547, 0.585] | 0.706 ± 0.003 | 0.333 ± 0.028  [0.267, 0.406] | 0.444 ± 0.025 | 0.038 ± 0.012  [0.036, 0.041] | 0.073 ± 0.025 | 0.036/0.016 | 9 |
| Candidate, specialist-only | 3 | 0.172 ± 0.051  [0.169, 0.176] | 0.293 ± 0.132 | 0.091 ± 0.017  [0.065, 0.117] | 0.651 ± 0.232 | 0.372 ± 0.006  [0.350, 0.389] | 0.386 ± 0.013 | 0.070/0.061 | 8 |
| LightGBM text-emb + structured | 3 | 0.555 ± 0.010  [0.538, 0.574] | 0.705 ± 0.002 | 0.348 ± 0.040  [0.284, 0.426] | 0.460 ± 0.002 | 0.357 ± 0.004  [0.337, 0.374] | 0.385 ± 0.004 | 0.029/0.024 | 20 |
| LightGBM structured only | 3 | 0.432 ± 0.001  [0.414, 0.449] | 0.641 ± 0.001 | 0.294 ± 0.013  [0.222, 0.365] | 0.577 ± 0.003 | 0.142 ± 0.004  [0.133, 0.151] | 0.303 ± 0.002 | 0.107/0.035 | 16 |

## Table 2. Paired differences on identical test cases (patient-grouped bootstrap, seed-averaged metrics; positive = first model better; not a significance test)

| Comparison | Urgency macro-F1 | Critical recall | Under-triage (neg = better) | Specialist macro-F1 |
|---|---|---|---|---|
| proposed_mt - concat_mt | 0.003 [-0.005, 0.012] | -0.038 [-0.075, 0.000] | 0.000 [-0.005, 0.006] | 0.015 [0.005, 0.025] |
| proposed_mt - concat_ind_aug_mt | -0.005 [-0.014, 0.003] | 0.011 [-0.023, 0.045] | 0.031 [0.026, 0.035] | 0.008 [0.001, 0.015] |
| proposed_mt - gated_plain_mt | -0.002 [-0.011, 0.007] | -0.041 [-0.077, -0.005] | 0.027 [0.023, 0.032] | 0.014 [0.007, 0.021] |
| proposed_mt - text_mt | 0.077 [0.058, 0.099] | 0.274 [0.205, 0.347] | -0.028 [-0.043, -0.013] | 0.035 [0.025, 0.045] |
| concat_mt - text_mt | 0.074 [0.053, 0.095] | 0.312 [0.240, 0.385] | -0.028 [-0.043, -0.013] | 0.020 [0.009, 0.031] |
| concat_mt - struct_mt | 0.127 [0.112, 0.144] | 0.121 [0.057, 0.189] | -0.107 [-0.122, -0.093] | 0.211 [0.195, 0.230] |
| proposed_mt - proposed_st_urg | -0.004 [-0.012, 0.006] | 0.072 [0.039, 0.109] | 0.034 [0.028, 0.040] | 0.336 [0.316, 0.356] |
| proposed_mt - proposed_st_spec | 0.390 [0.372, 0.409] | 0.316 [0.240, 0.396] | -0.174 [-0.194, -0.155] | 0.004 [-0.002, 0.010] |
| concat_mt - concat_st_urg | 0.001 [-0.009, 0.012] | 0.075 [0.030, 0.122] | 0.009 [0.004, 0.015] | 0.329 [0.310, 0.346] |
| concat_mt - concat_st_spec | 0.402 [0.385, 0.420] | 0.168 [0.085, 0.257] | 0.217 [0.198, 0.235] | -0.005 [-0.013, 0.003] |
| proposed_mt - gated_ind_mt | -0.003 [-0.010, 0.005] | -0.036 [-0.069, -0.007] | -0.002 [-0.006, 0.003] | 0.007 [0.000, 0.015] |
| proposed_mt - gated_aug_noind_mt | 0.009 [0.003, 0.015] | 0.015 [-0.010, 0.040] | 0.036 [0.031, 0.041] | 0.002 [-0.004, 0.007] |
| proposed_mt - lgbm_concat | 0.007 [-0.004, 0.019] | 0.057 [0.014, 0.105] | 0.018 [0.011, 0.026] | 0.019 [0.006, 0.031] |

## Table 3. Urgency per-class precision / recall / F1 (mean over seeds), test support in brackets

| Model | Low | Medium | High | Critical |
|---|---|---|---|---|
| Text only (MLP) | 0.45 / 0.55 / 0.50 (1600) | 0.76 / 0.75 / 0.75 (10460) | 0.49 / 0.48 / 0.49 (3771) | 0.47 / 0.13 / 0.20 (136) |
| Vitals/structured only (MLP) | 0.27 / 0.17 / 0.21 (1600) | 0.72 / 0.83 / 0.77 (10460) | 0.54 / 0.38 / 0.44 (3771) | 0.32 / 0.32 / 0.31 (136) |
| Concatenation fusion | 0.49 / 0.58 / 0.53 (1600) | 0.78 / 0.81 / 0.79 (10460) | 0.60 / 0.48 / 0.53 (3771) | 0.34 / 0.44 / 0.38 (136) |
| Gated + indicators + augmentation (candidate) | 0.51 / 0.57 / 0.54 (1600) | 0.78 / 0.81 / 0.80 (10460) | 0.60 / 0.49 / 0.54 (3771) | 0.37 / 0.40 / 0.38 (136) |
| LightGBM text-emb + structured | 0.49 / 0.59 / 0.54 (1600) | 0.79 / 0.80 / 0.79 (10460) | 0.59 / 0.51 / 0.55 (3771) | 0.34 / 0.35 / 0.34 (136) |

## Table 4. Urgency confusion matrices (rows = true, columns = predicted; mean counts over seeds)

**Concatenation fusion**

| true \ pred | Low | Medium | High | Critical |
|---|---|---|---|---|
| Low | 936 | 619 | 45 | 0 |
| Medium | 886 | 8431 | 1123 | 19 |
| High | 108 | 1737 | 1822 | 103 |
| Critical | 0 | 19 | 57 | 60 |

**Gated + indicators + augmentation (candidate)**

| true \ pred | Low | Medium | High | Critical |
|---|---|---|---|---|
| Low | 914 | 645 | 42 | 0 |
| Medium | 803 | 8517 | 1122 | 19 |
| High | 87 | 1759 | 1845 | 81 |
| Critical | 0 | 20 | 61 | 55 |

**LightGBM text-emb + structured**

| true \ pred | Low | Medium | High | Critical |
|---|---|---|---|---|
| Low | 952 | 594 | 54 | 1 |
| Medium | 881 | 8362 | 1204 | 12 |
| High | 100 | 1679 | 1913 | 79 |
| Critical | 1 | 15 | 72 | 47 |

## Table 5. Specialist (admitted patients only) per-class metrics, mean over seeds

**Concatenation fusion**

| Class | Test support | Precision | Recall | F1 | Included in macro-F1 (support>0) | Included in macro-F1 (support>=50) |
|---|---|---|---|---|---|---|
| CARDIO_PULM | 737 | 0.39 | 0.49 | 0.43 | yes | yes |
| ED | 1556 | 0.43 | 0.22 | 0.29 | yes | yes |
| ENT_OPHTHALMO | 38 | 0.24 | 0.67 | 0.35 | yes | no (support < 50) |
| GEN_MED | 2082 | 0.50 | 0.47 | 0.48 | yes | yes |
| GI | 117 | 0.14 | 0.24 | 0.18 | yes | yes |
| NEURO | 206 | 0.27 | 0.44 | 0.33 | yes | yes |
| OBGYN | 46 | 0.27 | 0.43 | 0.32 | yes | no (support < 50) |
| ONCOLOGY_HEME | 631 | 0.30 | 0.30 | 0.30 | yes | yes |
| ORTHO | 134 | 0.21 | 0.50 | 0.29 | yes | yes |
| PEDS | 0 | 0.00 | 0.00 | 0.00 | no (unsupported) | no (support < 50) |
| PSYCH | 93 | 0.67 | 0.88 | 0.76 | yes | yes |
| RENAL_URO | 55 | 0.14 | 0.35 | 0.19 | yes | yes |
| SURGERY | 683 | 0.38 | 0.41 | 0.40 | yes | yes |

Macro-F1 over supported classes (support>0, 12 classes) = 0.361; over classes with support>=50 (10 classes) = 0.365.

**Gated + indicators + augmentation (candidate)**

| Class | Test support | Precision | Recall | F1 | Included in macro-F1 (support>0) | Included in macro-F1 (support>=50) |
|---|---|---|---|---|---|---|
| CARDIO_PULM | 737 | 0.39 | 0.51 | 0.44 | yes | yes |
| ED | 1556 | 0.41 | 0.24 | 0.30 | yes | yes |
| ENT_OPHTHALMO | 38 | 0.22 | 0.65 | 0.32 | yes | no (support < 50) |
| GEN_MED | 2082 | 0.54 | 0.42 | 0.47 | yes | yes |
| GI | 117 | 0.20 | 0.19 | 0.19 | yes | yes |
| NEURO | 206 | 0.27 | 0.49 | 0.35 | yes | yes |
| OBGYN | 46 | 0.62 | 0.39 | 0.48 | yes | no (support < 50) |
| ONCOLOGY_HEME | 631 | 0.30 | 0.32 | 0.31 | yes | yes |
| ORTHO | 134 | 0.23 | 0.50 | 0.31 | yes | yes |
| PEDS | 0 | 0.00 | 0.00 | 0.00 | no (unsupported) | no (support < 50) |
| PSYCH | 93 | 0.65 | 0.89 | 0.75 | yes | yes |
| RENAL_URO | 55 | 0.14 | 0.34 | 0.20 | yes | yes |
| SURGERY | 683 | 0.35 | 0.50 | 0.41 | yes | yes |

Macro-F1 over supported classes (support>0, 12 classes) = 0.376; over classes with support>=50 (10 classes) = 0.371.

## Table 6. Missing-modality robustness (mean over seeds): urgency macro-F1 / critical recall / specialist macro-F1

| Model | complete | vit10 | vit30 | vit50 | vit100 | txt30 | txt50 | both | text_drop |
|---|---|---|---|---|---|---|---|---|---|
| Text only (MLP) | 0.485 / 0.13 / 0.340 | 0.485 / 0.13 / 0.340 | 0.485 / 0.13 / 0.340 | 0.485 / 0.13 / 0.340 | 0.485 / 0.13 / 0.340 | 0.430 / 0.12 / 0.287* | 0.376 / 0.08 / 0.246* | 0.379 / 0.09 / 0.247* | 0.147 / 0.00 / 0.033 |
| Vitals/structured only (MLP) | 0.433 / 0.32 / 0.148 | 0.420 / 0.27 / 0.145 | 0.391 / 0.18 / 0.137 | 0.358 / 0.12 / 0.125 | 0.246 / 0.00 / 0.082 | 0.433 / 0.32 / 0.148* | 0.433 / 0.32 / 0.148* | 0.398 / 0.21 / 0.134* | 0.433 / 0.32 / 0.148 |
| Concatenation fusion | 0.559 / 0.44 / 0.361 | 0.553 / 0.39 / 0.360 | 0.535 / 0.31 / 0.356 | 0.516 / 0.25 / 0.349 | 0.439 / 0.11 / 0.336 | 0.517 / 0.43 / 0.305* | 0.485 / 0.40 / 0.269* | 0.457 / 0.27 / 0.265* | 0.406 / 0.35 / 0.103 |
| Concat, urgency-only (single-task) | 0.558 / 0.37 / 0.030 | 0.548 / 0.32 / 0.030 | 0.529 / 0.25 / 0.029 | 0.509 / 0.21 / 0.027 | 0.434 / 0.10 / 0.024 | n/a | n/a | n/a | 0.410 / 0.34 / 0.024 |
| Concat, specialist-only (single-task) | 0.157 / 0.28 / 0.365 | 0.157 / 0.28 / 0.364 | 0.156 / 0.26 / 0.359 | 0.157 / 0.27 / 0.356 | 0.158 / 0.24 / 0.342 | n/a | n/a | n/a | 0.150 / 0.39 / 0.108 |
| Gated fusion (no mask, no aug.) | 0.564 / 0.45 / 0.362 | 0.559 / 0.41 / 0.361 | 0.538 / 0.30 / 0.358 | 0.518 / 0.24 / 0.355 | 0.434 / 0.09 / 0.342 | 0.507 / 0.43 / 0.304* | 0.470 / 0.45 / 0.263* | 0.447 / 0.31 / 0.261* | 0.355 / 0.53 / 0.116 |
| Gated + missing indicators | 0.565 / 0.44 / 0.368 | 0.541 / 0.41 / 0.364 | 0.504 / 0.35 / 0.347 | 0.475 / 0.31 / 0.331 | 0.406 / 0.10 / 0.261 | 0.518 / 0.45 / 0.308* | 0.480 / 0.43 / 0.268* | 0.408 / 0.39 / 0.249* | 0.382 / 0.48 / 0.112 |
| Gated + mask augmentation only | 0.553 / 0.39 / 0.374 | 0.548 / 0.36 / 0.373 | 0.534 / 0.28 / 0.370 | 0.518 / 0.23 / 0.368 | 0.443 / 0.08 / 0.358 | 0.522 / 0.37 / 0.318* | 0.500 / 0.34 / 0.279* | 0.478 / 0.25 / 0.278* | 0.409 / 0.33 / 0.127 |
| Concat + indicators + augmentation | 0.568 / 0.39 / 0.368 | 0.561 / 0.37 / 0.368 | 0.545 / 0.31 / 0.366 | 0.533 / 0.27 / 0.362 | 0.477 / 0.12 / 0.351 | 0.526 / 0.36 / 0.316* | 0.501 / 0.33 / 0.281* | 0.483 / 0.28 / 0.273* | 0.416 / 0.27 / 0.123 |
| Gated + indicators + augmentation (candidate) | 0.562 / 0.40 / 0.376 | 0.557 / 0.38 / 0.374 | 0.542 / 0.32 / 0.371 | 0.526 / 0.26 / 0.368 | 0.472 / 0.12 / 0.356 | 0.527 / 0.38 / 0.319* | 0.500 / 0.34 / 0.279* | 0.487 / 0.29 / 0.280* | 0.408 / 0.30 / 0.125 |
| Candidate, urgency-only | 0.566 / 0.33 / 0.038 | 0.561 / 0.31 / 0.038 | 0.549 / 0.27 / 0.037 | 0.535 / 0.23 / 0.035 | 0.484 / 0.11 / 0.030 | n/a | n/a | n/a | 0.413 / 0.29 / 0.050 |
| Candidate, specialist-only | 0.172 / 0.09 / 0.372 | 0.173 / 0.10 / 0.370 | 0.173 / 0.10 / 0.368 | 0.171 / 0.10 / 0.363 | 0.174 / 0.13 / 0.358 | n/a | n/a | n/a | 0.145 / 0.10 / 0.124 |
| LightGBM text-emb + structured | 0.555 / 0.35 / 0.357 | 0.529 / 0.35 / 0.355 | 0.484 / 0.32 / 0.339 | 0.450 / 0.30 / 0.331 | 0.398 / 0.16 / 0.276 | 0.520 / 0.26 / 0.304 | 0.487 / 0.19 / 0.260 | 0.418 / 0.21 / 0.240 | 0.379 / 0.08 / 0.074 |
| LightGBM structured only | 0.432 / 0.29 / 0.142 | 0.390 / 0.30 / 0.135 | 0.303 / 0.26 / 0.117 | 0.234 / 0.22 / 0.097 | 0.077 / 0.00 / 0.069 | 0.432 / 0.29 / 0.142 | 0.432 / 0.29 / 0.142 | 0.309 / 0.31 / 0.119 | 0.432 / 0.29 / 0.142 |

*Neural txt30/txt50/both come from the retrained checkpoint-enabled runs (see Table 7); all other cells come from the original runs. LightGBM cells are from one run family.

## Table 7. Checkpoint reproducibility (retrained vs original, same seed and code)

| Model | Seed | Urgency macro-F1 diff | Specialist macro-F1 diff | Epochs (orig / retrained) |
|---|---|---|---|---|
| Concat + indicators + augmentation | 0 | +0.00000 | +0.00000 | 13 / 13 |
| Concat + indicators + augmentation | 1 | +0.00000 | +0.00000 | 16 / 16 |
| Concat + indicators + augmentation | 2 | +0.00000 | +0.00000 | 11 / 11 |
| Concatenation fusion | 0 | +0.00000 | +0.00000 | 15 / 15 |
| Concatenation fusion | 1 | +0.00000 | +0.00000 | 14 / 14 |
| Concatenation fusion | 2 | +0.00000 | +0.00000 | 18 / 18 |
| Gated + mask augmentation only | 0 | +0.00000 | +0.00000 | 13 / 13 |
| Gated + mask augmentation only | 1 | +0.00000 | +0.00000 | 10 / 10 |
| Gated + mask augmentation only | 2 | +0.00000 | +0.00000 | 11 / 11 |
| Gated + missing indicators | 0 | +0.00000 | +0.00000 | 14 / 14 |
| Gated + missing indicators | 1 | +0.00000 | +0.00000 | 14 / 14 |
| Gated + missing indicators | 2 | +0.00000 | +0.00000 | 18 / 18 |
| Gated fusion (no mask, no aug.) | 0 | +0.00000 | +0.00000 | 14 / 14 |
| Gated fusion (no mask, no aug.) | 1 | +0.00000 | +0.00000 | 18 / 18 |
| Gated fusion (no mask, no aug.) | 2 | +0.00000 | +0.00000 | 9 / 9 |
| Gated + indicators + augmentation (candidate) | 0 | +0.00000 | +0.00000 | 13 / 13 |
| Gated + indicators + augmentation (candidate) | 1 | +0.00000 | +0.00000 | 10 / 10 |
| Gated + indicators + augmentation (candidate) | 2 | +0.00000 | +0.00000 | 10 / 10 |
| Vitals/structured only (MLP) | 0 | +0.00000 | +0.00000 | 14 / 14 |
| Vitals/structured only (MLP) | 1 | +0.00000 | +0.00000 | 13 / 13 |
| Vitals/structured only (MLP) | 2 | +0.00000 | +0.00000 | 7 / 7 |
| Text only (MLP) | 0 | +0.00000 | +0.00000 | 10 / 10 |
| Text only (MLP) | 1 | +0.00000 | +0.00000 | 23 / 23 |
| Text only (MLP) | 2 | +0.00000 | +0.00000 | 21 / 21 |

## Table 8. Human-escalation (low urgency-confidence cases sent to a clinician; threshold from validation, 80% coverage)

| Model | Accuracy on kept | Under-triage (High/Crit predicted Low/Med, not escalated) | Under-triage without escalation |
|---|---|---|---|
| Text only (MLP) | 0.708 ± 0.010 | 0.441 ± 0.004 | 0.505 ± 0.007 |
| Vitals/structured only (MLP) | 0.687 ± 0.012 | 0.450 ± 0.026 | 0.585 ± 0.029 |
| Concatenation fusion | 0.751 ± 0.007 | 0.357 ± 0.014 | 0.477 ± 0.016 |
| Concat, urgency-only (single-task) | 0.739 ± 0.017 | 0.350 ± 0.044 | 0.468 ± 0.041 |
| Concat, specialist-only (single-task) | 0.217 ± 0.108 | 0.199 ± 0.113 | 0.260 ± 0.133 |
| Gated fusion (no mask, no aug.) | 0.743 ± 0.011 | 0.335 ± 0.026 | 0.450 ± 0.029 |
| Gated + missing indicators | 0.756 ± 0.004 | 0.362 ± 0.016 | 0.479 ± 0.015 |
| Gated + mask augmentation only | 0.750 ± 0.001 | 0.330 ± 0.022 | 0.442 ± 0.019 |
| Concat + indicators + augmentation | 0.747 ± 0.015 | 0.337 ± 0.048 | 0.447 ± 0.050 |
| Gated + indicators + augmentation (candidate) | 0.758 ± 0.003 | 0.356 ± 0.029 | 0.477 ± 0.024 |
| Candidate, urgency-only | 0.754 ± 0.006 | 0.329 ± 0.021 | 0.444 ± 0.025 |
| Candidate, specialist-only | 0.262 ± 0.107 | 0.545 ± 0.185 | 0.651 ± 0.232 |
| LightGBM text-emb + structured | 0.757 ± 0.001 | 0.345 ± 0.001 | 0.460 ± 0.002 |
| LightGBM structured only | 0.707 ± 0.002 | 0.446 ± 0.003 | 0.577 ± 0.003 |