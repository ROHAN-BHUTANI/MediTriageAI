# 03 Training and checkpoint manifest (age-free v1)

| Architecture | Seed | Epochs | Best val score | Train s | Struct input width | Checkpoint sha256 (16) |
|---|---|---|---|---|---|---|
| Text only | 0 | 15 | 0.4039 | 47 | 11 | fac07a2b478c40ea |
| Text only | 1 | 26 | 0.4066 | 90 | 11 | e4e0a7f76aa04743 |
| Text only | 2 | 19 | 0.4046 | 63 | 11 | 8690d2db32fd16fc |
| Vitals only | 0 | 8 | 0.2502 | 24 | 11 | c9ca4cdcd40423f9 |
| Vitals only | 1 | 10 | 0.2562 | 30 | 11 | b0122d2c773d34f8 |
| Vitals only | 2 | 17 | 0.2612 | 49 | 11 | 2beb9ce2bf2ae0d4 |
| Concat fusion | 0 | 14 | 0.4528 | 79 | 11 | e3b9bdf1c2d6e97b |
| Concat fusion | 1 | 14 | 0.4513 | 79 | 11 | 70dc0d726754fd53 |
| Concat fusion | 2 | 18 | 0.4504 | 100 | 11 | 8868ab313e546f60 |
| Gated (plain) | 0 | 14 | 0.4516 | 59 | 11 | c5c0eadb19476264 |
| Gated (plain) | 1 | 13 | 0.4552 | 59 | 11 | 311cafa3e4292306 |
| Gated (plain) | 2 | 9 | 0.4457 | 45 | 11 | 1af4c1d6b48ed9bd |
| Gated + indicators | 0 | 10 | 0.4505 | 48 | 17 | 1b2358c5ed636105 |
| Gated + indicators | 1 | 14 | 0.4529 | 66 | 17 | c25803322e6688d9 |
| Gated + indicators | 2 | 11 | 0.4501 | 49 | 17 | 211c2db4d34588ed |
| Gated + augmentation | 0 | 12 | 0.4509 | 51 | 11 | 4048e8ccc972e5dd |
| Gated + augmentation | 1 | 16 | 0.4517 | 79 | 11 | 217db7f9ac076b51 |
| Gated + augmentation | 2 | 17 | 0.4532 | 81 | 11 | 18d30543f0d0e43b |
| Concat + ind. + aug. | 0 | 13 | 0.4506 | 56 | 17 | 1077bc6171b572f4 |
| Concat + ind. + aug. | 1 | 15 | 0.4476 | 69 | 17 | a245bdf4141105c0 |
| Concat + ind. + aug. | 2 | 11 | 0.4437 | 44 | 17 | d619e58ca0ad8a49 |
| Gated + ind. + aug. | 0 | 12 | 0.4517 | 56 | 17 | a432b5967ba4d6ad |
| Gated + ind. + aug. | 1 | 15 | 0.4514 | 64 | 17 | d6a867c20fbaae21 |
| Gated + ind. + aug. | 2 | 10 | 0.4509 | 51 | 17 | 516f4a8dfe300411 |

All 24 trained and saved without failure; none reached the 30-epoch cap. Original 24 checkpoints in `results/mm/checkpoints/` untouched (modification times 01:08-01:30 on 2026-12-10, before the age-free work began).