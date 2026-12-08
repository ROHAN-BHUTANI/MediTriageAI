# Adversarial internal review of the ALC-FS addition (2026-12-01)

| Question | Answer | Evidence |
|---|---|---|
| Is the question distinct from the literature? | Partly. Method is classical; the ESI cross-site application and measurements are the new part. | NOVELTY audit |
| Target leakage? | No. Threshold uses only calibration critical scores; held-out miss excludes calibration visits exactly (sorted-array subtraction). Model was trained on MIMIC only. | `ts_alc_fs.py` `Pop.heldout`; `test_threshold_uses_only_critical_scores_and_is_order_invariant` |
| Patient leakage? | MC-MED: one random visit per patient, so patients are independent. NHAMCS visit draws ignore hospitals (tests theory only); cluster draws respect them. | script |
| Is the guarantee valid? | Yes for independent critical calibration scores from the target distribution; ties are conservative. | derivation; simulation tests (n=45..250, delta 0.10 and 0.05); ties test |
| Do experiments agree with theory? | MC-MED: attainment 0.915-0.957 for >=48 critical visits (target 0.90; 2000 draws, SE about 0.006). NHAMCS independent visits: 0.915-0.94. | `alc_fs.json` |
| Where does it fail? | NHAMCS hospital-year draws: 0.91 at 300 visits falling to 0.84 at 2500, below 0.90. Visits within a hospital are dependent and hospitals differ; the guarantee is not claimed there. | `alc_fs.json`, paper Table and Discussion |
| Is the comparison to marginal CRC a straw man? | Partly: marginal CRC only promises an average. The paper says so; the point is that an average guarantee is the wrong target for a hospital that calibrates once. | paper Method |
| Cost of the guarantee? | Higher flag rate (0.89 vs 0.79 at 300 MC-MED visits; 0.80 vs 0.76 at 2500) and refusal below n_min. | table |
| Is attainment at small n meaningful? | At n below n_min the rule flags everyone (miss 0), so attainment 1.0 is trivial; the table's defer column and flag rate expose this. | table caption |
| Did we fit a sample-size law? | No. The analytic n_min is the planning rule; no empirical law claimed. | paper |
| Negative findings reported? | Yes: NHAMCS clustered shortfall, workload price, source threshold failure at MC-MED, over-conservative source threshold at NHAMCS (flags 0.88). | paper |
| Is the gain from the rule statistically meaningful? | Attainment differences (0.92 vs 0.57 at 2500 MC-MED) are far beyond Monte-Carlo error. | Wilson intervals stored in JSON |

## Unresolved weaknesses
1. Finite pools: draws come from a fixed pool (60,837 patients; 25,072 visits), not new hospitals; no real prospective or temporal-split check. MC-MED is one hospital.
2. Clustered dependence is only measured, not solved; a cluster-aware rule (hospital as unit, or block bound) is future work.
3. ESI label noise and the unreviewed critical definition and 5% target (needs clinicians).
4. Ties and discrete scores were tested only synthetically.
5. The ALC-FS name is provisional; a reviewer will say the contribution is an application.
6. Single model family (LightGBM A and C); the rule is model-agnostic but untested on other scorers.
7. Paper not yet compiled; page count unknown.
