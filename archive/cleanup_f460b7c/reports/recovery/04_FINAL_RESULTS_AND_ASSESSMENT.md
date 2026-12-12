# 04 Final results and assessment (MC-MED, multimodal multi-task triage)

Full tables: `results/mm/TABLES.md` (generated from `results/mm/summary.json`). Nothing is committed. All numbers are test-set, 3 seeds, patient-grouped splits; bootstrap = 1000 patient-grouped resamples of the test set with seed-averaged metrics (MRN was available, so repeated visits by one patient are resampled together).

## What was run
- 12 neural configurations x 3 seeds = 36 runs, all completed; none hit the 30-epoch cap; no NaN or failed run. 6 LightGBM runs (text-embedding+structured, structured only; 3 seeds).
- Text = frozen multilingual MiniLM embedding of the chief complaint (English text only). Structured = 6 triage vitals, age, sex, arrival mode (+ missing indicators where stated). Splits: patient-grouped, 73,965 / 15,902 / 15,967 visits.
- Model selection on validation macro-F1; test scored after training. The protocol was not changed after test results. Declared additions (partial-text and joint degradation; checkpoint-saving retraining) were added before their results existed; results for them are marked exploratory.

## Specialist (admitting-service) population
Labelled = admitted patients only: train 30,029, validation 6,417, test 6,378 (of 73,965 / 15,902 / 15,967). 12 classes supported; PEDS has zero adult examples and is unsupported. Test supports: CARDIO_PULM 737, ED 1,556, ENT_OPHTHALMO 38, GEN_MED 2,082, GI 117, NEURO 206, OBGYN 46, ONCOLOGY_HEME 631, ORTHO 134, PSYCH 93, RENAL_URO 55, SURGERY 683. Macro-F1 rule: average over classes with test support > 0 (12 classes); a stricter rule (support >= 50, 10 classes) is also shown in Table 5 and changes the value by < 0.01. Unlabelled visits are masked, never treated as negatives.
Selection bias: labelled patients are older (mean age 62 vs 48), have lower SpO2 and higher HR, and are mostly ESI 2-3 (93% of ESI-1 visits are labelled vs 5% of ESI-4/5). Discharged patients have no label. So the model predicts which service admits an already-admitted patient; it says nothing about discharged ED visits or about which specialist a patient should see. "Emergency Medicine"/"Critical Care" admissions are grouped into ED (recall only 0.22: the label is ambiguous).

## Main results (mean over 3 seeds)
| Model | Urgency macro-F1 [95% CI] | Critical recall [95% CI] | Specialist macro-F1 [95% CI] |
|---|---|---|---|
| Text only | 0.485 [0.465, 0.508] | 0.13 [0.08, 0.19] | 0.340 [0.321, 0.358] |
| Structured only | 0.433 [0.415, 0.450] | 0.32 [0.25, 0.39] | 0.148 [0.139, 0.157] |
| Concatenation fusion | 0.559 [0.542, 0.578] | 0.44 [0.37, 0.52] | 0.361 [0.340, 0.376] |
| Candidate (gated + indicators + augmentation) | 0.562 [0.545, 0.581] | 0.40 [0.33, 0.49] | 0.376 [0.354, 0.394] |
| LightGBM text-emb + structured | 0.555 [0.538, 0.574] | 0.35 [0.28, 0.43] | 0.357 [0.337, 0.374] |
| LightGBM structured only | 0.432 [0.414, 0.449] | 0.29 [0.22, 0.37] | 0.142 [0.133, 0.151] |

Paired differences on identical test visits (Table 2 of TABLES.md): fusion vs text only +0.074 urgency macro-F1 [0.053, 0.095], +0.020 specialist [0.009, 0.031]; fusion vs structured only +0.127 [0.112, 0.144] and +0.211 [0.195, 0.230]. Candidate vs plain concatenation: +0.003 urgency [-0.005, 0.012] (no difference), critical recall -0.038 [-0.075, 0.000], specialist +0.015 [0.005, 0.025]. Candidate vs LightGBM text+structured: +0.007 urgency [-0.004, 0.019], +0.019 specialist [0.006, 0.031]. Seed sd of urgency macro-F1 is 0.002 to 0.008, so the fusion gain is reproducible across seeds; critical recall varies much more (sd up to 0.09). Intervals are bootstrap intervals over test patients, not significance tests, and cover test-set sampling plus the seed-average, not retraining variance beyond 3 seeds.

## Critical (ESI-1) analysis (136 test visits, so wide intervals)
Candidate: precision 0.37, recall 0.40, F1 0.38; concatenation 0.34 / 0.44 / 0.38; LightGBM 0.34 / 0.35 / 0.34; text only 0.47 / 0.13 / 0.20; structured only 0.32 / 0.32 / 0.31. Confusion (candidate, mean counts): of 136 critical visits, 55 predicted Critical, 61 High, 20 Medium. Under-triage (true High or Critical predicted Low or Medium): 0.44 to 0.49 for the neural fusion models and 0.46 for LightGBM; with a validation-chosen low-confidence escalation at 80% coverage this falls to 0.33 to 0.36 (Table 8), still far too high for any safety claim. Text alone misses almost all critical cases (recall 0.13): vitals carry the critical signal.

## Missing-modality robustness (urgency macro-F1; artificial corruption at test time only; natural missingness is small: temperature 8%, other vitals < 1%, text 0%)
| Condition | Text only | Struct only | Concat fusion | Gated+ind. (no aug.) | Concat+ind.+aug. | Candidate | LightGBM concat |
|---|---|---|---|---|---|---|---|
| complete | 0.485 | 0.433 | 0.559 | 0.565 | 0.568 | 0.562 | 0.555 |
| 30% vitals missing | 0.485 | 0.391 | 0.535 | 0.504 | 0.545 | 0.542 | 0.484 |
| all vitals missing | 0.485 | 0.246 | 0.439 | 0.406 | 0.477 | 0.472 | 0.398 |
| 30% words dropped* | 0.430 | 0.433 | 0.517 | 0.518 | 0.526 | 0.527 | 0.520 |
| 50% words dropped* | 0.376 | 0.433 | 0.485 | 0.480 | 0.501 | 0.500 | 0.487 |
| 50% words + 30% vitals* | 0.379 | 0.398 | 0.457 | 0.408 | 0.483 | 0.487 | 0.418 |
| text removed | 0.147 | 0.433 | 0.406 | 0.382 | 0.416 | 0.408 | 0.379 |
\*neural cells from retrained checkpoint runs (below). Identical corruption patterns (same seeds and generation code) are applied to all models.

Reading: (1) fusion trained without mask augmentation is not robust: with all vitals missing it falls below text only (0.439 vs 0.485), and adding missing indicators without augmentation makes it worse (0.406), because indicators never equal 1 in training. (2) Mask augmentation recovers most of the loss (0.47 to 0.48) but still stays slightly below text only when vitals are completely absent. (3) With partial text or joint degradation, augmented fusion beats both single-modality baselines (e.g. 0.50 vs 0.376 and 0.433 at 50% word loss). (4) When text is removed entirely every fusion model falls below structured only (0.41 vs 0.433). (5) The gate adds nothing over concatenation with the same augmentation (concat+ind.+aug. equals or slightly exceeds the candidate in most cells; differences < 0.01 and no interval computed). So the robustness evidence supports modality-dropout-style augmentation, not the gated architecture. Robustness cells have no bootstrap intervals and only 3 seeds; treat differences below about 0.01 as noise. LightGBM was not trained with augmentation, so its larger drop compares methods, not just model families.

## Checkpoint reproducibility
Original runs saved no checkpoints. The 24 retrained runs (8 multi-task neural configurations x 3 seeds) used the same code, seeds, split, preprocessing, hyperparameters and evaluation: epochs matched exactly and the differences in urgency and specialist macro-F1 versus the original runs were exactly 0.00000 in all 24 cases (Table 7). They are therefore treated as the same experiment, reproduced exactly on this CPU/software stack (single machine; not tested on other hardware). Checkpoints: `results/mm/checkpoints/`.

## Error analysis (aggregates)
Urgency: the main error is High predicted Medium (about 1,740 of 3,771 High visits, 46%) and Medium predicted High (about 1,120); Low and Medium are also confused (about 620 Low predicted Medium). Critical visits go to High (about 60) rather than Medium (about 20), so most critical errors are adjacent. Specialist (admitted only): best classes PSYCH F1 0.75, GEN_MED 0.47, CARDIO_PULM 0.43; weakest GI 0.18-0.19 and RENAL_URO 0.19-0.20; ED recall 0.22-0.24 (ambiguous label); ENT_OPHTHALMO (38) and OBGYN (46) are too small for stable estimates. Mean confidences are reasonably calibrated after temperature scaling (urgency ECE 0.012 to 0.019 for fusion models; raw 0.02 to 0.04).

## Final scientific assessment
- **Does fusion consistently improve urgency prediction?** Yes over text-only and structured-only (+0.07 and +0.13 macro-F1, intervals clear of zero, small seed variance). It does not beat a LightGBM baseline on the same features in any clear way (+0.007, interval includes 0).
- **Admitting service?** Small gain over text only (+0.02) and a large one over structured only (the vitals barely help alone); candidate vs plain concatenation +0.015 [0.005, 0.025], small and exploratory. Specialist macro-F1 stays about 0.36-0.38.
- **Which task benefits most?** Urgency (about +15% relative to text only) more than specialist (about +6%).
- **Multi-task vs single-task:** no gain on urgency macro-F1 (+0.001 [-0.009, 0.012]) or specialist (-0.005 [-0.013, 0.003]); critical recall is higher in multi-task models (+0.075 [0.03, 0.12]) but is noisy across seeds. Cross-task columns of single-task models are not meaningful (their other head is untrained).
- **Gated fusion / missingness-aware gate:** no demonstrated benefit over concatenation; the component that helps robustness is mask augmentation. No novel architecture is claimed (see 03_NOVELTY_AND_PRIOR_WORK.md).
- **Does the benefit survive missing modalities?** Partly: yes for partial vitals and partial text with augmentation; no when a modality is entirely absent (below the surviving single modality for text removal; just below text-only for vitals removal).
- **Reproducible across seeds?** Urgency macro-F1 yes (sd <= 0.008); critical recall and per-class numbers no (sd up to 0.09; 136 test cases).
- **Exploratory:** all robustness conditions, escalation analysis, gating ablations, specialist per-class results, multi-task vs single-task.

## What is not shown
No clinical safety, no deployment readiness. Single hospital (Stanford), single time window, adult patients. English text only: no Hindi or Hinglish evidence at all, so the multilingual goal of the original brief is untested on real data. The original XLM-R/mBERT application was not retrained or compared on this task (CPU-only; the repo's only reproducible baseline is a 1,000-row smoke run), so there is no like-for-like comparison with the original baseline; the MLP-on-frozen-embedding models are the baselines here. Frozen embeddings, not fine-tuned transformers, were used. Under-triage near 45% means these models are not usable as a safety filter.

## Reproducibility
Python 3.12.10, torch 2.4.1 CPU, scikit-learn 1.8.0, lightgbm 4.6.0, transformers 4.44.2; 12 CPU threads. Split seed 20261201; training seeds 0-2; bootstrap seed 20261210; corruption seeds 777+seed (original runs) and 991+seed (extended conditions and LightGBM). Hashes (first 16 hex): data.npz 554d7449f04f1f80, meta.json ec7784afba713a72, summary.json 17bec7d1395c8bc2. Commands, in order:
`python -I scripts/mm/build_mcmed.py` (set USE_TF=0) ; `python -I scripts/mm/run_mm.py --seeds 0 1 2` ; `python -I scripts/mm/run_lgbm.py` ; `python -I scripts/mm/run_mm_ext.py` ; `python -I scripts/mm/audit_specialist.py` ; `python -I scripts/mm/aggregate_mm.py` ; `python -I scripts/mm/make_tables.py`.
Data (`data/mm_mcmed/`), per-visit probabilities and checkpoints stay local (PhysioNet credentialed data; untracked).
