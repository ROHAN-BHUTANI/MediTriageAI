# MediTriageAI: Viva Demo Guide

Research prototype. Not a medical device. Not clinically validated. Use only the synthetic sentences below. Do not type real patient information.

**Plan for the viva:** Stream C is the live demo (about 6 minutes). Stream D is presented as the main experimental research contribution (slides, no live run). Streams A and B are presented as genuine research and engineering history, including the failed experiments.

## 1. Start the app (do this 10 minutes early)

Launch folder: the cloned repository.

```powershell
cd C:\Users\bhuta\Desktop\MediTriageAI_from_GitHub
```

```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```

- Open http://localhost:8791. The first load takes about 20 seconds; wait until "Loading tokenizer + checkpoint" disappears.
- Health check: http://localhost:8791/_stcore/health returns `ok`.
- Port 8765 belongs to another application. If 8791 is already in use by another program, choose another free port (for example `--server.port 8792`) and do not stop the other program.
- Use the system Python 3.12 (it already has Streamlit, PyTorch and transformers). Check with `python --version`. A new machine needs `python -m pip install -r requirements.txt` and one online download of the `xlm-roberta-base` tokenizer.
- Stop with Ctrl+C in the same window.

If the TF-IDF file is missing, rebuild it:

```powershell
python scripts/hx/exp_baselines_s2.py
```

## 2. Which model, and where the checkpoint is loaded from

| Item | Detail |
|---|---|
| Model to use | Section **G. Live research demo**. Leave the toggle "Also run the trained XLM-R research model" **on**. Both models run side by side. |
| TF-IDF baseline | `prototype/artifacts/hx_tfidf_baseline.joblib` (word TF-IDF + logistic regression, trained on synthetic HX data) |
| Fine-tuned XLM-R | `results/xlmr_base_hx_urgency/best_checkpoint.pt` (1,112,263,112 bytes, git-ignored, not on GitHub) |
| Checkpoint check | the app refuses to load it unless its SHA-256 equals `checkpoint_sha256` in `results/xlmr_base_hx_urgency/manifest.json` (`be8086677b83c02a35fe0f7b649bef3ee81e39bc68892d2bfe851c5308246372`) |
| Elsewhere on disk? | set the environment variable `MEDITRIAGE_XLMR_CKPT` to the file path |
| If the file is missing | the app shows "Unavailable" and runs TF-IDF only; it never simulates XLM-R output |
| Not used | the untrained step-0 checkpoint (`results/xlm_roberta_large/`) is deliberately not used in the live demo |

## 3. Synthetic example complaints (built-in sample buttons in section G)

Outputs below were observed on 13 Dec 2026 on this machine. Exact scores may vary slightly; **do not present any of them as a correct triage**. Urgency scale: U1 most urgent, U5 least.

| Button | Text | TF-IDF | XLM-R | Red-flag banner |
|---|---|---|---|---|
| English | I have had a headache and fever since yesterday morning | abstains (top score 0.287) | U3 (0.49) | no |
| Hindi | मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है | U3 (0.599) | U3 (0.699) | **yes** |
| Romanized Hindi | mujhe do din se bukhar hai aur sar dard bhi hai | U4 (0.508) | U4 (0.898) | no |
| Hinglish | Mera bhut dard ho raha hai aur bukhar bhi hai | U2 (0.449) | U2 (0.598) | no |
| Emergency-style | my father is not breathing and his lips are blue | U1 (0.506) | U2 (0.67) | **yes** |

Scores are raw model outputs, not calibrated probabilities. Also try: `dard` (too little information; INSUFF or no estimate), an empty box, digits only, or more than 500 characters (clear message, no inference).

## 4. Suggested 6-minute flow (Stream C)

1. **Disclaimer (15 s).** Point at the banner: research demo, synthetic training data, not clinical.
2. **Section G, Hinglish button.** Press **Analyze complaint**. Show the input stage, tokenisation, the two model panels. Say the scores are uncalibrated and the specialist head is weak.
3. **Emergency-style button.** The red banner comes from hand-written keyword rules, not the model. Say it is not validated.
4. **Hindi chest-pain button.** The red flag fires while both models say U3. Say: **follow the emergency warning, not the model.** This is why under-triage is the main risk.
5. **Short or empty input.** Show validation: no inference without enough text.
6. **Section D, XLM-R experiment lab.** Show configuration, training curve and the checkpoint hash.
7. **Section C, Baseline experiments.** TF-IDF results (dev 0.489, eval 0.537).
8. **Section E, Embedding laboratory.** Legacy step-0 rows: untrained, mechanics only. The fine-tuned model uses the original vocabulary.
9. **Section H, Error analysis and safety.** Confusion matrix and under-triage (21.5% dev, 30.0% eval for XLM-R).
10. **Section I, Evidence library.** Show that every number comes from a stored artifact.
11. Close: the value is the audited evaluation and honest limits, not the model.

Do not enable the optional "AI restatement" or "second opinion" boxes. They need an API key and consent. The second opinion worked once on 13 Dec 2026 with synthetic text; its accuracy has not been evaluated. Use it only if the key is set and the network is up.

## 5. Where the original experimental evidence is located

| Stream | Evidence |
|---|---|
| Index of everything | `EXPERIMENT_INDEX.csv` (45 experiments), `CHECKPOINT_MANIFEST.csv`, `LITERATURE_INDEX.csv`, `RESEARCH_ARCHIVE_INDEX.md`, `FINAL_RESEARCH_HANDOVER.md` |
| A: model zoo | `archive/origin_main/BASELINE_RESULTS.md`, `archive/origin_main/results/*/metrics.json`, `archive/commit_208e2b3/RESULTS_MASTER*.md`, `archive/origin_main/DIAGNOSIS_V2.md`, `LEAKAGE_AUDIT.md`, `archive/old_workspace/results/multilingual_forensic/` |
| B: E-PATH and AMCO | `models/emergent_path_triage/`, `archive/origin_main/analysis/results/ablation_summary/`, `archive/old_workspace/results/emergent_path_triage/forensic_correction_report.md` |
| C: HX | `data/meditriageai_hx/`, `results/xlmr_base_hx_urgency/` (metrics, train log, predictions), `reports/final_submission/XLMR_*.md`, `reports/dataset_rebuild/` |
| D: TriageSafe | `results/triagesafe/`, `reports/final_research_audit/` (audit, 72 metric sets, 48 checkpoint hashes), `archive/old_workspace/results/mm/summary.json`, `archive/old_workspace/reports/transfer_mimic/agefree_v1/summary_agefree.json`, `paper/v6_1/`, `results/v62_yale/` |
| Full report and slides | this folder: `MediTriageAI_Complete_Research_Report.docx/.pdf`, `MediTriageAI_Final_Research_Viva.pptx` |

Model weights are local files, not in Git. The credentialed MIMIC-IV-ED and MC-MED data are local only; the repository holds aggregate results.

## 6. If the evaluator asks about limitations

- **Data:** HX is synthetic and AI-authored. No clinician or native-speaker review. All partitions were inspected, so there is no sealed test set.
- **XLM-R:** a single run (seed 20261214). Eval macro-F1 0.625 versus 0.537 for TF-IDF, but the 95% intervals overlap (0.508 to 0.706 and 0.415 to 0.609), so it is **not shown to be better**.
- **Under-triage:** XLM-R rates 30.0% of truly urgent eval documents as less urgent. Neither model is a safe triage component.
- **Stream D:** on external MIMIC-IV-ED, critical recall is only 0.05 to 0.09 and under-triage 0.65 to 0.77. The gated fusion is not shown to beat plain concatenation. Not clinically safe; no deployment claim.
- **Stream A:** early runs used random stand-ins and a slicing bug; severity labels are regex-derived; the large dataset was 99.63% English.
- **Stream B:** implemented but only smoke-trained; DWA and GRADNORM are not implemented; the DGX result is claimed-only and not reported.
- **Prototype:** the red-flag screen is hand-written and unvalidated. The optional Gemini second opinion was run once (13 Dec 2026, synthetic text); its accuracy has not been evaluated.
- **Repository:** third-party dataset copies were removed from the public tree on 13 Dec 2026; older commits may still contain earlier versions.

## 7. Tests (optional, before the viva)

```powershell
python -m pytest -p no:cacheprovider -q tests/test_app_ui.py tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_gate4b.py tests/test_hx_pilot.py tests/test_alc_fs.py tests/test_alc_fs_v61.py tests/test_amco.py
```

Last run: 94 passed, 7 skipped (checkpoint-dependent legacy tests), about 100 seconds. Do **not** run the full `pytest tests`: it writes about 6 GB of scratch checkpoints.
