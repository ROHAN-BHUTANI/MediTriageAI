# Final Paper Audit (2026-12-12)

Method: every quantitative statement in `MEDITRIAGEAI_RESEARCH_PAPER.md` was traced to a source file or recomputed. I re-read the code, `experiments/results.json`, the saved demo model and the checkpoint. No model was trained; the saved demo model was only run for inference. Original paper preserved; corrected copy: `MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md`.

## 1. Independent recomputation
| Claim | Method | Result |
|---|---|---|
| Urgency macro-F1: majority 0.096/0.054; structure-only 0.264/0.282; word 0.489/0.537; char 0.455/0.572; permuted 0.158/0.120; specialist word 0.094/0.169, char 0.168/0.239 | compared report values with `results.json` | all match |
| Word TF-IDF urgency macro-F1 dev/eval, under-triage "any" 0.279/0.357 | loaded saved `hx_tfidf_baseline.joblib`, re-ran inference on S2 dev (956 docs) and eval (1,404 docs) with the project's own loader | 0.489 / 0.537; 0.279 / 0.357 — reproduced independently of the experiment's stored numbers |
| Under-triage char variant | `results.json` | 0.140/0.284 any; 0.064/0.170 severe (the paper originally cited only the word model; now both) |
| Counts 2,532/956/1,404 documents; 45/16/25 families; 189/72/106 scenarios | `results.json` counts | match |
| 1,468 original texts | 367 × 4 | correct |
| Checkpoint untrained | loaded `results/xlm_roberta_large/checkpoint.pt`: epoch 0, global_step 0, backbone `xlm-roberta-base`; sha256 matches `.sha256` file | confirmed; directory name "xlm_roberta_large" is misleading |
| Baseline is TF-IDF, not a transformer | `scripts/hx/exp_baselines_s2.py`, `prototype/hx_demo.py` | confirmed; no transformer was trained on HX |
| Cramér's V 0.607 → 0.177; observer 85% → 72.5% | `gate4b/style_audit_*.json` | correct, but compares v1.0 originals with pooled v1.2 texts (wording fixed in revised copy) |
| Structure-only 0.404 on v1.0 | Gate 4 analysis JSON (leave-family-out, train+dev) | correct |
| 50 uncertain-term rows, 2 auto-flagged of 1,032 | worksheet build output | correct |
| 13 of 14 specialist groups in eval, CARDIO none; 0 spanning clusters | `S2_coverage.json`, test | correct |

## 2. Statements found inaccurate or incomplete (fixed in the revised copy)
1. **Reference 7 title** was a paraphrase, not the real title, and called the study paediatric. Actual: *Validity of the Manchester Triage System in emergency care: A prospective observational study* (adult and paediatric, three EDs).
2. **Reference 8 title and scope** were wrong (I wrote a paediatric review). Actual: *Performance of triage systems in emergency care: a systematic review and meta-analysis*, BMJ Open 2019;9(5):e026471. §3 text corrected accordingly. (The Gate 2 Source Register carries the same mislabel for S5/S6; left unedited to preserve history.)
3. Reference 9 title corrected to the actual CJEM title; reference 5 lacked authors; reference 6 titles tightened.
4. Under-triage was reported for the word model only; the char model (lower) is now disclosed.
5. Limitations were not in the abstract/conclusion; added. Red-flag vs classifier separation was implicit; now an explicit rationale.
6. Added the checkpoint-naming caveat and a statement that the two prototypes are not one trained model.

## 3. Scientific-framing check (what the paper must not claim)
| Item | Status in revised paper |
|---|---|
| Clinical validation | not claimed; stated as absent |
| Clinician-reviewed labels | not claimed |
| Native-speaker-validated translations | not claimed |
| Trained multilingual transformer | not claimed; XLM-R explicitly untrained |
| Sealed independent test set | not claimed; "all partitions exposed" |
| Proven cross-language generalisation | explicitly **not** demonstrated |
| Improved clinical safety | not claimed |
| Novelty | not claimed; contribution phrased as documented methodology; gap statement hedged |

## 4. Remaining weaknesses an examiner may raise (all disclosed)
- Contribution rests on a prior-art search that is limited and undocumented; its own bibliography is unverified and therefore not cited. The paper says so.
- Labels and text share one author and lexicon: scores measure lexicon recovery.
- 16–25 families per partition; CIs wide; single seed.
- Under-triage definition is project-specific; document-level rates; 2–7 families behind U1/U2.
- Dev/eval partition choice was made by coverage, not performance; still exposed.
- Two taxonomies (HX vs ESI) are not harmonised; the paper keeps tracks separate.
- Related-work section cites only 3 NLP papers; triage standards are secondary descriptions.

## 5. Change list (original → revised)
Header revision note; abstract limitation paragraph and V wording; §3 sentence on refs 7–8; §7 checkpoint naming, separation of tracks, red-flag-vs-classifier rationale; §8 char-model under-triage and imprecision note; §9 under-triage and no-generalisation paragraph; §12 limitations in conclusion; references 4–10 and reference-status note; readiness note. No numeric result was changed.

## 6. Verdict on the manuscript
Scientifically defensible **only** as a preliminary methodology/system report with negative and exploratory results, with the limitations above retained. Not defensible as an experimental study of a triage model.
