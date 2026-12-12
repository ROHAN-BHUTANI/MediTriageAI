# GATE 4B — Final Decision

Status: for independent review. Researcher/AI-assisted work; no clinician or native-speaker review; no model trained; nothing committed or pushed.

## 1. Decision
**Classification: B — structurally improved, still not ready for H1 (consistency-learning) training.**
The v1.2 additions and split S2 remove the most visible authoring shortcut in the pooled corpus and repair the evaluation partition design, but the data are still 86 AI-authored concept families with no sealed held-out set, no human language review and no clinical review. Allowed next use: **exploratory baselines only** (shortcut-only, TF-IDF, a justified multilingual encoder) on S2 train/dev, reported as development diagnostics with family-level bootstrap CIs. Do not train or claim anything about H1 until the blockers below are cleared.

## 2. Issue-by-issue status
| # | Issue | Status | Key evidence |
|---|---|---|---|
| 1 | Preserve versions, record hashes | **Resolved** | Original (Gate 4) hash file: 0 mismatches; Gate 4B hash file: only the intentionally edited `gate4_analysis.py` and the hash file itself differ; 0 modified tracked files; 0 stashes |
| 2 | Narrative/person shortcut | **Partially resolved** | Person V 0.607 -> 0.550 -> 0.177 (pooled); U1 observer 85% -> 72.5% -> 43.6%; style-only subset is reverse-confounded |
| 3 | Structural/lexical shortcuts | **Partially resolved / unresolved** | Negation V 0.234 -> 0.240, time 0.390 -> 0.438, form 0.322 -> 0.395, length 0.42 -> 0.406; structure-only urgency macro-F1 0.315 -> 0.359; BoW urgency F1 down 0.03–0.07 except Romanized (up 0.025) |
| 4 | Specialist evaluation / S2 | **Partially resolved** | S2: 45/16/25 families; 13 of 14 groups in eval (CARDIO none); every urgency class in eval; 0 cross-partition clusters; S1 had 7 specialists with no test family |
| 4b | Genuinely held-out challenge | **Unresolved** | All 86 families EXPOSED; no sealed set exists |
| 4c | Reliable 13-class evaluation | **Unresolved (infeasible)** | 4–10 families per specialist; per-specialist n = 1–3 in eval |
| 5 | Concept-family diversity | **Unresolved** | Generation plan only; still 86 families |
| 6 | Language quality | **Unresolved** | Protocol + 1,032-row worksheet; 2 automated flags; 50 uncertain-term rows; no native review |
| 7 | Age/population coverage | **Unresolved** | 6/367 records state age; plan only; no age rules invented |
| 8 | Evaluation methodology | **Resolved (design)** | Protocol in GATE4B_EVALUATION_REPAIR.md; not executed |

## 3. Measurements summary (all single-run, no CIs)
Cue-only urgency macro-F1 v1.1 -> v1.2: BoW English 0.433 -> 0.366; Hindi 0.476 -> 0.414; Romanized 0.463 -> 0.488; Hinglish 0.493 -> 0.436; char English 0.474 -> 0.415; structure-only 0.315 -> 0.359; permuted control 0.175 -> 0.130. Corpus size changed (546 -> 906 documents), so this is not a strict like-for-like comparison. Differences near 0.05 are comparable to the variation in the permuted control.

## 4. What this phase did not do (by instruction)
Trained no model; scaled no data; reused no exposed set as fresh test; made no clinical-validation or novelty claim; deleted no original file; made no commit or push. The only edits to existing files were additive changes to `scripts/hx/gate4_analysis.py` (it reproduces the Gate 4 v1.1 numbers exactly after the change).

## 5. Blockers before any H1 training
1. Author and review new families (plan in GATE4B_DATASET_REDESIGN.md) to reach the per-cell support needed.
2. A sealed challenge set from new families.
3. Native-speaker review of the worksheet rows (priority U1/U2 and flagged terms).
4. Clinician review of labels (starting with U1/U2 and age-sensitive concepts).
5. A validated encoder for Romanized Hindi/Hinglish.
6. Style-quota enforcement for new families; pooled-use rule for style counterfactuals.

## 6. Questions for the independent reviewer
- Is manual family clustering acceptable given no automatic pair reached cosine 0.5, or should an embedding-based check be added?
- Is splitting `vague_*` and `oos_*` into two clusters each acceptable for INSUFF/OOS evaluation?
- Should the style counterfactuals be rewritten per scenario (not one per family) before any training use?
- Is the proposed support threshold (>= 10 families per reported cell) adequate?

## 7. New and changed paths (all untracked unless noted)
New: `data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl`, `pilot_v1_2_changelog.json`, `splits_S2_family_map.json`, `pilot_v1_2_language_review_worksheet.csv`; `scripts/hx/{lexicon_v12_style,build_v1_2,build_splits_s2,build_language_worksheet,gate4b_style_audit}.py`; `tests/test_hx_gate4b.py`; `reports/dataset_rebuild/gate4b/` (hashes, style audits, `v1_1_recheck/`, `v1_2/`, `S2_coverage.json`); six `GATE4B_*.md`.
Edited (untracked file, additive): `scripts/hx/gate4_analysis.py`.
Tests: 23 passed (`test_hx_gate4b.py`, `test_hx_pilot.py`, `test_prototype_demo.py`).

Stop point: awaiting independent review. No further phase is started.
