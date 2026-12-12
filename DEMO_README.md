# MediTriageAI — demo README (Streamlit HX research prototype)

> **Interface update (12 December 2026, after submission).** `prototype/app.py` was redesigned: one Analyze button, a separate safety screen, side-by-side TF-IDF and fine-tuned XLM-R estimates (XLM-R only if its weights file is present), the explanation, a status table and information tabs. The untrained step-0 transformer tabs (Prediction, Tokens, Embeddings, Model info) were removed. The tab names and the five tested cases below describe the earlier layout; the model behaviour and the safety rules are unchanged. See `prototype/README.md`.


**Research demonstration. Not a medical device, not clinically validated, not a triage decision.** Use only synthetic or illustrative text. The previous version is kept at `docs/legacy/DEMO_README_pre_closure.md`. Full script: `reports/final_submission/DEMO_SCRIPT.md`.

## Launch (PowerShell, repo root; start 10 minutes early — first load ≈ 20 s)
```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```
Open http://localhost:8791 . Missing baseline file? `python scripts/hx/exp_baselines_s2.py`. Do not use port 8765. Backup (no browser): `python scripts/pipeline_demo.py "<text>"` (untrained transformer mechanics only).

## What is actually trained
- **Trained:** the TF-IDF + logistic-regression baseline on synthetic HX data (S2 train families). Urgency macro-F1 ≈ 0.49 (dev) / 0.54 (eval); specialist ≈ 0.09 / 0.17; about 28–36% of truly urgent synthetic documents are predicted less urgent. Dev/eval are exposed; this is exploratory.
- **Not trained:** the XLM-R checkpoint loaded by the app (epoch 0, global step 0). A separate fine-tuned XLM-R research checkpoint exists in `results/xlmr_base_hx_urgency/` but **is not loaded by the demo**; do not say the demo uses it. **Do not present the Prediction / Tokens / Embeddings / Model-info tabs as predictions.** They show tokenisation and tensor shapes only; for very short input they still print a department and urgency from untrained heads, which would be misleading on stage.
- **Rule-based, not ML:** the red-flag banner.

## Which tab to demonstrate
Stay on **"Research demo (HX baseline)"** (first tab). Optionally show "Limitations". Open "Tokens & pipeline" only to explain preprocessing, saying "untrained, mechanics only".

## The five tested cases (verified by running the real app)
| # | Input | Expected output | Say |
|---|---|---|---|
| 1 Mild Hinglish | `Mera bhut dard ho raha hai aur bukhar bhi hai` | no red flag (info note: not a safety statement); urgency **U2** (p 0.449); specialist: model abstains | "A mild complaint is **over-triaged** to U2: an artefact of the synthetic lexicon." |
| 2 Emergency-style | `my father is not breathing and his lips are blue` | red error banner "EMERGENCY WARNING SIGNS (rule-based keyword screen, not ML)" + emergency text (India: 112); urgency U1 (p 0.506) | "The banner comes from a keyword rule, independent of the model." |
| 3 Disagreement | `मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है` | red-flag banner (chest pain) **and** classifier urgency **U3** (p 0.599); extra warning that the screen and model disagree; specialist abstains | see "When they disagree" |
| 4 Insufficient | `dard` (under 3 words) | "INSUFFICIENT INFORMATION … no urgency or specialist is shown". Also `Tabiyat theek nahi lag rahi` → class "Insufficient information" (p 0.908) | "Vague input is not forced into a level." |
| 5 Invalid | empty; `12345 !!!`; text over 500 characters | clear message ("Please enter a complaint." / letters required / too long) and no inference | "Bad input never reaches the model." |

## When the red-flag screen and the classifier disagree (case 3)
Say: "The classifier is a weak baseline trained on synthetic data, and it can under-triage. That is why the emergency warning is a separate, transparent rule. When they disagree, follow the emergency warning, not the model. The rule itself is not clinically validated and has no measured sensitivity — a missing banner never means a situation is safe."

## Also say
The language selector is informational (script detection cannot tell English from Romanized Hindi or Hinglish). The red-flag screen over-flags negations ("no chest pain"). The optional AI-assist tab is off without an API key; never enter real patient data.

## The other application (Track B) is separate
`python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000` serves an **English** emergency-department ESI model (credentialed MIMIC-derived local artifacts; not available on other machines). Its Hindi/Hinglish output is lexical re-rendering of the English input, not multilingual inference. Do not describe A and B as one trained system.

## Checklist
- [ ] Prototype running 10 minutes early; Research demo tab open
- [ ] First words: "synthetic data, TF-IDF baseline, rule-based emergency screen, untrained XLM-R, no clinical or native-speaker validation, exposed evaluation partitions"
- [ ] Do NOT state 89.9% / 88.0%, a sealed test set, or clinical validity
- [ ] Offline backups: CLI, screenshots, deck `reports/final_submission/MediTriageAI_Final_Presentation_v2_xlmr.pptx`
- [ ] Nothing committed or pushed

## AI-assisted Response Explanation (new section in the app)
Below the emergency banner the app shows "AI-assisted Response Explanation": the original model output on the left (unchanged) and a five-section explanation on the right, with a language choice (English / Hindi / Hinglish). Without an API key it is an offline template (labelled "not an LLM"); the optional AI restatement needs `MEDITRIAGE_AI_API_KEY` plus a consent tick. Say: "This layer only explains. It cannot change the prediction or the emergency warning, and it is not part of my evaluated results." Checked on 12 December 2026 (Streamlit test harness): English chest-pain text shows the warning and model U3 with the disagreement line; Hindi text defaults to a Hindi explanation; "dard hai" shows insufficient information.
