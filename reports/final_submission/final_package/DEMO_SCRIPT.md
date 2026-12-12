# Demo Script (about 6 minutes)

Before: start the app 10 minutes early (commands in `SETUP_AND_RUN_GUIDE.md`); open http://localhost:8791; use only the synthetic sentences below.

1. **Disclaimer (15 s)** – point at the red banner: research demo, synthetic training data, not clinical.
2. **Mild Hinglish** – "Mera bhut dard ho raha hai aur bukhar bhi hai". Research demo tab shows urgency/specialist with probabilities; say specialists are weak (macro-F1 ≈ 0.1–0.2) and the model abstains when unsure.
3. **Emergency** – "my father is not breathing and his lips are blue". Red banner appears (rule-based, not ML) with emergency guidance (112). Urgency tab shows U1. Say: the screen is independent of the model on purpose.
4. **Model disagreement (important, honest)** – Devanagari: "मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है". Red flag fires, but the baseline says U3. Show the warning: "follow the emergency warning, not the model". This shows why under-triage is the main risk (28–36% in evaluation).
5. **Insufficient information** – type "dard": "INSUFFICIENT INFORMATION"; "Tabiyat theek nahi lag rahi" → INSUFF class.
6. **Validation** – empty input, numbers only, or 600 characters → clear message, no inference.
7. **Transformer tab (Prediction/Tokens/Embeddings/Model info)** – show tokenisation with injected tokens and shapes; state clearly: *untrained step-0 checkpoint*, mechanics only.
8. **(Optional) Prototype B** – http://127.0.0.1:8000: English complaint with vitals → ESI probabilities, conformal flag, similar complaints; note it is a separate English/ED model with local credentialed-data artifacts.
9. **Close (30 s)** – the research value is the dataset audit and honest evaluation; open `reports/final_submission/EXPERIMENTAL_RESULTS.md` if asked.

Fallback if the app fails: CLI `python scripts/pipeline_demo.py "<text>"`, the new deck `reports/final_submission/MediTriageAI_Final_Presentation_v2_xlmr.pptx` (NOT the legacy deck in `presentation/`), and this folder's reports. Do not state 89.9% / 88.0%; do not call any output a diagnosis.

## Presenter cautions (closure update, 2026-12-14)

Read these before presenting; each reflects behaviour observed in the real app.

1. **Mild Hinglish is over-triaged.** "Mera bhut dard ho raha hai aur bukhar bhi hai" is rated U2 (p ≈ 0.45), a more urgent level than the scenario label. Say so; do not present it as a correct triage. The specialist head abstains here.
2. **Emergency-style input activates the red-flag screen.** The banner comes from hand-written rules (`prototype/safety.py`), not from the model. It is small, not clinically validated, and has no measured sensitivity or specificity. Never say "no banner means safe".
3. **Insufficient and invalid inputs are handled before inference.** Empty, digits-only, over 500 characters and under 3 words give a message with no prediction. A longer vague sentence ("Tabiyat theek nahi lag rahi") is classed INSUFF by the baseline.
4. **A red-flag alert can coexist with a U3 classifier output** (the Devanagari chest-pain case). This is the intended demonstration of why the two are separate: the baseline under-triages 28-36% of truly urgent synthetic documents. Say: "follow the emergency warning, not the model."
5. **Do not present the red-flag mechanism as validated.** No clinician has reviewed the patterns.
6. **Avoid the untrained transformer tabs as predictions.** Prediction, Tokens, Embeddings and Model info use a step-0 XLM-R checkpoint (the folder name `xlm_roberta_large` is misleading; the backbone is `xlm-roberta-base`). Their Department/Urgency values are meaningless, and they still appear even for input the Research demo rejects as too short. If shown, show tokenisation and shapes only, and say "untrained".
7. **The FastAPI + React app is a separate, English-oriented model** (LightGBM on MIMIC-IV-ED complaints and vitals, local artifacts only). Its Hindi/Hinglish text is a lexical re-rendering of the English input, not multilingual inference. Do not describe it as the same system or as the source of the HX results.
8. **Data and claims.** All demo text is synthetic. Say: HX data is AI-authored; the TF-IDF baseline is the only trained HX model; partitions are exposed (no sealed test set); no clinical or native-speaker validation. Do not quote 89.9% / 88.0%.
9. **Questions you cannot answer yet** (say "not done"): XLM-R fine-tuning on HX, cross-language generalisation, red-flag sensitivity, novelty vs prior work.

10. **The new XLM-R experiment is not in the demo.** The fine-tuned `xlm-roberta-base` run (eval macro-F1 0.625, TF-IDF 0.537, overlapping intervals) is a separate, single-seed research result stored in `results/xlmr_base_hx_urgency/`. Show it only from `XLMR_EXPERIMENTAL_RESULTS.md` or the slides. Never say the app's transformer tabs use it, and never say it is "better" without the overlapping-interval caveat. If asked about the 66/160 INSUFF→U1 errors: three families, mostly third-person wording, consistent with the observer-wording shortcut; hypothesis, not proven.

## Added step: AI-assisted Response Explanation (1 minute, after the red-flag demo)
1. With "I have severe chest pain and sweating" entered, scroll to "AI-assisted Response Explanation".
2. Point out: left = original model output (U3, uncalibrated score) and rule-based warning, unchanged; right = explanation. The "Safety warning" section says the emergency warning stands and to follow it, not the model.
3. Switch the language to Hindi, then Hinglish: the warning and the note are preserved in meaning.
4. Enter "dard hai": the explanation states insufficient information and shows no estimate.
5. Say the mode caption: "template (deterministic, offline; not an LLM)". Mention the optional AI restatement exists but needs an API key and consent; do not enable it in the viva.
