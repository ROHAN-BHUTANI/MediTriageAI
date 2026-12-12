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

Fallback if the app fails: CLI `python scripts/pipeline_demo.py "<text>"`, the deck in `presentation/`, and this folder's reports. Do not state 89.9% / 88.0%; do not call any output a diagnosis.
