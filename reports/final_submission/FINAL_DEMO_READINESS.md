# Final Demo Readiness (2026-12-12)

Test method: the real `prototype/app.py` run headlessly with Streamlit's `AppTest` (real checkpoint, real baseline), plus the browser session in the previous stage. No UI changes were made in this audit.

## 1. Demo cases
| Case | Input | Observed | Verdict |
|---|---|---|---|
| Mild Hinglish | "Mera bhut dard ho raha hai aur bukhar bhi hai" | no red flag (info note says this does not mean safe); urgency **U2** (p 0.449); specialist abstains (p 0.121) | works, but a mild complaint is rated U2 (over-triage, a lexicon artefact). **Say so on stage.** |
| Emergency-style | "my father is not breathing and his lips are blue" | red error banner "EMERGENCY WARNING SIGNS… rule-based keyword screen, not ML" + emergency text; urgency U1 (0.506); specialist abstains | works |
| Disagreement | "मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है" | red-flag banner (chest pain); baseline urgency **U3** (0.599), specialist abstains; extra warning: red-flag matched but model did not rate U1/U2, follow the emergency warning | works exactly as intended |
| Insufficient | "dard" (<3 words) | "INSUFFICIENT INFORMATION: fewer than 3 words. No urgency or specialist is shown." Also "Tabiyat theek nahi lag rahi" → INSUFF class p 0.908 | works, with a caveat below |
| Invalid | empty; "12345 !!!"; 549-char text | "Please enter a complaint."; "Please enter text containing letters…"; "Complaint is too long (… limit 500)." — no inference | works |

## 2. Findings that need presenter care
1. **Transformer tabs ignore the insufficient-information gate.** For "dard" the Prediction tab still shows "Department CARDIO_PULM / Urgency S2" from the untrained checkpoint. The tab states it is untrained, but a viewer may read it as a result. Stay on the "Research demo" tab; if you open the transformer tabs, say "untrained, mechanics only".
2. **Language selector is cosmetic** (a mismatch warning only). Do not say the app "supports Hindi" as if the model uses the selection; say it accepts and tokenises the four forms.
3. **Arrow serialisation message** (a column mixing booleans and strings in the legacy Embeddings table) is logged to the console; no on-screen exception was raised. Low risk; avoid the Embeddings tab if it shows a warning.
4. Red-flag screen fires on negations too ("no chest pain") — it over-flags by design; keyword list is unvalidated with no measured sensitivity.
5. First load ≈ 20 s (1 GB checkpoint). Start the app early.

## 3. Warnings and context
- Top-of-page red banner: "RESEARCH DEMO, NOT A MEDICAL DECISION… not clinically validated… nothing replaces a clinician or emergency assessment… XLM-R checkpoint is UNTRAINED… TF-IDF baseline trained on SYNTHETIC data." Clear and appropriate.
- The Research-demo tab caption states the baseline's measured weakness (urgency macro-F1 ≈ 0.49–0.54, ≈ 28–36% of urgent synthetic cases rated less urgent).
- **Emergency number:** the text says "India: 112". 112 is India's unified emergency number, appropriate for a Graphic Era (India) audience. Text is English only; if the audience is Hindi-speaking, say it aloud. If shown outside India, the number must be changed.
- The prototype is localhost-only (`--server.address localhost`); no data is stored.

## 4. Verdict
**The prototype can be demonstrated**, provided the presenter (a) uses only synthetic text, (b) states the disclaimers first, (c) discusses the U2-for-mild-complaint and the red-flag/U3 disagreement openly, and (d) avoids presenting the transformer tabs as predictions. `DEMO_SCRIPT.md` should be amended before the demo to add points (a)–(d) (not changed in this audit).

## 5. Prototype B (FastAPI + React)
Verified in the earlier stage: API 200/422/400 and SPA loads. It is a **separate English ED model** using MIMIC-related local artifacts; its Hindi/Hinglish output is lexical re-rendering of English input; voice dictation sends audio to the browser's speech service (privacy risk; do not use). Demonstrable only as a separate, clearly labelled extra, and only on a machine that has the local `data/dashboard` artifacts.
