# MediTriageAI: Start here (submission and viva, 14 Dec 2026)

Research prototype. Not a medical device. Not clinically validated. Author: Rohan Bhutani.

## 1. What to submit (final set)

| # | Document | File |
|---|---|---|
| 1 | Internship report (official) | `../MediTriageAI_Final_Internship_Report.pdf` (+ `.docx`) |
| 2 | Internship certificate (original, unedited) | `../MediTriageAI_Internship_Certificate.pdf` |
| 3 | Complete research report, all four streams (38 pages) | `MediTriageAI_Complete_Research_Report.pdf` (+ `.docx`) |
| 4 | IEEE-style review paper, 59 verified references | `MediTriageAI_IEEE_Review_Paper_v2.pdf` (+ `.docx`) |
| 5 | Viva deck, 22 slides with speaker notes | `MediTriageAI_Final_Research_Viva.pptx` |
| 6 | Pitch and defence sheet (read before the viva) | `PITCH_AND_DEFENCE_SHEET.md` |
| 7 | Demo guide (commands, sample inputs) | `MediTriageAI_Viva_Demo_Guide.md` |
| 8 | Draw.io diagrams (7, editable) | `diagrams/*.drawio` (+ PNG previews) |
| 9 | Reference verification table | `REFERENCE_VERIFICATION.csv` |

## 2. Superseded files (do not present these)

- `../MediTriageAI_IEEE_Review_Paper.pdf` (v1, 10 references): replaced by item 4.
- `../MediTriageAI_Final_Viva_Presentation.pptx` (older deck): replaced by item 5.
- `../MediTriageAI_Final_Research_Paper.md`: earlier draft; its content is inside item 3.

They are kept, not deleted, so nothing is lost.

## 3. Live dashboard

```powershell
cd C:\Users\bhuta\Desktop\MediTriageAI_from_GitHub
.\START_DEMO.ps1
```

Opens http://localhost:8791 (or the next free port). Sections A to J. J shows TriageSafe; D shows the XLM-R training run; K is the one-page pitch.

## 4. Check everything is ready (30 seconds)

```powershell
python reports/final_submission/final_package/final_viva_release/build/preflight.py
```

It checks that every file above exists, that the XLM-R checkpoint hash matches, and that the headline numbers in the result files equal the numbers in the documents.

## 5. The four streams in one line each

- **C (live demo):** synthetic English, Hindi, Romanized Hindi and Hinglish urgency set; TF-IDF vs fine-tuned XLM-R.
- **D (main contribution):** real emergency-department data, 48 audited checkpoints, external under-triage measured honestly.
- **A:** model-zoo baselines, including what failed and why.
- **B:** E-PATH-CO-REASON architecture, implemented, smoke-trained only.
