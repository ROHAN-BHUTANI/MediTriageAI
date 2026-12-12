# Demo script, presentation script, files to open, backup plan

## Files to open before the committee (in this order)
1. `presentation/MediTriageAI_Committee_Presentation.pptx` (14 slides, speaker notes)
2. Terminal in repo root (for `scripts/pipeline_demo.py`)
3. Browser tab http://localhost:8791 (prototype, started beforehand)
4. `reports/final_delivery/PROJECT_AUDIT.md` and `LABEL_QUALITY_AND_BASELINE_AUDIT.md` (if asked about discrepancies)
5. `reports/final_delivery/embedding_inspection/pca.png`
6. The submitted PDF (authoritative report)

## 5-minute live demo
1. (0:00) Start: "This is a research demo; the checkpoint is untrained, so I will show mechanics, not accuracy."
2. (0:30) Terminal: `python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"` -> point at tokens, `bhut` = custom token 250014, mask, shapes, logits, softmax.
3. (2:00) App, Prediction tab: click the five illustrative examples; show red banner and probabilities.
4. (3:00) Embeddings tab: 39 tokens, 7 anchored, PCA.
5. (3:45) AI assist tab: fallback only; explain it cannot change the ML output.
6. (4:30) Experiment tab: normalisation did not help. Stop.

## 10-minute presentation (slides)
Slides 1-3 (2 min: problem, alternatives) -> 4-5 (2 min: architecture, data) -> 6 (2 min: label audit, the key finding) -> 7-8 (1.5 min: embeddings, pipeline) -> 9-11 (1.5 min: prototype, baselines, experiment) -> 12-14 (1 min: gaps, limits, next steps). Never state 89.9%/88.0% as verified.

## Likely hard questions (short answers)
- "Where do 89.9% / 88.0% come from?" -> The submitted report; I could not tie them to a local artifact; DGX checkpoints are not on this machine.
- "Why is accuracy on urgency meaningless?" -> 96% one class; majority baseline 0.9559.
- "Is the data real?" -> Public MTSamples, synthetic Hinglish, regex urgency labels.

## Offline / no-AI-API backup plan
- App needs no internet and no key (AI layer shows the offline fallback).
- If Streamlit fails: run the CLI demo; if that fails, show `reports/final_delivery/pipeline_demo/example_hinglish.txt` and `embedding_inspection/pca.png`.
- If the machine is slow (first model load ~30 s): start the app 10 minutes early and keep the tab open.
