"""Editable source for the committee deck. Run: python presentation/build_deck.py"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
P = Presentation(); P.slide_width, P.slide_height = Inches(13.33), Inches(7.5)
PCA = ROOT / "reports/final_delivery/embedding_inspection/pca.png"

SLIDES = [
 ("MediTriageAI: Multitask Hinglish Complaint Routing", ["Research project, Graphic Era", "Dual-head XLM-RoBERTa: department + urgency", "Status: research prototype, NOT a medical device"],
  "Introduce yourself and the project. Set expectations: this is a research framework; I will also show what I could and could not verify."),
 ("Problem", ["Patients write romanised Hindi mixed with English", "Spelling varies: bohot / bahut / bhut", "Goal: route a complaint to a department and an urgency level"],
  "Why Hinglish matters: spelling variants fragment subword tokenisation. Keep this to 30 seconds."),
 ("Alternatives considered", ["Keyword rules / TF-IDF: cheap, brittle to spelling", "Translate-then-classify: loses code-mixing", "Multilingual encoder + vocabulary extension (chosen)"],
  "Say why a multilingual encoder: one model, shared representation. Admit the TF-IDF baseline is a serious competitor (shown later)."),
 ("Architecture", ["xlm-roberta-base, 12 layers, 768-d", "[CLS] pooling -> Dropout 0.1", "Linear(768,13) department + Linear(768,5) urgency", "Loss: focal gamma 2, weights 1.0 / 1.2"],
  "Point at src/model.py. Note: the submitted report draws 768->256->ReLU heads; the repo implements single linear heads. Disclose this."),
 ("Data and provenance", ["Public MTSamples transcriptions (4,999 notes)", "Synthetic Hinglish: templated perturbation + one English fragment", "16,030 rows; split by source note; 0 overlap", "No real patient messages"],
  "State clearly the Hinglish is synthetic. Leakage check: zero shared source notes across splits."),
 ("Label audit (key finding)", ["Urgency: regex heuristic, all rows", "96.1% of rows are one class (S4)", "Majority baseline accuracy 0.9559", "Department: mapped specialty metadata, not triage decisions"],
  "This is the most important slide. High urgency accuracy would only restate the majority class. Macro-F1 and balanced accuracy are the honest metrics."),
 ("Tokenizer and embeddings", ["+39 spelling-variant tokens: 250,002 -> 250,041", "7 rows anchored (cloned from an original word), 32 default init", "Report's 7 tokens: only bhut, darad, tabiyat overlap", "PCA of real rows (init state)"],
  "Show scripts/inspect_embeddings.py output. At step 0, anchored tokens sit exactly on their anchors (cosine 1.0). That is initialisation, not learned meaning."),
 ("Inference pipeline", ["text -> tokens -> IDs -> attention mask", "embedding [1,L,768] -> encoder -> CLS [1,768]", "logits [13] and [5] -> softmax -> prediction", "Live: python scripts/pipeline_demo.py"],
  "Run the CLI demo. Emphasise the checkpoint is step 0 so predictions are mechanics only."),
 ("Prototype", ["Streamlit app: prediction, tokens, embeddings, model info", "Optional AI-assist, separate, off by default, never overrides ML", "Offline deterministic fallback", "Examples labelled illustrative"],
  "Run the app. Show the red banner. Explain the AI layer cannot change the ML output or emit a label."),
 ("Baselines (validation)", ["Department macro-F1: majority 0.037, TF-IDF 0.159, TF-IDF balanced 0.248", "Urgency macro-F1: majority 0.196, TF-IDF balanced 0.663", "No trained transformer result is reported", "Only 25-step / step-0 smoke checkpoints exist locally"],
  "Be explicit: I have no trained-model metric to show. These baselines are what the data supports."),
 ("Experiment: does normalisation help?", ["ML only macro-F1 0.2482", "ML + normalisation 0.2395 (-0.0087)", "English 0.51 vs Hinglish 0.20 (degradation)", "AI workflow: not run, no claim"],
  "A negative result reported honestly. Normalising spelling did not help this baseline."),
 ("Reproducibility gaps", ["Report: 89.9% / 88.0%, 10 departments, 7 tokens, 17,996 rows", "No local artifact reproduces these", "DGX checkpoints cited in the forensic report are absent", "17,996 = 19,996 - 2,000 (consistent with draft lineage; inference)"],
  "Own this slide. Say what is verified, what is inferred, what is missing, and the plan to recover the DGX checkpoint."),
 ("Limitations and ethics", ["Synthetic text, heuristic urgency, no clinician validation", "Not for clinical use; no patient data used", "No claim of deployment readiness or generalisation"],
  "Read the limitations plainly; do not hedge them away."),
 ("Next steps", ["Recover DGX checkpoint and the 17,996-row file", "Clinician-labelled Hinglish urgency data", "Re-train with fixed protocol; report macro-F1 vs baselines", "Controlled AI-assist comparison"],
  "Close with what would change the conclusion. Invite questions."),
]
for title, bullets, notes in SLIDES:
    s = P.slides.add_slide(P.slide_layouts[1])
    s.shapes.title.text = title
    body = s.placeholders[1]; body.left, body.top, body.width, body.height = Inches(0.6), Inches(1.5), Inches(6.4 if title.startswith("Tokenizer") else 12), Inches(5)
    tf = body.text_frame; tf.clear()
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = b; p.font.size = Pt(24)
    if title.startswith("Tokenizer") and PCA.exists():
        s.shapes.add_picture(str(PCA), Inches(7.2), Inches(1.5), width=Inches(5.8))
    s.notes_slide.notes_text_frame.text = notes
out = ROOT / "presentation/MediTriageAI_Committee_Presentation.pptx"
P.save(out); print(out, len(P.slides.__iter__.__self__._sldIdLst), "slides")
