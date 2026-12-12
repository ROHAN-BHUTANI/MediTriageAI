# Presentation Outline (about 12 slides, 10–12 minutes)

Opening line (say first): "This is an audited research prototype on synthetic data. It is not a medical device and it is not clinically validated."

1. **Title and framing** – MediTriageAI: multilingual complaint triage-support research (English, Hindi, Romanized Hindi, Hinglish). Preliminary study; honest results.
2. **Problem** – Indian users write complaints in four forms; public triage scales assume clinicians, vitals and discriminators, not free text. Under-triage is the dangerous error.
3. **Objectives** – (a) a reproducible multilingual scenario dataset, (b) audit for shortcuts, (c) a family-level evaluation protocol, (d) a safe, honest prototype.
4. **Research contribution (cautious)** – documented dataset protocol, shortcut audit with negative results, evaluation design, prototype. *No novelty claim; prior-art search incomplete.*
5. **Architecture** – Prototype A (Streamlit + safety layer + baseline + untrained transformer path), Prototype B (FastAPI + React, English ED model). No database. Diagram: `SYSTEM_ARCHITECTURE.md` §1.
6. **Technology and why** – Python, scikit-learn, PyTorch/XLM-R, Streamlit, FastAPI, React; table in `TECHNOLOGY_JUSTIFICATION.md`.
7. **Dataset methodology** – 86 concept families → 367 scenarios → 4 forms; labels before wording; versions v1.0/1.1/1.2; AI-authored, no clinician/native review.
8. **Audit findings (the strongest slide)** – observer wording marked U1 in 85%; structure-only classifier macro-F1 0.40; counterfactual fix works only when pooled; split S1 left 7/13 specialists untested → S2.
9. **Prototype workflow** – validation → red-flag screen (rule-based) → baseline with abstention → transformer mechanics tab. Live demo (see `DEMO_SCRIPT.md`).
10. **Actual results** – urgency macro-F1: majority 0.05–0.10, structure-only 0.26–0.28, TF-IDF 0.49 (dev) / 0.54 (eval), permuted 0.12–0.16; under-triage 28–36%; specialist 0.09–0.24; cross-language agreement 0.25 vs 1.0 for majority. All exposed partitions, wide CIs.
11. **Limitations** – synthetic, 86 families, no clinical/native review, exposed partitions, remaining shortcuts, untrained transformer, no H1 result.
12. **Future scope and conclusion** – new families + sealed challenge, native-speaker and clinician review, validated encoder, then matched multitask vs consistency comparison. Conclusion: reliable, honest foundation; not a validated triage model.

Backup/anticipated questions: "Why not 89.9%?" (unverified legacy number, not reproducible); "Is the transformer trained?" (no, step-0 checkpoint); "Is Hinglish correct?" (AI-authored, review pending); "Does it replace a doctor?" (no).
Screenshots: take live from the running app (synthetic text only).
