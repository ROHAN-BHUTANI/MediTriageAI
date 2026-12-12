# Final Project Status

1. **What is MediTriageAI?** A dual-head multitask XLM-RoBERTa framework that routes a (Hinglish) complaint to a department and an urgency level. Research project, not a medical device.
2. **What was built in this delivery?** Repository audit; label/baseline audit; embedding inspector; pipeline CLI; Streamlit prototype with an optional, separate AI layer and offline fallback; ML-only vs normalisation experiment; manuscript draft; 14-slide deck; demo scripts; tests.
3. **What works?** Real tokenizer (+39 tokens), real checkpoint load on CPU, both heads, batch/empty/long/Devanagari input, the app (exercised in a browser), the AI-failure fallback, 6 new tests.
4. **What does not work / is not possible?** A *meaningful* classifier: no trained checkpoint exists locally and the labels do not justify training one. The AI layer was not run with a real key.
5. **Which checkpoint is correct?** None. The submitted report's model is **not recoverable here**. For mechanics the demo uses `results/xlm_roberta_large/checkpoint.pt` (base-size, step 0, SHA-256 `4479b86d...cc`). See `MODEL_RECOVERY_DECISION.md`.
6. **Where are the embeddings?** `encoder.embeddings.word_embeddings.weight`, shape 250,041x768, in that checkpoint (and the smoke `emergent_path_triage` one).
7. **How to display them?** `python scripts/inspect_embeddings.py --checkpoint results/xlm_roberta_large/checkpoint.pt` or the app's Embeddings tab.
8. **How to launch the prototype?** `python -m streamlit run prototype/app.py --server.port 8791` (see `DEMO_README.md`).
9. **How to demo inference?** `python scripts/pipeline_demo.py "<text>"`.
10. **What does the AI layer do?** Optional paraphrase/ambiguity note via an external LLM (env-var key, user consent). It never changes or replaces the ML prediction and never outputs labels. Offline deterministic fallback always available.
11. **Does the AI layer improve metrics?** Not tested, no claim. Spelling normalisation (deterministic) slightly *reduced* department macro-F1 (0.2482 -> 0.2395).
12. **Exact verified metrics?** Baselines only (validation): urgency majority acc 0.9559 / macro-F1 0.1955; TF-IDF balanced macro-F1 0.6626; department majority macro-F1 0.0374; TF-IDF balanced 0.2482. **89.9% / 88.0% are unverified.**
13. **Limitations?** Synthetic Hinglish; regex urgency labels, 96.1% one class; weak department signal; no clinician validation; report/implementation mismatches (10 vs 13 departments; 7 vs 39 tokens; 256-d head vs linear head).
14. **Is a complete paper available?** No. A framework + audit draft exists (`paper/MEDITRIAGEAI_RESEARCH_MANUSCRIPT.md`); nothing published.
15. **What is ready to present?** Deck, scripts, CLI and app demos, audits. Present the project as an audited research prototype with honest negative findings.
16. **What is incomplete?** Original checkpoint and 17,996-row data (need DGX/source); clinician-labelled data; a trained, reproduced model; AI-layer experiment; visual check of the deck rendering.
