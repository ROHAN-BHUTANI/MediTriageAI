# One-page revision sheet

**Identity:** MediTriageAI, research prototype, not a medical device.
**Data:** HX synthetic; 86 families; v1.2 4,892 docs; split S2 families 45/16/25 = 2,532/956/1,404 docs; classes U1-U5, INSUFF, OOS; labels lexicon-derived; no clinician/native review; partitions exposed.
**TF-IDF (word 1-2-gram + balanced LR):** dev 0.489, eval 0.537, U1-U5 eval 0.521, under-triage eval 35.7%.
**XLM-R-base:** pretrained, 7 classes, CPU, word embeddings frozen, 85,650,439 of 278,049,031 trainable, 3 epochs, lr 2e-5, batch 16, max len 64, seed 20261214; dev by epoch 0.426/0.499/0.525; dev 0.525, eval 0.625, U1-U5 eval 0.572, under-triage dev 21.5% / eval 30.0%.
**CIs (eval):** XLM-R 0.508-0.706; TF-IDF 0.415-0.609: overlap, no superiority claim.
**Failure:** 66 of 160 INSUFF predicted U1 (3 families, third-person wording; hypothesis only).
**Disclosure:** duplicate training process, stopped; no clean re-run; one seed.
**Corrections to the original report:** 17,996 unsupported; 39 tokens not 7 (3 overlap); anchors = canonical spellings; linear heads; 13 classes not 10; 89.9/88.0 not reproducible; only checkpoint untrained.
**Apps:** Track A Streamlit (TF-IDF + rule-based red flags, untrained XLM-R tabs); Track B FastAPI+React (English ED, LightGBM, lexicon Hindi). Fine-tuned XLM-R not integrated.
**Never say:** accurate, safe, validated, deployable, better than, state of the art, generalises.
**Always say:** exploratory, synthetic, one seed, exposed partitions, not clinically validated.

**Response Explanation layer (UI feature, added 12 Dec):** `prototype/response_enhancer.py`, after classifier and red-flag screen; 5 sections; default = deterministic offline template (EN/HI/Hinglish), NOT an LLM; optional Anthropic call needs `MEDITRIAGE_AI_API_KEY` + consent and may add ONE restatement line to section 1 only; label, red flags, emergency note are locked copies; failure -> template. Live LLM call NOT verified (no key). Hindi/Hinglish templates NOT native-reviewed. Not in the evaluated experiments: no metric change, no clinical benefit. 24 tests (fake provider).
