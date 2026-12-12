# Committee presentation: 10 slides (about 10-12 minutes)

**Rules for these slides**
- Every bullet comes from the submitted report or is marked `[FILL]` for you to complete from your own code/logs.
- No figure, class definition or result appears that is not in the report.
- Do not show a slide that contains a `[FILL]` you could not fill; delete the bullet instead and say less.
- Slide 6 reuses your own Fig. 3.1 (PDF p.9). Redraw it only if the text and the figure disagree on the heads (see Slide 6).

---

## Slide 1. Problem and motivation
**Bullets**
- Emergency intake needs two fast decisions: which specialist, and how urgent.
- Patients often write informal Hinglish (Roman-script Hindi + English): "drd ho rha hai", "bkar aa rha hai".
- Standard tokenizers split such words into small fragments (report claim; shown on Slide 4).
- MediTriageAI: a research prototype that predicts specialist and urgency from the same text.

**Visual:** the two example phrases on screen, with the two outputs as arrows ("department", "urgency").

**Speaker notes:** Say it is a prototype. Do not claim real-world use. 40 seconds.

**Likely interruption:** "Is this used on real patients?" **Response:** "No. It is a research prototype with no clinical validation."

---

## Slide 2. Project objectives
**Bullets** (from the report, p.8)
- Build a data pipeline for 17,996 case logs (15,996 train / 2,000 validation).
- Extend the XLM-RoBERTa vocabulary for Hinglish slang.
- Anchor new tokens to pretrained meanings by weight cloning in PyTorch.
- Build a dual-head model: 10 departments, 5 urgency levels.
- Show training progress with a live console display (`rich`).

**Visual:** five-box checklist.

**Speaker notes:** These are the five responsibilities in the report. State which you can show evidence for.

**Interruption:** "What was your own contribution versus your mentor's?" **Response:** "[F3: state precisely what you wrote and what was provided.]"

---

## Slide 3. Dataset and preprocessing
**Bullets**
- 17,996 logs; 15,996 training, 2,000 validation (11.1% held out).
- Language: Hinglish and English `[FILL: share]`.
- Source: `[FILL: exact source and whether real, public or generated]`.
- Labels: 10 departments, 5 urgency levels; labelled by `[FILL: who/what]`.
- Cleaning and formatting; padded to 64 tokens (figure).
- Split method: `[FILL: random or grouped; seed]`.

**Visual:** a split bar (88.9% / 11.1%); a small table for the 10 department names and 5 urgency names if you can fill them.

**Speaker notes:** This is your highest-risk slide. If the source or labelling are synthetic or rule-derived, say so here, in plain words, before anyone asks.

**Interruption:** "Who labelled urgency?" **Response:** the exact fact from A4. If unknown: "That is not documented in my report and I cannot confirm it; it limits what the accuracy means."

---

## Slide 4. The Hinglish tokenization problem
**Bullets**
- Subword tokenizers cut unfamiliar spellings into fragments.
- Report claim: "drd", "bkar" break into "meaningless sub-word characters".
- `[FILL: your tokenizer printout for 3-4 words, before the change]`.
- Why it matters: the encoder then has to infer meaning from fragments.

**Visual:** a table: word → pieces (from your own printout, C9).

**Speaker notes:** Show real output only. If you do not have it, run the snippet tonight (facts file, Part 3).

**Interruption:** "Does XLM-R not already handle romanised Hindi?" **Response:** "It has seen some Hindi and possibly some romanised text. I did not measure the unmodified model on my data, so I can't say how much my change matters."

---

## Slide 5. Tokenizer expansion and semantic anchoring
**Bullets**
- Added 7 tokens: drd, bkar, shans, bhut, darad, tabiyat, shikayat (Eq. 3.1).
- New embedding rows start random by default.
- Warm start: copy a pretrained row into the new token (Eq. 3.2-3.4):
  - drd ← pain
  - bkar ← fever
  - shans ← breath
- Intended effect (report): fewer loss spikes, faster convergence. Not separately tested.
- `[FILL: how the other four were handled]`.

**Visual:** a before/after of the embedding matrix: 250,002 rows → 250,009 rows [verify], with three arrows from old rows to new rows.

**Speaker notes:** Explain the steps in order: add tokens, resize, initialise, clone. State clearly that the benefit was not ablated.

**Interruption:** "Only three of seven?" **Response:** the real answer from C7. **Interruption 2:** "How did you pick the anchors?" **Response:** the real answer from C8.

---

## Slide 6. Shared encoder and dual-head architecture
**Bullets**
- Input text → tokenizer (+7 tokens) → padding to 64 → DataLoader (batch 8; figure).
- Shared backbone: XLM-RoBERTa base, 768-d hidden state.
- Pooling: the [CLS] vector, `last_hidden_state[:, 0, :]`.
- Two heads on the same vector: department (10 classes) and urgency (5 levels).
- Heads: `[FILL: linear, or 768→256→ReLU→classes as in the figure]`.

**Visual:** your Fig. 3.1 (PDF p.9). Note on the slide any figure-text mismatch you found.

**Speaker notes:** Walk left to right once, then explain "shared" with one sentence.

**Interruption:** "Why CLS and not mean pooling?" **Response:** "CLS is the standard classification setup for this encoder family; I did not compare alternatives."

---

## Slide 7. Multitask loss and training
**Bullets**
- L_total = 1.0 · L_spec + 1.2 · L_sev.
- Severity gets 20% more weight because under-estimating urgency is the costlier error (stated as motivation, not tested).
- Each head's loss: `[FILL: cross-entropy? weighted?]`.
- Training: `[FILL: optimiser, learning rate, epochs, batch 8 per figure, seed, hardware]`.
- Progress shown in a live `rich` console display.

**Visual:** the equation, and a small diagram of gradient flow: two losses → one sum → encoder; head weights get only their own loss.

**Speaker notes:** Be careful: "custom gradient scalar weights" in your report means loss weights. 1.2 was not tuned.

**Interruption:** "Why 1.2?" **Response:** "A modest hand-chosen emphasis; I did not tune or ablate it."

---

## Slide 8. Results and interpretation
**Bullets**
- Validation accuracy (report): ~89.9% for department, ~88.0% for urgency.
- Evaluated on 2,000 validation examples.
- Majority-class baseline: `[FILL after computing]`.
- Macro-F1 and per-class recall: `[FILL if computed; otherwise: not computed]`.
- Interpretation: these figures show fit to the validation split. They do not show clinical accuracy or generalisation.

**Visual:** two bars (89.9, 88.0) with a dotted line at the majority-class rate once you have it. If you do not have the baseline, use no chart; show only the two numbers.

**Speaker notes:** Say the sentence "accuracy alone is not enough for triage" yourself before they do. With n = 2,000, sampling uncertainty alone is about ±1.3 to 1.4 points (simple binomial, my arithmetic).

**Interruption:** "Is this good?" **Response:** "I cannot say without the baseline and class-wise metrics; here is what I computed: [FILL]."

---

## Slide 9. Limitations and clinical safety
**Bullets**
- Data source and labelling process insufficiently documented in the report.
- Accuracy only: no per-class metrics, confusion matrix, baseline, uncertainty or ablation.
- Single validation split; no independent test set.
- Anchoring and loss weighting are design choices, not validated improvements.
- No clinical validation, no prospective evaluation; false-low urgency not measured.
- Latency and CPU claims not benchmarked in the report.
- Not deployable. Research prototype only.

**Visual:** a plain list, one colour; no icons.

**Speaker notes:** Read it with confidence. Committees respond well to limitations stated first.

**Interruption:** "Can this be deployed?" **Response:** "No."

---

## Slide 10. Conclusion and future scope
**Bullets**
- Implemented a Hinglish-oriented dual-head triage pipeline with vocabulary expansion and embedding warm-start.
- Reported validation accuracy ~89.9% (department) and ~88.0% (urgency).
- Next steps: document data and labels; per-class metrics and confusion matrix; baselines and a no-new-token ablation; grouped held-out test set; measured CPU latency; clinician review.

**Visual:** one slide with three next-step boxes.

**Speaker notes:** End on what you would do next; stop talking after your last bullet.

**Interruption:** "What is the single most important next step?" **Response:** "Class-wise evaluation on a properly held-out set with labels whose source is documented."

---

## Timing and delivery
- Slides 1-2: 1.5 min; 3-5: 4 min; 6-7: 3 min; 8-9: 2.5 min; 10: 1 min.
- Keep Slides 3, 5 and 8 flexible: they draw the most questions.
- Bring backups (not slides): printout of tokenizer output, class counts, confusion matrix, loss curves, a copy of the report page with Fig. 3.1.
