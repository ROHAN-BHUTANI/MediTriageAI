# Pitch and defence sheet (all numbers come from result files in the repository)

## 1. The 90-second pitch

"Emergency triage decides who is seen first, and in India people describe symptoms in English, Hindi, Hindi typed in Latin letters, or a mix. I asked a narrow question: what can a text-only model learn about urgency from such short complaints, and how does it fail?

I built four separate studies. **C** is a controlled synthetic multilingual set with a family-level split, a TF-IDF baseline and a fine-tuned XLM-R; that is the live demo. **D** is my main experimental result: real emergency-department data, eight fusion architectures times three seeds, 48 audited checkpoints. **A** and **B** are the earlier model zoo and an architecture I implemented but only smoke-trained.

The contribution is not a good triage model. It is an audited evaluation that shows where such models fail: XLM-R scored 0.625 against 0.537, but the intervals overlap, and it still rated 30% of urgent cases as less urgent. On real external data, critical recall was only 0.05 to 0.09. I report that openly, which is why I make no clinical claim."

## 2. Why this is not "just a failed project"

- It found and corrected its own errors: a data audit showed the large dataset was 99.63% English; early runs had a slicing bug; I reset the plan because of it.
- Evaluation is designed to prevent leakage (whole concept families held out, bootstrap over families, a permuted-label control).
- Everything is traceable: 45 indexed experiments, 58 checkpoints with hashes, 48 of 48 verified, 72 metric sets recomputed by an independent audit.
- The result is a clear negative finding about a safety-critical task, with the measured size of the problem. That is a legitimate research outcome.

## 3. The hard questions

**Is XLM-R better than TF-IDF?** Not shown. 0.625 vs 0.537 macro-F1 on eval, but the 95% family-bootstrap intervals overlap (0.508 to 0.706 vs 0.415 to 0.609), one seed, and the partitions were inspected.

**Is the data real?** No. HX is synthetic and AI-authored from a fixed vocabulary; no clinician or native speaker reviewed it. That is why Stream D uses real data.

**Can this triage patients?** No. XLM-R rated 30.0% of truly urgent eval documents as less urgent (TF-IDF 35.7%). On real external data, critical recall was 0.05 to 0.09 with under-triage 0.65 to 0.77. I make no clinical or deployment claim.

**Why did your gated model not win?** Fusion beats a single modality (concatenation over text +0.074, over vitals +0.127, intervals exclude zero), but the proposed gated model over concatenation is +0.003 with an interval that includes zero. I report it as not demonstrated.

**What is the contribution then?** The family-level evaluation protocol, the audited multi-seed comparison, and a measured picture of external under-triage in text-plus-vitals models.

**Why XLM-R and not a Hindi-specific model?** XLM-R covers Hindi and English in one pretrained encoder. In Stream A I also ran mBERT, DistilBERT and MuRIL, with their own caveats (no paired statistics). A fair comparison on HX is future work.

**What about the red-flag banner?** It is hand-written keyword rules, separate from the model and not validated. The message is: follow the emergency warning, not the model.

**Why only one seed for XLM-R?** The run was done late in the programme on CPU (about 36 minutes). It is a stated limitation, and Stream D (three seeds per architecture) shows seed variation is small compared with the gaps that matter.

**Is the repository safe to publish?** On 13 Dec 2026 I removed third-party dataset copies from the public tree and kept credentialed data local; older commits may still contain earlier versions, and I say so.

**What would you do next?** Clinician-labelled, consented text; native-speaker review; a sealed test set; several seeds; calibration and abstention.

## 4. Never say

- "accurate", "clinically validated", "ready for deployment", "triages patients"
- "native-speaker reviewed" or "clinician reviewed"
- That the AI second opinion is accurate or evaluated (it ran once on a synthetic sentence; no accuracy test)
- That the E-PATH DGX result exists (it is claimed-only)

## 5. Demo order (6 minutes)

Hinglish sample, then emergency-style sample (red banner from rules), then Hindi chest pain (banner fires while both models say U3: the point), then D (training run), then J (TriageSafe). Close on: "The value is the audited evaluation and the honest limits."
