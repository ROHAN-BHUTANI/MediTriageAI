# Novelty and Prior Art Review (revised for Gate 2)

**Status: provisional. No novelty claim is made.** Prior-art searches so far were quick web searches (this session) on: Hinglish/code-mixed medical datasets; cross-lingual consistency and code-switching robustness; synthetic clinical text evaluation; triage-system validity. **Not searched:** selective prediction/abstention, hierarchical text classification, class-imbalance methods, contrastive augmentation, multitask consistency. A missing result in a quick search is not proof of absence; a systematic search (Semantic Scholar, ACL Anthology, arXiv, PubMed) with logged queries is required before any novelty wording in a paper.

## Prior art found
- Hinglish health classification exists: zero-shot LLM hierarchical classification of Hinglish sexual and reproductive health queries; clinical Hinglish summarisation (MedSumm); Telugu-English medical dialogues; general code-mixed benchmarks (LinCE, GLUECoS, COMI-LINGUA, MUTANT).
- Consistency regularisation across languages is established (e.g. arXiv 2106.08226 on multilingual spoken-language understanding); code-switching augmentation is established (Qin et al., 2020); phonetic-perturbation vulnerability of Hinglish classifiers has been studied.
- Risks of synthetic clinical text (hallucination, mode collapse, shallow evaluation) are documented.
- I did not find, in a quick search, a Hinglish medical *urgency + routing* benchmark with scenario-linked four-variant labels. This is a **gap observation, not a novelty claim**.
- Bibliographic details for these items are in the earlier search log and must be re-verified before citation.

## Strict hypothesis (Gate 2 item 5)
> **H1.** On *unseen scenarios*, training a multilingual encoder with a scenario-level cross-lingual consistency loss (pulling the English, Hindi, Romanized and Hinglish variants of one scenario together) yields higher cross-language prediction agreement and no lower macro-F1 than an otherwise identical model without it.
> **H0.** No reliable difference across seeds.

Arms (same encoder, data, seeds, budget):
1. **Baseline:** standard multilingual classifier (single task, urgency).
2. **Multitask:** shared encoder with urgency and specialist heads.
3. **Multitask + consistency:** arm 2 plus a symmetric-KL (or embedding-distance) consistency term across the four variants of each training scenario.
4. **Ablations:** consistency on urgency head only; consistency on embeddings only; consistency weight sweep (on dev only); no-augmentation vs spelling-perturbation augmentation.

Metrics: macro-F1 and per-class recall (urgency and specialist); per-language scores; cross-language agreement (fraction of test scenarios where all four variants receive the same prediction); accuracy under spelling perturbations (held-out perturbation types); calibration (ECE, reliability); error consistency (Jaccard overlap of error sets between languages and between arms). 3-5 seeds; paired bootstrap over **scenarios**, not variants. Majority and bag-of-words baselines are reported for context.

Split discipline: splitting is by **concept family**, stricter than scenario level, so all variants (and all phrasings of one concept) stay in one partition. Test and challenge partitions are never used for model, prompt, loss-weight or threshold selection.

Falsified if: the consistency arm shows no improvement in agreement or perturbation robustness beyond seed variance, or gains agreement by collapsing predictions (macro-F1 or minority recall falls). A negative result is reportable.

## Limits that must be stated with any result
- The pilot is compositional: about 2 authored phrasings per family, 86 families. Agreement across variants may reflect shared templates, not semantic understanding. A BoW baseline on unseen families (urgency macro-F1 0.472 vs majority 0.228) shows lexical cues carry signal.
- Labels are not clinician-validated. Hindi/Hinglish text is AI-authored and not native-speaker reviewed.
- Test/challenge partitions are small (47 scenarios each, about 10 families each); expect wide intervals.
- The consistency loss is an application of known methods. Do not call it novel; the defensible contribution is the dataset design, the four-variant scenario-linked protocol and an honest measurement.

## Candidate matrix (reduced)
| Candidate | Prior art | Distinct element (honest) | Decision |
|---|---|---|---|
| A. Cross-lingual scenario consistency | Established method | Application to four scenario-linked variants in a triage setting | **Primary (H1)** |
| E. Perturbation robustness | Studied for Hinglish | Evaluation protocol with held-out perturbation types | **Primary, evaluation arm of H1** |
| C. Abstention on flags | General literature (search pending) | Use dataset flags | Secondary, only if flags prove reliable |
| B, D, F | Search pending | Weak or needs a clinician-approved hierarchy | Dropped |
