# Technical concepts study guide (from first principles, tied to your report)

**Labels used.**
- **[G]** = general ML knowledge; true in general, not proof of what you did.
- **[R]** = the submitted report says this (PDF page given).
- **[V]** = you must verify this from your own code before saying it as fact.

Numbers marked "general" (for example model sizes) are standard published figures for `xlm-roberta-base`; confirm with the snippets in `PERSONAL_IMPLEMENTATION_FACTS_TO_VERIFY.md`.

---

## 1. Multilingual transformer encoders and XLM-RoBERTa
- **Plain:** a neural network that reads a sentence and turns each word piece into a vector that depends on the whole sentence. "Multilingual" means one network, trained on text in about 100 languages, so similar meanings in different languages end up close together.
- **Technical [G]:** XLM-RoBERTa (Conneau et al., 2020) is a Transformer encoder pre-trained with masked language modelling on CommonCrawl text (CC-100) with a shared SentencePiece vocabulary of about 250,000 pieces. Base: 12 layers, hidden size 768, 12 attention heads, about 270-280 million parameters. Large: 24 layers, hidden size 1024. It has no next-sentence objective, and its sentence-start token `<s>` plays the role of "CLS".
- **Your report:** backbone is "XLM-RoBERTa", d_model = 768 [R, PDF p.10]; the figure says `xlm-roberta-base` [R, PDF p.9]. The 768 is consistent with base [G].
- **Committee question:** "Why XLM-RoBERTa and not mBERT or IndicBERT?"
- **Say aloud:** "It is a multilingual encoder that already covers Hindi and English, and it is widely used for code-mixed tasks. [Add your actual reason; the report does not state one. I did not compare other encoders in this report.]"

## 2. Tokenization and subword fragmentation
- **Plain:** a model cannot read letters; the text is cut into pieces that exist in a fixed list (the vocabulary). Common words are one piece; rare or misspelled words are cut into several small pieces.
- **Technical [G]:** SentencePiece with a unigram model chooses the likeliest split. A word like "drd" that is not frequent may become several short fragments (for example a few letters each). Each fragment has its own embedding; the encoder must work out from context that they together mean "dard".
- **Your report:** "Standard tokenizers fail by breaking these words into meaningless sub-word characters" [R, PDF p.9-10]. No output shown [V].
- **Question:** "Show me what the tokenizer does to 'drd'."
- **Say:** "[Run the snippet; read out the pieces.] Without my change it splits into [n] pieces; with the added token it is one piece."  Do this live from your saved printout; do not guess the fragments.

## 3. Vocabulary expansion
- **Plain:** adding new entries to the model's word list so special words become single pieces.
- **Technical [G]:** two coordinated steps: (1) tell the tokenizer about the new strings (new ids at the end of the vocabulary); (2) enlarge the model's embedding matrix so it has a row for each new id. If only step 1 happens, a new id indexes past the matrix and fails or reads garbage; if only step 2 happens, no input ever uses the new rows. Added tokens are matched before the subword algorithm runs, so how they match inside longer words depends on tokenizer settings [V].
- **Your report:** "7 custom phonetic tokens were injected directly into the XLM-RoBERTa dictionary lookup table" with Eq. 3.1 [R, PDF p.10].
- **Question:** "Did you add the tokens to the tokenizer, or just substitute text before tokenising?"
- **Say:** "[V C2: state which.] The report describes injecting them into the vocabulary lookup table."

## 4. Token embeddings and embedding-matrix resizing
- **Plain:** each vocabulary piece owns a row of numbers (768 numbers for the base model). The model looks up these rows first.
- **Technical [G]:** embedding matrix E has shape (vocabulary size × 768). For `xlm-roberta-base` that is 250,002 × 768 ≈ 192 million numbers, about two-thirds of the model. Resizing to add 7 tokens copies all old rows unchanged and appends 7 new rows: 7 × 768 = 5,376 new numbers, about 0.002% of the model [V: confirm the row count]. In recent versions of the Transformers library new rows are initialised from a distribution fitted to the old embeddings; older versions use a small random normal. Check your version [V C5].
- **Your report:** "Resized Token Matrix" [R, figure]; "Newly added tokens default to uninitialized random vector weights" [R]. Careful: new rows are initialised (randomly), not left uninitialised.
- **Question:** "Did you resize the embedding matrix, and how were new rows initialised?"
- **Say:** "[V C4, C5] Yes, resized to the new vocabulary size. New rows start from the library default; then for [which tokens] I overwrote them with anchor vectors."

## 5. Warm-start initialisation and semantic anchoring
- **Plain:** instead of starting a new word with random numbers, copy the numbers of a word that means roughly the same thing, so the model starts "knowing" something about it.
- **Technical [G]:** initialise E[id(drd)] ← E[id(pain)] (Eq. 3.2). At step 0 the model treats "drd" exactly like "pain". Training can then move the two rows apart. Variants: average several related rows; copy plus small noise (to break exact ties); a learned projection.
- **Your report:** weight-cloning for drd/bkar/shans only [R, Eq. 3.2-3.4]; claimed purpose: "prevent loss spikes and accelerate convergence" [R]. No evidence shown for either [D].
- **Question:** "How did you choose the anchors, and did anchoring actually help?"
- **Say:** "I chose the English words with the same meaning [V C8: say how]. I did not run a controlled comparison in the report, so I cannot claim measured benefit."

## 6. Why random initialisation can be problematic
- **Plain:** a random row carries no meaning, so the encoder initially sees noise where the word should be; the model has to learn the word from scratch from limited data.
- **Technical [G]:** a randomly initialised row may have a different scale or direction from the pretrained rows, which can disturb early layers' activations and make early training unstable; pretrained rows lie in a structured space. With a small dataset, a rare token may be updated rarely, so it stays poorly trained. Counter-point to be ready for: with fine-tuning, a few thousand steps often fix this, so the benefit of anchoring is an empirical question, not guaranteed.
- **Your report:** asserts the benefit; no ablation [D].
- **Question:** "Is random init really a problem? Prove it."
- **Say:** "It is a known risk for rare new tokens. I did not measure it; a no-anchor run is the right test and would be my first follow-up."

## 7. CLS pooling and alternatives
- **Plain:** the encoder outputs one vector per word piece. To classify the whole sentence you need one vector; CLS pooling takes the vector of the first special token.
- **Technical [G]:** `last_hidden_state[:, 0, :]` (the `<s>` position in XLM-R). Alternatives: mean pooling (average of the non-padding token vectors using the attention mask), max pooling, attention pooling, last-layer concatenations. For RoBERTa-style models there is no next-sentence objective, so the `<s>` vector is not specifically pre-trained as a sentence summary; fine-tuning teaches it. Mean pooling is often as good or better for short texts.
- **Your report:** CLS pooling shown only in the figure (`last_hidden_state[:, 0, :]`) [R, PDF p.9].
- **Question:** "Why CLS and not mean pooling?"
- **Say:** "CLS is the standard classification setup for RoBERTa-style encoders. I did not compare it with mean pooling in this report."

## 8. Shared encoder architectures
- **Plain:** one reader, two answer sheets. The same encoder builds one understanding of the text that both questions use.
- **Technical [G]:** parameters θ_enc are shared; each task has its own head. Advantages: fewer parameters, one forward pass, related tasks can share features. Risks: negative transfer when tasks conflict, and one task dominating the gradient.
- **Your report:** "Shared Backbone ... [CLS] vector ... Multi-Task Heads" [R, figure].
- **Question:** "Why one model with two heads, not two models?"
- **Say:** "One forward pass for both outputs is cheaper and the tasks are related: both depend on symptom meaning. I did not compare against two separate models."

## 9. Multi-task learning
- **Plain:** teach one model several related jobs at once.
- **Technical [G]:** minimise a weighted sum of task losses, L = Σ w_t L_t. Benefits come from regularisation and shared features; harm comes from conflict. Alternatives to a fixed sum: uncertainty weighting, gradient surgery (e.g. PCGrad), staged training.
- **Your report:** concurrent estimation of department and urgency [R]; no comparison with single-task models [D].
- **Question:** "What happens if the two tasks conflict?"
- **Say:** "Then the shared encoder gets opposing gradients and one task can lose. I did not measure conflict. The check would be single-task baselines and per-task loss curves."

## 10. Independent classification heads
- **Plain:** two small decision layers on top of the same sentence summary, with no connection between them.
- **Technical [G]:** h_spec: R^768 → R^10, h_sev: R^768 → R^5 (logits). "Independent" means no shared head parameters, so each head's weights get gradient only from its own loss; the encoder gets both.
- **Your report:** text says "two independent linear classification heads" [R, p.10]; the figure shows Linear 768→256 → ReLU → classes for each [R, p.9]. These differ [D]. Which is right? [V D1]
- **Question:** "Is the head linear or an MLP?"
- **Say:** "[V D1] The figure shows a 768→256→ReLU→classes MLP; the text calls them linear heads. [State which is accurate.]"

## 11. Cross-entropy loss
- **Plain:** a score that is small when the model puts high probability on the correct class and large when it does not.
- **Technical [G]:** with softmax probabilities p, L = −log p_y. For k classes, a random guess has loss about log k (ln 10 ≈ 2.30 for departments; ln 5 ≈ 1.61 for urgency). Class-weighted or focal variants change how rare classes count.
- **Your report:** the loss type is not stated [C]. [V D3]
- **Question:** "Which loss did you use for each head?"
- **Say:** "[V D3] ..."

## 12. Weighted multitask loss
- **Plain:** a recipe for adding the two errors, with severity counted 20% more.
- **Technical [G]:** L_total = 1.0·L_spec + 1.2·L_sev. The encoder gradient is 1.0·∇L_spec + 1.2·∇L_sev; the severity head receives 1.2× its own gradient. Because Adam normalises step sizes, multiplying both weights by the same constant changes little; the ratio 1.2 : 1.0 is what matters. The weight is a hyperparameter, not a measured fact.
- **Your report:** Eq. 3.5; "custom gradient scalar weights" [R]. No justification [D].
- **Question:** "Why 1.2? What if it were 2.0, or 1.0?"
- **Say:** "1.2 is a modest hand-chosen emphasis on severity because under-estimating urgency is the costlier error. I did not tune it or run an ablation, so I cannot say 1.2 is optimal."

## 13. Backpropagation and gradient sharing
- **Plain:** after each batch, the model finds how each number contributed to the error and nudges it to reduce the error. For the shared encoder, both tasks send their corrections.
- **Technical [G]:** ∂L_total/∂θ_enc = 1.0·∂L_spec/∂θ_enc + 1.2·∂L_sev/∂θ_enc; the department head's weights only see ∂L_spec/∂W_spec. Embedding rows only get nonzero gradient for tokens present in the batch; a rare token's row is updated rarely. That is the case for a good initial value.
- **Your report:** not described; only the loss equation.
- **Question:** "Explain how gradients flow in your model."
- **Say:** "Two losses, one sum, one backward pass. Head weights get only their task's gradient; the encoder gets both, with severity weighted 1.2. Each embedding row is updated only when its token appears."

## 14. Overfitting and validation
- **Plain:** memorising the training examples instead of learning general rules; validation data, unseen during training, reveals this.
- **Technical [G]:** watch training vs validation loss; early stopping; dropout; weight decay. If the validation set is used to choose the checkpoint or settings, its accuracy is optimistically biased; a separate untouched test set is needed for an unbiased estimate.
- **Your report:** only "validation performance" with 2,000 examples [R].
- **Question:** "Is 88% validation accuracy evidence of generalisation?"
- **Say:** "It shows fit to the validation set, not generalisation. I did not report a held-out test set, and I would not claim generalisation from it."

## 15. Accuracy versus precision, recall, F1 and confusion matrices
- **Plain:** accuracy = share of correct predictions. It can look good while a rare but vital class is always wrong. Precision = of those I flagged, how many were right. Recall = of those that were real, how many I caught. F1 balances the two.
- **Technical [G]:** per class, precision P = TP/(TP+FP), recall R = TP/(TP+FN), F1 = 2PR/(P+R); macro-F1 averages classes equally. A confusion matrix shows which classes are mistaken for which. For triage, the cell "truly urgent, predicted non-urgent" is the dangerous one.
- **Your report:** accuracy only [R].
- **Question:** "Why only accuracy?"
- **Say:** "That is a limitation. For triage I should have given per-class recall, macro-F1 and a confusion matrix. [If you have them, bring them.]"

## 16. Class imbalance in medical triage
- **Plain:** some classes are much more common than others, and the serious ones are usually rare.
- **Technical [G]:** with imbalance, the majority-class baseline can already score high. Remedies: class-weighted loss, resampling, focal loss, threshold adjustment; and metrics that respect rare classes (recall per class, macro-F1). In a heuristic-labelled dataset, imbalance can be extreme.
- **Your report:** class balance not stated [D]. [V B6]
- **Question:** "What is the class distribution, and what would a constant predictor score?"
- **Say:** "[V B6: give the numbers.] A constant predictor of the majority class would score [x]%. My model scored 88.0%/89.9%."

## 17. Dataset leakage and patient-level splitting
- **Plain:** if the same case (or a near-copy) appears in both training and validation, the model is tested on what it already saw.
- **Technical [G]:** split by the unit that defines "the same case" (patient, source note, template group) so no group straddles splits; check near-duplicates; for augmented or perturbed text, all variants of one source must go to the same split.
- **Your report:** split method not stated [D]. [V B1, B2]
- **Question:** "How do you know there is no leakage?"
- **Say:** "[V B1, B2] The split was [method]; I checked [how]. If it was a random row split I cannot rule out leakage."

## 18. Inference latency and CPU constraints
- **Plain:** how long one prediction takes on a normal computer without a graphics card.
- **Technical [G]:** latency depends on model size, sequence length (here MAX_LEN 64), batch size, threads and hardware. An `xlm-roberta-base` model is on the order of 1.1 GB in 32-bit floats; options to speed up: dynamic quantisation, ONNX, distillation, shorter sequences. Always report median and 95th percentile and the hardware.
- **Your report:** "CPU-safe", "mock simulation profiles", "low-latency" [R], with no measurements [D].
- **Question:** "What was your inference latency on CPU?"
- **Say:** "[V E2] I measured [x] ms. / I did not benchmark production latency; the CPU 'profiles' were simulations."
