# Viva presentation script (speaker notes, ~12 minutes)

The same text is in the PPTX speaker notes.

## Slide 1: Title
Good morning. I am Rohan Bhutani. My project is MediTriageAI, a multilingual research prototype for understanding short clinical complaints. In this talk I show what I proposed, what I actually built, what the experiments showed, and what they do not show.

## Slide 2: The healthcare problem
Patients describe complaints in English, Hindi, Romanized Hindi and Hinglish. Triage scales such as ESI are designed for trained clinicians. The costly error is under-triage, so any model has to be judged on it, not only on accuracy.

## Slide 3: Objectives
Four objectives: build and audit a documented synthetic dataset, compare an honest baseline with a fine-tuned multilingual transformer, report failures, and keep a prototype that is clearly labelled as research. Clinical validation is explicitly out of scope.

## Slide 4: Literature review
XLM-R by Conneau and colleagues is the multilingual backbone. GLUECoS by Khanuja and colleagues is the code-mixed Hindi-English benchmark, which motivates the Hinglish focus. Triage scales are clinician instruments. I have not completed a full prior-art search, so I do not claim novelty.

## Slide 5: Original proposed architecture (Fig. 3.1)
This is the architecture in my original report: tokenizer extension, warm-start anchoring, XLM-R-base encoder, CLS pooling and two heads. It is a proposal. The audit found five differences from the code, which I correct in the report.

## Slide 6: Evolution of the architecture
I compare the original claims with what the audit found. 39 tokens, not 7; anchors are canonical Hinglish spellings; single linear heads; 13 specialist classes; the 89.9 and 88.0 percent figures could not be reproduced. The work was then rebuilt on a new, documented dataset.

## Slide 7: Dataset provenance
Three data generations. The legacy data came from public MTSamples transcriptions with a regex severity label, 96 percent in one class. The current MEDiTRIAGEAI-HX data is synthetic and AI-authored: 86 concept families in four language forms. The split is by family so variants of one family never cross partitions. All partitions have been inspected, so there is no sealed test set.

## Slide 8: Multilingual preprocessing and embeddings
Informal Hinglish breaks standard tokenisation. The XLM-R sentencepiece tokenizer splits drd into dr and d. The vocabulary-extension code adds 39 spelling variants and warm-starts each from the embedding of its canonical spelling. The fine-tuned experiment does not use this extension; it uses the pretrained tokenizer unchanged.

## Slide 9: TF-IDF baseline
The baseline is word one-to-two-gram TF-IDF into class-balanced logistic regression. Controls: majority, structure-only and label-permuted. Dev macro-F1 0.489, eval 0.537, under-triage 35.7 percent on eval. Structure alone scores 0.26 to 0.28, so shortcuts are present.

## Slide 10: XLM-R training pipeline
Pipeline: HX v1.2, family split, tokenisation, frozen word embeddings, pretrained XLM-R-base, CPU fine-tuning, checkpoint chosen on development macro-F1, exploratory evaluation. The diagram is editable in draw.io. The fine-tuned checkpoint is not integrated into any application.

## Slide 11: XLM-R fine-tuning methodology
I fine-tuned the pretrained xlm-roberta-base for seven-class urgency classification on CPU. I froze the word-embedding matrix to fit memory, leaving 85,650,439 trainable parameters. Three epochs, learning rate 2e-5, batch 16, max length 64, class-weighted cross-entropy, one seed. Epoch 3 was selected on development macro-F1, which went 0.426, 0.499, 0.525. I must disclose that I accidentally started two identical training processes; I stopped one, and I did not do a clean re-run.

## Slide 12: Results and comparison
XLM-R reaches 0.525 dev and 0.625 eval macro-F1 against 0.489 and 0.537 for TF-IDF; on the five urgency classes alone, 0.572 against 0.521. Under-triage is 30.0 versus 35.7 percent. But the confidence intervals overlap, there is one seed, and the partitions are exposed. So I do not claim XLM-R is better.

## Slide 13: Working prototypes (two separate tracks)
There are two applications and they are not one system. Track A is the Streamlit research prototype: input validation, a rule-based red-flag screen, a TF-IDF classifier that abstains at low confidence, and an untrained XLM-R demonstration path. Track B is FastAPI plus React for English emergency-department text with LightGBM. Neither loads the fine-tuned XLM-R checkpoint. In the demo I will show Track A. Track A also has a newly added AI-assisted Response Explanation. It sits after the classifier and the red-flag screen and only explains their output: the original prediction is shown separately and cannot be changed by it. By default it is a deterministic offline template generator in English, Hindi and Hinglish; it is not a generative AI. Optionally, with an API key and the user's consent, an Anthropic model may add one restatement line of the complaint to the first section. It cannot touch the urgency label, the red flags or the emergency warning. I did not have an API key, so the live provider call has not been verified. The Hindi and Hinglish templates have not been reviewed by native speakers. This is an interface feature outside the evaluated experiments: it changes no reported metric and shows no clinical benefit.

## Slide 14: Challenges, limitations and error analysis
Main failures. Under-triage of 30 percent. XLM-R predicted U1, the most urgent class, for 66 of 160 insufficient-information documents, all from three families, mostly third-person wording; that is a hypothesis, not a tested cause. Data are synthetic and unreviewed by clinicians or native speakers. Partitions are exposed. For the new explanation layer: the optional LLM call was never run against a real provider, and its Hindi and Hinglish templates have no native-speaker review.

## Slide 15: Future scope
Next steps in priority order: a sealed evaluation set, clinician and native-speaker review, several seeds, and a cross-language transfer test. Integration of any model into an application only after those. I do not claim these are done.

## Slide 16: Conclusion
In conclusion: a research test-bed with honest results. A documented synthetic dataset, a baseline, and one exploratory fine-tuned run. The numbers are 0.489 and 0.537 for TF-IDF and 0.525 and 0.625 for XLM-R, with overlapping intervals. It under-triages and is not clinically validated. The main contribution is the audited methodology and the corrected record of earlier claims.

