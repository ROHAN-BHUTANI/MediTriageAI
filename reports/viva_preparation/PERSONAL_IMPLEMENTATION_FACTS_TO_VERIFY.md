# Facts only you can verify (from your code, logs and notes)

**Rule for the viva:** answer from what the report says plus what you can show. For each row below, write the real answer in the last column from your own code/logs. If you cannot find it, the honest answer is "I did not record that / I cannot confirm it", not a plausible guess.

**Priority:** P1 = must know before the viva; P2 = should know; P3 = nice to know.

---

## Part 1. Checklist

### A. Data (highest risk)
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| A1 | Where did the 17,996 logs come from (real patients, public corpus, generated, mixed)? | P1 | data folder, ingestion script, notes, mentor | |
| A2 | Are any of them real patient records? If yes, consent / de-identification / permission. If no, say so plainly. | P1 | same | |
| A3 | How was the Hinglish text produced (collected, written by people, rule-based conversion)? | P1 | data generation code | |
| A4 | Who or what assigned the 10 department labels and 5 urgency labels? Clinician, rule/regex, model, source metadata? | P1 | label column provenance | |
| A5 | The exact list of the 10 departments, with counts | P1 | label map | |
| A6 | The exact definition, order and counts of the 5 urgency levels; is Level 1 the most urgent? | P1 | label map, any guideline used | |
| A7 | Share of Hinglish vs English rows; share of duplicate or near-duplicate rows | P2 | dataframe | |
| A8 | Where does "17,996" come from? (the report gives 15,996 + 2,000; was there a third split, a test set, rows removed?) | P1 | split script | |
| A9 | How were "rural Hinglish clinical slang" examples obtained? | P2 | notes | |

### B. Splitting and evaluation
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| B1 | Split method: random rows or grouped (by patient / source note / template)? Stratified? Seed? | P1 | split script | |
| B2 | Could near-copies of one case be in both train and validation? How did you check? | P1 | split script, duplicate check | |
| B3 | Was the validation set also used to choose the best epoch/checkpoint, loss weights, or any setting? | P1 | training loop, early stopping | |
| B4 | Is there any test set that was never used for selection? | P1 | split script | |
| B5 | Which epoch, seed and checkpoint gave 89.9% and 88.0%? One run or several? | P1 | training logs | |
| B6 | Class distribution of both label sets in train and validation (so the majority-class baseline can be computed) | P1 | dataframe | |
| B7 | Per-class precision/recall/F1, macro-F1, confusion matrices from the same checkpoint | P1 | evaluation script | |
| B8 | Was the "~" in "~89.9% / ~88.0%" rounding, or an average over epochs/runs? | P2 | logs | |
| B9 | Which accuracy: top-1 on all 2,000 examples? Any masking or ignored labels? | P2 | metric code | |

### C. Tokenizer and embeddings
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| C1 | Exact model name used (`xlm-roberta-base`? `-large`?) and exact library versions | P1 | training script, `pip freeze` | |
| C2 | Were the 7 tokens added to the tokenizer vocabulary (add-tokens call) or substituted in text before tokenisation? | P1 | tokenizer code | |
| C3 | Vocabulary size before and after; number of rows added (7?) | P1 | print `len(tokenizer)` | |
| C4 | Was the model's embedding matrix resized (resize-token-embeddings)? Before or after anchoring? | P1 | model code | |
| C5 | How were the new rows initialised **before** cloning (library default?) and which library version? | P1 | code + version | |
| C6 | For drd/bkar/shans: which source row was cloned: the single token of "pain"/"fever"/"breath", or the average of its subwords? Do "pain", "fever", "breath" each map to a single token? | P1 | tokenizer output | |
| C7 | What happened to bhut, darad, tabiyat, shikayat? (cloned from what? left default? other?) | P1 | code | |
| C8 | How were the seven tokens chosen? (frequency in the data? manual list?) How were the three anchors chosen? | P1 | notes | |
| C9 | Did you check what the original tokenizer does to each of the seven words (token counts)? Keep the printout. | P1 | run snippet below | |
| C10 | Is anything in the embedding layer frozen? Same learning rate for embeddings and encoder? | P2 | optimiser setup | |
| C11 | After training, are the cloned rows still close to the anchors or did they move? (optional check) | P3 | compare rows | |
| C12 | Any ablation without anchoring (default init) or without added tokens? If none, say none. | P1 | logs | |

### D. Model and training
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| D1 | Heads: single linear layer (text of report) or Linear 768→256→ReLU→classes (figure)? Dropout? | P1 | model class | |
| D2 | Pooling: confirm CLS (`[:, 0, :]`) was used and whether anything else was tried | P1 | forward pass | |
| D3 | L_spec and L_sev: plain cross-entropy? class weights? label smoothing? focal loss? ignore-index for missing labels? | P1 | loss code | |
| D4 | Why 1.2? Any test of other values? | P1 | notes | |
| D5 | Is the encoder fine-tuned (all layers) or partly frozen? | P1 | optimiser setup | |
| D6 | Optimiser, learning rates, scheduler, epochs, early stopping, batch size, MAX_LEN, seed, hardware | P1 | config / logs | |
| D7 | Diagram says batch size 8 and MAX_LEN 64; was that the run that produced the reported accuracy? | P1 | config of that run | |
| D8 | Percentage of inputs longer than 64 tokens before and after adding tokens | P3 | tokenizer stats | |
| D9 | Training and validation loss curves for both heads (to answer overfitting questions) | P1 | logs | |

### E. Deployment claims
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| E1 | What exactly does the `rich` live display show, and do you have a screenshot/recording? | P1 | code, run it | |
| E2 | Measured inference latency on CPU (device, threads, batch, p50/p95)? If none, say none. | P1 | measure | |
| E3 | Memory/model size; any quantisation or ONNX? | P2 | checkpoint | |
| E4 | Is there a frontend ("Patient / Frontend" in Fig. 3.1)? What does it do? | P2 | code | |
| E5 | What are the "mock simulation profiles"? | P2 | code | |

### F. Report logistics
| # | Fact | Pri | Where to look | Your answer |
|---|---|---|---|---|
| F1 | The true internship start and end dates (1 Jun-15 Jul vs 15 Jun-30 Jul vs certificate 30 Jul) | P1 | mentor, offer letter, certificate | |
| F2 | Is a corrected report copy allowed, or do you present the discrepancy as an erratum? | P2 | university rules, mentor | |
| F3 | Who reviewed the work besides Mr. Bose? | P3 | | |
| F4 | Which references do you actually used (XLM-R paper, others)? Have them ready. | P2 | | |

---

## Part 2. What I found in your repository (read-only; **candidate evidence, not proof of what you submitted**)

You told me to treat the PDF as authoritative. I did not use these files to judge the report. But while looking for the code behind it I found material in `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine` that belongs to the same project lineage (commits from 29 June 2026) and **disagrees with the PDF in several places**. You must decide which artefacts produced the reported numbers. I could not.

**What matches the report**
- `configs/production_xlm_roberta.yaml`: `alpha_specialist: 1.0`, `beta_severity: 1.2` (same weights as Eq. 3.5); `encoder_model: xlm-roberta-base`; dropout 0.1.
- `docs/PAPER_RESULTS_DRAFT.md` (marked at the top "SUPERSEDED / DO NOT CITE"): a split of "15,996 train / 2,000 validation / 2,000 test" (the same 15,996 and 2,000 as the report). If the report's 17,996 is 15,996 + 2,000 with the test set left out, that would explain the number. **This is my arithmetic guess; verify it.**
- `scripts/train.py` default `max_length: 64`.

**What disagrees or raises questions**
| Topic | Report (PDF) | Repository artefact |
|---|---|---|
| Departments | 10 | 13 (`docs/specification/frozen/v1.0.0/SPECIFICATION.md`; `dataset_improved.csv` has 13 `department_code` values) |
| Data source | "medical case logs", "colloquial Hinglish and English" | `docs/PAPER_RESULTS_DRAFT.md`: 4,999 MTSamples transcriptions (English medical transcriptions) turned into 19,996 rows by a deterministic rule-based "Hinglish phonetic perturbation"; it says "Hinglish coverage is entirely synthetic" |
| Urgency labels | 5 levels, undefined | Same draft and `dataset_improved.csv`: labels come from a regex keyword rule (`severity_label_source = regex_heuristic_v0`, "severity_confidence = low"). In that file 15,411 of 16,030 rows (96.1%) are level S4. In `data/clinical_triage_hinglish.csv` 13,647 of 13,779 rows (99.0%) share one severity code |
| Split | not stated | seed-level (grouped) split in the draft; `data/clinical_triage_hinglish.csv` has 3 rows per `patient_id` |
| Tokens | 7: drd, bkar, shans, bhut, darad, tabiyat, shikayat | `generate_embeddings_proof.py` (commit `b4d29b2`, 1 July 2026): `xlm-roberta-large`, custom tokens `drd, bkar, shans, khasi, bht`, anchor `dard` for `drd`. `src/vocab_injection.py` builds tokens and anchors from a variant table (anchors are canonical words) |
| Anchors | drd→pain, bkar→fever, shans→breath | `generate_embeddings_proof.py`: `drd` copies the embedding of `dard`; `src/vocab_injection.py` copies each variant from its canonical anchor |
| Encoder size | 768 (diagram: base) | the 1 July script and the draft use `xlm-roberta-large` (1024-d) |
| Heads | linear (text) / 768→256→ReLU (diagram) | `Linear(hidden_size, 13)` and `Linear(hidden_size, 5)` in the frozen specification |
| Loss | L_spec and L_sev (type unstated) | frozen spec: masked focal loss (γ = 2.0), α = 1.0, β = 1.2; the draft says weighted cross-entropy |
| Batch / padding | batch 8, MAX_LEN 64 (figure) | config: batch 32, dynamic padding; `scripts/train.py`: batch 32, max_length 64 |
| Accuracy | ~89.9% spec, ~88.0% severity | I could not tie these two numbers to any artefact (I did not open every file). The superseded draft reports macro-F1 of 2.81% (specialist) and 17.71% (severity) for the XLM-R model on its test split, a collapse of transformer baselines, and 94-98% severity *accuracy* for TF-IDF baselines (the class skew above); its ablation table is labelled "simulated placeholder" |
| Dates | 3 ranges | first commit 29 June 2026; 113 commits in July 2026; dataset manifests stamped 27 July 2026; this fits work continuing past 15 July but does not prove who did what |

**How to use this**
1. Find the exact run and data that produced 89.9% / 88.0%. If you can, tie them to a config, checkpoint and log.
2. If the repository artefacts are an earlier or different version of the pipeline, the report may describe a simplified or different configuration. Decide what to tell the committee **before** they ask. The safe form is: state what the report says, state what your code did, and name the difference.
3. If the data are synthetic or the labels rule-derived, say so openly. A committee forgives a clearly-stated limitation far more easily than a discovered one. **Do not present the data as real patient or field data unless you can document that.**
4. If severity is one dominant class, compute the majority baseline first. 88.0% accuracy could then be at or below the trivial baseline and must not be called "high performance".

---

## Part 3. Generic snippets to get facts quickly (not your code; adapt paths)

Run these on your machine, in your own environment. They download nothing patient-related. The first one needs the public tokenizer files from Hugging Face; skip it if offline, or use a cached copy.

**Tokenizer behaviour on your seven words (answers C3, C9):**
```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("xlm-roberta-base")   # use the name from your code
words = ["drd","bkar","shans","bhut","darad","tabiyat","shikayat","pain","fever","breath","dard"]
print("vocab size:", len(tok))
for w in words:
    print(w, tok.tokenize(w), tok.encode(w, add_special_tokens=False))
```

**Parameter counts (answers the "how many parameters changed" question):**
```python
from transformers import AutoModel
m = AutoModel.from_pretrained("xlm-roberta-base")
emb = m.get_input_embeddings().weight
print("embedding shape:", tuple(emb.shape), "of total", sum(p.numel() for p in m.parameters()))
```

**Class balance and majority baseline (answers B6, A5, A6):**
```python
import pandas as pd
df = pd.read_csv("YOUR_DATA.csv")
for col in ["YOUR_SPECIALIST_COL", "YOUR_SEVERITY_COL"]:
    vc = df[col].value_counts(normalize=True)
    print(col, "n_classes", len(vc), "majority share", round(vc.iloc[0], 4))
    print(vc.round(4).to_dict())
```

**Check that cloned rows were really cloned in a saved checkpoint (answers C11):** load the checkpoint, take the embedding rows of the new token ids and of their anchors, and compare with `torch.allclose` (exact equality is expected only at initialisation, before any training step).

**CPU latency (answers E2):** time 200+ single-example forward passes after 20 warm-up passes, with `torch.inference_mode()`, fixed `torch.set_num_threads(n)`, and report median and 95th percentile in milliseconds, with the CPU name.
