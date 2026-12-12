# 48-hour preparation plan

**Principle:** fix facts first (what you can show), then understanding, then delivery. Do not polish slides before the data and evaluation facts are known. Sleep at least 6 hours each night; tired recall fails exactly on the technical questions.

**Time budget:** about 11 working hours per day (adapt to your viva time). Block A items are the risks ranked highest in `VIVA_RISK_REGISTER.md`.

---

## Day 1 (facts and understanding)

### Block A: recover facts (3.5 h) **do first**
1. (45 min) Read `PERSONAL_IMPLEMENTATION_FACTS_TO_VERIFY.md` Part 2 once, calmly. Decide which artefacts produced the reported numbers.
2. (60 min) Data: A1-A8. Open the data, write the source, label provenance, 10 departments, 5 levels, counts.
3. (45 min) Compute class shares and the majority-class baseline for both tasks (snippet in the facts file). Write it on a card.
4. (45 min) Split and evaluation: B1-B5. If you can, run a confusion matrix and macro-F1 from the checkpoint behind 89.9/88.0.
5. (30 min) Tokenizer and embedding: C1-C9. Run the tokenizer printout. Save it.
- **Done when:** your facts sheet has an answer or an explicit "not recorded" for every P1 row.

### Block B: understand (3 h)
1. (60 min) `TECHNICAL_CONCEPTS_STUDY_GUIDE.md` concepts 1-6 (encoder, tokenization, vocabulary expansion, embedding resize, warm start, random init). Close the file and explain each in 60 seconds to a wall.
2. (45 min) Concepts 7-10 (CLS vs mean pooling, shared encoder, multitask, heads).
3. (45 min) Concepts 11-13 (cross-entropy, weighted loss, backprop with gradient sharing). Derive the gradient sum on paper.
4. (30 min) Concepts 14-18 (overfitting, metrics, imbalance, leakage, latency).

### Block C: whiteboard practice (1.5 h)
Draw from memory, without notes, three times each:
1. The full architecture (Fig. 3.1): input → tokenizer → pad → embeddings → backbone → CLS → two heads → outputs.
2. The vocabulary expansion: old matrix (rows) + 7 new rows, three arrows for the anchors.
3. The loss: L_total and the gradient flow into the encoder and into each head.
Check each against the report page. Fix the mismatches.

### Block D: memorise (45 min)
- Eq. 3.1 token list (seven words), Eq. 3.2-3.4 anchors, Eq. 3.5 loss, 17,996 = 15,996 + 2,000, 10 and 5, 768, MAX_LEN 64, batch 8 (figure), 89.9 / 88.0.
- Dates: write the correct one down and say it three times.
- Your "limitations in 30 seconds" speech (Q51).

### Evening (1 h): first mock viva
- Ask yourself (or a friend) Questions 1-20 of the bank aloud. Record yourself. Replay, mark every answer where you guessed.

---

## Day 2 (delivery and drills)

### Block E: close remaining gaps (2 h)
1. Revisit every P1 row still blank. If it cannot be recovered, rehearse "I did not record that" for it.
2. If you have time and the data allow: a TF-IDF + logistic regression baseline on your split, and, if feasible, a no-new-tokens run. If not, do not rush new experiments; prepare the sentence "this is the first follow-up".
3. Settle the dates and report-hygiene points (F1, F2): prepare a one-page erratum if allowed.

### Block F: slides (2 h)
1. Fill `PRESENTATION_SLIDE_CONTENT.md` placeholders, delete any slide bullet you cannot fill.
2. Build the 10 slides; one idea per slide; reuse Fig. 3.1.
3. First timed run-through: 12 minutes max.

### Block G: mock vivas (3 h)
1. Session 1 (60 min): Questions 21-40 (tokenizer, anchoring, multitask, loss, training). Be interrupted mid-answer; practise saying "good question; short answer first".
2. Session 2 (60 min): Questions 41-58 (evaluation, safety, limitations, logistics). Have a friend ask the follow-ups.
3. Session 3 (60 min): hostile round: have someone attack the data source, labels and accuracy meaning (Risk R1-R4). Practise honest, calm answers. No defensiveness.

### Block H: final rehearsal (1.5 h)
- Present the 10 slides standing, timed, with the likely interruptions from each slide. Do it twice.

### Evening (1 h)
- Re-read the report once, start to end (it takes 10 minutes).
- Re-read `VIVA_RISK_REGISTER.md` "honest line" column.
- Prepare printed backups: tokenizer printout, class counts, confusion matrix, loss curves, Fig. 3.1, erratum page.
- Stop studying 1.5 hours before bed.

---

## Morning of the viva (60 min)
- Eat. Arrive early.
- Read the facts sheet once; read the Q51 speech; read the three honesty rules.
- Do not start a new topic.

---

## Priority ladder (if you run out of time)
1. Data source and labels (A1-A6) and class balance (B6).
2. What 89.9% / 88.0% mean (B5-B7).
3. Split method and leakage (B1-B4).
4. Tokens and anchors: what was done to each of the seven (C2-C8).
5. Loss and 1.2 (D3-D4); heads (D1).
6. Safety answers (Q46-Q48).
7. Dates (F1).
8. Dashboard and CPU claims (E1-E2).

## Three honesty rules (read before every mock)
1. "I do not have that documented" is a valid answer. A guess is not.
2. State limitations before they are found.
3. Never defend a number or claim you cannot reproduce on request.

## Whiteboard checklist
- [ ] Architecture drawn from memory, correct
- [ ] Vocabulary expansion drawn, correct
- [ ] Loss and gradient flow drawn, correct
- [ ] Can explain CLS vs mean pooling in 30 seconds
- [ ] Can compute a majority-class baseline and explain why it matters
- [ ] Can explain leakage with an example
