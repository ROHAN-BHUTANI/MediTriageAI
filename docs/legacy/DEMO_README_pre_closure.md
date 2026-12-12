# MediTriageAI: demo README

**Research demonstration. Not a medical device. The only loadable checkpoint is an untrained (step-0) export, so predictions show mechanics, not accuracy.** Read `reports/final_delivery/FINAL_PROJECT_STATUS.md` first.

## Commands (PowerShell, repo root, system Python)
```powershell
python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"
```
```powershell
python scripts/inspect_embeddings.py --checkpoint results/xlm_roberta_large/checkpoint.pt
```
```powershell
python -m streamlit run prototype/app.py --server.port 8791
```
```powershell
python prototype/normalization_experiment.py
```
```powershell
python -m pytest tests/test_prototype_demo.py -q
```
```powershell
python presentation/build_deck.py
```
Optional AI layer (off by default): set `MEDITRIAGE_AI_API_KEY` in your own shell; never commit it; only synthetic text.

## Show-the-committee checklist
- [ ] Prototype running at http://localhost:8791 (started 10 min early)
- [ ] Deck open: `presentation/MediTriageAI_Committee_Presentation.pptx`
- [ ] Say first: synthetic data, regex urgency labels, untrained demo checkpoint
- [ ] Label-audit slide ready (96.1% one class; majority baseline 0.9559)
- [ ] Do NOT state 89.9% / 88.0% as verified
- [ ] Offline backup ready (`presentation/SCRIPTS_AND_BACKUP_PLAN.md`)
- [ ] Nothing committed or pushed
