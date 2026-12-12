# Final Verification Report (2026-12-12)

All checks were run this session on the local machine. Nothing was committed or pushed; no branch changed; no file deleted.

| Check | Result | Evidence |
|---|---|---|
| Streamlit startup (localhost:8791) | PASS | HTTP 200; page rendered in the built-in browser; first load ≈ 20 s |
| Streamlit headless default binds to network | FIXED | restarted with `--server.address localhost`; guide updated |
| Language input (English, Hinglish, Devanagari) | PASS | browser test and unit tests; detection is script-only (documented) |
| Emergency input | PASS | "my father is not breathing…" → red-flag banner + emergency text + U1 |
| Red flag vs model disagreement | PASS (shows a real weakness) | Devanagari chest-pain sentence: red flag fires, baseline says U3, warning displayed |
| Invalid inputs | PASS | empty, non-letter, 600 chars, <3 words → clear messages, no inference (`tests/test_prototype_safety.py`) |
| Model loading | PASS | transformer checkpoint loads (untrained step-0); app degrades if missing (code path, not forced here) |
| FastAPI startup (127.0.0.1:8011) | PASS | `/api/health` → `{"ok":true}` |
| `/api/predict` valid | PASS | 200 with probabilities, threshold, flag |
| `/api/predict` empty text | PASS | 422 |
| `/api/search?q=` empty | PASS | 400 |
| React SPA served | PASS | `/` → 200; UI rendered (complaint box, vitals, language selector, voice-dictation button) |
| Tests | PASS | `pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py` → **33 passed** |
| Original HX hashes (Gate 4 file) | PASS | 0 mismatches |
| Gate 4B hash file | EXPECTED DIFFS | `HASHES_BEFORE_GATE4B.txt` (self-reference) and `scripts/hx/gate4_analysis.py` (additive edit in Gate 4B) |
| Git hygiene | PASS | 0 modified tracked files, 0 stashes; new work is untracked (`prototype/`, `reports/final_submission/`, new tests, scripts) |
| Fabricated results | NONE FOUND | every number in `EXPERIMENTAL_RESULTS.md` comes from `results.json` produced by the script; TriageSafe numbers are labelled "not re-run" |
| Data modifications | NONE | `pilot_v1_2_style_balanced.jsonl` unchanged this phase; only new files created (`prototype/artifacts/hx_tfidf_baseline.joblib`, `reports/final_submission/experiments/results.json`) |
| Servers started this session | STOPPED | ports 8011 and 8791 |

## Not verified / known gaps
- Prototype B voice dictation uses the browser speech service (audio may leave the machine); not tested and a privacy risk; avoid in demos.
- React UI was inspected structurally, not exhaustively click-tested; the 3-D map was not exercised.
- AI-assist layer never run with a real key (intended).
- The red-flag screen has no measured sensitivity/specificity; some Hindi and Romanized patterns are untested.
- The TF-IDF demo model abstains below an untuned threshold (0.35).
- Port 8765 was not touched.
