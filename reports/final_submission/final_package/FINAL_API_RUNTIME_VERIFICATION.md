# Runtime verification of the applications (12 December 2026)

Everything here was run on this machine (Windows, system Python 3.12.10, Node 24.16.0). Requests were sent to real running servers. No metric, checkpoint or prediction file was changed.

## Track B: FastAPI backend
Framework: FastAPI (served by uvicorn). Command: `python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000`. It started with no import or configuration error and was ready after about 30 seconds. Model files `data/dashboard/model.txt` and `meta.pkl` are present locally.

Endpoints in `dashboard/api.py` (also confirmed in `/openapi.json`): `GET /api/health`, `GET /api/map`, `GET /api/search?q=`, `POST /api/predict`, and a catch-all that serves the React app.

| Request | Result |
|---|---|
| `GET /api/health` | 200 `{"ok":true}` |
| `GET /docs`, `GET /openapi.json` | 200 both (the docs page loads its styling from a CDN, so it needs internet) |
| `GET /api/map` | 200, point coordinates and statistics |
| `GET /api/search?q=chest pain` | 200, ten similar past complaints |
| `GET /api/search?q=%20` (blank) | 400 `{"detail":"empty query"}` |
| `GET /api/search` (no q) | 422 field required |
| `POST /api/predict` with text, vitals, arrival, gender, alpha | 200: probabilities for ESI 1–5, `p_critical`, threshold, flag, neighbours, vitals check, Hinglish and Hindi re-rendering |
| `POST /api/predict` with text only | 200 |
| missing `text`; empty `text`; `o2sat` 500; arrival `BOAT`; alpha 0.5; text over 200 characters; malformed JSON | 422 each, with a clear validation message |
| Server log | Only the requests above; no traceback |

Findings, not fixed (code was not changed):
- `GET /api/predict` (wrong method) returns 200 with the React page instead of 405, because of the catch-all route.
- A very mild complaint ("mild sore throat") is flagged because the conformal threshold (0.138 at the 5% target) is deliberately low. This matches the stated design (about 71% of patients flagged at that target).

## React frontend
Command: `cd frontend; npm run dev -- --port 5174`. Port 5173, the default in `vite.config.js`, was already used by another program on this machine, so I used 5174. Vite started in about 2 seconds and forwarded `/api` to port 8000 (`/api/health` through Vite returned `{"ok":true}`).
- Normal case: the "Chest pain · ambulance" example loaded, the page called `/api/map` and `/api/predict` (both 200) and showed the result: 94% critical probability, flag, ESI probabilities, similar complaints, vitals check, and the Hinglish and Hindi check.
- Invalid case: SpO2 set to 500 showed "Request failed" with the backend's validation message (raw JSON text; the interface does not reword it).
- The built copy in `frontend/dist` is also served by the backend at `http://127.0.0.1:8000/` (HTTP 200).

## Track A: Streamlit
Command: `python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true`. Health returned `ok`; the page loaded in the browser pane and showed the "AI-assisted Response Explanation" section with the offline note. No traceback in the server log. Cases below were driven with Streamlit's test runner (`streamlit.testing.v1`) against the real `prototype/app.py`:

| Input | Result |
|---|---|
| English: "I have had a mild fever and sore throat since yesterday" | No red flag; baseline abstains (top p 0.221); template explanation, offline |
| Hinglish: "Mera bhut dard ho raha hai aur bukhar bhi hai" | U2, p 0.449; no red flag |
| Hindi: "मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है" | Red-flag banner (chest pain); baseline U3, p 0.599; disagreement warning shown |
| Emergency: "my father is not breathing and his lips are blue" | Red-flag banner; U1, p 0.506 |
| Insufficient: "dard" | "INSUFFICIENT INFORMATION: fewer than 3 words"; no urgency shown |
| Invalid: `12345 !!!`, empty, 550 characters | Clear warning each; processing stops; no explanation shown |

- **Output unchanged by the explanation:** for every valid case, switching the explanation language (English, Hindi, Hinglish) left the baseline metrics and the red-flag banner identical. The shown probabilities equal a direct call to `HXBaseline().predict(text)` (for example 0.4488 for the Hinglish case).
- **Offline fallback:** with no API key the mode is "template (deterministic, offline; not an LLM)". With a provider that raises an error, `enhance` returned the template with an error note and the invariant check held. Without consent, the provider is not used.
- Side observation (existing behaviour): the transformer tabs show "Department CARDIO_PULM / S2" for every input because they use the untrained step-0 checkpoint. This is labelled as mechanics only.
- Side observation: the app logs a pyarrow warning when it shows one table (a mixed-type column). It converts the data automatically and the page works.

## Live LLM (Anthropic) check: NOT TESTED
`MEDITRIAGE_AI_API_KEY` is not set, and no paid call was authorised. The fake-provider tests and the failure test above do not verify the live provider.

## Separation of tracks
Track A (Streamlit) and Track B (FastAPI + React) were started and tested separately. The trained XLM-R checkpoint is not loaded by either. Track A's transformer tabs load the untrained `results/xlm_roberta_large/checkpoint.pt`.

## Cleanup after the run
I stopped only the three servers I started (by process id) and confirmed ports 8000, 8791 and 5174 have no listeners. Port 5173 belongs to another program and was not touched.
