# Demo commands (Windows PowerShell)

Every command below was run on this machine on 12 December 2026, except where marked "not run". Use **one PowerShell window per server**. Do not use port 8765 (another application).

## 1. Open the repository (every window)
```powershell
cd C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine
```

## 2. Python environment
The repository has a `.venv` folder, but it is **empty of packages** (no Streamlit or FastAPI). Do not activate it. The project runs on the **system Python 3.12.10**, which already has the packages. Check with:
```powershell
python --version
```
On a new machine, install once:
```powershell
python -m pip install -r requirements.txt
```
A new machine also needs one online download of the XLM-R tokenizer (Track A transformer tabs).

## 3. Track A: Streamlit (Terminal 1)
```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```
Open **http://localhost:8791** (the first load takes about 20 seconds; wait for "Loading tokenizer + checkpoint" to disappear). Health check: `http://localhost:8791/_stcore/health` returns `ok`.

If the TF-IDF file is missing, rebuild it first:
```powershell
python scripts/hx/exp_baselines_s2.py
```

## 4. Track B: FastAPI (Terminal 2)
Needs the local files `data/dashboard/model.txt` and `meta.pkl` (credentialed-data derivatives; present on this machine only).
```powershell
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** (the backend serves the built React app) or **http://127.0.0.1:8000/docs** (API page; it loads its styling from the internet). Health check: `http://127.0.0.1:8000/api/health` returns `{"ok":true}`. Wait about a minute after starting before the first request.

## 5. React frontend in development mode (Terminal 3, optional)
Not needed for the demo, because step 4 already serves the built app. Start step 4 first, then:
```powershell
cd frontend
npm run dev
```
Open the address Vite prints (**http://127.0.0.1:5173** by default). It forwards `/api` requests to port 8000. If 5173 is taken, Vite picks the next port, or you can choose one yourself: `npm run dev -- --port 5174`. To rebuild the served app after changing the source: `npm install` then `npm run build`.

## 6. Tests and consistency check (Terminal 4, repository root)
Submission tests (57 tests, about one minute):
```powershell
python -m pytest tests/test_response_enhancer.py tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```
Consistency check, link check and diagram check:
```powershell
python reports/final_submission/final_package/verify_consistency.py
python reports/final_submission/final_package/check_links.py
python reports/final_submission/final_package/diagrams/validate_drawio.py
```
Do not run `python -m pytest tests` on its own: the older tests from earlier project phases are slow, did not finish in ten minutes, and write a 6 GB scratch folder (`temp_test_checkpoints/`).

## 7. Stop the servers safely
In each server window press **Ctrl+C**. If a window was closed and the server keeps running, find it by port and stop only that process:
```powershell
Get-NetTCPConnection -LocalPort 8791,8000 -State Listen | Select-Object LocalPort, OwningProcess
Stop-Process -Id <the OwningProcess number>
```
Do not stop other Python or Node processes: other programs on this computer use them.

## What I verified (12 December 2026)
Results of running these servers are in `FINAL_API_RUNTIME_VERIFICATION.md`.
