# frontend/ — Track B interface (React + Vite)

The browser interface for the FastAPI backend in `dashboard/`.

## What is here
`src/` (React source), `index.html`, `vite.config.js`, `package.json`, and a built copy in `dist/` that the backend serves. `node_modules/` and `dist/` are git-ignored.

## Use
Normally you only run the backend (`python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000`); it serves `dist/`.

To rebuild after changing the source (needs Node.js):

```powershell
cd frontend
npm install
npm run build
```

`npm run dev` starts a development server.

## Limits
It needs the backend and its local credentialed-data model files to show real results. It is a research demo, not a clinical tool.
