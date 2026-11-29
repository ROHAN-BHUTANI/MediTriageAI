"""TriageSafe research demo: FastAPI backend (serves the model, the embedding map and the built React app).

Run (localhost only):  python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
Research demo only - NOT a medical device and NOT clinical advice. Returns aggregates of similar past complaints, never patient rows.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dashboard import core
from triagesafe import multilingual as ML

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
S = {}


@asynccontextmanager
async def lifespan(app):
    from sentence_transformers import SentenceTransformer
    S["art"] = core.load()
    S["emb"] = SentenceTransformer(core.EMB_MODEL, device="cpu")
    yield


app = FastAPI(title="TriageSafe research demo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Patient(BaseModel):
    text: str = Field(..., min_length=1, max_length=200)
    temperature: Optional[float] = Field(None, ge=80, le=115)
    heartrate: Optional[float] = Field(None, ge=10, le=300)
    resprate: Optional[float] = Field(None, ge=2, le=80)
    o2sat: Optional[float] = Field(None, ge=30, le=100)
    sbp: Optional[float] = Field(None, ge=30, le=300)
    dbp: Optional[float] = Field(None, ge=10, le=200)
    arrival: Literal["WALK IN", "AMBULANCE", "OTHER"] = "WALK IN"
    gender: Literal["F", "M"] = "M"
    alpha: Literal[0.05, 0.1] = 0.05


def _predict(p: Patient, text: str):
    vit = {k: getattr(p, k) for k in core.V6 if getattr(p, k) is not None}
    return vit, core.predict(S["art"], S["emb"], text, vit, p.arrival, p.gender)


@app.get("/api/health")
def health():
    return {"ok": "art" in S}


@app.get("/api/map")
def get_map():
    art, mp = S["art"], S["art"]["map"]
    return {"x": np.round(mp["xyz"][:, 0], 3).tolist(), "y": np.round(mp["xyz"][:, 1], 3).tolist(), "z": np.round(mp["xyz"][:, 2], 3).tolist(),
            "n": mp["n"].astype(int).tolist(), "crit": np.round(mp["crit_share"], 3).tolist(),
            "label": [str(art["strings"][i]) for i in mp["idx"]], "layout": mp["layout"], "train_rows": art["n_train_rows"],
            "stats": {str(a): v for a, v in art["stats"].items()}}


@app.get("/api/search")
def search(q: str):
    q = q.strip()[:200]
    if not q:
        raise HTTPException(400, "empty query")
    e = S["emb"].encode([q.lower()], normalize_embeddings=True)[0].astype(np.float32)
    return {"neighbours": core.neighbours(S["art"], e, 10), "position": core.map_position(S["art"], e)}


@app.post("/api/predict")
def predict(p: Patient):
    art = S["art"]
    vit, res = _predict(p, p.text)
    lam = art["lam"][p.alpha]
    out = {"probs": [round(float(x), 4) for x in res["probs"]], "p_critical": round(res["p_critical"], 4), "threshold": round(float(lam), 4),
           "flagged": res["p_critical"] >= lam, "alpha": p.alpha, "stats": art["stats"][p.alpha],
           "neighbours": core.neighbours(art, res["q"], 8), "position": core.map_position(art, res["q"]), "vitals": core.vital_flags(vit),
           "language": []}
    for sc in ("hinglish", "hindi"):
        t2 = ML.render(p.text.lower(), sc)
        _, r2 = _predict(p, t2)
        out["language"].append({"script": sc, "text": t2, "p_critical": round(r2["p_critical"], 4), "flagged": r2["p_critical"] >= lam})
    return out


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = (DIST / path).resolve()
        return FileResponse(f if f.is_file() and DIST in f.parents else DIST / "index.html")
