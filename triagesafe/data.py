"""Data loading + feature construction for the frozen MIMIC-IV-ED splits.

Design choices (documented for the paper):
* Features are strictly triage-time: chief complaint, 7 vitals, arrival mode, gender.
* `race` is deliberately EXCLUDED from model inputs (proxy-bias risk; it is only
  used for post-hoc subgroup audits).
* No imputation is baked in. Tree models use native NaN handling; neural models
  use train-split medians + explicit missingness flags.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "mimic_iv_ed" / "splits"
VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
TRANSPORT = ["AMBULANCE", "HELICOPTER", "OTHER", "UNKNOWN", "WALK IN"]
GENDER = ["F", "M"]


def load_split(name: str) -> pd.DataFrame:
    path = SPLIT_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - build it with scripts/build_mimic_iv_ed.py")
    df = pd.read_parquet(path)
    df["chiefcomplaint"] = df["chiefcomplaint"].fillna("").astype(str)
    return df.reset_index(drop=True)


def labels(df: pd.DataFrame) -> np.ndarray:
    """ESI 1..5 -> 0..4 (0 = most urgent)."""
    y = df["mimic_esi"].astype(int).to_numpy() - 1
    assert y.min() >= 0 and y.max() <= 4
    return y


def tabular(df: pd.DataFrame) -> pd.DataFrame:
    """Raw tabular features, NaN preserved (for tree models)."""
    X = df[VITALS].astype(float).copy()
    # physiologically impossible values -> NaN (data-entry errors), thresholds are generous
    lim = {
        "temperature": (80, 115), "heartrate": (10, 300), "resprate": (2, 80),
        "o2sat": (30, 100), "sbp": (30, 300), "dbp": (10, 200), "pain": (0, 10),
    }
    for c, (lo, hi) in lim.items():
        X.loc[(X[c] < lo) | (X[c] > hi), c] = np.nan
    X["transport"] = pd.Categorical(df["arrival_transport"].fillna("UNKNOWN"), categories=TRANSPORT).codes
    X["gender"] = pd.Categorical(df["gender"].fillna("F"), categories=GENDER).codes
    X["n_missing_vitals"] = X[VITALS].isna().sum(axis=1)
    return X


def neural_tabular(df: pd.DataFrame, stats: dict | None = None):
    """Standardised vitals (train-median imputed) + missingness flags + one-hots.

    Returns (array float32 [N, 7+7+5+2], stats). Pass `stats` from train for val/test.
    """
    X = tabular(df)
    miss = X[VITALS].isna().to_numpy(dtype=np.float32)
    if stats is None:
        med = X[VITALS].median()
        filled = X[VITALS].fillna(med)
        stats = {"median": med.to_dict(), "mean": filled.mean().to_dict(), "std": filled.std().replace(0, 1).to_dict()}
    filled = X[VITALS].fillna(pd.Series(stats["median"]))
    z = ((filled - pd.Series(stats["mean"])) / pd.Series(stats["std"])).to_numpy(dtype=np.float32)
    z = np.clip(z, -6, 6)
    t = np.eye(len(TRANSPORT), dtype=np.float32)[np.clip(X["transport"].to_numpy(), 0, len(TRANSPORT) - 1)]
    g = np.eye(len(GENDER), dtype=np.float32)[np.clip(X["gender"].to_numpy(), 0, len(GENDER) - 1)]
    return np.concatenate([z, miss, t, g], axis=1), stats


def grouped_halves(df: pd.DataFrame, seed: int = 0, frac: float = 0.5):
    """Patient-grouped random split of a dataframe -> (idx_a, idx_b).

    Used to split validation into (selection/tuning) and (conformal calibration),
    never splitting a patient across halves.
    """
    rng = np.random.default_rng(seed)
    subj = df["subject_id"].to_numpy()
    uniq = np.unique(subj)
    rng.shuffle(uniq)
    cut = int(len(uniq) * frac)
    in_a = np.isin(subj, uniq[:cut])
    return np.where(in_a)[0], np.where(~in_a)[0]


def class_prior(y: np.ndarray, k: int = 5) -> np.ndarray:
    return np.bincount(y, minlength=k) / len(y)
