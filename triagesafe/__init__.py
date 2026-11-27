"""TriageSafe: under-triage-controlled, multilingual ED triage on MIMIC-IV-ED.

Modules
-------
data         load frozen MIMIC-IV-ED splits, build leakage-safe features
metrics      imbalance-aware + safety metrics (macro-F1, under-triage, QWK, ECE)
crc          ordinal-quantile decision rule + Conformal Risk Control (the safety layer)
multilingual lexicon-based Hindi / Hinglish stress test (synthetic, needs native review)
model        multimodal XLM-R + vitals model with logit-adjusted ordinal loss (pod)

Privacy rule: nothing in this package prints or logs individual patient rows.
Only aggregate statistics are ever written to disk in tracked files.
"""

__version__ = "0.1.0"
SEVERITY = ["S1", "S2", "S3", "S4", "S5"]
NUM_CLASSES = 5
