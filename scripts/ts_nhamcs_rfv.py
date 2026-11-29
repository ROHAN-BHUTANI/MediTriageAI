"""Parse the NHAMCS 'Reason for Visit Classification Tabular Listing' (CDC documentation PDFs) into code -> text maps.

Input (local, public domain): data/nhamcs_docs/doc{19,20,21}-ed-508.pdf   Output: data/nhamcs_docs/rfv_codes_{year}.json
A stored 5-digit code is the listing code without its decimal point (1010.0 -> 10100). Only the code title (first line) is kept.
Run with an isolated interpreter:  python -I scripts/ts_nhamcs_rfv.py
"""
import json
import re
from pathlib import Path

import pypdf

DOCS = Path(__file__).resolve().parents[1] / "data" / "nhamcs_docs"
LINE = re.compile(r"^\s*(\d{4})\.(\d)\s+([A-Za-z].*?)\s*$")


def parse(pdf: Path) -> dict:
    r = pypdf.PdfReader(str(pdf))
    start = next(i for i, p in enumerate(r.pages) if "REASON FOR VISIT CLASSIFICATION TABULAR LISTING" in (p.extract_text() or "").upper() and i > 50)
    codes = {}
    for p in r.pages[start:start + 110]:
        for line in (p.extract_text() or "").splitlines():
            m = LINE.match(line)
            if m:
                codes.setdefault(m.group(1) + m.group(2), re.sub(r"\s+", " ", m.group(3)).strip(" ,;"))
    return codes


if __name__ == "__main__":
    for y in (19, 20, 21):
        codes = parse(DOCS / f"doc{y}-ed-508.pdf")
        (DOCS / f"rfv_codes_20{y}.json").write_text(json.dumps(codes, indent=0), encoding="utf-8")
        print(f"20{y}: {len(codes)} codes; examples:", {k: codes.get(k) for k in ("10100", "10501", "15451", "14150", "14400", "12100")})
