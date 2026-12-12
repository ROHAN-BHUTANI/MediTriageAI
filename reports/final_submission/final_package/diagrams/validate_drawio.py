"""Strict structural validation of the .drawio files (no draw.io app needed): XML parses, mxfile > diagram > mxGraphModel > root,
unique cell ids, valid parents, edges with existing source/target, geometry present, no overlapping boxes, non-empty labels, PNG exists."""
import sys, glob, pathlib, xml.etree.ElementTree as ET
H = pathlib.Path(__file__).parent; bad = 0
for f in sorted(H.glob("*.drawio")):
    errs = []
    try: root = ET.parse(f).getroot()
    except Exception as e: print(f.name, "XML ERROR", e); bad += 1; continue
    if root.tag != "mxfile": errs.append("root is not mxfile")
    g = root.find("diagram/mxGraphModel/root")
    if g is None: errs.append("missing diagram/mxGraphModel/root"); print(f.name, errs); bad += 1; continue
    cells = g.findall("mxCell"); ids = [c.get("id") for c in cells]
    if len(ids) != len(set(ids)): errs.append("duplicate ids")
    idset = set(ids); boxes = {}; n_v = n_e = 0
    for c in cells:
        if c.get("id") in ("0", "1"): continue
        if c.get("parent") not in idset: errs.append(f"bad parent {c.get('id')}")
        geo = c.find("mxGeometry")
        if geo is None: errs.append(f"no geometry {c.get('id')}")
        if c.get("vertex") == "1":
            n_v += 1
            if not (c.get("value") or "").strip(): errs.append(f"empty label {c.get('id')}")
            a = {k: float(geo.get(k)) for k in ("x", "y", "width", "height")}
            if "container" not in (c.get("style") or "") or "verticalAlign=top" not in (c.get("style") or ""): boxes[c.get("id")] = a   # groups excluded
        if c.get("edge") == "1":
            n_e += 1
            if c.get("source") not in idset or c.get("target") not in idset: errs.append(f"dangling edge {c.get('id')}")
    items = list(boxes.items())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ia, a), (ib, b) = items[i], items[j]
            if a["x"] < b["x"] + b["width"] and b["x"] < a["x"] + a["width"] and a["y"] < b["y"] + b["height"] and b["y"] < a["y"] + a["height"]:
                errs.append(f"overlap {ia}/{ib}")
    png = f.with_suffix(".png")
    if not png.exists() or png.stat().st_size < 10000: errs.append("PNG missing or tiny")
    print(f"{f.name:46s} vertices={n_v:2d} edges={n_e:2d} ", "OK" if not errs else errs); bad += bool(errs)
print("ALL VALID" if not bad else f"{bad} FILE(S) WITH PROBLEMS"); sys.exit(1 if bad else 0)
