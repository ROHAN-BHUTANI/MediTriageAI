"""Verify DOCX/PDF parity and layout. Usage: python verify_document.py <docx> <pdf>"""
import sys, re, hashlib, zipfile, collections, json
import docx, pymupdf
from docx.oxml.ns import qn
DOCX, PDF = sys.argv[1:3]
ORIG = r"C:\Users\bhuta\Downloads\internship_report (3).pdf"
R = {}
def norm(t): return re.sub(r"\s+", " ", t).strip()

# 1 original untouched
R["orig_sha256_prefix"] = hashlib.sha256(open(ORIG, "rb").read()).hexdigest()[:16]

d = docx.Document(DOCX); pdf = pymupdf.open(PDF)
R["pdf_pages"] = len(pdf); R["docx_sections"] = len(d.sections)
R["docx_tables"] = len(d.tables); R["docx_inline_images"] = len(d.inline_shapes)

# 2 text parity (body of document in reading order, DOCX vs PDF)
def docx_tokens():
    out = []
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            out.append("".join(t.text or "" for t in el.iter(qn("w:t"))))
        elif el.tag == qn("w:tbl"):
            for tc in el.iter(qn("w:tc")):
                out.append("".join(t.text or "" for t in tc.iter(qn("w:t"))))
    return out
dx = norm(" ".join(docx_tokens()))
pdf_body = []
for i, p in enumerate(pdf):
    t = p.get_text()
    pdf_body.append(t)
px = norm(" ".join(pdf_body))
# drop running header / footer / TOC from PDF; drop TOC instr from docx
px = px.replace("MediTriageAI: Final Internship and Project Report (revised and extended edition)", "")
px = re.sub(r"\bPage \d+\b", "", px)
px = re.sub(r"\.{4,}\s*\d+", "", px)
dx = re.sub(r'TOC \\o "1-2" \\h \\z \\u', "", dx)
# remove the contents block (titles repeat later) from both: compare as word multisets after removing TOC titles from pdf
tok = lambda s: re.findall(r"[A-Za-z0-9\u0900-\u097F%.\-]+", s.lower())
cd, cp = collections.Counter(tok(dx)), collections.Counter(tok(px))
only_d = cd - cp; only_p = cp - cd
R["words_docx"] = sum(cd.values()); R["words_pdf"] = sum(cp.values())
R["only_in_docx_top"] = only_d.most_common(12); R["only_in_pdf_top"] = only_p.most_common(12)
R["only_in_docx_total"] = sum(only_d.values()); R["only_in_pdf_total"] = sum(only_p.values())

# 2b paragraph-level parity: every DOCX paragraph / table cell found in the PDF text (whitespace-insensitive)
flat = lambda t: re.sub(r"\s+", "", t)
pdf_flat = flat("".join(pdf_body))
missing = []; checked = 0
for t in docx_tokens():
    t = t.replace('TOC \\o "1-2" \\h \\z \\u', "")
    ft = flat(t)
    if len(ft) < 6: continue
    checked += 1
    if ft not in pdf_flat and flat(re.sub(r"\d+$", "", t)) not in pdf_flat:
        missing.append(t[:80])    # (contents entries end in a page number: tested without it)
R["paragraphs_checked"] = checked
R["paragraphs_not_found_in_pdf"] = len(missing)
R["paragraphs_not_found_examples"] = missing[:8]

# 3 numbering: body pages "Page k"
foot = {}
for i, p in enumerate(pdf):
    m = re.search(r"edition\)\s*Page (\d+)", p.get_text())
    foot[i + 1] = int(m.group(1)) if m else None
nums = [v for v in foot.values() if v]
R["front_matter_pages_without_number"] = [k for k, v in foot.items() if v is None]
R["body_numbers_sequential"] = nums == list(range(1, len(nums) + 1))
R["body_first_last"] = (nums[0], nums[-1])

# 4 TOC vs actual
toc_text = pdf[2].get_text()
entries = re.findall(r"^(.*?)\s*\.{3,}\s*(\d+)\s*$", toc_text, flags=re.M)
page_of = {}
mism = []
for title, pg in entries:
    title = norm(title); pg = int(pg); found = None
    for k, v in foot.items():
        if v == pg and title and norm(pdf[k - 1].get_text()).find(title) >= 0 and k > 6:
            found = v; break
    if found is None: mism.append((title, pg))
R["toc_entries"] = len(entries); R["toc_mismatches"] = mism

# 5 facsimile integrity (lossless chain: original PDF -> rendered asset -> DOCX media -> PDF image)
import io, pathlib
from PIL import Image, ImageChops
orig = pymupdf.open(ORIG)
def same(a, b):
    a, b = a.convert("RGB"), b.convert("RGB")
    return a.size == b.size and ImageChops.difference(a, b).getbbox() is None
fac = {1: 1, 2: 2, 4: 4, 5: 5, 6: 6}   # original page -> final PDF page
chain = {}
for op, pp in fac.items():
    asset = Image.open(f"assets/orig_page{op:02d}.png")
    pm = orig[op - 1].get_pixmap(dpi=160)
    rerender = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
    pm2 = pdf[pp - 1].get_pixmap(dpi=160)
    pdfpage = Image.frombytes("RGB", (pm2.width, pm2.height), pm2.samples)
    chain[f"original p{op} -> final PDF p{pp}"] = dict(
        asset_equals_fresh_render_of_original=same(asset, rerender),
        final_pdf_page_render_equals_original_page_render=same(rerender, pdfpage),
        text_identical=(norm(orig[op - 1].get_text()) == norm(pdf[pp - 1].get_text())), size=asset.size)
R["facsimile_chain"] = chain
z = zipfile.ZipFile(DOCX); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
media = {n: sha(z.read(n)) for n in z.namelist() if n.startswith("word/media/")}
assets = {f.name: sha(f.read_bytes()) for f in pathlib.Path("assets").glob("*.png")}
R["docx_media_matching_assets"] = sorted(a for a, h in assets.items() if h in media.values() and a.startswith("orig_page0") and a != "orig_page09.png")
R["docx_figure_media_matching_assets"] = sorted(a for a, h in assets.items() if h in media.values() and a.startswith("fig_"))
fig31 = pathlib.Path("../original_extract/page09_img0_Im7.png").read_bytes()
R["fig3_1_in_docx_equals_original_extract_file"] = sha(fig31) in media.values()
oi = orig[8].get_images(full=True)
ofig = Image.open(io.BytesIO(orig.extract_image(oi[0][0])["image"]))
R["fig3_1_extract_equals_image_embedded_in_original_pdf"] = same(ofig, Image.open("../original_extract/page09_img0_Im7.png"))

# 6 layout checks on PDF
over = []
for i, p in enumerate(pdf):
    if i + 1 in (1, 2, 4, 5, 6): continue
    W = p.rect.width
    for b in p.get_text("blocks"):
        if b[2] > W - 40 or b[0] < 40: over.append((i + 1, round(b[0]), round(b[2])))
R["text_outside_margins"] = over[:10]
R["equations_found"] = [f"(5.{k})" for k in range(1, 6) if any(f"(5.{k})" in t for t in pdf_body)]
imgs = [(i + 1, len(p.get_images())) for i, p in enumerate(pdf) if p.get_images()]
R["pages_with_images"] = imgs
blank = [i + 1 for i, p in enumerate(pdf) if not p.get_text().strip() and not p.get_images()]
R["blank_pages"] = blank

# 7 89.9 / 88.0 context
ctx = []
for i, t in enumerate(pdf_body):
    for m in re.finditer(r"89\.9|88\.0", t):
        ctx.append((i + 1, norm(t[max(0, m.start() - 70): m.end() + 70])))
R["figure_mentions"] = len(ctx)
R["figure_mention_pages"] = sorted(set(c[0] for c in ctx))
json.dump(R, open("verification_results.json", "w"), indent=1, default=str)
json.dump(ctx, open("verification_figure_contexts.json", "w"), indent=1)
print(json.dumps(R, indent=1, default=str))
