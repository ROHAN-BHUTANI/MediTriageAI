# -*- coding: utf-8 -*-
"""Build the IEEE-format review paper (two-column, Letter) as .docx.  python build_ieee_review.py <out.docx>"""
import sys
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

FONT = "Times New Roman"

TITLE = "Urgency Triage from Short Multilingual Text: A Review of Triage Standards and Code-Mixed Language Models, with a Small Case Study"
AUTHOR = ["Rohan Bhutani", "Department of Computer Science and Engineering", "Graphic Era (Deemed to be University), Dehradun, India"]

ABSTRACT = ("Emergency triage decides who is seen first. The scales used in practice, such as the Australasian Triage Scale, the Emergency Severity Index and the "
            "Canadian Triage and Acuity Scale, depend on trained staff, vital signs and clinical discriminators. None of them was designed for software that reads only a "
            "short typed complaint, and in India that complaint may be written in English, in Hindi, in Hindi with Latin letters, or in a mix. This paper reviews what the "
            "triage literature and the multilingual language-model literature say about that problem. It compares five triage schemes, summarises evidence that their "
            "validity changes with the setting, and describes XLM-R and two code-switching resources. It then reports a small case study by the author: a synthetic "
            "English, Hindi and Hinglish dataset, a TF-IDF baseline and one fine-tuned XLM-R base model. On a family-level split the evaluation macro-F1 was 0.537 for "
            "TF-IDF and 0.625 for XLM-R, with overlapping intervals, and both models rated 30 to 36 percent of urgent texts as less urgent. The review found no verified "
            "prior work on triage from code-mixed text, but the search was limited and this should not be read as proof that none exists.")
KEYWORDS = "emergency triage, code-mixed text, Hinglish, XLM-R, TF-IDF, under-triage, synthetic data"

SECTIONS = [
 ("I. Introduction", [
  "Triage sorts patients by urgency before a full assessment. A nurse or doctor usually does it, using the presenting complaint together with vital signs and a short examination. "
  "Software that does the same from text alone would be a very different tool, and it raises a question that the clinical literature does not answer: what can a model "
  "reliably learn from a sentence like “mujhe seene me dard hai aur pasina aa raha hai”?",
  "India makes the question harder. People describe symptoms in English, in Devanagari Hindi, in Hindi typed with Latin letters, and in sentences that switch between "
  "the two. Romanized Hindi has no fixed spelling, so one word can appear in several forms. Public triage tools and public code-mixed benchmarks were built for different purposes.",
  "This paper has two aims. The first is a review of the sources that bear on the problem: published triage schemes, studies of how well they work, and language models "
  "for multilingual and code-mixed text. The second is a short report of the author’s own small experiment, included as a worked example of what a text-only baseline "
  "can and cannot show. The experiment is exploratory and the data are synthetic. Nothing here supports clinical use."]),
 ("II. Triage Systems", [
  "Five schemes appear in the sources reviewed here. They are summarised in Table I.",
  "TABLE:1",
  "The Australasian Triage Scale assigns one of five categories using clinical discriminators [4]. The Emergency Severity Index also has five levels and uses an estimate of the "
  "resources a patient will need, together with vital signs [5]. The Canadian Triage and Acuity Scale "
  "keeps five levels as well and was revised in 2016 [9]. The World Health Organization’s paediatric guidance and its ETAT course use three tiers for "
  "sick children [6]. Indian primary-care emergency guidance uses fewer tiers than the five-level scales [10].",
  "The sources define urgency from clinical discriminators, vital signs or resource needs [4]\u2013[6], [9]. Vital signs and examination findings are absent from a typed "
  "sentence. A text-only system therefore estimates something different from what these scales define, and its labels should not be treated as equal to theirs."]),
 ("III. How Well Triage Systems Work", [
  "Zachariasse and colleagues studied the Manchester Triage System in a prospective observational study and found that its validity depended on the outcome measured and "
  "on the setting [7]. Their later systematic review and meta-analysis of triage systems reached a similar conclusion across systems [8]. For "
  "anyone building a text model this suggests caution. Performance measured against one scale or setting may not carry over to another, and the outcome used as the "
  "target changes what the result means."]),
 ("IV. Language Models for Multilingual and Code-Mixed Text", [
  "XLM-R is a transformer pretrained with masked-language modelling on text in 100 languages [1]. It is the model used in the case study below.",
  "GLUECoS is a benchmark for code-switched tasks in English and Hindi and in English and Spanish [2]. It gives a way to measure "
  "performance on code-switched text. CoSDA-ML augments training data with synthetic code-switching and reports gains in zero-shot cross-lingual transfer [3]. That result "
  "is one reason to consider synthetic variants when real code-mixed data are scarce.",
  "None of the three sources studies triage or any other clinical task. They describe tools and evaluation methods that a triage study could borrow."]),
 ("V. What the Review Could Not Find", [
  "Searches for earlier work on urgency classification of Hinglish or Romanized Hindi health text did not produce a source that could be opened and checked, so none is "
  "cited. The search was small and was not a systematic review. The absence of a citation here is a limit of this paper, not evidence about the field.",
  "Two further gaps matter. No source reviewed here tests how triage models behave when the same complaint is written in four language forms. And none of the "
  "triage-validity studies [7], [8] concerns text input, so the accuracy a text model would need before it could help is unknown."]),
 ("VI. Case Study: A Synthetic Baseline", [
  "To see what a text-only baseline does, the author built MEDiTRIAGEAI-HX, a synthetic dataset. It has 367 scenarios from 86 hand-written concept families, each written "
  "in English, Hindi, Romanized Hindi and Hinglish, giving 4,892 texts once extra phrasings are counted. Labels are five urgency levels (U1 most urgent to U5), "
  "an insufficient-information class and an out-of-scope class. An AI system wrote the texts and labels from a fixed word list. No clinician or native speaker has "
  "checked them. The data were split by family: 45 families for training, 16 for development and 25 for evaluation. The development and evaluation parts were looked at "
  "during the work, so they are not a sealed test.",
  "Two models were trained on the same split. The first is word TF-IDF with logistic regression. The second is xlm-roberta-base, fine-tuned for three epochs on a "
  "CPU with one random seed and the word-embedding matrix frozen. Table II gives the results from the saved result files. Intervals are 95 percent family-level bootstrap intervals.",
  "TABLE:2",
  "The XLM-R score is higher, but the intervals overlap and only one seed was run, so the data do not show that XLM-R is better. The more important result is the last "
  "row. Of the documents whose true level was U1 or U2, 30.0 percent (XLM-R) and 35.7 percent (TF-IDF) were predicted as U3 to U5 on the evaluation part. XLM-R also "
  "labelled 66 of the 160 insufficient-information evaluation texts as U1. A model that behaves this way cannot be used to decide urgency.",
  "A separate check on vocabulary injection in an earlier model design found that 32 of 39 added Romanized-Hindi tokens were not tied to an existing word embedding. "
  "That model was never trained beyond its first step, so no claim is made about it."]),
 ("VII. Open Problems", [
  "Real complaints are the largest missing piece. A study would need consented, de-identified text in the four language forms, labelled by clinicians against a stated "
  "scale. Native-speaker review of the Hindi and Hinglish text is also needed. Evaluation should use a sealed test set, several random seeds and a report of "
  "under-triage next to macro-F1, since an average score hides the errors that matter most. Cross-language transfer, calibration and abstention deserve separate tests. "
  "Finally, any tool that moved toward use would need regulatory and ethical review, which no model result can replace."]),
 ("VIII. Conclusion", [
  "Published triage scales depend on information that short text does not contain, and studies of their validity show that results change with the setting. "
  "Multilingual language models and code-switching resources exist, but the sources reviewed here do not apply them to triage. In the author’s small synthetic "
  "case study, a fine-tuned XLM-R and a TF-IDF baseline both under-triaged a large share of urgent texts. The work supports a careful research agenda and "
  "gives no support for clinical use."]),
]

TABLE1 = ("TABLE I. TRIAGE SCHEMES IN THE SOURCES REVIEWED",
          ["Scheme", "Levels", "Main basis"],
          [["ATS [4]", "5", "Clinical discriminators"],
           ["ESI [5]", "5", "Acuity, expected resources, vital signs"],
           ["CTAS [9]", "5", "Five-level scale, 2016 revision"],
           ["WHO ETAT [6]", "3", "Three tiers for sick children"],
           ["Indian primary care [10]", "Fewer than 5", "Primary-care emergency guidance"]])
TABLE2 = ("TABLE II. CASE-STUDY RESULTS ON THE FAMILY-LEVEL SPLIT",
          ["Measure", "TF-IDF + LR", "XLM-R base"],
          [["Dev macro-F1", "0.489", "0.525"],
           ["Eval macro-F1", "0.537", "0.625"],
           ["Eval 95% interval", "0.415–0.609", "0.508–0.706"],
           ["Eval macro-F1, U1–U5 only", "0.521", "0.572"],
           ["Urgent rated less urgent, dev", "27.9%", "21.5%"],
           ["Urgent rated less urgent, eval", "35.7%", "30.0%"]])

REFS = [
 "A. Conneau et al., “Unsupervised cross-lingual representation learning at scale,” in Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL), 2020, pp. 8440–8451, doi: 10.18653/v1/2020.acl-main.747.",
 "S. Khanuja, S. Dandapat, A. Srinivasan, S. Sitaram, and M. Choudhury, “GLUECoS: An evaluation benchmark for code-switched NLP,” in Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL), 2020, pp. 3575–3585, doi: 10.18653/v1/2020.acl-main.329.",
 "L. Qin, M. Ni, Y. Zhang, and W. Che, “CoSDA-ML: Multi-lingual code-switching data augmentation for zero-shot cross-lingual NLP,” in Proc. 29th Int. Joint Conf. Artif. Intell. (IJCAI), 2020, pp. 3853–3860, doi: 10.24963/ijcai.2020/533.",
 "Australasian College for Emergency Medicine, “Policy on the Australasian Triage Scale (P06),” version 5, Nov. 2023. [Online]. Available: https://policy.acem.org.au/index.php/policies-menu/p06-policy-on-the-australasian-triage-scale",
 "N. Gilboy et al., Emergency Severity Index (ESI): A Triage Tool for Emergency Department Care, Implementation Handbook, version 4, AHRQ Publication No. 12-0014, Agency for Healthcare Research and Quality, 2012.",
 "World Health Organization, Paediatric Emergency Triage, Assessment and Treatment: Care of Critically-Ill Children (Updated Guideline), Geneva, Switzerland, 2016, ISBN 9789241510219; and Emergency Triage Assessment and Treatment (ETAT): Manual for Participants, WHO, 2005.",
 "J. M. Zachariasse et al., “Validity of the Manchester Triage System in emergency care: A prospective observational study,” PLoS ONE, vol. 12, no. 2, Art. no. e0170811, 2017, doi: 10.1371/journal.pone.0170811.",
 "J. M. Zachariasse et al., “Performance of triage systems in emergency care: A systematic review and meta-analysis,” BMJ Open, vol. 9, no. 5, Art. no. e026471, 2019, doi: 10.1136/bmjopen-2018-026471.",
 "M. J. Bullard et al., “Revisions to the Canadian Emergency Department Triage and Acuity Scale (CTAS) guidelines 2016,” Can. J. Emerg. Med., vol. 19, no. S2, pp. S18–S27, 2017, doi: 10.1017/cem.2017.365.",
 "National Health Systems Resource Centre and Ministry of Health and Family Welfare, Government of India, Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level, undated.",
]


def set_font(run, size, bold=False, italic=False, small_caps=False):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic
    run.font.small_caps = small_caps


def para(doc, text="", size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, space_after=6, first_indent=None, small_caps=False, left=None, hanging=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after, pf.space_before, pf.line_spacing = Pt(space_after), Pt(0), 1.0
    if first_indent is not None:
        pf.first_line_indent = Inches(first_indent)
    if left is not None:
        pf.left_indent = Inches(left)
    if hanging is not None:
        pf.first_line_indent = Inches(-hanging)
    if text:
        set_font(p.add_run(text), size, bold, italic, small_caps)
    return p


def columns(section, n, space=0.25):
    sectPr = section._sectPr
    for c in sectPr.findall(qn("w:cols")):
        sectPr.remove(c)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space * 1440)))
    sectPr.append(cols)


def add_table(doc, spec):
    cap, head, rows = spec
    para(doc, cap, size=8, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3, small_caps=False)
    t = doc.add_table(rows=1 + len(rows), cols=len(head))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for j, h in enumerate(head):
        cell = t.rows[0].cells[j]
        cell.text = ""
        set_font(cell.paragraphs[0].add_run(h), 8, bold=True)
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            c = t.rows[i].cells[j]
            c.text = ""
            set_font(c.paragraphs[0].add_run(v), 8)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
    para(doc, "", size=4, space_after=4)


def main(out):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10)
    s0 = doc.sections[0]
    s0.page_width, s0.page_height = Inches(8.5), Inches(11)
    s0.left_margin = s0.right_margin = Inches(0.625)
    s0.top_margin, s0.bottom_margin = Inches(0.75), Inches(1.0)
    para(doc, TITLE, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, space_after=10)
    for i, line in enumerate(AUTHOR):
        para(doc, line, size=11 if i == 0 else 10, align=WD_ALIGN_PARAGRAPH.CENTER, italic=i > 0, space_after=0 if i < len(AUTHOR) - 1 else 12)
    s1 = doc.add_section(WD_SECTION.CONTINUOUS)
    columns(s1, 2)
    p = para(doc, "", space_after=6, first_indent=0.2)
    set_font(p.add_run("Abstract—"), 9, bold=True, italic=True)
    set_font(p.add_run(ABSTRACT), 9, bold=True)
    p = para(doc, "", space_after=8, first_indent=0.2)
    set_font(p.add_run("Index Terms—"), 9, bold=True, italic=True)
    set_font(p.add_run(KEYWORDS), 9, bold=True)
    for head, paras in SECTIONS:
        para(doc, head.upper() if False else head, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4, small_caps=True).paragraph_format.space_before = Pt(6)
        for t in paras:
            if t.startswith("TABLE:"):
                add_table(doc, TABLE1 if t.endswith("1") else TABLE2)
            else:
                para(doc, t, first_indent=0.2)
    para(doc, "References", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4, small_caps=True).paragraph_format.space_before = Pt(6)
    for i, r in enumerate(REFS, 1):
        p = para(doc, "", size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=2, left=0.3, hanging=0.3)
        set_font(p.add_run(f"[{i}]\t{r}"), 8)
    doc.core_properties.title = TITLE
    doc.core_properties.author = "Rohan Bhutani"
    doc.save(out)


if __name__ == "__main__":
    main(sys.argv[1])
