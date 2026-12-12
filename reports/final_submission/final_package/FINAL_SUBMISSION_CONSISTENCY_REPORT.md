# Final submission consistency report (12 December 2026)

Each line says what was checked and how. "Run" means the check was executed in this session.

## Certificate
- Source: page 4 of `MediTriageAI_Final_Internship_Report.pdf` (printed page "3"). Extracted with pypdf, not redrawn.
- Result (run): 1 page, same A4 size, pixel-identical to report page 4 and to original page 4 at 150 and 300 dpi. Embedded image identical to the original. Date, certificate number and signature unchanged. The certificate also remains inside the full report.

## Report, deck, paper and viva script (run: text search of all four)
| Check | Result |
|---|---|
| TF-IDF 0.489 dev / 0.537 eval; XLM-R 0.525 / 0.625 | Same in all four |
| U1–U5-only eval macro-F1 (0.521 / 0.572) kept apart from seven-class | Present in all four |
| Under-triage shown (TF-IDF 27.9/35.7%, XLM-R 21.5/30.0%) | Present; paper writes them as 0.215–0.357 |
| 13 specialist classes, seven urgency labels | Consistent |
| App XLM-R checkpoint untrained; trained checkpoint not integrated | Stated in report, deck, paper, script |
| Two tracks not one trained multilingual app | Stated |
| Response layer = communication feature outside experiments; live LLM unverified; Hindi/Hinglish not native-reviewed | Stated in README, DEMO_README, architecture docs, deck notes, viva material |
| Risky phrases (89.9/88.0, "clinically validated", "sealed test") | Every hit is a negation or a disclosure that the old figures cannot be reproduced |
| Deck | 16 slides, speaker notes on all 16 |

`verify_consistency.py` (run): CONSISTENT (deck, viva files, question counts).

## Diagrams
- Ten `.drawio` files, each with a PNG. `diagrams/validate_drawio.py` (run): ALL VALID.
- Disclosure: draw.io Desktop is not installed, so the PNGs were rendered by `diagrams/make_diagrams.py` from the same specification, not exported by draw.io.
- The original proposal diagram is labelled historical. No diagram shows the trained XLM-R checkpoint as loaded by an app.

- Addendum (12 December, later): the combined `MediTriageAI_Complete_Architecture_Diagrams.pdf` (12 pages: cover, contents, 10 diagrams) is drawn from the .drawio XML by `diagrams/render_drawio_pdf.py`. One edge label in the overall diagram was removed (it did not fit its gap) and the .drawio and PNG were regenerated. All pages were viewed for clipping; the validator still prints ALL VALID.

## Links (run: `check_links.py`)
Relative links in the root README, DEMO_README, prototype/dashboard/frontend READMEs, package index, diagram inventory, handover and this report were checked. Result is recorded in `FINAL_HANDOVER.md`.

## Not changed (run)
- Original report SHA-256 prefix 6f4a2654871f6841 unchanged. Report PDF is 17 pages.
- No tracked file under `results/` or `reports/final_submission/experiments/` was modified. The only item in `results/` shown by git is the untracked `results/triagesafe/baselines_dev_quick.json`, present before this task.

## Writing quality
The root README, three folder READMEs and the package index were rewritten in short plain sentences. Other documents were not reworded, to keep verified wording and evidence unchanged. No AI-detector or humanizer tool was used and no detection score is claimed.

## Known remaining items
- The legacy part of `tests/` (about 40 older test files from earlier phases) was not run in full: the full run did not finish in ten minutes and was stopped. The 57 tests that cover this submission passed.
- Older root documents (`PROJECT_STATUS.md`, `DEPLOYMENT.md`, `API_REFERENCE.md`, etc.) describe the superseded trainer framework. The root README says so.
