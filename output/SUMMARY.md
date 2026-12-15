# The full run: summary (10 Dec 2026)

Every PDF of `input/pdfs/` screened at full text, then every included paper extracted, with the code and settings of
this folder (screening criteria `screening_prompt_version` 1.2; extraction field list v4.4). Reviewer A: Claude Opus
5.5; reviewer B: GPT-6-astra (both through Amazon Bedrock). Both checkpoints were
filled first by AI checkers standing in for the people. The second human reviewer has since checked and confirmed the
171 screening decisions marked `human` and the 2,945 extraction decisions.

## Screening (`screening/stage3_fulltext_screening/`)
| | |
|---|---|
| PDFs screened | 354 (twice: the second run with the design record's borderline rules in the criteria) |
| The two AI screeners | agreed on 327 papers, disagreed on 19; 8 incomplete (reviewer A's answer blocked by the provider's content filter) |
| The person's check | 171 papers (every conflict, incomplete or unsure answer, and a random sample of agreements) |
| The second reviewer | her six differing decisions applied as final: included R00363, R02044, R04516, R04958; excluded R00409, R01226 |
| **Final** | **206 included, 148 excluded** (E6 42, E4a 37, E7 30, E4b 19, E5 17, E8 3): `screening_final.csv` |

## Extraction (`extraction/`)
| | |
|---|---|
| Step 0 | 2,913 pages to read (reference-only pages left out) |
| Step 1 | 5,826 page readings, both AIs; 9 without an answer, all reviewer A's (given to step 2 as their text layer) |
| Step 2 | 1,101 extraction calls; reviewer A's answer for R03424 blocked by the content filter (the paper is merged with B's extraction only) |
| Checkpoint 2 | 2,945 rows decided, 0 pending; random check of 760 agreed results (14 wrong, corrected) and 638 fields (3 wrong) |
| Independent evaluation | every included paper read again from its PDF and compared with the final data (20 groups). Almost no wrong value; its corrections were mostly comparisons the papers draw that no AI listed, missing results in a few papers, and record fields: `3_merge/decisions/corrections_evaluation.csv` |
| Partly-eligible notes | the 69 papers whose screening note names analyses that are not eligible, checked against the kept results: 304 results left out in three papers of host cells marked by bacteria (`corrections_partly_eligible.csv`) |
| **Final data** | **206 studies, 570 evaluations, 2,490 models, 847 metrics, 11,795 results, 9,252 comparisons**; `main.py check`: 0 failures. `extraction/4_final/extraction_final.xlsx` (its About sheet explains every column) and one CSV per table |

Twelve included papers have no result left: R01661 and R01881 (datasets whose classes are mostly not bacteria),
R03846, R03920, R05350 and R06701 (readers with AI help), R05995 (values cited from R06346), R03780 (the model reads
contour coordinates, not the image), R04516 (no eligible analysis), R03897, R04958, R05778 (decision log, open item
13).

## The analysis (`eda/`)
`eda/eda_extracted_data_run.ipynb` is `../eda_extracted_data.ipynb` run on the final data (0 errors); its tables are
in `eda/tables/`, its figures in `eda/figures/`.

## The front end (`review_pipeline_run.ipynb`)
`../review_pipeline.ipynb` run end to end on the full run with no AI call (every answer reused; 9 page readings and
one extraction call that never got an answer are shown as "would send" and not sent). It ran every code step again:
the screening's merge and final sheet, steps 0 to 3, and finalize. Step 3 kept the decided folder as
`extraction/3_merge/previous_1/` and carried all 2,945 decisions, the random checks and the corrections over by
content. The final tables came out the same as before in every column but the decision notes, except one added
comparison whose side was given by a record id that a correction creates (R01594); it was added again under the
record's name (`3_merge/decisions/corrections_evaluation_r01594.csv`), and finalize then gave the same tables.

## Open points for the people
- The coding questions the run raised: decision log, open items 12–18 (R00409 against the host-cell rule; papers with
  no result; bacteria-vs-host-cell classifiers; per-class values from a confusion matrix; one value printed two ways;
  coding points found inconsistent; factor levels a factorial record does not list).
- `extraction/4_final/finalize_report.md` lists what a person may want to look at, among them 98 screening flags the
  extraction contradicts (the screening reads the text layer only; the analysis uses the extraction's own fields) and
  170 comparisons with no pair of values (a side whose value the AIs may have missed).
- 355 design comparisons are coded "not one-factor" while their differences list one item: the second change is in
  their `decision_notes` (the list could not hold it when they were decided).
