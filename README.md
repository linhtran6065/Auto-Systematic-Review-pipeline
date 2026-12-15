# Auto Systematic Review pipeline

Code for an AI-assisted systematic review: **full-text screening** and **data extraction** of a folder of PDFs. Each
is done independently by **two AI reviewers** (A and B, two different models), and a **person** decides where the two
differ, where one failed, and on a random sample of what they agree on.

- AI is used **only** for screening and extraction. Everything else is plain code, and every decision rule lives in
  code, not in a prompt:
  - reading PDFs, merging the two reviews, agreement, sampling, final lists, copying PDFs, logs;
  - for the extraction: comparing the two readings, merging the two extractions, the checking workbook, the final tables.
- Everything you provide is in `input/`: the papers (`input/pdfs/`), the prompts (`input/prompts/`) and the settings
  (`input/settings/`: criteria, field list, which models, paper sets). To run another review, edit only those files
  (section 7). The code is in `helpers/`; everything the code makes goes to `output/`.
- API keys live only in a local `.env` file in this folder, which is never committed and never printed or logged.

| Stage | What it does | Command | Status |
|---|---|---|---|
| 1 | Literature search → records file | `main.py search` | **Stub**: prints the plan and what is missing, exit code 3 |
| 2 | Title/abstract screening → included records → full-text retrieval | `main.py tiab` | **Stub**: prints the plan and what is missing, exit code 3 |
| 3 | Full-text screening (PDF → text and quality report, two AI reviewers, the person's check, the included PDFs) | `main.py screening screen \| finalize \| validate` | **Built, run** on all 354 PDFs (the full run, 9–10 Dec 2026) |
| 4 | Extraction from the included papers: both AIs read every page image, each extracts from its own reading, code merges the two, a person decides where they differ | `main.py step0 … finalize`, `main.py check` | **Built, run** on the 206 included papers (the full run, 10 Dec 2026) |

Until stages 1 and 2 exist, the input is a folder of PDFs.

**The full run and paper sets.** Without `--set`, every stage runs on every PDF in `input/pdfs/` (screening →
`output/screening/`, extraction of the included papers → `output/extraction/`, EDA → `output/eda/`). With
`--set <set>`, every stage runs on the papers listed for that set in `input/settings/paper_sets.toml`, with every
output under `output/<set>/` in the same layout; e.g. the test set: `--set test` → `output/test/`.

**Where the results are:** the full run in `output/screening/`, `output/extraction/` and `output/eda/`, with its
`output/SUMMARY.md` (what was run, checked and found; section 10).

**What is in this repository, and what is not**
- **Here:** the code, prompts, criteria, settings and tests; the AI reviewers' screening answers (`raw/`) and extraction
  answers (`2_extraction/`); the merged data and every decision (`3_merge/`); the final tables; the analysis.
- **Not here, because of the papers' copyright:** the PDFs, the text taken from them (`01_text/`, `0_conversion/`), the
  AIs' page transcriptions (`1_page_reading/`) and the saved requests, which contain that text (`requests/`).
- **So, without an AI call:** `eda_extracted_data.ipynb` runs as it is. `review_pipeline.ipynb` can be read, and
  `output/review_pipeline_run.ipynb` shows it executed; running its extraction again needs the PDFs and paid AI calls.

---

## 1. Setup (once)

You need Python **3.14** (the pinned versions in `requirements.txt` were tested with 3.14.9). For the delivered
configuration (provider `bedrock`), you also need an AWS account whose Bedrock access includes both model IDs in
`input/settings/config.toml` (region `us-west-2`). The commands are for Linux/macOS; on Windows use WSL.

```bash
cd Auto-Systematic-Review-pipeline
python3 -m venv .venv                        # python3 must be Python 3.14
.venv/bin/pip install -r requirements.txt
cp .env.example .env                         # then fill in .env (see below)
.venv/bin/python -m pytest tests -q -p no:cacheprovider    # checks the installation; no AI is called
```

Run every command from inside this folder.

**Keys (`.env`).** `.env` has two variables, one per reviewer: `REVIEWER_A_API_KEY` and `REVIEWER_B_API_KEY` (the names
are set in `input/settings/config.toml`, `api_key_env` of `[reviewers.A]` and `[reviewers.B]`). What goes in each depends on
that reviewer's `provider`:

| provider (config.toml) | What to put in the variable |
|---|---|
| `bedrock` (delivered setting for both) | a Bedrock API key, **or leave it empty** to use the machine's AWS credentials (an EC2 instance role, `~/.aws/credentials`, `AWS_PROFILE`, ...) |
| `anthropic` | an Anthropic API key |
| `openai` | an OpenAI API key |
| `mock` / `--mock` (screening) | nothing: no AI, no key |

Never put a key in `config.toml`, a prompt, the notebook, this README or any other file. Each run prints the provider
and model of each reviewer and whether its key variable is set, never the key.

**The front end: `review_pipeline.ipynb`.** It shows the whole pipeline: read it top to bottom to see every step, run
it to do the review.
- **No logic of its own:** each cell calls the same functions as `main.py`, and prints each setting, prompt and API
  request right before it is used.
- **Each step:** first a table (**Input**, **Run**, **Output**, **Log**, **You**), then a **reading guide**: what every
  output file and column means.
- **Its defaults cost nothing.** Its first code cell sets `RUN_SET = ""` (the full run: every PDF, outputs in
  `output/`; a set's name, e.g. `"test"`, runs only that set's papers into `output/<set>/`) and `RUN_AI = False`.
  With every answer saved, running it makes no AI call.
- **The AI steps are guarded:** with `RUN_AI = False` (screening's reviewers, extraction steps 1 and 2) they show only
  their plan, and stop if anything would be sent.
- **Kernel:** `.venv/bin/python -m ipykernel install --user --name sr-pipeline --display-name "Python (sr-pipeline)"`,
  then pick that kernel (or pick `.venv` directly in VS Code).

---

## 2. Inputs

| Input | Where | Notes |
|---|---|---|
| The PDFs | `input/pdfs/` (`[paths] pdf_dir`; screening's command line can name another folder with `--pdf-dir`) | One PDF per paper, named `<PaperID>.pdf`; the file name without `.pdf` is the paper ID in every sheet. Only read, never changed. A better version of a paper (e.g. the published version of a preprint) simply replaces its file here. |
| Records file (optional) | `[paths] records_csv` | Bibliographic records (`Record_ID, Title, DOI, Journal`), used only to confirm that each PDF is the right paper and version; skipped if the file does not exist. |
| The included PDFs (extraction) | `output/screening/stage3_fulltext_screening/pdfs_included/` (a paper set's: `output/<set>/screening/...`) | Made by screening's finalize: exact copies of the included papers. The extraction reads these. |
| Paper sets | `input/settings/paper_sets.toml` | Lists of paper ids, to run the whole pipeline on a few papers (`--set <set>`, outputs in `output/<set>/`): `test`, the 20 papers the extraction was built and checked on. |

PDFs are never in git: put your own copies into `input/pdfs/`. `eda_extracted_data.ipynb` needs no PDFs: it reads the final
tables.

---

## 3. Running it

### Stage 3: full-text screening

```bash
.venv/bin/python main.py screening screen --mock     # try it: fake answers for every paper, no key, no cost (output/mock_run/)
.venv/bin/python main.py screening screen   [--pdf-dir DIR] [--out DIR] [--mock] [--force] [--only ID ...]
.venv/bin/python main.py screening finalize [--out DIR] [--mock] [--allow-pending]
.venv/bin/python main.py screening validate [--out DIR] [--reference FILE]
```

**screen:**
1. Converts the PDFs to text and writes the quality report.
2. Both reviewers screen every paper at the same time, independently, with the same prompt. The plan (how many papers
   go to each AI, how many saved answers are reused) is printed before any call.
3. Writes one sheet per reviewer and the merged sheet for the person.

It stops with **exit code 2** when rows need a person (checkpoint 1, section 5).

**finalize** writes the final decisions, the counts for the flow diagram, the near misses and the agreement, and copies
the included PDFs (the extraction's input).

**validate** compares the AI screening with a person's blind screening (PASS / FAIL against `[screening_validation]`).

**Defaults and options:**
- **Paper set:** `--set <set>` screens only the set's PDFs, into `output/<set>/screening/` (e.g. `main.py screening screen --set test`).
- **Output root:** the default is `output/` (everything under `output/screening/`); a mock run without `--out` goes to `output/mock_run/`.
- **Saved answers are reused** where the model and the prompt are unchanged, and what the person typed is kept.
- **Asking again:** `--force` asks the models again; `--only ID ...` limits the run to those papers.

**Exit codes:** `0` finished; `2` stopped for a person; `1` error (the message says what is wrong); `3` stage not built.

### Stage 4: extraction

Every step is one command. Each takes paper ids (default: every paper screening included), and `--set <set>` for a
paper set: the papers its screening included (`output/<set>/screening/`), the outputs in `output/<set>/extraction/`.
Without `--set`, it is the full run on every included paper (`output/extraction/`).

```bash
.venv/bin/python main.py step0                # (code) page texts, and the pages the AIs read (the reference list cut)
.venv/bin/python main.py step1 --plan         # what step 1 would send, and what it would reuse (nothing is sent)
.venv/bin/python main.py step1                # (AI) A and B each read every page image   [--workers N] [--dpi N]
.venv/bin/python main.py compare              # (code) where the two readings of a page differ
.venv/bin/python main.py step2 --plan         # what step 2 would send (nothing is sent)
.venv/bin/python main.py step2                # (AI) A and B each extract the data from their own reading
.venv/bin/python main.py reassemble           # (code) step 2 rebuilt from the saved answers, no AI (after a code change)
.venv/bin/python main.py step3                # (code) merge A and B; ids; the checking workbook for the person
#   ... the person decides (checkpoint 2, section 5) ...
.venv/bin/python main.py finalize             # (code) the decisions applied; the final workbook
.venv/bin/python main.py check                # (code) the checks every final workbook must pass (exit code 1 if one fails)
```

- **Saved answers.** Steps 1 and 2 reuse a saved answer when it was asked with the same prompt and the same model. A
  rerun after a code change therefore pays nothing.
- **After a prompt or field-list change:** run `reassemble`, not `step2`, unless you mean to pay for new answers.
  `step2` would ask again; `--plan` shows how many calls.
- **A page without a usable answer** (e.g. the provider's content filter blocks it, also on the retry): step 2 gives
  that AI the page's text layer instead, marked as such.
- **The prompts are fixed.** Steps 1 and 2 send the same prompt to both AIs, from `input/prompts/page_reading.md`,
  `input/prompts/context.md` and `input/prompts/results.md`, filled with the field list `input/settings/extraction_fields.toml`.

### Cost

`.venv/bin/python main.py cost [--md FILE]` prices every call log under `output/` with `input/settings/prices.toml`, per run
folder, stage and model.

---

## 4. Where the outputs go

**Screening** (inside the output root, `output/` by default):

| Path | What |
|---|---|
| `screening/01_text/<ID>.json`, `.md` | The text of each paper (machine / human version); `<ID>.error.json` if the PDF could not be read |
| `screening/01_qa/qa_report.csv`, `.xlsx` | Quality report, one row per PDF (OK / CHECK / ERROR, with flags) |
| `screening/stage3_fulltext_screening/reviewer_A.csv`/`.xlsx`, `reviewer_B…` | Each reviewer's decisions, one row per paper |
| `…/screening_for_human_review.xlsx` | **Checkpoint 1**: the merged sheet a person fills in (`.previous.xlsx`: the version before the last merge) |
| `…/screening_final.csv`/`.xlsx` | The plan's screening log (§9.6): both reviewers' outcomes and codes, final outcome, who decided, first failing code, reason, page, flags, near miss, notes |
| `…/screening_summary.csv`, `screening_near_misses.csv`, `screening_agreement.csv`, `screening_keyword_check.csv`, `screening_papers.csv` | Counts for the flow diagram; near-miss exclusions; agreement (percent, Cohen's kappa) and the random check; a keyword cross-check (a hint only); which file was screened |
| `…/screening_validation.csv`/`.md` | `validate`: the AI against a person's blind screening |
| `…/pdfs_included/` + `manifest.csv` | Copies of exactly the included PDFs (sha256 checked): the extraction's input |
| `…/raw/<A\|B>/<ID>.json`, `…/requests/<A\|B>/<ID>.<purpose>.json` | Each reviewer's saved answer, and the exact request of every call (kept locally, not in git) |
| `screening/logs/api_calls.jsonl`, `run_events.jsonl` | One line per AI API attempt (never the prompt text, never a key); every other event |

**Extraction** (`output/extraction/`, or `output/<set>/extraction/`), one folder per step:

| Path | What |
|---|---|
| `0_conversion/<ID>.json`, `<ID>.md`, `summary.csv`, `summary.md` | Each page's text (for the code's checks), the reference list (where it starts, what is cut, what follows it and is kept), the pages the AIs read |
| `1_page_reading/<dpi>dpi/<ID>/<A\|B>_p<n>.json`, `<A\|B>_paper.json` | One page as one AI read it (text, tables cell by cell, every number printed inside a figure, equations, what could not be read), with the prompt's fingerprint and tokens; the paper as that AI read it (kept locally, not in git) |
| `1_page_reading/<dpi>dpi/comparison.json`, `.md` | Where the two readings of a page differ (a cell's value, a row's label, a row or header only one has, a figure value only one lists) and which one the text layer supports |
| `2_extraction/<ID>/<A\|B>_context.json`, `<A\|B>_results/`, `<A\|B>_extracted.json` | Each AI's two calls, and the extracted paper with the code's checks (kept locally, not in git) |
| `1_page_reading/api_calls.jsonl`, `2_extraction/api_calls.jsonl` | One line per AI API attempt |
| `3_merge/<ID>/merged.json`, `merged_ids.json` | The merged paper: A's and B's version of every record and result, whether they agree, the code's flags; with ids |
| `3_merge/checking.xlsx`, `checking_groups.json` | **Checkpoint 2**: the workbook for the person, and the ids each row applies to |
| `3_merge/decisions/*.csv` | The person's decisions, random checks and corrections (section 5) |
| `4_final/extraction_final.xlsx`, `extraction_<table>.csv` | **The final data**: the six linked tables (Study, Evaluations, Models, Metrics, Results, Comparisons; §10.1) with full ids (`R04141-M3`), the joined columns and the derived ones (tier, dataset key and sharing, value_percent, higher_is_better, summary_row; comparisons one row per shared metric and class with both values, change, counts_for), and the merge's columns (agreement, source, page, cell, printed, also_printed_in, one_factor, made_by_code, factors, decision_notes, unclear). The About tab explains every derived column |
| `4_final/finalize_report.md` | Counts, and lists for a person (values under two metric records, a recall equal to the accuracy, class names joined, comparisons with no pair of values) |
| `4_final/validation/` | Optional: the sample people check against the PDFs (section 5) |
| `eda/` | The EDA notebook run on this workbook (section 11) |

---

## 5. The two human checkpoints

Open the sheet in Excel or LibreOffice. Each has an **About** sheet that explains every column. Type only in the
columns named below, keep the file name and the `.xlsx` format, save, **close the file**, then run the next command.

### Checkpoint 1: `screening/stage3_fulltext_screening/screening_for_human_review.xlsx` (one row per paper)

**Which rows to check:** those with `human_check = yes`; `check_reason` says why.
- The reviewers disagree, also when only one of them is unsure (red).
- A reviewer failed, or no text could be extracted (grey).
- Both were unsure.
- Both excluded, but for different criteria: type the first failing code in `human_exclusion_code`.
- The row is in the random check of agreed decisions (yellow): 30 agreed includes and 30 agreed excludes, a seeded draw.

**What to type:**
- `human_decision`: `include` or `exclude`.
- `human_exclusion_code`: for an exclusion, the first criterion the paper fails (optional).
- `human_notes`: free text.

**The rule:**
- The final decision is `human_decision` if it is filled.
- Otherwise it is `suggested_decision` for a row with `human_check = no` (both reviewers agreed).
- Otherwise the row is pending, and finalize stops.

A decision typed for an earlier version of a PDF is not reused: the sheet records each PDF's sha256.

### Checkpoint 2: `3_merge/checking.xlsx` (one row per group of the same disagreement)

- **To decide:** one row per group of the same disagreement (the same paper, the same field, the same values of A and
  B). For example: "metric of 'AP', Tables 3-6: A precision, B average precision, 148 results". Other rows: a result only
  one AI has, a code flag, a record or study field the two fill differently.
  - Look at the PDF (page and cell in `example`), then write `decision`, a `note` if useful, and your name in `decided_by`.
  - The decision is applied to every id of the row.

  | `decision` | Meaning |
  |---|---|
  | `A` / `B` | Take A's / B's version (for an item only one AI has: whether it is kept; for a split: whose split is right) |
  | `other` | The value in `final_value`; or field assignments `field=value; field=value` (e.g. `one_factor=no; same_model=no`, `model_id=M23`); `merge into <id>` for a record; `model_id=NEW: <name>` (or `evaluation_id=`, `metric_id=`) on results for a record no AI made, created once per name |
  | `keep` / `drop` | Keep or leave out the row's result, record or comparison |
  | `ok` | A code check that needs no change |
  | `split` | Different decisions for different ids, in `final_value`: `A: M19 M22; B: rest`; inside a part, assignments are separated by commas (`other factor_type=data, sub_category=synthetic data: C12 C13`) |

- **Random check:** results both AIs agree on, drawn at random (both can be wrong the same way, and this measures it).
  Write `yes` or `no` in `correct`; for a `no`, the correct value. **Random check (fields):** the same, for record and
  study fields.
- **The same as CSV files.** Decisions can also be written to `3_merge/decisions/`; a CSV decision overrides the
  workbook's.
  - `decisions_<name>.csv`: `group, decision, final_value, note, decided_by`.
  - `random_<name>.csv`: `paper_id, id, correct, correct_value, note`.
  - A value with a comma must be in quotes (write the files with a CSV writer): a row with more cells than the header
    stops finalize, with its line number.
- **Corrections** of errors no row asks about (e.g. a field both AIs left empty although the paper gives it) go in
  `3_merge/decisions/corrections*.csv`. A fix for one paper is always **data** there, never a change of the code.
  - Columns: `paper_id, table, id, field, value, unclear, note`.
  - `table`: study, evaluations, models, metrics, results or comparisons. `id`: the merged id; empty for the study.
  - Field `keep` with value `no` leaves an item out. Field `note` only adds a note.
  - Ids `NEW1`, `NEW2`, … add a result or a comparison both AIs missed.
  - A link or a comparison side on a record no AI made: `NEW: <name>`, the same name in every row (the record's id
    depends on the order the records are made, so it is named, not numbered).
- **Only performance values are results:** a result a decision or correction gives another kind (`value_kind`, e.g.
  `non_bacterial_class`) is left out, as the merge leaves out those the AIs gave another kind.
- **Step 3 again, with decisions already made** (e.g. after a code change): nothing is lost. Step 3 first keeps the
  decided folder as `3_merge/previous_<n>/` (every earlier copy is kept too), then carries every decision, random-check answer and correction over by
  content (`helpers/extraction/carry.py`; ids and row numbers may change, the content is matched). They are written to
  `decisions/*carried.csv` and shown in the new workbook; a row whose content changed is left to decide again.
  - Which entry wins: what was carried over < what is typed in `checking.xlsx` < `decisions/decisions_<name>.csv`.
  - By hand (e.g. from another folder): `.venv/bin/python helpers/extraction/carry.py <new 3_merge> <old 3_merge>`.
- **Checking the final data against the PDFs** (optional, on a sample):
  1. Make the sample: `PAPER_SET=<set> .venv/bin/python helpers/extraction/make_validation.py`. It writes `4_final/validation/`:
     results drawn at random, tables and figures for completeness, every record and study field, comparisons, and
     every headline result.
  2. People fill it in.
  3. Get the numbers: `PAPER_SET=<set> .venv/bin/python helpers/extraction/summarize_validation.py`.

---

## 6. Keys, safety and reproducibility

- **Keys** are read only from the environment, filled from `.env`. They are never printed, logged or written; logs
  record at most the *name* of the key variable.
- **Only the AI steps call AI.** Every AI call goes through `helpers/llm_client.py`, which accepts only the stages
  `tiab_screening`, `fulltext_screening` and `extraction`.
- **Both AIs get exactly the same prompt;** neither sees the other's answer.
- **Inputs are never changed.** Outputs go only under `output/`.
- **One bad paper never stops a run.** API errors are retried (with a random factor on the backoff); invalid answers
  get one correction call; what still fails is flagged for the person. A problem of the whole run stops it at once:
  Ctrl+C, or a settings file edited during the run.
- **The plan comes before the cost.** Screening prints its plan before any call. For the extraction, `main.py step1
  --plan` and `step2 --plan` show the same, per AI. Nothing is paid twice: an answer is reused while the model and the
  prompt are unchanged.
- **One set of settings per run.** `input/settings/config.toml` is read once. If it is edited during a run, the next step
  stops and asks you to start again; comment-only edits are fine.
- **Traceability.** `review_settings.code_fingerprint()` is a short hash of `helpers/*.py`. It is recorded with the
  screening answers and in the About sheets ("made by pipeline code …"), never used to decide a reuse. Every extraction
  answer records its model and the fingerprint of its prompt.
- **Saved requests (screening).** Every call first saves its exact request (`requests/<A|B>/<ID>.<purpose>.json`).
  `fulltext_screening.replay_request(file, OUT)` sends it again unchanged; it is logged as `replay` and the sheets do
  not change. The models do not accept a fixed temperature: the pipeline's results are reproducible because the
  answers it used are saved and reused.
- **Kept out of git** (`.gitignore`): `.env`, `.venv/`, caches, mock runs, logs, **every PDF**, and the files that hold the
  papers' text (see the start of this README).

---

## 7. Adapting the pipeline to another review

| File | What it holds |
|---|---|
| `input/settings/screening_criteria.toml` | Review title, question and context; the inclusion criteria (code, question, when yes, when no, rules), in the order they are applied |
| `input/settings/extraction_fields.toml` | The six linked tables and their fields (name, label, type including references between tables, allowed values, unit, description, `applies_when`, `compare`) and the general rules (v4.4) |
| `input/prompts/screening_prompt.md`, `input/prompts/tiab_screening_prompt.md` | Screening's prompt templates. Every prompt file has the same layout: a comment for people, then the `[[SYSTEM]]` and `[[USER]]` parts with `{{placeholders}}` the code fills |
| `input/prompts/page_reading.md`, `input/prompts/context.md`, `input/prompts/results.md` | The extraction's prompts (steps 1 and 2); topic-neutral: the review's content comes from the field list |
| `input/settings/config.toml` | Paths; the two reviewers (provider, model, region, `api_key_env`, `max_tokens`, `extra_request_fields`, `cache_system_prompt`); AI-call limits and retries; human-check sample sizes and seed; screening's prompt version; the converters' settings (`[conversion]`, `[page_text]`); the extraction's settings (`[extraction]`: field list, page-image resolution, parallel calls) |
| `input/settings/screening_output.schema.json` | The shape every screening answer must have |
| `input/settings/search_strategy.toml` | Stage 1 (stub): databases, query blocks, limits |
| `input/settings/prices.toml` | Prices per model, for the cost report |

- **A changed prompt, field list or model** changes the prompt's fingerprint, so the papers are asked again on the next
  run. Bump `screening_prompt_version` when screening's prompt changes.
- **Other models:** change `provider` / `model` (and `region`) of a reviewer, and put its key in `.env`.
- **No code change is needed.** After editing a settings file, run the tests (and a mock screening).

---

## 8. Folder layout

```
main.py                 the logic of each extraction step, and the command line of every stage
review_pipeline.ipynb   the front end
eda_extracted_data.ipynb  the EDA notebook: the review's tables and figures from the final workbook
input/                  everything you provide
  pdfs/                 the papers, <PaperID>.pdf (not in git)
  prompts/              the prompts, one .md file per AI step: screening_prompt, tiab_screening_prompt,
                        page_reading, context, results
  settings/             config.toml (all settings), screening_criteria.toml, screening_output.schema.json,
                        search_strategy.toml, extraction_fields.toml (the field list), paper_sets.toml, prices.toml
helpers/                the code: the shared modules
  settings_loader.py, review_settings.py, llm_client.py, ai_output.py, sheets.py, run_log.py   settings, the API client, answers, sheets, logs
  cost_report.py                                               the cost of every run
helpers/screening/      stages 1-3
  pdf_to_text.py, pdf_quality_check.py, fulltext_screening.py, screening_cli.py                stage 3
  literature_search.py, tiab_screening.py, search_cli.py, tiab_cli.py                          stages 1-2 (stubs)
helpers/extraction/     stage 4
  paths.py                                                     which papers, and the output folder
  page_text.py                                                 step 0: page texts, the reference cut
  compare_readings.py, check_step1.py                          step 1: the two readings compared; what they keep
  paper_reading.py, extraction.py, fields.py                   step 2: its input, answer formats and checks, the field list
  merge.py, ids.py, checking_sheet.py, carry.py                step 3: merge, ids, the checking workbook, carrying decisions
  finalize.py, final_tables.py, test_final.py                  finalize: decisions applied, final tables, checks
  make_validation.py, summarize_validation.py                  the check of the final data against the PDFs
output/                 everything the code makes: screening/, extraction/, eda/ (the full run); <set>/ (a paper
                        set's run, the same folders: e.g. output/test/)
tests/                  the automatic tests
```

---

## 9. Tests

```bash
.venv/bin/python -m pytest tests -q -p no:cacheprovider      # the automatic tests: synthetic data, no real AI call
.venv/bin/python main.py check                               # the checks of the final workbook (add --set <set> for a set's)
```

- **pytest:** the tests use temporary folders and the mock provider (or fakes). They never call a real API and never
  write to the real `output/` or `input/`: the session fails if either changes.
- **The checks of a final workbook** (`helpers/extraction/test_final.py`):
  - ids are unique and every reference is found;
  - no result appears twice, and no value is repeated under two metric records;
  - values and counts are numbers;
  - every record is used;
  - the comparison flags are consistent;
  - two values under one key only with a note.

---

## 10. The runs and their results

**The full run (9–10 Dec 2026)**: every PDF screened (`output/screening/`), then every included paper extracted
(`output/extraction/`); `output/SUMMARY.md` has the numbers and the open points. 8,396 AI calls.
- **Screening (354 PDFs):** run twice, the second time with the design record's borderline rules in the AI screeners'
  criteria (`screening_prompt_version` 1.2). Checkpoint 1 was filled first by AI checkers standing in for the person, then
  the second human reviewer's six differing decisions were applied as final (added R00363, R02044, R04516, R04958;
  removed R00409, R01226). Final: **206 included, 148 excluded** (`screening_final.csv`). The
  second human reviewer has since checked and confirmed the 171 papers marked `human`.
- **Extraction (206 papers, field list v4.4):** 2,913 pages, 5,826 page readings, 1,101 extraction calls; 2,945 rows
  decided at checkpoint 2 by AI checkers standing in for the person, and a random check of 760 agreed values (14
  wrong, corrected).
- **An independent evaluation** read every included paper again from its PDF and compared the final data with it
  (20 groups): almost no wrong value; its corrections (mostly comparisons the papers draw that no AI listed, and
  record fields) are in `3_merge/decisions/corrections_evaluation.csv`, and the general causes it found were fixed in
  code and tested; the partly-eligible notes were checked against the kept results. Final data:
  study 206, evaluations 570, models 2,490, metrics 847, results 11,795, comparisons 9,252; 0 check failures.
- **The EDA and the front-end notebook** ran end to end on it: 0 errors; the notebook made no AI call, ran every code
  step again and gave the same final tables (`output/review_pipeline_run.ipynb`).
- **Who filled the checkpoints.** Checkpoint 1 (screening): AI checkers first, then a person confirmed every row marked
  `human`; the notes in the files are the AI checkers' own. Checkpoint 2 (extraction): AI checkers first
  (`decided_by`: `AI checker group N`), then the second human reviewer checked and confirmed the 2,945 decisions.

**Earlier tests of the extraction** (their outputs are not in this repository):
- **The test set (9–10 Dec 2026):** 20 papers, the whole pipeline with fresh AI calls: 19 included, 3,441 results.
- **A hold-out of 10 other papers (9 Dec 2026):** of 143 results drawn at random, 0 were wrong, and 99.2% of the
  printed results were extracted. The check was done by AI checkers reading the PDFs.

---

## 11. The EDA notebook

`eda_extracted_data.ipynb` turns the final workbook (only that) into the review's tables and figures. It follows the synthesis plan
(§12 of the design record), uses no AI and no random steps.

It reads `output/extraction/4_final/extraction_final.xlsx` by default and writes to `output/eda/` (`tables/`,
`figures/`). A paper set's run (`PAPER_SET=<set>`) reads `output/<set>/extraction/4_final/extraction_final.xlsx` and
writes to `output/<set>/eda/`; the executed notebook is saved there too:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute eda_extracted_data.ipynb \
  --output-dir output/eda --output eda_extracted_data_run.ipynb --ExecutePreprocessor.timeout=-1
```

It is written to be read on its own, by someone who does not know the project: what each table and column means, how
the tables link, then each analysis step with its reason. Its row-count check reads the CSV files next to the
workbook.

---

## 12. Licence

Code: MIT (`LICENSE`). Data (`output/`): CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Short quotations from the reviewed papers stay under their own copyright.
