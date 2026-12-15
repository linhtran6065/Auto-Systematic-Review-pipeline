"""Stage 2 (STUB, not built yet): title/abstract screening of the stage-1 records, then full-text retrieval.

Planned flow: the same pattern as stage 3 (fulltext_screening.py), so
the code can be shared rather than written twice.
  1. Read the records file (literature_search.read_records: Record_ID, Title, DOI, Journal, Abstract, Year,
     Authors, Source).
  2. Both AI reviewers ([reviewers.A] and [reviewers.B] in config.toml, the same two as in stages 3 and 4) screen
     every record independently and at the same time, with the SAME prompt (input/prompts/ file named by
     [tiab_screening] tiab_prompt_file) and the SAME criteria as full-text screening (tiab_criteria_file).
     Every AI call goes through llm_client.call_model(reviewer, system, user, stage="tiab_screening",
     paper_id=<Record_ID>, ...). The prompt is filled from the record's title and abstract only.
  3. Lenient rule ("when in doubt, include"), in code, not left to the prompt:
       - a criterion that the title and abstract cannot settle is answered "unclear" (at full text, "not
         determinable" counts as "no");
       - decision rule (lenient_decision below): any "no" -> exclude, with the first "no" code; otherwise
         include ("unclear" counts as include, so a record without an abstract goes on to full text);
       - a record a reviewer could not screen (invalid answer, API error) is never excluded by code: it goes
         to the human check, and if still undecided it goes on to full text.
  4. Same validation, format retry, cache and resume rules as stage 3 (section 6.2): every outcome saved in
     <tiab_dir>/raw/<A|B>/<Record_ID>.json and reused when provider, model and prompt are unchanged.
  5. Sheets, as in stage 3 (sections 6.3 and 6.4, with record_id and title instead of paper_id and file_name):
       <tiab_dir>/reviewer_A.csv/.xlsx, reviewer_B.csv/.xlsx   identical columns for A and B
       <tiab_dir>/tiab_for_human_review.xlsx                   the one file a person edits: conflicts, failed rows
           and a random sample of agreed includes and agreed excludes get human_check = yes; the person types
           include or exclude in human_decision (optionally human_exclusion_code, human_notes).
  6. Finalize: final decision per record (the person's, else the agreed one; rows still pending stop the run):
       <tiab_dir>/tiab_final.csv/.xlsx      record_id, title, final_decision, decided_by, final_exclusion_code, ...
       <tiab_dir>/tiab_summary.csv          counts for the flow diagram (screened, excluded by code, included)
       <tiab_dir>/included_records.csv      FORMAT FINAL: the records-file format of stage 1 (same columns, same
                                            order, written with literature_search.write_records), only the
                                            records whose final decision is include.
  7. retrieve_pdfs(): the full text of every included record into one folder, as <Record_ID>.pdf. That folder is
     stage 3's input (main.py screening screen --pdf-dir <folder>), and included_records.csv can be stage 3's records
     file (config [paths] records_csv), so that each PDF is checked against its title and DOI.

What works now (tested): lenient_decision() and missing_pdfs(). run_tiab_screening() and retrieve_pdfs() raise
NotImplementedError with the list of what is missing (TIAB_TODO, RETRIEVAL_TODO).
"""
from pathlib import Path

from literature_search import read_records, todo_message

STAGE = "tiab_screening"                       # the stage name llm_client.call_model() accepts for this stage
INCLUDED_RECORDS_FILE = "included_records.csv"
PDF_RETRIEVAL_FILE = "pdf_retrieval.csv"       # written next to included_records.csv by retrieve_pdfs()
ANSWERS = ("yes", "no", "unclear")

TIAB_TODO = (
    "prompt: input/prompts/tiab_screening_prompt.md ([tiab_screening] tiab_prompt_file), filled by code with the review "
    "and criteria placeholders of stage 3 plus {{record_id}}, {{title}}, {{abstract}}; it asks for 'no' only when the "
    "title/abstract clearly shows the criterion is not met",
    "output schema for a title/abstract answer (like screening_output.schema.json: per criterion code, answer, reason, "
    "quote from the title or abstract; decision include|exclude; exclusion_reason; confidence; notes; no page numbers), "
    "named in config [tiab_screening]",
    "config [tiab_screening]: prompt version, schema file, human-check sample sizes and seed (read with a clear "
    "error if missing)",
    "reviewer run: the per-record loop of stage 3 (validation incl. lenient_decision, format retry, cache in "
    "raw/<A|B>/<Record_ID>.json, both reviewers in parallel) with stage 'tiab_screening'; best by moving the shared "
    "part of fulltext_screening.py into one module used by both stages",
    "deterministic mock answers for --mock (like fulltext_screening.mock_answer)",
    "reviewer sheets, merged sheet tiab_for_human_review.xlsx (human entries kept on re-run), finalize -> "
    "tiab_final.csv/.xlsx, tiab_summary.csv, included_records.csv (literature_search.write_records)",
    "the command line main.py tiab (built as a stub) and tests with the mock provider",
)

RETRIEVAL_TODO = (
    "look up a legal open-access copy of the published version of each included record by DOI (e.g. Unpaywall, "
    "OpenAlex, PubMed Central Open Access, the publisher's open-access page); no paywall bypass, no shadow library",
    "download it, check it (starts with %PDF, opens in PyMuPDF, the title is on pages 1-3, the DOI is printed) and "
    "save it as <pdf_dir>/<Record_ID>.pdf; never overwrite a PDF already in the folder",
    "log every record in pdf_retrieval.csv (record_id, status, pdf_path, source_url, note) next to included_records.csv",
    "list the records with no open copy, for a person to fetch through the library and put in the folder by hand "
    "(missing_pdfs() already lists what is still missing)",
    "tests with a fake downloader (never live downloads in tests)",
)


def lenient_decision(answers):
    """The title/abstract decision rule. answers = [(criterion code, "yes" | "no" | "unclear"), ...] in the order
    of the criteria. Returns (decision, exclusion_code): ("exclude", first code answered "no") if any answer is
    "no", else ("include", "") -- "unclear" never excludes at this stage."""
    answers = list(answers)
    bad = [(c, a) for c, a in answers if a not in ANSWERS]
    if bad:
        raise ValueError(f"Answers must be one of {ANSWERS}; got {bad}")
    if not answers:
        raise ValueError("No criterion answers given")
    first_no = next((c for c, a in answers if a == "no"), None)
    return ("exclude", first_no) if first_no is not None else ("include", "")


def missing_pdfs(included_records_csv, pdf_dir):
    """Record IDs in included_records.csv that have no PDF yet in pdf_dir (as <Record_ID>.pdf, the extension in any
    letter case, as stage 3 reads them). Sorted. Lets a person see what is still to fetch before stage 3."""
    ids = read_records(included_records_csv).iloc[:, 0].str.strip()
    folder = Path(pdf_dir)
    have = {f.stem for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"} if folder.is_dir() else set()
    return sorted(set(ids) - have)


def run_tiab_screening(records_csv, out_root=None, *, mock=False):
    """Screen the titles and abstracts of every record in records_csv with both AI reviewers, merge the two
    reviews, and (once the human check is complete) write included_records.csv. Resumable: saved answers are
    reused; values a person typed in the merged sheet are kept.

    records_csv  the records file of stage 1 (literature_search format)
    out_root     None = the output folders of config.toml; otherwise every output folder under out_root
                 (review_settings.run_paths(out_root).tiab_dir)
    mock         True = provider "mock" for both reviewers (no AI, no key; sheets marked "MOCK RUN")

    Returns {"paths", "records" (DataFrame), "reviewer_sheets": {"A": Path, "B": Path}, "merged_sheet": Path,
    "n_need_human": int, "pending": [record IDs still to decide], "included_records": Path, or None while
    the human check is pending, "calls"}.

    NOT BUILT YET: raises NotImplementedError with the TODO list (TIAB_TODO)."""
    raise NotImplementedError(todo_message("Stage 2 (title/abstract screening)", TIAB_TODO))


def retrieve_pdfs(included_records_csv, pdf_dir):
    """Fetch the full text of every record in included_records_csv into pdf_dir as <Record_ID>.pdf (that folder is
    then stage 3's input). PDFs already in the folder are kept as they are.

    Returns one dict per record: {"record_id", "status": "already_there" | "retrieved" | "not_found" | "failed",
    "pdf_path" ("" if none), "source_url", "note"}; the same rows go to pdf_retrieval.csv next to
    included_records_csv.

    NOT BUILT YET: raises NotImplementedError with the TODO list (RETRIEVAL_TODO)."""
    raise NotImplementedError(todo_message("Full-text retrieval (end of stage 2)", RETRIEVAL_TODO))
