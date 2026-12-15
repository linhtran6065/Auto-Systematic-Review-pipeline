"""Stage 3: full-text screening by two AI reviewers, then a check by a person.

What happens (run_screening() does steps 1-4, finalize_screening() does step 6):
1. Text     every PDF in the PDF folder is converted to page-tagged text (pdf_to_text.py) and checked
            (pdf_quality_check.py). A paper with no usable text (an unreadable file, or a scan / picture
            without a text layer) is marked "no_text" and is never sent to an AI model.
2. Review   two AI reviewers, A and B, screen every paper at the same time and independently. Both get
            exactly the same prompt (input/prompts/screening_prompt.md, filled with the review, the criteria
            and the paper's text) and neither ever sees the other's answers. Each answer must be one JSON
            object shaped as in input/settings/screening_output.schema.json. The code, not the AI, then checks
            it: the paper ID, one answer per criterion in the criteria file's order, and the decision rule
            (any "no" -> exclude, with the first "no" as the reason; otherwise any "unclear" -> unsure;
            otherwise include). An answer that breaks a rule is sent back (format_retries times) with the
            list of problems; if it is still wrong, the row is flagged "invalid_output". An API failure is
            flagged "api_error". One bad paper never stops the run.
            Every outcome is saved (raw/<A|B>/<paper ID>.json), so a run that stops can simply be started
            again: answers already received are reused, failed ones are tried again.
3. Sheets   one sheet per reviewer (reviewer_A / reviewer_B, with the same columns for both).
4. Merge    one sheet for the check by a person (screening_for_human_review.xlsx): whether the reviewers
            agree, which rows a person must check (every conflict, failure and "unsure", plus a random
            sample of agreed papers) and why. Its "About" page explains how to fill it.
5. Person   fills human_decision (include / exclude) in that sheet (and, if needed, human_exclusion_code,
            human_notes, human_flags).
6. Final    finalize_screening() checks the person's entries and writes the screening log of the review plan
            (§9.6: screening_final), the counts for the flow diagram (screening_summary.csv), the near-miss
            exclusions (screening_near_misses.csv) and the agreement between the reviewers
            (screening_agreement.csv), and copies the PDFs of the included papers into their own folder (the
            input of stage 4). The input PDF folders are never changed.
7. Check    validation_report() compares the AI screening with a person's blind screening of some papers
            (screening_validation.csv / .md, PASS / FAIL against [screening_validation] in config.toml).

All settings come from input/settings/config.toml ([ai_calls], [fulltext_screening], [screening_validation],
[reviewers.A/B]) and the
files it names in input/settings/ (criteria, output schema) and input/prompts/ (prompt). Nothing about the review topic is written
in this file.
"""
import hashlib
import math
import json
import os
import random
import re
import shutil
import threading
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import ai_output
import llm_client
import pdf_quality_check as qa
import pdf_to_text as p2t
import review_settings as rs
import run_log
import sheets
from settings_loader import CONFIG_FILE, PIPELINE_DIR

STAGE = "fulltext_screening"
REVIEWERS = ("A", "B")
STATUSES = ("ok", "invalid_output", "api_error", "no_text", "too_long")
DECISIONS = ("include", "exclude", "unsure")
ANSWERS = ("yes", "no", "unclear")
MOCK_NOTE = "MOCK RUN: not real AI output"
MOCK_OUT_DIR = "mock_run"                     # with mock=True and no out_root: <output_dir>/mock_run
PREVIOUS_ANSWER_MAX_CHARS = 4000              # how much of a rejected answer is shown back to the model
CODE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
CLI = ".venv/bin/python main.py screening"

# file names inside paths.screening_dir
PAPERS_FILE = "screening_papers.csv"          # the papers of the run: text status, quality check, the PDF screened
MERGED_FILE = "screening_for_human_review.xlsx"
MERGED_BACKUP = "screening_for_human_review.previous.xlsx"   # the sheet as it was before the last re-merge
MERGED_PDFS_FILE = "screening_for_human_review.pdfs.json"      # the sha256 of each PDF when the sheet was written
EARLIER_PDF_MARK = "[typed for the earlier PDF: "
MERGED_TAB = "human_review"
FINAL_STEM = "screening_final"
SUMMARY_FILE = "screening_summary.csv"
MANIFEST_FILE = "manifest.csv"
NEAR_MISS_FILE = "screening_near_misses.csv"
AGREEMENT_FILE = "screening_agreement.csv"
VALIDATION_STEM = "screening_validation"

# the screening-log flags (review plan §9.6); the allowed list itself is read from the output schema
SCREENING_FLAGS = ("partly_eligible", "results_not_usable", "validation_possibly_used_for_tuning", "not_determinable")
FLAG_NOT_DETERMINABLE, FLAG_PARTLY_ELIGIBLE = "not_determinable", "partly_eligible"
NOT_DETERMINABLE_REASON = "not determinable from the report"   # how such a "no" answer's reason starts (§7.1)
NO_FLAGS = "none"            # typed in human_flags: no flag applies (the reviewers' flags are not used)

PAPER_COLUMNS = ["paper_id", "file_name", "text_status", "text_problem", "qa_status", "qa_flags", "n_pages",
                 "approx_tokens", "source_path", "source_sha256"]
_REVIEWER_HEAD = ["paper_id", "file_name", "reviewer", "provider", "model", "status", "decision", "exclusion_code",
                  "exclusion_reason", "screening_flags", "partly_eligible_note", "exclusion_page", "supporting_quote",
                  "quote_page", "quote_found", "confidence", "notes"]
_REVIEWER_TAIL = ["criteria_evidence", "quotes_not_found", "flags", "attempts", "input_tokens", "output_tokens",
                  "prompt_sha256", "prompt_version", "criteria_version", "screened_at"]
HUMAN_COLUMNS = ("human_decision", "human_exclusion_code", "human_notes", "human_flags")
MERGED_COLUMNS = ["paper_id", "file_name", "agreement", "human_check", "check_reason", "suggested_decision",
                  *HUMAN_COLUMNS, "A_decision", "B_decision", "A_exclusion_code", "B_exclusion_code",
                  "A_exclusion_reason", "B_exclusion_reason", "A_exclusion_page", "B_exclusion_page",
                  "A_screening_flags", "B_screening_flags", "criteria_disagreements", "A_confidence", "B_confidence",
                  "A_supporting_quote", "B_supporting_quote", "A_quote_found", "B_quote_found", "A_notes", "B_notes",
                  "A_status", "B_status", "A_flags", "B_flags", "text_status", "text_problem", "qa_status", "qa_flags"]
# the screening log of the review plan (§9.6), in this order
FINAL_COLUMNS = ["paper_id", "file_name", "criteria_version", "screener_A_outcome", "screener_A_code",
                 "screener_B_outcome", "screener_B_code", "final_outcome", "decided_by", "first_failing_code", "reason",
                 "page_section", "flags", "partly_eligible_note", "near_miss", "notes", "agreement", "human_check",
                 "check_reason"]
NEAR_MISS_COLUMNS = ["paper_id", "first_failing_code", "reason", "page_section", "flags", "near_miss_because"]
PROMPT_PLACEHOLDERS = ("review_title", "review_question", "review_context", "criteria_version", "how_to_apply",
                       "criteria", "criteria_codes", "output_schema", "paper_id", "paper_text")
_CRITERION_KEYS = ("code", "name", "question", "yes_when", "no_when", "rules")
DECIDED_BY_HUMAN, DECIDED_BY_REVIEWERS = "human", "both reviewers agreed"


class HumanCheckNeeded(ValueError):
    """The human check is not finished: some rows still need a person's decision (pending), or some entries in
    the sheet cannot be used (invalid). The message names the rows; .pending and .invalid list them."""

    def __init__(self, message, pending=(), invalid=()):
        super().__init__(message)
        self.pending = list(pending)
        self.invalid = list(invalid)


class _Stopped(Exception):
    """Raised inside a reviewer thread when the run is being stopped (the other reviewer failed, or Ctrl+C)."""


# --- small helpers ------------------------------------------------------------------------------------------------
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rel(path):
    """A path relative to the pipeline folder when that is shorter to read (absolute otherwise)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PIPELINE_DIR))
    except ValueError:
        return str(path)


def _from_rel(text):
    """The inverse of _rel(): a stored path (relative to the pipeline folder, or absolute) as an absolute Path."""
    p = Path(text)
    return p if p.is_absolute() else (PIPELINE_DIR / p).resolve()


def _log(paths, event, **fields):
    run_log.log_event(paths.event_log, STAGE, event, **fields)


def _say(message):
    print(message, flush=True)


def _write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _text(value):
    """A sheet cell as a trimmed text ("" for empty / missing)."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def default_out_root(mock=False):
    """The output root used when none is given: the configured output_dir, or <output_dir>/mock_run for a mock
    run (so fake answers are never mixed with real ones)."""
    return rs.run_paths().out_root / MOCK_OUT_DIR if mock else rs.run_paths().out_root


# --- settings files -------------------------------------------------------------------------------------------------
def settings_files():
    """The settings files stage 3 uses, as named in config.toml [fulltext_screening]:
    {"criteria": Path, "prompt": Path, "schema": Path}. A missing file gives a clear error.
    (Tests replace this function to use their own small files.)"""
    fs = rs.section("fulltext_screening")
    return {"criteria": rs.settings_path(fs["screening_criteria_file"]),
            "prompt": rs.settings_path(fs["screening_prompt_file"]),
            "schema": rs.settings_path(fs["screening_schema_file"])}


def describe_settings_files():
    """Lines that are safe to print: each settings file stage 3 uses, with its sha256 fingerprint."""
    files = {"config": CONFIG_FILE, **settings_files()}
    return [f"{_rel(p)}  (sha256 {rs.file_sha256(p)[:16]})" for p in files.values()]


def load_criteria(path=None):
    """The review and its criteria from input/settings/screening_criteria.toml (format: the file's own header), checked.

    Returns {"file", "sha256", "title", "question", "context", "version", "how_to_apply",
             "criteria": [{"code", "name", "question", "yes_when", "no_when", "rules"}, ...], "codes": [...]}.
    Every problem in the file is listed in one clear error."""
    path = Path(path) if path else settings_files()["criteria"]
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path.name} is not valid TOML: {e}") from None
    problems = []

    def text(table, key, where, required=True, allow_empty=False):
        value = table.get(key) if isinstance(table, dict) else None
        if value is None:
            if required:
                problems.append(f"{where} {key} is missing")
            return ""
        if not isinstance(value, str):
            problems.append(f"{where} {key} should be a text in quotes")
            return ""
        if not value.strip() and not allow_empty:
            problems.append(f"{where} {key} is empty")
        return value.strip()

    review, crit = raw.get("review"), raw.get("criteria")
    if not isinstance(review, dict):
        problems.append("[review] is missing")
    if not isinstance(crit, dict):
        problems.append("[criteria] is missing")
    out = {"file": path.name, "sha256": rs.file_sha256(path)[:16],
           "title": text(review, "title", "[review]"), "question": text(review, "question", "[review]"),
           "context": text(review, "context", "[review]", required=False, allow_empty=True),
           "version": text(crit, "version", "[criteria]"),
           "how_to_apply": text(crit, "how_to_apply", "[criteria]", allow_empty=True), "criteria": []}
    blocks = raw.get("criterion")
    if not isinstance(blocks, list) or not blocks:
        problems.append("there is no [[criterion]] block (one per criterion is needed)")
        blocks = []
    reserved = set(_REVIEWER_HEAD) | set(_REVIEWER_TAIL)
    seen = set()
    for i, block in enumerate(blocks, start=1):
        if not isinstance(block, dict):
            problems.append(f"[[criterion]] number {i} is not a table")
            continue
        where = f"[[criterion]] number {i}" + (f" ({block['code']})" if isinstance(block.get("code"), str) else "")
        unknown = sorted(set(block) - set(_CRITERION_KEYS))
        if unknown:
            problems.append(f"{where} has unknown key(s) {unknown}; the keys are {list(_CRITERION_KEYS)}")
        c = {k: text(block, k, where) for k in ("code", "name", "question", "yes_when", "no_when")}
        c["rules"] = text(block, "rules", where, required=False, allow_empty=True)
        code = c["code"]
        if code and not CODE_PATTERN.match(code):
            problems.append(f"{where} code {code!r} may only use letters, digits, '_', '.' and '-'")
        if code in seen:
            problems.append(f"{where} code {code!r} is used twice; each criterion needs its own code")
        if code in reserved:
            problems.append(f"{where} code {code!r} is also the name of a sheet column; choose another code")
        seen.add(code)
        out["criteria"].append(c)
    if problems:
        raise ValueError(f"Problems in {path.parent.name}/{path.name}:\n  - " + "\n  - ".join(problems))
    out["codes"] = [c["code"] for c in out["criteria"]]
    return out


def render_criteria(criteria):
    """The criteria as plain text for the prompt ({{criteria}}): one block per criterion, in order."""
    blocks = []
    for c in criteria["criteria"]:
        lines = [f"{c['code']} – {c['name']}", f"Question: {c['question']}", f'Answer "yes" when: {c["yes_when"]}',
                 f'Answer "no" when: {c["no_when"]}']
        if c.get("rules"):
            lines.append(f"Coding rules: {c['rules']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def load_prompt_template(path=None):
    """(system_template, user_template) from input/prompts/screening_prompt.md (format: the file's own header), checked: only
    known {{placeholders}}, and {{paper_text}} must be used (otherwise the paper would never be sent)."""
    path = Path(path) if path else settings_files()["prompt"]
    system_t, user_t = rs.split_prompt(path.read_text(encoding="utf-8"))
    used = rs.placeholders(system_t) | rs.placeholders(user_t)
    unknown = sorted(used - set(PROMPT_PLACEHOLDERS))
    if unknown:
        raise ValueError(f"{path.parent.name}/{path.name} uses unknown placeholder(s) {unknown}. "
                         f"Available: {', '.join('{{' + p + '}}' for p in PROMPT_PLACEHOLDERS)}")
    if "paper_text" not in used:
        raise ValueError(f"{path.parent.name}/{path.name} does not use {{{{paper_text}}}}, so the paper would never be sent")
    return system_t, user_t


def load_schema(path=None):
    """The JSON schema every screening answer must follow (input/settings/screening_output.schema.json)."""
    path = Path(path) if path else settings_files()["schema"]
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path.parent.name}/{path.name} is not valid JSON: {e}") from None


def load_screening_settings():
    """Everything a screening run needs, loaded once (so both reviewers use exactly the same files):
    criteria, prompt template, schema, and the [ai_calls] / [fulltext_screening] settings."""
    files = settings_files()
    return SimpleNamespace(criteria=load_criteria(files["criteria"]), template=load_prompt_template(files["prompt"]),
                           schema=load_schema(files["schema"]), files=files, ai=rs.section("ai_calls"),
                           fs=rs.section("fulltext_screening"), stop=threading.Event(), lock=threading.Lock(),
                           log_index=None)


def build_prompt(criteria, paper_id, paper_text, *, template=None, schema=None):
    """(system, user): the prompt for one paper, identical for reviewers A and B.
    template / schema: as returned by load_prompt_template() / load_schema() (loaded if not given)."""
    system_t, user_t = template or load_prompt_template()
    schema = schema if schema is not None else load_schema()
    values = {"review_title": criteria["title"], "review_question": criteria["question"],
              "review_context": criteria["context"], "criteria_version": criteria["version"],
              "how_to_apply": criteria["how_to_apply"], "criteria": render_criteria(criteria),
              "criteria_codes": ", ".join(criteria["codes"]),
              "output_schema": json.dumps(schema, indent=2, ensure_ascii=False),
              "paper_id": paper_id, "paper_text": paper_text}
    return rs.fill_prompt(system_t, values), rs.fill_prompt(user_t, values)


# --- step 1: text -----------------------------------------------------------------------------------------------------
def _pdf_ids(pdf_dir):
    """{paper ID: file name} for the PDF files directly in pdf_dir (the extension in any letter case)."""
    return {f.stem: f.name for f in sorted(Path(pdf_dir).iterdir()) if f.is_file() and f.suffix.lower() == ".pdf"}


def prepare_texts(pdf_dir, paths, *, mock=None):
    """Convert every PDF of pdf_dir (with a paper set active: the set's) to text and run the quality check. Returns one row per paper (sorted):
    paper_id, file_name, text_status ("ok" | "no_text"), text_problem, qa_status, qa_flags, n_pages,
    approx_tokens, and the PDF screened (source_path, source_sha256).

    pdf_dir None = the configured pdf_dir.
    "no_text": the PDF could not be read, or (almost) no text in the whole paper (fewer than image_only_chars
    characters per page on average: a scan or a picture). Such papers are never sent to the AI. Conversions are
    reused when nothing changed. Also writes <screening_dir>/screening_papers.csv.
    mock True/False (the notebook gives it): first refuse, before anything is written, a folder that holds the other
    kind of run (mock or real)."""
    if mock is not None:
        _check_same_kind(paths, _reviewers(mock, None))
    pdf_dir = Path(pdf_dir) if pdf_dir else p2t.C.PDF_DIR
    if not pdf_dir or not Path(pdf_dir).is_dir():
        raise FileNotFoundError(f"PDF folder not found: {pdf_dir}")
    files = _pdf_ids(pdf_dir)
    wanted = rs.set_papers()   # a paper set (main.py --set): only its papers
    if wanted is not None:
        missing = [p for p in wanted if p not in files]
        if missing:
            raise FileNotFoundError(f"paper set {rs.PAPER_SET}: no PDF for {', '.join(missing)} in {pdf_dir}")
        files = {k: v for k, v in files.items() if k in set(wanted)}
    ids = sorted(files)
    send_refs = rs.section("fulltext_screening")["screening_send_references"]
    qa_problem = ""
    summary = p2t.convert_folder(ids, pdf_dir=pdf_dir, out_dir=paths.text_dir)
    try:
        qa_df = qa.run_quality_check(ids, text_dir=paths.text_dir, qa_dir=paths.qa_dir, pdf_dir=pdf_dir)
        qa_rows = {r["record_id"]: r for r in qa_df.to_dict("records")}
    except rs.SettingsChanged:
        raise
    except Exception as e:   # the quality report is information for the person; it must not stop screening
        qa_rows, qa_problem = {}, f"quality check not run: {type(e).__name__}: {e}"
        _log(paths, "qa_failed", problem=qa_problem)
        _say(f"WARNING: {qa_problem}")
    sources = {rid: p2t.source_pdf(rid, pdf_dir) for rid in ids}
    rows = []
    for s in summary:
        rid = s["record_id"]
        path = sources[rid]
        q = qa_rows.get(rid, {})
        row = {"paper_id": rid, "file_name": Path(path).name, "text_status": "ok", "text_problem": "",
               "qa_status": _text(q.get("status")) or "not checked",
               "qa_flags": "; ".join(f for f in (_text(q.get("check_flags")), _text(q.get("info_flags"))) if f)
                           or qa_problem,
               "n_pages": 0, "approx_tokens": 0, "source_path": _rel(path), "source_sha256": ""}
        if s["status"] == "error":
            row.update(text_status="no_text", text_problem=f"the PDF could not be read: {s['reason']}")
        else:
            paper = p2t.load_paper(rid, paths.text_dir)
            n_pages = paper["n_pages"]
            n_chars = sum(p["n_chars"] for p in paper["pages"])
            row.update(n_pages=n_pages, source_sha256=paper["source_sha256"],
                       approx_tokens=len(p2t.paper_text(paper, include_references=send_refs)) // 4)
            if n_chars < qa.C.IMAGE_ONLY_CHARS * max(1, n_pages):
                row.update(text_status="no_text",
                           text_problem=f"(almost) no text in the PDF: {n_chars} characters on {n_pages} page(s); "
                                        f"it is probably scanned or a picture (no OCR is done)")
        if row["text_status"] == "no_text":
            _log(paths, "text_failed", paper_id=rid, file=row["source_path"], problem=row["text_problem"])
        rows.append(row)
    papers = pd.DataFrame(rows, columns=PAPER_COLUMNS).sort_values("paper_id", ignore_index=True)
    written = sheets.write_sheet(papers, paths.screening_dir / Path(PAPERS_FILE).stem, formats=("csv",))
    _log(paths, "papers_listed", path=written[0], n_papers=len(papers),
         n_no_text=int((papers["text_status"] == "no_text").sum()), pdf_dir=_rel(pdf_dir))
    return papers


def _read_papers(paths):
    path = paths.screening_dir / PAPERS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{_rel(path)} is missing: run the screening first (screen).")
    return sheets.read_sheet(path)


# --- step 2: one reviewer ---------------------------------------------------------------------------------------------
def decision_rule(answers):
    """(decision, exclusion_code) from the criteria answers [(code, answer), ...] in criteria order:
    any "no" -> ("exclude", first "no" code); else any "unclear" -> ("unsure", ""); else ("include", "")."""
    for code, answer in answers:
        if answer == "no":
            return "exclude", code
    if any(answer == "unclear" for _, answer in answers):
        return "unsure", ""
    return "include", ""


def check_answer(text, stop_reason, paper_id, codes, schema):
    """(answer, problems): the parsed answer if it can be used (problems == []), else (None, [readable problems]).
    Checks: complete (not cut at max_tokens), one JSON object, the schema, the paper ID, one entry per criterion
    code in order, and the decision rule."""
    problems = []
    if stop_reason == "max_tokens":
        problems.append("the answer was cut off: it reached the length limit (max_tokens) before it was complete")
    try:
        obj = ai_output.extract_json(text)
    except ValueError as e:
        return None, problems + [str(e)]
    repair_answer(obj, codes)
    problems += answer_problems(obj, paper_id, codes, schema)
    return (None, problems) if problems else (obj, [])


REPAIRED_MARK = "[repaired by the code: "


def repair_answer(obj, codes):
    """Undo, in place, a slip that code can undo without doubt, so that no correction call is needed: extra entries
    after the full list of criteria (all codes present once, in order) that only repeat a code already answered,
    e.g. a trailing {"code": "E8", "reason": "duplicate guard", "quote": ""}. The decision never rests on them
    (the first entry of each code is the answer). The repair is named at the end of notes. Returns the repairs."""
    crit = obj.get("criteria") if isinstance(obj, dict) else None
    codes = list(codes)
    if not isinstance(crit, list) or len(crit) <= len(codes):
        return []
    head = [c.get("code") if isinstance(c, dict) else None for c in crit[:len(codes)]]
    extra = crit[len(codes):]
    if head != codes or not all(isinstance(c, dict) and c.get("code") in codes for c in extra):
        return []
    obj["criteria"] = crit[:len(codes)]
    done = [f"criteria: {len(extra)} extra entr{'y' if len(extra) == 1 else 'ies'} repeating "
            f"{', '.join(str(c.get('code')) for c in extra)} removed"]
    note = f"{REPAIRED_MARK}{'; '.join(done)}]"
    obj["notes"] = f"{obj['notes']} {note}".strip() if isinstance(obj.get("notes"), str) else note
    return done


def answer_problems(obj, paper_id, codes, schema):
    """The problems of a parsed answer ([] = it can be used): the schema, the paper ID, one entry per criterion code in
    order, the decision rule, and the flags: "not_determinable" if and only if a criterion is answered "no" with a
    reason starting "not determinable from the report"; "partly_eligible" if and only if partly_eligible_note is
    filled. Also used to check a saved answer again before it is reused."""
    problems = []
    errors = ai_output.schema_errors(obj, schema)
    if errors:
        return errors
    if obj["paper_id"] != paper_id:
        problems.append(f"paper_id is {obj['paper_id']!r}, but this paper's ID is {paper_id!r}")
    got = [c["code"] for c in obj["criteria"]]
    if got != list(codes):
        problems.append(f"criteria must have one entry per criterion, in this order: {', '.join(codes)}; "
                        f"the answer has: {', '.join(got) or 'none'}")
    else:
        decision, reason = decision_rule([(c["code"], c["answer"]) for c in obj["criteria"]])
        if obj["decision"] != decision:
            problems.append(f"decision is {obj['decision']!r}, but the decision rule gives {decision!r} (any 'no' -> "
                            f"exclude; otherwise any 'unclear' -> unsure; otherwise include)")
        if obj["exclusion_reason"] != reason:
            problems.append(f"exclusion_reason is {obj['exclusion_reason']!r}, but it must be {reason!r}" +
                            (" (the code of the first criterion answered 'no')" if reason else
                             " (an empty text, because no criterion is answered 'no')"))
    if "flags" in obj:
        flags = obj["flags"]
        not_determinable = [c["code"] for c in obj["criteria"] if c["answer"] == "no"
                            and c["reason"].strip().lower().startswith(NOT_DETERMINABLE_REASON)]
        if FLAG_NOT_DETERMINABLE in flags and not not_determinable:
            problems.append(f"flags contains '{FLAG_NOT_DETERMINABLE}', but no criterion is answered 'no' with a reason "
                            f"that starts with '{NOT_DETERMINABLE_REASON}'")
        if not_determinable and FLAG_NOT_DETERMINABLE not in flags:
            problems.append(f"criterion {', '.join(not_determinable)} is answered 'no' because it is "
                            f"'{NOT_DETERMINABLE_REASON}', so flags must contain '{FLAG_NOT_DETERMINABLE}'")
    if "partly_eligible_note" in obj and "flags" in obj:
        note = obj["partly_eligible_note"].strip()
        if FLAG_PARTLY_ELIGIBLE in obj["flags"] and not note:
            problems.append(f"flags contains '{FLAG_PARTLY_ELIGIBLE}', so partly_eligible_note must say which evaluated "
                            f"analyses do not meet the criteria")
        if note and FLAG_PARTLY_ELIGIBLE not in obj["flags"]:
            problems.append(f"partly_eligible_note is filled, but flags does not contain '{FLAG_PARTLY_ELIGIBLE}' "
                            f"(add the flag, or leave the note empty)")
    return problems


def correction_block(problems, previous_answer):
    """The text added after the user message for a format retry."""
    prev = previous_answer if len(previous_answer) <= PREVIOUS_ANSWER_MAX_CHARS else \
        previous_answer[:PREVIOUS_ANSWER_MAX_CHARS] + " [... cut]"
    listed = "\n".join(f"- {p}" for p in problems)
    return (f"\n\nYour previous answer could not be used:\n{listed}\n\nYour previous answer was:\n{prev}\n\n"
            "Reply again with only the corrected JSON object.")


def _cache_path(paths, name, paper_id):
    return paths.screening_dir / "raw" / name / f"{paper_id}.json"


def _read_saved(path, paths=None):
    """A saved outcome, or None (missing or unreadable: then the paper is simply screened again)."""
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) else None
    except (OSError, ValueError) as e:
        if paths is not None:
            _log(paths, "saved_outcome_unreadable", path=path, problem=str(e))
        return None


def _call_dict(res):
    return asdict(res) if is_dataclass(res) else dict(vars(res))


def _new_outcome(name, reviewer, paper_id, setup):
    return {"paper_id": paper_id, "reviewer": name, "provider": reviewer["provider"], "model": reviewer["model"],
            "prompt_sha256": "", "criteria_sha256": setup.criteria["sha256"],
            "prompt_version": setup.fs["screening_prompt_version"], "criteria_version": setup.criteria["version"],
            "status": "", "answer": None, "raw_texts": [], "problems": [], "calls": [], "screened_at": "",
            "code_fingerprint": rs.code_fingerprint()}


def _paper_text(paper, setup):
    return p2t.paper_text(paper, include_references=setup.fs["screening_send_references"])


def _load_text(paper_id, paths, setup):
    """(paper, text): the converted paper of this run and the text sent to the reviewers (the one code path used by
    the run, prompt_for_paper() and the cache check)."""
    paper = p2t.load_paper(paper_id, paths.text_dir)
    return paper, _paper_text(paper, setup)


def _prompt_from_text(paper_id, text, setup):
    """(system, user, prompt_sha256) for one paper: exactly what both reviewers receive."""
    system, user = build_prompt(setup.criteria, paper_id, text, template=setup.template, schema=setup.schema)
    return system, user, rs.prompt_sha256(system, user)


def _request_path(paths, name, paper_id, label):
    """Where the exact request of one API call is saved: <screening_dir>/requests/<A|B>/<paper_id>.<label>.json
    (label "initial", "format_retry_1", "format_retry_2", ...)."""
    return paths.screening_dir / "requests" / name / f"{paper_id}.{label}.json"


def _split_request_name(path):
    """(paper_id, label) from a request file name "<paper_id>.<label>.json" (a paper ID may itself contain dots)."""
    stem = Path(path).name[:-len(".json")] if Path(path).name.endswith(".json") else Path(path).stem
    pid, _, label = stem.rpartition(".")
    return pid, label


# --- what happens to one paper: decided once, by the same code for the run and for the plan --------------------------
ACTION_SEND, ACTION_REUSE, ACTION_REBUILD = "send", "reuse", "rebuild request only"
ACTION_KEEP_FAILED = "keep failed"   # retry_failed=False: a saved failure is kept, not sent again
ACTION_NO_TEXT, ACTION_TOO_LONG, ACTION_NOT_IN_RUN = "skip: no_text", "skip: too_long", "skip: not in this run"


def _decide(name, reviewer, paper_row, paths, setup, force, *, in_run=True, log=False):
    """What happens to one paper for one reviewer, decided WITHOUT any AI call or file write. The run
    (_screen_paper) and plan_reviewers() both use this, so the plan always matches the run.

    in_run=False: the paper is not among the papers of this run (only=...): its saved outcome is kept as it is.
    log=True: an unreadable saved outcome is logged (the run); the plan writes nothing.
    Returns a SimpleNamespace: action (ACTION_*), reason, paper, text, system, user, prompt_sha256, saved (the saved
    outcome or None), rebuild (missing request files of a reused answer, see _request_rebuild_plan), note (a flag
    for a kept outdated outcome)."""
    pid = paper_row["paper_id"]
    d = SimpleNamespace(action="", reason="", paper=None, text=None, system=None, user=None, prompt_sha256="",
                        saved=None, rebuild=[], note="")
    cache = _cache_path(paths, name, pid)
    if not in_run:
        d.saved = _read_saved(cache, paths if log else None)
        if not d.saved:
            d.action, d.reason = ACTION_NOT_IN_RUN, "not among the papers of this run (only=...) and never screened"
            return d
        d.action = ACTION_REUSE
        d.reason = f"not among the papers of this run (only=...): its saved outcome ({d.saved.get('status')}) is kept"
        if paper_row["text_status"] == "ok":
            d.paper, d.text = _load_text(pid, paths, setup)
            d.system, d.user, d.prompt_sha256 = _prompt_from_text(pid, d.text, setup)
            up_to_date = (d.saved.get("provider"), d.saved.get("model"), d.saved.get("prompt_sha256")) == \
                (reviewer["provider"], reviewer["model"], d.prompt_sha256)
            if not up_to_date:
                d.note = ("saved answer from an earlier prompt, text or model: not screened again in this run "
                          "(only some papers were screened)")
            elif d.saved.get("status") == "ok":
                d.rebuild = _request_rebuild_plan(name, pid, d.system, d.user, d.saved, paths, setup)
        if d.saved.get("status") != "ok" and not d.note:
            d.note = "not screened again in this run (only some papers were screened)"
        if any(r.problem == "" for r in d.rebuild):
            d.action = ACTION_REBUILD
        return d
    if paper_row["text_status"] != "ok":
        d.action, d.reason = ACTION_NO_TEXT, paper_row["text_problem"] or "no text could be extracted"
        return d
    d.paper, d.text = _load_text(pid, paths, setup)
    tokens = len(d.text) / 4
    if tokens > setup.ai["max_input_tokens"]:
        d.action = ACTION_TOO_LONG
        d.reason = (f"the text is too long to send: about {int(tokens):,} tokens, more than max_input_tokens "
                    f"= {setup.ai['max_input_tokens']:,}; a person must screen this paper")
        return d
    d.system, d.user, d.prompt_sha256 = _prompt_from_text(pid, d.text, setup)
    d.action = ACTION_SEND
    if force:
        d.reason = "force=True"
        return d
    saved = d.saved = _read_saved(cache, paths if log else None)
    if saved is None:
        d.reason = "the saved answer cannot be read" if cache.is_file() else "new paper"
    elif saved.get("status") != "ok" or not saved.get("answer"):
        d.reason = f"saved answer failed: {saved.get('status') or 'unknown status'}"
        if not getattr(setup, "retry_failed", True):
            d.action, d.reason = ACTION_KEEP_FAILED, d.reason + " (kept: retry_failed=False)"
    elif (saved.get("provider"), saved.get("model")) != (reviewer["provider"], reviewer["model"]):
        d.reason = "provider or model changed since the saved answer"
    elif saved.get("prompt_sha256") != d.prompt_sha256:
        d.reason = "prompt changed since the saved answer"
    # today's answer checks (e.g. an answer saved before "flags" existed fails them, so it is asked again)
    elif stale := answer_problems(saved["answer"], pid, setup.criteria["codes"], setup.schema):
        d.reason = "the saved answer does not pass the current answer checks: " + "; ".join(stale)[:300]
    else:
        d.rebuild = _request_rebuild_plan(name, pid, d.system, d.user, saved, paths, setup)
        n_ok = sum(1 for r in d.rebuild if r.problem == "")
        d.action = ACTION_REBUILD if n_ok else ACTION_REUSE
        d.reason = "saved answer is up to date (same provider, model and prompt)" + \
            (f"; {n_ok} missing request file(s) will be rebuilt" if n_ok else "") + \
            (f"; {len(d.rebuild) - n_ok} missing request file(s) cannot be rebuilt" if len(d.rebuild) > n_ok else "")
    return d


def _screen_paper(name, reviewer, paper_row, paths, setup, force):
    """Screen one paper with one reviewer (or reuse the saved outcome). Returns a SimpleNamespace with
    outcome (the saved dict), text (sent, or None), paper (or None) and reused (True = no API call)."""
    if setup.stop.is_set():
        raise _Stopped()
    pid = paper_row["paper_id"]
    cache = _cache_path(paths, name, pid)
    d = _decide(name, reviewer, paper_row, paths, setup, force, log=True)
    out = _new_outcome(name, reviewer, pid, setup)

    def clear_requests():   # the requests folder always shows the requests of the latest outcome
        for old_request in _request_files(paths, pid, name):
            old_request.unlink()

    def finish(status, problems, answer=None):
        out.update(status=status, problems=problems, answer=answer, screened_at=_now())
        _write_json_atomic(cache, out)
        if status != "ok":
            _log(paths, "paper_not_screened", reviewer=name, paper_id=pid, status=status, problems=problems)

    if d.action in (ACTION_NO_TEXT, ACTION_TOO_LONG):
        clear_requests()
        finish("no_text" if d.action == ACTION_NO_TEXT else "too_long", [d.reason])
        return SimpleNamespace(outcome=out, text=d.text, paper=d.paper, reused=False)
    if d.action == ACTION_KEEP_FAILED:
        return SimpleNamespace(outcome=d.saved, text=d.text, paper=d.paper, reused=True)
    if d.action in (ACTION_REUSE, ACTION_REBUILD):
        _rebuild_missing_requests(name, reviewer, pid, d, paths)
        return SimpleNamespace(outcome=d.saved, text=d.text, paper=d.paper, reused=True)
    system, user, text = d.system, d.user, d.text
    out["prompt_sha256"] = d.prompt_sha256

    def mock_reply():   # only used by the mock provider; looked up at call time so tests can replace it
        return mock_answer(pid, text, setup.criteria, name)

    def call(user_text, purpose, label):
        request = _request_path(paths, name, pid, label)   # the exact request is saved before it is sent
        res = llm_client.call_model(reviewer, system, user_text, stage=STAGE, paper_id=pid, purpose=purpose,
                                    mock_reply=mock_reply, log_path=paths.api_log, request_path=request)
        out["calls"].append({**_call_dict(res), "purpose": purpose, "prompt_sha256": rs.prompt_sha256(system, user_text),
                             "request_file": request.relative_to(paths.screening_dir).as_posix()})
        return res

    clear_requests()
    res = call(user, "initial", "initial")
    rejected = []          # problems of each answer that could not be used ("answer 1: ...")
    retries_left = setup.ai["format_retries"]
    while True:
        if not res.ok:
            finish("api_error", rejected + [res.error or "the API call failed (no error text was given)"])
            break
        out["raw_texts"].append(res.text)
        answer, problems = check_answer(res.text, res.stop_reason, pid, setup.criteria["codes"], setup.schema)
        if not problems:
            finish("ok", rejected, answer)
            break
        rejected += [f"answer {len(out['raw_texts'])}: {p}" for p in problems]
        if retries_left <= 0:
            finish("invalid_output", rejected)
            break
        retries_left -= 1
        n_retry = setup.ai["format_retries"] - retries_left
        res = call(user + correction_block(problems, res.text), "format_retry", f"format_retry_{n_retry}")
    return SimpleNamespace(outcome=out, text=text, paper=d.paper, reused=False)


def _logged_sha(paths, setup, name, paper_id, purpose, started_at):
    """The prompt_sha256 the API log recorded for one call (its first attempt), or "" (read once per run)."""
    with setup.lock:
        if setup.log_index is None:
            setup.log_index = {(c.get("reviewer"), c.get("paper_id"), c.get("purpose"), c.get("time_start")):
                               c.get("prompt_sha256") or "" for c in llm_client.read_call_log(paths.api_log)
                               if c.get("stage") == STAGE and c.get("attempt") == 1}
        return setup.log_index.get((name, paper_id, purpose, started_at), "")


def _request_rebuild_plan(name, paper_id, system, user, saved, paths, setup):
    """For a saved answer that is reused: the request files of its calls that are missing (e.g. answers saved before
    requests were kept), each as SimpleNamespace(call, path, rel, purpose, user, problem). The initial request is the
    paper's prompt; a format retry is that prompt plus the same correction block, made from the saved previous answer.
    problem == "" means it can be written again: the rebuilt prompt's fingerprint equals the one recorded for that
    call (in the call record, the saved outcome or the API log). Nothing is written here."""
    calls = saved.get("calls") or []
    raw_texts = saved.get("raw_texts") or []
    items = []
    for k, call in enumerate(calls):
        label = "initial" if k == 0 else f"format_retry_{k}"
        purpose = call.get("purpose") or ("initial" if k == 0 else "format_retry")
        path = _request_path(paths, name, paper_id, label)
        if path.is_file():
            continue
        item = SimpleNamespace(call=call, path=path, rel=path.relative_to(paths.screening_dir).as_posix(),
                               purpose=purpose, user=None, problem="")
        items.append(item)
        if k == 0:
            user_k = user
        elif len(raw_texts) >= k:
            previous = raw_texts[k - 1]
            problems = check_answer(previous, calls[k - 1].get("stop_reason", ""), paper_id, setup.criteria["codes"],
                                    setup.schema)[1]
            user_k = user + correction_block(problems, previous)
        else:
            item.problem = "the previous answer this format retry corrected is not saved"
            continue
        sha = rs.prompt_sha256(system, user_k)
        recorded = call.get("prompt_sha256") or (saved.get("prompt_sha256") if k == 0 else "") or \
            _logged_sha(paths, setup, name, paper_id, purpose, call.get("started_at"))
        if not recorded:
            item.problem = "no prompt_sha256 was recorded for this call (not in the saved answer nor in the API log)"
        elif sha != recorded:
            item.problem = f"the rebuilt prompt is not the one that was sent (prompt_sha256 {sha}, recorded {recorded})"
        else:
            item.user = user_k
    return items


def _rebuild_missing_requests(name, reviewer, paper_id, d, paths):
    """Write the request files planned in d.rebuild (event "request_rebuilt"; those that cannot be rebuilt exactly
    are not written: event "request_not_rebuilt" with the reason). Rebuilt files carry "rebuilt_from_saved_answer":
    true and "original_call_time"; the saved outcome's call records get their request_file."""
    saved = d.saved
    changed = False
    for k, call in enumerate(saved.get("calls") or []):   # files that exist but are not yet named in the record
        path = _request_path(paths, name, paper_id, "initial" if k == 0 else f"format_retry_{k}")
        rel = path.relative_to(paths.screening_dir).as_posix()
        if path.is_file() and call.get("request_file") != rel:
            call["request_file"], changed = rel, True
    for item in d.rebuild:
        if item.problem:
            _log(paths, "request_not_rebuilt", reviewer=name, paper_id=paper_id, request=item.rel, reason=item.problem)
            continue
        llm_client.save_request(item.path, reviewer=reviewer, system=d.system, user=item.user, stage=STAGE,
                                paper_id=paper_id, purpose=item.purpose)
        doc = json.loads(item.path.read_text(encoding="utf-8"))
        doc.update(rebuilt_from_saved_answer=True, original_call_time=item.call.get("started_at", ""))
        _write_json_atomic(item.path, doc)
        item.call["request_file"], changed = item.rel, True
        _log(paths, "request_rebuilt", reviewer=name, paper_id=paper_id, request=item.rel,
             prompt_sha256=rs.prompt_sha256(d.system, item.user))
    if changed:
        _write_json_atomic(_cache_path(paths, name, paper_id), saved)


def _saved_result(name, reviewer, paper_row, paths, setup):
    """For a paper not screened in this run (only= was used): its saved outcome, flagged if it is out of date;
    None if it was never screened."""
    d = _decide(name, reviewer, paper_row, paths, setup, False, in_run=False, log=True)
    if d.action == ACTION_NOT_IN_RUN:
        return None
    if d.rebuild:
        _rebuild_missing_requests(name, reviewer, paper_row["paper_id"], d, paths)
    return SimpleNamespace(outcome=d.saved, text=d.text, paper=d.paper, reused=True, note=d.note)


def reviewer_columns(codes):
    """The reviewer sheet's columns (identical for A and B)."""
    return [*_REVIEWER_HEAD, *codes, *_REVIEWER_TAIL]


def _sum_or_blank(values):
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return int(sum(values)) if values else ""


def _yes_no(found):
    return {True: "yes", False: "no"}.get(found, "")


def _reviewer_row(result, paper_row, codes, quote_min_chars=None):
    o = result.outcome

    def found(quote, text):
        return ai_output.quote_found(quote, text, quote_min_chars)

    row = dict.fromkeys(reviewer_columns(codes), "")
    calls = o.get("calls") or []
    row.update(paper_id=paper_row["paper_id"], file_name=paper_row["file_name"], reviewer=o.get("reviewer", ""),
               provider=o.get("provider", ""), model=o.get("model", ""), status=o.get("status", ""),
               attempts=sum(int(c.get("attempts") or 1) for c in calls),
               input_tokens=_sum_or_blank(c.get("input_tokens") for c in calls),
               output_tokens=_sum_or_blank(c.get("output_tokens") for c in calls),
               prompt_sha256=o.get("prompt_sha256", ""), prompt_version=o.get("prompt_version", ""),
               criteria_version=o.get("criteria_version", ""), screened_at=o.get("screened_at", ""))
    flags = []
    answer = o.get("answer")
    if o.get("status") == "ok" and answer:
        text = result.text
        by_code = {c["code"]: c for c in answer["criteria"]}
        code = answer["exclusion_reason"]
        page = by_code[code].get("page") if code in by_code else None
        row.update(decision=answer["decision"], exclusion_code=code,
                   exclusion_reason=by_code[code]["reason"] if code in by_code else "",
                   screening_flags="; ".join(answer.get("flags") or []),
                   partly_eligible_note=answer.get("partly_eligible_note", ""),
                   exclusion_page="" if page is None else page,
                   supporting_quote=answer["supporting_quote"],
                   quote_page="" if answer["quote_page"] is None else answer["quote_page"],
                   quote_found=_yes_no(found(answer["supporting_quote"], text)) if text else "",
                   confidence=answer["confidence"], notes=answer["notes"])
        evidence, not_found = [], []
        for c in answer["criteria"]:
            if c["code"] in codes:
                row[c["code"]] = c["answer"]
            if text and found(c["quote"], text) is False:
                not_found.append(c["code"])
            page = f" (p. {c['page']})" if c.get("page") is not None else ""
            quote = f" | “{c['quote']}”" if c.get("quote") else ""
            evidence.append(f"{c['code']} {c['answer']}{page}: {c['reason']}{quote}")
        row["criteria_evidence"] = "\n".join(evidence)
        row["quotes_not_found"] = ", ".join(not_found)
        if row["quote_found"] == "yes" and answer["quote_page"] is not None and result.paper is not None:
            pages = [(p["page"], p["text"]) for p in result.paper["pages"]]
            found_on = ai_output.quote_page(answer["supporting_quote"], pages, quote_min_chars)
            if found_on is not None and found_on != answer["quote_page"]:
                flags.append(f"supporting quote is on page {found_on}, not page {answer['quote_page']}")
        n_retries = sum(1 for c in calls if c.get("purpose") == "format_retry")
        if o.get("problems"):
            flags.append(f"accepted after {n_retries} format retr{'y' if n_retries == 1 else 'ies'}; "
                         + "; ".join(o["problems"]))
    else:
        flags.extend(o.get("problems") or [])
    if getattr(result, "note", ""):
        flags.append(result.note)
    row["flags"] = "; ".join(flags)
    return row


def _reviewer_sheet_stem(paths, name):
    return paths.screening_dir / f"reviewer_{name}"


_ROW_COLOURS = {"include": "green", "exclude": None, "unsure": "yellow"}


def write_reviewer_sheet(name, df, paths):
    """Write reviewer_<name>.csv + .xlsx. Returns the .xlsx path."""
    mock = bool(len(df)) and (df["provider"] == "mock").any()
    note = "\n".join(([MOCK_NOTE, ""] if mock else []) + [
        f"Reviewer {name}: one row per paper, as answered by this AI reviewer alone (it never saw the other reviewer's "
        "answers). Do not edit this sheet: decisions are made in screening_for_human_review.xlsx.",
        "status: ok | invalid_output (the answer broke the format or the decision rule, also after the retry) | "
        "api_error | no_text (no text could be extracted: not sent) | too_long (not sent).",
        "One column per criterion code: yes | no | unclear. criteria_evidence: the answer, page, reason and quote for "
        "each criterion. quote_found: yes = the supporting quote was found in the paper text; no = not found "
        "(it may be invented); empty = too short to check. quotes_not_found: criteria whose quote was not found.",
        "screening_flags: the answer's screening-log flags (" + ", ".join(SCREENING_FLAGS) + "); partly_eligible_note: "
        "which evaluated analyses do not meet the criteria; exclusion_page: the page of the first 'no' criterion's quote.",
        "attempts: API calls made for this paper by this reviewer; tokens: summed over those calls.",
        f"made by pipeline code {rs.code_fingerprint()}"])
    colours = [_ROW_COLOURS.get(d) if s == "ok" else "grey" for s, d in zip(df["status"], df["decision"])]
    written = sheets.write_sheet(df, _reviewer_sheet_stem(paths, name), row_colours=colours, note=note,
                                 sheet_name=f"reviewer_{name}",
                                 wrap_columns=("exclusion_reason", "supporting_quote", "notes", "criteria_evidence",
                                               "flags"),
                                 widths={"criteria_evidence": 80, "flags": 50})
    _log(paths, "sheet_written", sheet=f"reviewer_{name}", files=[str(p) for p in written], n_rows=len(df))
    return written[-1]


def _run_reviewer(name, reviewer, papers, paths, *, force=False, only=None, setup=None):
    """run_reviewer(), also returning how many API calls this run made."""
    setup = setup or load_screening_settings()
    codes = setup.criteria["codes"]
    rows_in = papers.to_dict("records")
    to_screen = [r for r in rows_in if only is None or r["paper_id"] in only]
    results, calls_made, done = {}, 0, 0
    step = max(1, len(to_screen) // 10)
    pool = ThreadPoolExecutor(max_workers=setup.ai["max_parallel_papers"], thread_name_prefix=f"reviewer_{name}")
    try:
        futures = {pool.submit(_screen_paper, name, reviewer, r, paths, setup, force): r for r in to_screen}
        for fut in as_completed(futures):
            res = fut.result()
            pid = futures[fut]["paper_id"]
            results[pid] = res
            done += 1
            if not res.reused:
                calls_made += sum(int(c.get("attempts") or 1) for c in res.outcome["calls"])
            status = res.outcome["status"]
            if status != "ok":
                _say(f"  reviewer {name} {pid}: {status} – {'; '.join(res.outcome['problems'])[:200]}")
            if done % step == 0 or done == len(to_screen):
                _say(f"  reviewer {name}: {done}/{len(to_screen)} papers done")
    except BaseException:
        setup.stop.set()          # the other reviewer stops too (after the papers it is sending now)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    if only is not None:          # papers not screened in this run keep their saved outcome
        for r in rows_in:
            if r["paper_id"] not in only:
                saved = _saved_result(name, reviewer, r, paths, setup)
                if saved:
                    results[r["paper_id"]] = saved
    by_id = {r["paper_id"]: r for r in rows_in}
    rows = [_reviewer_row(results[pid], by_id[pid], codes, setup.ai["quote_min_chars"]) for pid in sorted(results)]
    df = pd.DataFrame(rows, columns=reviewer_columns(codes))
    write_reviewer_sheet(name, df, paths)
    return df, calls_made


def run_reviewer(name, reviewer, papers, paths, *, force=False, only=None, setup=None):
    """One AI reviewer screens the papers (up to max_parallel_papers at once) and its sheet is written.

    papers: the table from prepare_texts(). force=True: ask again even when a saved answer can be reused.
    only: paper IDs to screen in this run; the other papers keep their saved outcome (left out if they have none).
    setup: from load_screening_settings() (pass the same one to both reviewers). Returns the reviewer's rows."""
    return _run_reviewer(name, reviewer, papers, paths, force=force, only=only, setup=setup)[0]


def _reviewers(mock, reviewers_override):
    revs = rs.reviewers(mock=mock)
    for name, changes in (reviewers_override or {}).items():
        if name not in revs or not isinstance(changes, dict):
            raise ValueError(f"reviewers_override: {name!r} should be one of {list(revs)} with a dict of settings")
        revs[name] = {**revs[name], **changes, "name": name}
    return revs


def _kind(provider):
    return "mock" if provider == "mock" else "real"


def _existing_kinds(paths, name):
    """{"mock"/"real": example provider} of the answers already in this output folder for reviewer `name`: from its
    reviewer sheet, else from its saved raw answers."""
    found = {}
    sheet = _reviewer_sheet_stem(paths, name).with_suffix(".csv")
    if sheet.is_file():
        for provider in sheets.read_sheet(sheet).get("provider", pd.Series(dtype=object)):
            if _text(provider):
                found.setdefault(_kind(_text(provider)), _text(provider))
    if not found:
        for raw in sorted((paths.screening_dir / "raw" / name).glob("*.json")):
            saved = _read_saved(raw)
            if saved and _text(saved.get("provider")):
                found.setdefault(_kind(_text(saved["provider"])), _text(saved["provider"]))
    return found


def _check_same_kind(paths, revs):
    """Refuse to put mock answers into a folder with real ones, or the reverse (before anything is done)."""
    for name, r in revs.items():
        now = _kind(r["provider"])
        other = {k: v for k, v in _existing_kinds(paths, name).items() if k != now}
        if other:
            kind, provider = next(iter(other.items()))
            raise ValueError(f"The output folder {_rel(paths.out_root)} already holds a {kind} screening (reviewer "
                             f"{name}: provider {provider}), but this run uses {now} reviewers (reviewer {name}: provider "
                             f"{r['provider']}). Mock and real answers must never be mixed: use another output folder "
                             f"(--out); mock runs go to {_rel(default_out_root(mock=True))} by default. Nothing was done.")


def _only_set(paths, papers, only):
    """The paper IDs of only= as a set (None = all papers), checked against the papers of the run."""
    if papers.empty:
        raise ValueError(f"There are no papers to screen ({_rel(paths.screening_dir / PAPERS_FILE)} is empty).")
    if not only:
        return None
    only_set = {str(x).strip() for x in only}
    unknown = sorted(only_set - set(papers["paper_id"]))
    if unknown:
        raise ValueError(f"Not in the PDF folder: {', '.join(unknown)}")
    return only_set


PLAN_COLUMNS = ["paper_id", "reviewer", "provider", "model", "action", "reason", "approx_input_tokens"]


def _plan(paths, revs, setup, papers, *, force=False, only_set=None):
    """The plan table (see plan_reviewers): the same _decide() the run uses, no AI call, no file written."""
    rows = []
    for name in REVIEWERS:
        for r in papers.to_dict("records"):
            in_run = only_set is None or r["paper_id"] in only_set
            d = _decide(name, revs[name], r, paths, setup, force, in_run=in_run)
            rows.append({"paper_id": r["paper_id"], "reviewer": name, "provider": revs[name]["provider"],
                         "model": revs[name]["model"], "action": d.action,
                         "reason": d.reason + (f" ({d.note})" if d.note else ""),
                         "approx_input_tokens": (len(d.system) + len(d.user)) // 4 if d.action == ACTION_SEND else None})
    df = pd.DataFrame(rows, columns=PLAN_COLUMNS).sort_values(["reviewer", "paper_id"], ignore_index=True)
    df["approx_input_tokens"] = df["approx_input_tokens"].astype("Int64")
    df.attrs["summary"] = plan_summary(df).set_index("reviewer").to_dict("index")
    return df


def plan_summary(plan):
    """Per reviewer, from a plan_reviewers() table: n_papers, n_send (AI calls that will be made, not counting format
    retries), n_reuse (saved answers used, including "rebuild request only"), n_rebuild_request_only, n_skip (no_text,
    too_long, not in this run) and approx_input_tokens_to_send (characters of the prompts to send / 4)."""
    out = []
    for name, g in plan.groupby("reviewer", sort=True):
        out.append({"reviewer": name, "model": g["model"].iloc[0], "n_papers": len(g),
                    "n_send": int((g["action"] == ACTION_SEND).sum()),
                    "n_reuse": int(g["action"].isin([ACTION_REUSE, ACTION_REBUILD]).sum()),
                    "n_rebuild_request_only": int((g["action"] == ACTION_REBUILD).sum()),
                    "n_skip": int(g["action"].str.startswith("skip").sum() + (g["action"] == ACTION_KEEP_FAILED).sum()),
                    "approx_input_tokens_to_send": int(g.loc[g["action"] == ACTION_SEND, "approx_input_tokens"].sum())})
    return pd.DataFrame(out, columns=["reviewer", "model", "n_papers", "n_send", "n_reuse", "n_rebuild_request_only",
                                      "n_skip", "approx_input_tokens_to_send"])


def _both_reviewers(paths, revs, setup, papers, *, force=False, only=None, on_plan=None):
    """Both reviewers side by side (one thread each) on the papers table; writes the two reviewer sheets.
    on_plan: if given, called with the plan (see plan_reviewers) before any AI call."""
    only_set = _only_set(paths, papers, only)
    if on_plan is not None:
        on_plan(_plan(paths, revs, setup, papers, force=force, only_set=only_set))
    _log(paths, "reviewers_started", n_papers=len(papers), only=sorted(only_set) if only_set else None, force=force,
         reviewers={n: f"{r['provider']} {r['model']}" for n, r in revs.items()},
         criteria_sha256=setup.criteria["sha256"], code_fingerprint=rs.code_fingerprint())
    with ThreadPoolExecutor(max_workers=len(REVIEWERS), thread_name_prefix="reviewers") as pool:
        futures = {n: pool.submit(_run_reviewer, n, revs[n], papers, paths, force=force, only=only_set, setup=setup)
                   for n in REVIEWERS}
        try:
            results, errors = {}, {}
            for n, fut in futures.items():
                try:
                    results[n] = fut.result()
                except _Stopped:
                    pass
                except Exception as e:
                    errors[n] = e
        except BaseException:    # Ctrl+C: stop starting new papers; what is saved is reused next time
            setup.stop.set()
            raise
    if errors:
        name, err = next(iter(errors.items()))
        if isinstance(err, (ValueError, OSError, rs.SettingsChanged)):   # a settings or input problem: its own message
            raise err
        raise RuntimeError(f"Reviewer {name} stopped with an error: {type(err).__name__}: {err}. Answers received "
                           f"so far are saved; run the screening again to continue.") from err
    dfs = {n: results[n][0] for n in REVIEWERS}
    calls = {n: results[n][1] for n in REVIEWERS}
    _log(paths, "reviewers_finished", calls=calls)
    return {"paths": paths,
            "reviewer_sheets": {n: _reviewer_sheet_stem(paths, n).with_suffix(".xlsx") for n in REVIEWERS},
            "calls": calls, "status_counts": {n: dict(Counter(dfs[n]["status"])) for n in REVIEWERS},
            "reviewer_rows": dfs, "mock": any(r["provider"] == "mock" for r in revs.values())}


def run_reviewers(out_root=None, *, mock=False, force=False, only=None, reviewers_override=None, retry_failed=True):
    """The step "both reviewers": reviewers A and B screen, side by side and independently, the papers prepared by
    prepare_texts() (screening_papers.csv must exist), and their two sheets are written. It does not merge them.

    out_root None = the configured output_dir (with mock=True: <output_dir>/mock_run). mock=True: fake answers,
    no AI. force=True: ask again even where a saved answer could be reused. only: paper IDs for this run (the
    others keep their saved outcome). reviewers_override: {"A": {...}} merged over the configured reviewer.
    retry_failed=False: a paper whose saved answer failed (API error, invalid answer) is not sent again (the notebook
    uses this, so running all cells again never pays twice for a failure; the person decides such papers).
    Refuses to mix mock and real answers in one output folder. Every request is saved before it is sent
    (requests/<A|B>/<paper_id>.<initial|format_retry_n>.json), so each call can be looked at and replayed.
    Returns {"paths", "reviewer_sheets", "calls" (API calls made by this run), "status_counts", "reviewer_rows",
             "mock"}."""
    if out_root is None and mock:
        out_root = default_out_root(mock=True)
    paths = rs.run_paths(out_root)
    revs = _reviewers(mock, reviewers_override)
    _check_same_kind(paths, revs)
    papers_file = paths.screening_dir / PAPERS_FILE
    if not papers_file.is_file():
        raise FileNotFoundError(f"{_rel(papers_file)} is missing: run prepare_texts first (it converts the PDFs to text "
                                f"and lists the papers), then run the reviewers.")
    setup = load_screening_settings()
    setup.retry_failed = retry_failed
    llm_client.remove_stale_temp_files(paths.screening_dir / "raw", paths.screening_dir / "requests")
    if any(r["provider"] == "mock" for r in revs.values()):
        llm_client.mock_failures()   # a wrong MOCK_FAILURES value stops here, before any paper
    return _both_reviewers(paths, revs, setup, _read_papers(paths), force=force, only=only)


def plan_reviewers(out_root=None, *, mock=False, force=False, only=None, reviewers_override=None, retry_failed=True):
    """What run_reviewers() with the same arguments would do, WITHOUT any AI call and without writing anything: one row
    per reviewer x paper (columns paper_id, reviewer, provider, model, action, reason, approx_input_tokens).

    action: "send" (an AI call will be made) | "reuse" (the saved answer is used) | "rebuild request only" (the saved
    answer is used and its missing request file(s) are written again) | "skip: no_text" | "skip: too_long" |
    "skip: not in this run" (only=... and never screened). reason: why (e.g. "new paper", "prompt changed since the
    saved answer", "saved answer failed: api_error", "force=True"). approx_input_tokens: the prompt's characters / 4,
    for "send" rows (format retries, if needed, add more). The decisions come from the same code as the run.
    .attrs["summary"]: plan_summary() per reviewer, as a dict."""
    if out_root is None and mock:
        out_root = default_out_root(mock=True)
    paths = rs.run_paths(out_root)
    revs = _reviewers(mock, reviewers_override)
    _check_same_kind(paths, revs)
    papers_file = paths.screening_dir / PAPERS_FILE
    if not papers_file.is_file():
        raise FileNotFoundError(f"{_rel(papers_file)} is missing: run prepare_texts first (it converts the PDFs to text "
                                f"and lists the papers), then plan the reviewers.")
    setup = load_screening_settings()
    setup.retry_failed = retry_failed
    papers = _read_papers(paths)
    return _plan(paths, revs, setup, papers, force=force, only_set=_only_set(paths, papers, only))


def run_screening(pdf_dir=None, out_root=None, *, mock=False, force=False, only=None,
                  reviewers_override=None, on_plan=None):
    """The whole automatic part of stage 3, in three steps: prepare_texts() -> run_reviewers() (both reviewers side by
    side, the two reviewer sheets) -> merge_reviews() (the sheet for the human check).

    pdf_dir None = the configured pdf_dir. out_root None = the configured output_dir (with mock=True:
    <output_dir>/mock_run). mock=True: both reviewers give fake answers (no AI, no key) and the sheets say so.
    force=True: ask the reviewers again even where a saved answer could be reused. only: paper IDs to (re)screen;
    the other papers keep their saved outcome. reviewers_override:
    {"A": {...}} merged over the configured reviewer (tests and failure checks). on_plan: if given, called with the
    plan (see plan_reviewers) when the texts are ready, before any AI call (the command line prints it).
    Returns {"paths", "papers", "reviewer_sheets": {"A": Path, "B": Path}, "merged_sheet", "n_need_human",
             "pending", "calls": {"A": n, "B": n} (API calls made by this run), "status_counts", "agreement_counts"}."""
    if out_root is None and mock:
        out_root = default_out_root(mock=True)
    paths = rs.run_paths(out_root)
    revs = _reviewers(mock, reviewers_override)
    _check_same_kind(paths, revs)          # first: never mix mock and real answers
    setup = load_screening_settings()      # stop on a settings problem before converting anything
    _log(paths, "screening_started", code_fingerprint=rs.code_fingerprint(), force=force,
         only=sorted(only) if only else None, reviewers={n: f"{r['provider']} {r['model']}" for n, r in revs.items()})
    papers = prepare_texts(pdf_dir, paths)
    if papers.empty:
        raise ValueError(f"No PDF files found in {pdf_dir or p2t.C.PDF_DIR}")
    step = _both_reviewers(paths, revs, setup, papers, force=force, only=only, on_plan=on_plan)
    merged = merge_reviews(paths, papers)
    status = human_sheet_status(paths.out_root)
    merged_df = sheets.read_sheet(merged, MERGED_TAB)
    _log(paths, "screening_finished", calls=step["calls"], n_need_human=status["n_need_human"])
    return {"paths": paths, "papers": papers, "reviewer_sheets": step["reviewer_sheets"],
            "merged_sheet": merged, "n_need_human": status["n_need_human"], "pending": status["pending"],
            "calls": step["calls"], "reviewer_rows": step["reviewer_rows"], "status_counts": step["status_counts"],
            "agreement_counts": dict(Counter(merged_df["agreement"])), "mock": _is_mock(paths)}


# --- looking at (and replaying) exactly what was sent ----------------------------------------------------------------------
def _paper_row(paths, paper_id):
    papers_file = paths.screening_dir / PAPERS_FILE
    if not papers_file.is_file():
        raise FileNotFoundError(f"{_rel(papers_file)} is missing: run prepare_texts first.")
    rows = {r["paper_id"]: r for r in _read_papers(paths).to_dict("records")}
    if paper_id not in rows:
        raise ValueError(f"{paper_id} is not one of the papers of this run ({_rel(papers_file)}).")
    return rows[paper_id]


def prompt_for_paper(paper_id, out_root=None):
    """Exactly what BOTH reviewers receive for this paper in this run, built by the same code as the real run from the
    run's converted text (with or without the reference list, as screening_send_references says), so its
    prompt_sha256 equals the one in the API log and in the saved outcome.
    Returns {"paper_id", "system", "user", "prompt_sha256", "n_chars" (system + user), "approx_tokens" (n_chars / 4),
             "text_file" (the readable text, <text_dir>/<paper_id>.md), "too_long" (True = not sent: over
             max_input_tokens)}. A paper without text is never sent: that gives a clear error."""
    paths = rs.run_paths(out_root)
    row = _paper_row(paths, paper_id)
    if row["text_status"] != "ok":
        raise ValueError(f"{paper_id}: no text could be extracted ({row['text_problem']}), so nothing is sent to the "
                         f"reviewers for this paper.")
    setup = load_screening_settings()
    _paper, text = _load_text(paper_id, paths, setup)
    system, user, sha = _prompt_from_text(paper_id, text, setup)
    n = len(system) + len(user)
    return {"paper_id": paper_id, "system": system, "user": user, "prompt_sha256": sha, "n_chars": n,
            "approx_tokens": n // 4, "text_file": paths.text_dir / f"{paper_id}.md",
            "too_long": len(text) / 4 > setup.ai["max_input_tokens"]}


def api_request_for_paper(paper_id, reviewer_name, out_root=None, *, mock=False):
    """The exact API request body that reviewer A or B gets for this paper (llm_client.request_for with the
    configured reviewer and the prompt of prompt_for_paper()). mock=True: the mock reviewer (and, without out_root,
    the mock run's folder). Nothing is sent."""
    if out_root is None and mock:
        out_root = default_out_root(mock=True)
    revs = _reviewers(mock, None)
    if reviewer_name not in revs:
        raise ValueError(f"reviewer_name should be one of {list(revs)}, not {reviewer_name!r}")
    p = prompt_for_paper(paper_id, out_root)
    return llm_client.request_for(revs[reviewer_name], p["system"], p["user"])


def _request_files(paths, paper_id=None, reviewer=None):
    base = paths.screening_dir / "requests"
    found = []
    for name in ([reviewer] if reviewer else REVIEWERS):
        for f in (base / name).glob("*.json"):
            if paper_id is None or _split_request_name(f)[0] == paper_id:
                found.append(f)
    return sorted(found)


def request_files(out_root=None, paper_id=None, reviewer=None):
    """The saved request files of this run (sorted), optionally only of one paper and/or one reviewer ("A"/"B").
    Each is the exact request of one API call: requests/<A|B>/<paper_id>.<initial|format_retry_n>.json."""
    return _request_files(rs.run_paths(out_root), paper_id, reviewer)


def replay_request(path, out_root=None):
    """Send a saved request again, exactly as it was saved (llm_client.replay_request; logged in this run's API log
    with purpose "replay"; a mock request gets its mock answer again). Returns the CallResult, to look at: nothing
    is written into the sheets or the saved outcomes."""
    paths = rs.run_paths(out_root)
    path = Path(path)
    meta = {}
    try:
        meta = llm_client.load_request(path) or {}
    except Exception:   # the file names are enough to find the paper and the reviewer
        meta = {}
    pid = (meta.get("paper_id") if isinstance(meta, dict) else None) or _split_request_name(path)[0]
    name = (meta.get("reviewer") if isinstance(meta, dict) else None) or path.parent.name

    def mock_reply():   # only used when the saved request is a mock request
        setup = load_screening_settings()
        _paper, text = _load_text(pid, paths, setup)
        return mock_answer(pid, text, setup.criteria, name)

    result = llm_client.replay_request(path, log_path=paths.api_log, mock_reply=mock_reply)
    _log(paths, "request_replayed", request=path, paper_id=pid, reviewer=name, ok=result.ok)
    return result


# --- step 6: mock answers ------------------------------------------------------------------------------------------------
def _quote_candidates(paper_text):
    """[(page, line)] lines of the paper text long enough to serve as quotes."""
    out, page = [], None
    for line in paper_text.splitlines():
        m = re.match(r"^=== PAGE (\d+) ===$", line.strip())
        if m:
            page = int(m.group(1))
            continue
        line = " ".join(line.split())
        if page is not None and len(re.sub(r"\W", "", line)) >= 24 and not line.startswith("[REFERENCE LIST REMOVED"):
            out.append((page, line))
    return out


def mock_answer(paper_id, paper_text, criteria, reviewer_name):
    """A deterministic, valid fake answer (JSON text) for --mock runs and tests. The decision comes from a hash of
    the paper ID, so A and B usually agree, but on about 1 paper in 4 reviewer B decides differently (so conflicts
    appear). Quotes are copied from the paper text, and the decision rule and the flag rules are followed exactly:
    about 1 exclusion in 4 is "not determinable from the report" (that "no" reason, with the flag not_determinable);
    some includes are partly_eligible (with a note), have results_not_usable or validation_possibly_used_for_tuning."""
    codes = criteria["codes"]
    h = int(hashlib.sha256(paper_id.encode("utf-8")).hexdigest(), 16)
    kind = ("include", "exclude", "exclude", "unsure")[h % 4]
    if reviewer_name == "B" and (h >> 4) % 4 == 0:
        kind = {"include": "exclude", "exclude": "include", "unsure": "include"}[kind]
    answers = ["yes"] * len(codes)
    if kind == "exclude":   # B sometimes names another criterion (an agreed exclusion with different codes)
        shift = 1 if reviewer_name == "B" and (h >> 12) % 3 == 0 else 0
        answers[((h >> 8) + shift) % len(codes)] = "no"
    elif kind == "unsure":
        answers[(h >> 8) % len(codes)] = "unclear"
    candidates = _quote_candidates(paper_text)

    def quote(k):
        if not candidates:
            return "", None
        page, line = candidates[((h >> 16) + 7 * k) % len(candidates)]
        words, cut = line.split(), []
        for w in words:
            if len(" ".join(cut + [w])) > 100:
                break
            cut.append(w)
        return " ".join(cut) or line[:100], page

    not_determinable = kind == "exclude" and (h >> 20) % 4 == 0        # about 1 exclusion in 4
    items = []
    for k, (code, ans) in enumerate(zip(codes, answers)):
        q, page = quote(k)
        why = f"Mock reason: criterion {code} answered {ans!r}."
        if ans == "no" and not_determinable:
            why = f"{NOT_DETERMINABLE_REASON}: mock reason for {code}."
        items.append({"code": code, "answer": ans, "reason": why, "quote": q, "page": page})
    decision, reason = decision_rule([(c["code"], c["answer"]) for c in items])
    flags, note = [], ""
    if not_determinable:
        flags.append(FLAG_NOT_DETERMINABLE)
    if decision == "include" and (h >> 24) % 4 == 0:
        flags.append(FLAG_PARTLY_ELIGIBLE)
        note = "Mock: one evaluated analysis does not meet the criteria and will not be extracted."
    if decision == "include" and (h >> 28) % 5 == 0:
        flags.append("validation_possibly_used_for_tuning")
    if decision == "include" and (h >> 32) % 6 == 0:
        flags.append("results_not_usable")
    q, page = quote(len(codes))
    return json.dumps({"paper_id": paper_id, "criteria": items, "decision": decision, "exclusion_reason": reason,
                       "flags": flags, "partly_eligible_note": note, "supporting_quote": q, "quote_page": page,
                       "confidence": "medium" if decision == "unsure" else "high",
                       "notes": f"{MOCK_NOTE} (reviewer {reviewer_name})."}, ensure_ascii=False)


# --- step 4: merged sheet for the human check ----------------------------------------------------------------------------
def _read_reviewer_sheet(paths, name):
    path = _reviewer_sheet_stem(paths, name).with_suffix(".csv")
    if not path.is_file():
        raise FileNotFoundError(f"Reviewer {name}'s sheet is missing ({_rel(path)}): run the screening first (screen).")
    return sheets.read_sheet(path)


def _codes_from_columns(columns):
    cols = list(columns)
    try:
        return cols[cols.index("notes") + 1: cols.index("criteria_evidence")]
    except ValueError:
        return []


def _is_mock(paths):
    for name in REVIEWERS:
        path = _reviewer_sheet_stem(paths, name).with_suffix(".csv")
        if path.is_file() and (sheets.read_sheet(path).get("provider", pd.Series(dtype=object)) == "mock").any():
            return True
    return False


_GROUP_ORDER = {"conflict": 0, "incomplete": 1, "unsure": 2, "code": 3, "sampled": 4, "agreed": 5}
_GROUP_COLOURS = {"conflict": "red", "incomplete": "grey", "unsure": "yellow", "code": "yellow", "sampled": "yellow",
                  "agreed": "green"}
SAMPLED_REASON = "random check of agreed decisions"
CODE_CONFLICT_REASON = "both exclude, for different criteria"


def _merge_row(pid, ra, rb, info, codes):
    """One merged row (without the random sample) and its group."""
    def get(r, col):
        return _text(r.get(col)) if r is not None else ""
    sa = get(ra, "status") or "missing"
    sb = get(rb, "status") or "missing"
    da, db = get(ra, "decision"), get(rb, "decision")
    row = dict.fromkeys(MERGED_COLUMNS, "")
    row.update(paper_id=pid, file_name=get(ra, "file_name") or get(rb, "file_name") or _text(info.get("file_name")),
               text_status=_text(info.get("text_status")), text_problem=_text(info.get("text_problem")),
               qa_status=_text(info.get("qa_status")), qa_flags=_text(info.get("qa_flags")))
    for x, r, s in (("A", ra, sa), ("B", rb, sb)):
        row.update({f"{x}_decision": get(r, "decision"), f"{x}_exclusion_code": get(r, "exclusion_code"),
                    f"{x}_exclusion_reason": get(r, "exclusion_reason"), f"{x}_exclusion_page": get(r, "exclusion_page"),
                    f"{x}_screening_flags": get(r, "screening_flags"), f"{x}_confidence": get(r, "confidence"),
                    f"{x}_supporting_quote": get(r, "supporting_quote"), f"{x}_quote_found": get(r, "quote_found"),
                    f"{x}_notes": get(r, "notes"), f"{x}_status": s, f"{x}_flags": get(r, "flags")})
    diffs = [f"{c}: A {get(ra, c)} / B {get(rb, c)}" for c in codes
             if get(ra, c) and get(rb, c) and get(ra, c) != get(rb, c)]
    row["criteria_disagreements"] = "; ".join(diffs)
    if sa == "ok" and sb == "ok":
        row["agreement"] = "agree" if da == db else "conflict"
    else:
        row["agreement"] = "incomplete"
    if row["agreement"] == "conflict":
        group, reason = "conflict", f"conflict: A {da}, B {db}"
    elif row["agreement"] == "incomplete":
        group = "incomplete"
        if row["text_status"] == "no_text" or (sa == "no_text" and sb == "no_text"):
            reason = "no text could be extracted"
        else:
            parts = []
            for x, s in (("A", sa), ("B", sb)):
                if s == "ok":
                    continue
                parts.append({"missing": f"reviewer {x} has no row for this paper",
                              "too_long": f"reviewer {x}: text too long to send",
                              "no_text": "no text could be extracted"}.get(s, f"reviewer {x} failed: {s}"))
            reason = "; ".join(dict.fromkeys(parts))
    elif da == "unsure":
        group, reason = "unsure", "both unsure"
    elif da == "exclude" and get(ra, "exclusion_code") != get(rb, "exclusion_code"):
        # §9.6 needs the first failing code of every exclusion (the flow diagram): a person decides which one
        group = "code"
        reason = (f"{CODE_CONFLICT_REASON}: A {get(ra, 'exclusion_code')} / B {get(rb, 'exclusion_code')} "
                  f"(type the first failing code in human_exclusion_code)")
        row["suggested_decision"] = da
    else:
        group, reason = "agreed", ""
        row["suggested_decision"] = da
    row["check_reason"] = reason
    row["human_check"] = "no" if group == "agreed" else "yes"
    return row, group


def _about_merged(paths, mock, fs, n_rows, n_check):
    codes_text = []
    try:
        crit = load_criteria()
        codes_text = [f"  {c['code']} – {c['name']}" for c in crit["criteria"]]
        crit_line = f"Criteria (helpers/screening/{crit['file']}, version {crit['version']}), in the order they are applied:"
    except Exception:   # the sheet is still useful without the list
        crit_line = "Criteria: see input/settings/screening_criteria.toml."
    out_arg = "" if paths.out_root == default_out_root() else \
        " --mock" if paths.out_root == default_out_root(mock=True) else f' --out "{_rel(paths.out_root)}"'
    lines = ([MOCK_NOTE, ""] if mock else []) + [
        "HOW TO FILL THIS SHEET (full-text screening: the check by a person)",
        "",
        f"Each row is one paper ({n_rows} papers), screened independently by two AI reviewers, A and B. "
        f"{n_check} rows have human_check = yes: they come first and NEED your decision.",
        "  red     conflict: A and B decided differently.",
        "  grey    incomplete: a reviewer could not screen the paper (no text could be extracted, text too long, "
        "invalid answer, API error). Open the PDF and screen it yourself.",
        "  yellow  a reviewer answered \"unsure\", or a random check of papers both reviewers agreed on "
        f"({fs['human_check_agreed_include']} agreed includes and {fs['human_check_agreed_exclude']} agreed excludes, "
        f"drawn with seed {fs['human_check_seed']}).",
        "  green   both reviewers agreed: nothing to do (suggested_decision is used), unless you want to change it.",
        "",
        "Type only in these four columns:",
        "  human_decision        include or exclude (nothing else). Needed in every row with human_check = yes. "
        "Empty = keep suggested_decision (possible only where human_check = no).",
        "  human_exclusion_code  for exclude: the code of the first criterion the paper fails (codes below). "
        "Empty = the reviewers' code if both excluded for the same criterion. Leave it empty for include.",
        "  human_notes           anything worth recording (optional).",
        "  human_flags           optional: the screening-log flags that apply, separated by \"; \": "
        + ", ".join(_allowed_flags()) + f", or {NO_FLAGS} (no flag applies). Filled = used instead of the reviewers' "
        "flags; empty = the union of A's and B's flags (A_screening_flags, B_screening_flags; without "
        f"{FLAG_NOT_DETERMINABLE} if the paper is included).",
        "Do not change paper_id, do not delete rows, and keep the file name and the .xlsx format. The other columns "
        "are for information; changes to them are ignored. Running the screening again keeps what you typed here "
        f"(a copy of the previous sheet is kept as {MERGED_BACKUP}).",
        "",
        "When you are done, save the file and run:",
        f"  {CLI} finalize{out_arg}",
        "It lists any row that still needs a decision or has an entry it cannot use.",
        "",
        "Columns:",
        "  agreement               agree (both reviewers screened it and decided the same) | conflict | incomplete",
        "  check_reason            why a person must check the row",
        "  suggested_decision      the reviewers' common decision where they agree on include or exclude",
        "  A_... / B_...           each reviewer's decision, exclusion code and reason, confidence, supporting quote, "
        "notes and status",
        "  A_exclusion_page        the page of the quote for that reviewer's exclusion reason",
        "  A_screening_flags       that reviewer's screening-log flags (" + ", ".join(_allowed_flags()) + ")",
        "  A_flags                 problems of that reviewer's run (not screening-log flags): failed calls, "
        "corrected answers, a quote on another page",
        "  A_quote_found           yes = the supporting quote was found in the paper text; no = not found (it may be "
        "invented: check it); empty = too short to check",
        "  criteria_disagreements  criteria the two reviewers answered differently",
        "  text_status, text_problem, qa_status, qa_flags   the PDF's text and its quality check",
        "",
        crit_line, *codes_text,
        "",
        f"made by pipeline code {rs.code_fingerprint()}"]
    return "\n".join(lines)


def _compute_merge(paths, papers=None, require_papers=True):
    """The merged rows exactly as the code makes them from the two reviewer sheets (and the papers table), with the
    seeded random sample of agreed papers. Used by merge_reviews() and, to recompute everything a person must not
    change, by the human-sheet check. Returns a SimpleNamespace: rows (sorted as in the sheet), groups ({paper_id:
    group}), codes (criteria codes), mock (mock run?), fs (the [fulltext_screening] settings), a_rows / b_rows (the
    reviewer sheets' rows by paper_id)."""
    a, b = _read_reviewer_sheet(paths, "A"), _read_reviewer_sheet(paths, "B")
    if papers is None:
        if require_papers or (paths.screening_dir / PAPERS_FILE).is_file():
            papers = _read_papers(paths)
        else:
            papers = pd.DataFrame(columns=PAPER_COLUMNS)
    info = {r["paper_id"]: r for r in papers.to_dict("records")}
    codes = list(dict.fromkeys(_codes_from_columns(a.columns) + _codes_from_columns(b.columns)))
    a_rows = {r["paper_id"]: r for r in a.to_dict("records")}
    b_rows = {r["paper_id"]: r for r in b.to_dict("records")}
    rows, groups = [], {}
    for pid in sorted(set(a_rows) | set(b_rows)):
        row, group = _merge_row(pid, a_rows.get(pid), b_rows.get(pid), info.get(pid, {}), codes)
        rows.append(row)
        groups[pid] = group
    fs = rs.section("fulltext_screening")
    drawn_code = set()
    for decision, key in (("include", "human_check_agreed_include"), ("exclude", "human_check_agreed_exclude")):
        # the pool: papers whose two decisions agree (also those excluded for different criteria, which a person
        # checks for the code anyway), so the seeded draw does not depend on how the codes compare
        agreed = sorted(r["paper_id"] for r in rows if groups[r["paper_id"]] in ("agreed", "code")
                        and r["suggested_decision"] == decision)
        for pid in random.Random(fs["human_check_seed"]).sample(agreed, min(fs[key], len(agreed))):
            if groups[pid] == "agreed":
                groups[pid] = "sampled"
            else:
                drawn_code.add(pid)
    for row in rows:
        if groups[row["paper_id"]] == "sampled":
            row.update(human_check="yes", check_reason=SAMPLED_REASON)
        elif row["paper_id"] in drawn_code:   # checked anyway; it still counts in the random check of the decision
            row["check_reason"] += f"; also drawn in the {SAMPLED_REASON}"
    rows.sort(key=lambda r: (_GROUP_ORDER[groups[r["paper_id"]]], r["paper_id"]))
    mock = bool((a.get("provider", pd.Series(dtype=object)) == "mock").any() or
                (b.get("provider", pd.Series(dtype=object)) == "mock").any())
    return SimpleNamespace(rows=rows, groups=groups, codes=codes, mock=mock, fs=fs, a_rows=a_rows, b_rows=b_rows)


def merge_reviews(paths, papers=None):
    """Read both reviewer sheets and write the merged sheet for the human check (checkpoint 1, README §5). Human entries
    already typed in an existing sheet are carried over by paper_id. Returns the sheet's path."""
    m = _compute_merge(paths, papers)
    rows, groups, mock, fs = m.rows, m.groups, m.mock, m.fs
    df = pd.DataFrame(rows, columns=MERGED_COLUMNS)
    target = paths.screening_dir / MERGED_FILE
    shas = {pid: _text(r.get("source_sha256")) for pid, r in
            ((r["paper_id"], r) for r in (papers if papers is not None else _read_papers(paths)).to_dict("records"))}
    _carry_over_human_entries(target, df, paths, shas)
    note = _about_merged(paths, mock, fs, len(df), int((df["human_check"] == "yes").sum()))
    sheets.write_sheet(df, target, formats=("xlsx",), sheet_name=MERGED_TAB, note=note,
                       row_colours=[_GROUP_COLOURS[groups[pid]] for pid in df["paper_id"]],
                       wrap_columns=("check_reason", "human_notes", "human_flags", "A_exclusion_reason",
                                     "B_exclusion_reason", "A_screening_flags", "B_screening_flags",
                                     "criteria_disagreements", "A_supporting_quote", "B_supporting_quote", "A_notes",
                                     "B_notes", "A_flags", "B_flags", "text_problem", "qa_flags"),
                       widths={"human_decision": 16, "human_exclusion_code": 16, "human_notes": 40, "check_reason": 30,
                               "A_flags": 40, "B_flags": 40, "qa_flags": 40, "text_problem": 40})
    _write_pdf_record(paths.screening_dir / MERGED_PDFS_FILE, shas)
    _log(paths, "sheet_written", sheet="screening_for_human_review", path=target, n_rows=len(df),
         n_need_human=int((df["human_check"] == "yes").sum()),
         groups=dict(Counter(groups.values())))
    return target


def _write_pdf_record(path, shas):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(shas, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _read_pdf_record(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_merged(sheet):
    """The merged sheet as typed by the person (its data tab; the first tab if that was renamed)."""
    try:
        try:
            return sheets.read_sheet(sheet, MERGED_TAB)
        except ValueError:
            return sheets.read_sheet(sheet)
    except Exception as e:
        raise ValueError(f"The sheet {_rel(sheet)} could not be read ({type(e).__name__}: {e}). It may hold a person's "
                         f"entries, so it is never replaced while it cannot be read. Close or repair it (or move it "
                         f"away) and run again.") from None


def _require_columns(df, sheet):
    """Stop with a clear message if paper_id or a column for the person is missing (renamed or deleted): otherwise
    what the person typed there would be silently ignored, or lost at the next merge."""
    required = ["paper_id", "human_decision", "human_exclusion_code", "human_notes"]
    if "A_screening_flags" in df.columns:      # a sheet made since human_flags exists
        required.append("human_flags")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{_rel(sheet)} has no column(s) {', '.join(missing)}: the sheet was changed too much (a "
                         f"column was renamed or deleted). Do not rename or delete columns. Put the column back with "
                         f"exactly this name (the entries typed in it are needed), or move the sheet away to start the "
                         f"human check again, then run again. Nothing was changed.")


def _carry_over_human_entries(target, df, paths, shas=None):
    """Copy what a person typed in an existing merged sheet into df (by paper_id), in place. Refuses (and so the
    sheet is not replaced) if a column for the person is missing. A decision typed for an earlier version of a PDF
    (its sha256 differs from the one recorded when the sheet was written) is not used: it is moved into human_notes
    as "[typed for the earlier PDF: ...]", so the person decides again on the new PDF."""
    if not target.exists():
        return
    old = _read_merged(target)
    _require_columns(old, target)
    cols = [c for c in HUMAN_COLUMNS if c in old.columns]
    entries = {}
    for r in old.to_dict("records"):
        pid = _text(r.get("paper_id"))
        values = {c: r.get(c, "") for c in cols if _text(r.get(c))}
        if pid and values:
            entries[pid] = values
    if not entries:
        return
    shutil.copy2(target, target.with_name(MERGED_BACKUP))
    index = {pid: i for i, pid in enumerate(df["paper_id"])}
    before = _read_pdf_record(target.with_name(MERGED_PDFS_FILE))
    kept, dropped, earlier = [], [], []
    for pid, values in entries.items():
        if pid in index:
            old_sha, new_sha = before.get(pid, ""), (shas or {}).get(pid, "")
            if old_sha and new_sha and old_sha != new_sha:
                typed = "; ".join(f"{c}={_text(v)}" for c, v in values.items()
                                  if c != "human_notes" and not _text(v).startswith(EARLIER_PDF_MARK))
                note = _text(values.get("human_notes"))
                df.at[index[pid], "human_notes"] = (f"{EARLIER_PDF_MARK}{typed}]" + (f" {note}" if note else "")
                                                    if typed else note)
                earlier.append(pid)
                continue
            for c, v in values.items():
                df.at[index[pid], c] = v
            kept.append(pid)
        else:
            dropped.append(pid)
    if earlier:
        _log(paths, "human_entries_for_earlier_pdf", paper_ids=sorted(earlier))
        _say(f"WARNING: the PDF changed after a decision was typed for: {', '.join(sorted(earlier))}. That decision "
             f"is not used (it is in human_notes as {EARLIER_PDF_MARK}...]): decide these rows again.")
    _log(paths, "human_entries_carried_over", n=len(kept), paper_ids=sorted(kept), backup=target.with_name(MERGED_BACKUP))
    if dropped:
        _log(paths, "human_entries_dropped", paper_ids=sorted(dropped), backup=target.with_name(MERGED_BACKUP))
        _say(f"WARNING: entries typed for paper(s) no longer in the run were not carried over: {', '.join(sorted(dropped))} "
             f"(they are still in {MERGED_BACKUP})")


# --- step 5: the person's entries -------------------------------------------------------------------------------------------
def _screened_codes(paths):
    for name in REVIEWERS:
        path = _reviewer_sheet_stem(paths, name).with_suffix(".csv")
        if path.is_file():
            codes = _codes_from_columns(sheets.read_sheet(path).columns)
            if codes:
                return codes
    try:
        return load_criteria()["codes"]
    except Exception:
        return []


# columns the code fills; a person's changes to them are ignored (and reported), never used
_CHECKED_COLUMNS = ("file_name", "agreement", "human_check", "check_reason", "suggested_decision", "A_decision",
                    "B_decision", "A_exclusion_code", "B_exclusion_code", "A_exclusion_page", "B_exclusion_page",
                    "A_screening_flags", "B_screening_flags", "A_status", "B_status")


def _allowed_flags(schema=None):
    """The screening-log flags allowed in an answer (the output schema's list; the plan's four flags if the schema has
    none)."""
    try:
        schema = schema if schema is not None else load_schema()
        return list(schema["properties"]["flags"]["items"]["enum"])
    except (KeyError, TypeError, ValueError, FileNotFoundError):
        return list(SCREENING_FLAGS)


def _parse_flags(text, allowed):
    """(flags in the allowed order, problems) from a "; "-separated text typed by a person (spaces or "-" may stand
    for "_", any letter case). "none" alone = no flag applies: ([], [])."""
    canon = {f.lower(): f for f in allowed}
    found, problems, none_typed = set(), [], False
    for part in re.split(r"[;,]", text or ""):
        key = re.sub(r"[\s-]+", "_", part.strip().lower())
        if not key:
            continue
        if key in canon:
            found.add(canon[key])
        elif key == NO_FLAGS:
            none_typed = True
        else:
            problems.append(f"human_flags {part.strip()!r} is not one of: {', '.join(allowed)} "
                            f"(or {NO_FLAGS} for no flag)")
    if none_typed and found:
        problems.append(f"human_flags has both {NO_FLAGS!r} and flags; write either the flags or {NO_FLAGS}")
    return [f for f in allowed if f in found], problems


def _reviewer_view(r, codes):
    """What the screening log needs from one reviewer's row ({} values when the reviewer has no usable answer)."""
    ok = r is not None and _text(r.get("status")) == "ok"
    get = (lambda c: _text(r.get(c))) if ok else (lambda c: "")
    return SimpleNamespace(ok=ok, decision=get("decision"), code=get("exclusion_code"), reason=get("exclusion_reason"),
                           page=get("exclusion_page"), note=get("partly_eligible_note"),
                           flags=[f.strip() for f in get("screening_flags").split(";") if f.strip()],
                           n_no=sum(1 for c in codes if get(c) == "no"),
                           criteria_version=_text(r.get("criteria_version")) if r is not None else "")


def _criteria_version_now():
    """The [criteria] version of the current criteria file ("" if it cannot be read)."""
    try:
        return load_criteria()["version"]
    except Exception:   # the log is still written; the version the reviewers recorded is used where there is one
        return ""


def _log_row(e, h, final, by, final_code, flags, va, vb, version_now):
    """One row of the screening log (FINAL_COLUMNS) plus near_miss_because, for one paper (review plan §9.6).
    final "pending": only the reviewers' columns, the flags and the person's notes are filled.

    The deciding reviewer is the one whose code equals first_failing_code (A first): its reason and page are used,
    else the person's note. Near miss (excluded papers only; this pipeline's rule): not_determinable among the flags;
    a reviewer whose code equals first_failing_code answered exactly one criterion "no"; a conflict; or a reviewer
    was unsure."""
    exclude, pending = final == "exclude", final == "pending"
    deciding = next((v for v in (va, vb) if exclude and final_code and v.ok and v.code == final_code), None)
    reason = deciding.reason if deciding else (h["human_notes"] if exclude else "")
    page = f"p. {deciding.page}" if deciding and deciding.page else ""
    note = ""
    if FLAG_PARTLY_ELIGIBLE in flags and not pending:
        order = ([deciding] if deciding else []) + [v for v in (va, vb) if v.decision == final] + [va, vb]
        note = next((v.note for v in order if v.note), "")
    because = []
    if exclude:
        if FLAG_NOT_DETERMINABLE in flags:
            because.append(NOT_DETERMINABLE_REASON)
        because += [f"reviewer {n} answered only one criterion 'no'" for n, v in (("A", va), ("B", vb))
                    if final_code and v.ok and v.code == final_code and v.n_no == 1]
        if e["agreement"] == "conflict":
            because.append("the reviewers disagreed")
        because += [f"reviewer {n} was unsure" for n, v in (("A", va), ("B", vb)) if v.decision == "unsure"]
    # the version the reviewers screened with (both, if they differ); else the criteria file's version now
    version = "; ".join(dict.fromkeys(v for v in (va.criteria_version, vb.criteria_version) if v)) or version_now
    return {"paper_id": e["paper_id"], "file_name": e["file_name"], "criteria_version": version,
            "screener_A_outcome": va.decision, "screener_A_code": va.code,
            "screener_B_outcome": vb.decision, "screener_B_code": vb.code,
            "final_outcome": final, "decided_by": by, "first_failing_code": final_code if exclude else "",
            "reason": reason, "page_section": page, "flags": "; ".join(flags), "partly_eligible_note": note,
            "near_miss": "" if pending else "yes" if because else "no", "notes": h["human_notes"],
            "agreement": e["agreement"], "human_check": e["human_check"], "check_reason": e["check_reason"],
            "near_miss_because": "; ".join(because)}


def _check_human_sheet(paths):
    """Each paper's final decision and its screening-log row: {"sheet", "exists", "n_rows", "n_need_human",
    "pending", "invalid", "ignored_edits", "rows"}.

    Only human_decision, human_exclusion_code, human_notes and human_flags are taken from the person's sheet (matched
    by paper_id). Everything else (agreement, human_check with the random sample, suggested_decision, the reviewers'
    decisions, codes, pages and flags) is computed again from the reviewer sheets, exactly as the merge does, so a
    change typed in those columns can never change the outcome; such changes are listed in "ignored_edits" as
    (paper_id, column)."""
    sheet = paths.screening_dir / MERGED_FILE
    result = {"sheet": sheet, "exists": sheet.exists(), "n_rows": 0, "n_need_human": 0, "pending": [], "invalid": [],
              "ignored_edits": [], "rows": []}
    if not sheet.exists():
        return result
    m = _compute_merge(paths, require_papers=False)
    codes = m.codes
    expected = {r["paper_id"]: r for r in m.rows}
    allowed = _allowed_flags()
    version_now = _criteria_version_now()
    df = _read_merged(sheet)
    _require_columns(df, sheet)
    canon = {c.lower(): c for c in codes}
    counts = Counter(_text(p) for p in df["paper_id"])
    typed, duplicated = {}, set()
    for i, r in enumerate(df.to_dict("records"), start=2):
        pid = _text(r.get("paper_id"))
        human = {c: _text(r.get(c)) for c in HUMAN_COLUMNS}
        if not pid:
            if any(human.values()):
                result["invalid"].append((f"(row {i})", "a row without a paper_id has entries; put them in the "
                                                        "paper's own row"))
            continue
        if counts[pid] > 1:
            if pid not in duplicated:
                result["invalid"].append((pid, f"the paper appears {counts[pid]} times in the sheet; keep one row"))
            duplicated.add(pid)
            continue
        if pid not in expected:
            result["invalid"].append((pid, "this paper_id is not one of the screened papers"))
            continue
        typed[pid] = human
        for col in _CHECKED_COLUMNS:
            if col in r and _text(r[col]) != _text(expected[pid][col]):
                result["ignored_edits"].append((pid, col))
    for pid in sorted(expected):
        e = expected[pid]
        if e["human_check"] == "yes":
            result["n_need_human"] += 1
        if pid in duplicated:
            continue
        if pid not in typed:
            result["invalid"].append((pid, "this paper's row is missing from the sheet; run the screening again to "
                                           "restore it (typed entries are kept)"))
            continue
        result["n_rows"] += 1
        h = typed[pid]
        problems = []
        decision_raw, code_raw = h["human_decision"], h["human_exclusion_code"]
        decision = decision_raw.lower()
        if decision not in ("", "include", "exclude"):
            problems.append(f"human_decision {decision_raw!r} is not include or exclude")
            decision = ""
        code = ""
        if code_raw:
            code = canon.get(code_raw.lower(), "")
            if not code:
                problems.append(f"human_exclusion_code {code_raw!r} is not a criterion code"
                                + (f" ({', '.join(codes)})" if codes else ""))
        human_flags, flag_problems = _parse_flags(h["human_flags"], allowed)
        problems += flag_problems
        if decision:
            final = decision
        elif e["human_check"] == "no" and e["suggested_decision"] in ("include", "exclude"):
            final = e["suggested_decision"]
        elif code and e["suggested_decision"] == "exclude" and _text(e["check_reason"]).startswith(CODE_CONFLICT_REASON):
            final = "exclude"   # both excluded for different criteria: the code the person typed settles the row
        else:
            final = "pending"
        # a person who typed a decision or an exclusion code decided (part of) the outcome
        by = "" if final == "pending" else DECIDED_BY_HUMAN if (decision or code_raw) else DECIDED_BY_REVIEWERS
        if code_raw and final == "include":
            problems.append("human_exclusion_code is filled but the decision is include (leave it empty for an "
                            "included paper)")
        if FLAG_NOT_DETERMINABLE in human_flags and final == "include":
            problems.append(f"human_flags has {FLAG_NOT_DETERMINABLE}, but the decision is include (a criterion that is "
                            f"{NOT_DETERMINABLE_REASON} is answered 'no', so the paper is excluded)")
        final_code = ""
        if final == "exclude":
            common = e["A_exclusion_code"] if (e["A_decision"] == e["B_decision"] == "exclude"
                                               and e["A_exclusion_code"] == e["B_exclusion_code"]) else ""
            final_code = code or common
        result["invalid"] += [(pid, p) for p in problems]
        if final == "pending" and not problems:
            result["pending"].append(pid)
        va, vb = _reviewer_view(m.a_rows.get(pid), codes), _reviewer_view(m.b_rows.get(pid), codes)
        # human_flags if filled ("none" = no flag), else the union of both reviewers' flags, in the schema's order;
        # not_determinable is left out for an included paper: it comes from a reviewer that excluded the paper, and
        # "not determinable" means "no", i.e. exclude (design record §7.1)
        if h["human_flags"]:
            flags = human_flags
        else:
            flags = [f for f in allowed if f in set(va.flags) | set(vb.flags)
                     and not (f == FLAG_NOT_DETERMINABLE and final == "include")]
        result["rows"].append(_log_row(e, h, final, by, final_code, flags, va, vb, version_now))
    return result


def _ignored_edits_text(edits):
    by_paper = {}
    for pid, col in edits:
        by_paper.setdefault(pid, []).append(col)
    return ", ".join(f"{pid} ({', '.join(cols)})" for pid, cols in by_paper.items())


def human_sheet_status(out_root=None):
    """Where the human check stands: {"sheet": Path, "exists": bool, "n_rows", "n_need_human", "pending": [ids],
    "invalid": [(id, problem)], "ignored_edits": [(id, column)], "complete": bool}. complete = the sheet exists, no
    row is pending, nothing invalid. ignored_edits: changes typed in columns that are not for the person (they are
    ignored: those values are always computed from the reviewer sheets)."""
    paths = rs.run_paths(out_root)
    r = _check_human_sheet(paths)
    r.pop("rows")
    r["complete"] = r["exists"] and not r["pending"] and not r["invalid"]
    return r


def _problem_message(sheet, invalid, pending, allow_pending):
    lines = []
    if invalid:
        lines.append(f"Some entries in {_rel(sheet)} cannot be used:")
        lines += [f"  - {pid}: {problem}" for pid, problem in invalid]
        lines.append("Fix them, save the file, and run finalize again.")
    if pending and not allow_pending:
        lines.append(f"{len(pending)} row(s) still need a person's decision (human_check = yes and human_decision "
                     f"empty): {', '.join(pending)}")
        lines.append(f"Type include or exclude in human_decision for these rows in {_rel(sheet)}, save the file, and run "
                     f"finalize again (or finalize with --allow-pending to leave them out for now).")
    return "\n".join(lines)


# --- step 6: final decisions ------------------------------------------------------------------------------------------------
def _copy_included_pdfs(paths, included):
    """Make paths.included_pdf_dir hold exactly the PDFs of the included papers (exact copies, sha256 checked) and
    write manifest.csv. Returns the manifest rows."""
    dest = paths.included_pdf_dir
    papers = {r["paper_id"]: r for r in _read_papers(paths).to_dict("records")}
    unknown = [pid for pid in included if pid not in papers]
    if unknown:
        raise ValueError(f"No record of which PDF was screened for: {', '.join(unknown)} ({PAPERS_FILE}); run the "
                         f"screening again.")
    sources = {pid: _from_rel(papers[pid]["source_path"]) for pid in included}
    for pid, src in sources.items():
        if src.parent.resolve() == dest.resolve():
            raise ValueError(f"The folder for included PDFs ({_rel(dest)}) is the folder the PDFs are read from; "
                             f"choose another included_pdf_folder in config.toml.")
        if not src.is_file():
            raise FileNotFoundError(f"The PDF screened for {pid} is no longer there: {src}")
    changed = []
    sha = {}
    for pid, src in sources.items():
        sha[pid] = _sha256_file(src)
        recorded = _text(papers[pid].get("source_sha256"))
        if recorded and recorded != sha[pid]:
            changed.append(f"{pid} ({_rel(src)})")
    if changed:
        raise ValueError(f"These PDFs changed after they were screened: {', '.join(changed)}. Run the screening again "
                         f"so the decisions are made on the current files.")
    dest.mkdir(parents=True, exist_ok=True)
    wanted = {src.name: pid for pid, src in sources.items()}
    for f in sorted(dest.iterdir()):
        if f.is_file() and f.name.endswith(".part"):
            f.unlink()
        elif f.is_file() and f.suffix.lower() == ".pdf" and f.name not in wanted:
            f.unlink()
            _log(paths, "pdf_removed", path=f, reason="no longer included")
    manifest = []
    for pid in sorted(sources):
        src = sources[pid]
        target = dest / src.name
        if not (target.is_file() and _sha256_file(target) == sha[pid]):
            part = target.with_name(target.name + ".part")
            shutil.copyfile(src, part)
            if _sha256_file(part) != sha[pid]:
                part.unlink()
                raise OSError(f"The copy of {src} is not identical to the original (sha256 differs); nothing was "
                              f"replaced. Check the disk and run finalize again.")
            os.replace(part, target)
            _log(paths, "pdf_copied", paper_id=pid, source=_rel(src), target=target, sha256=sha[pid])
        if _sha256_file(target) != sha[pid]:
            raise OSError(f"{target} is not identical to {src} (sha256 differs)")
        manifest.append({"paper_id": pid, "source_path": _rel(src), "sha256": sha[pid]})
    written = sheets.write_sheet(pd.DataFrame(manifest, columns=["paper_id", "source_path", "sha256"]),
                                 dest / Path(MANIFEST_FILE).stem, formats=("csv",))
    _log(paths, "manifest_written", path=written[0], n_pdfs=len(manifest))
    return manifest


def _summary(rows, codes, flags_order):
    df = pd.DataFrame(rows)
    out = [{"measure": "papers", "value": "all", "n": len(df)}]

    def counts(measure, series, order):
        c = Counter(series)
        for v in [*order, *sorted(set(c) - set(order))]:
            if c.get(v):
                out.append({"measure": measure, "value": v or "(none given)", "n": c[v]})

    if len(df):
        excluded = df[df["final_outcome"] == "exclude"]
        counts("final_outcome", df["final_outcome"], ["include", "exclude", "pending"])
        counts("first_failing_code", excluded["first_failing_code"], codes)
        counts("near_miss", excluded["near_miss"], ["yes", "no"])
        counts("flags", [f.strip() for v in df["flags"] for f in v.split(";") if f.strip()], flags_order)
        counts("decided_by", df["decided_by"].replace("", "(pending)"), [DECIDED_BY_HUMAN, DECIDED_BY_REVIEWERS])
        counts("agreement", df["agreement"], ["agree", "conflict", "incomplete"])
        counts("human_check", df["human_check"], ["yes", "no"])
        counts("screener_A_outcome", df["screener_A_outcome"].replace("", "(no decision)"), list(DECISIONS))
        counts("screener_B_outcome", df["screener_B_outcome"].replace("", "(no decision)"), list(DECISIONS))
    return pd.DataFrame(out, columns=["measure", "value", "n"])


# --- agreement (plain code) ----------------------------------------------------------------------------------------------
def percent_agreement(pairs):
    """Share of pairs (rating 1, rating 2) that are equal (0.9 = 90%); None if there are no pairs."""
    return sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None


def cohen_kappa(pairs):
    """Cohen's kappa of two ratings per item, pairs = [(rating 1, rating 2), ...]: (po - pe) / (1 - pe), where po is the
    observed agreement and pe the agreement expected by chance from each rater's own shares. None when it is not
    defined: no pairs, or pe = 1 (both raters always gave one and the same category)."""
    n = len(pairs)
    if not n:
        return None
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[k] * second[k] for k in set(first) | set(second))   # = pe * n * n, kept as a whole number
    if chance == n * n:
        return None
    po, pe = percent_agreement(pairs), chance / (n * n)
    return (po - pe) / (1 - pe)


def _share(numerator, denominator):
    return numerator / denominator if denominator else None


def _shown_number(value):
    return "n/a" if value is None else round(value, 4)


AGREEMENT_COLUMNS = ["comparison", "decisions", "n", "agreement", "kappa", "sensitivity_include", "specificity", "note"]


def agreement_table(rows, a_rows, b_rows):
    """screening_agreement.csv: A vs B (on the 3 decisions, and on include/exclude only), and each reviewer vs the
    final decision (sensitivity for includes, specificity, agreement, kappa; unsure counts as "not include" for
    sensitivity and specificity). Only papers where the reviewer(s) answered (status ok) and, against the final
    decision, papers that are not pending."""
    def decision(r):
        return _text(r.get("decision")) if r is not None and _text(r.get("status")) == "ok" else ""

    ids = sorted(r["paper_id"] for r in rows)
    final = {r["paper_id"]: r["final_outcome"] for r in rows}
    out = []
    both = [(decision(a_rows.get(p)), decision(b_rows.get(p))) for p in ids]
    both = [(a, b) for a, b in both if a and b]
    two = [(a, b) for a, b in both if a in ("include", "exclude") and b in ("include", "exclude")]
    out.append({"comparison": "A vs B", "decisions": "include / exclude / unsure", "n": len(both),
                "agreement": _shown_number(percent_agreement(both)), "kappa": _shown_number(cohen_kappa(both)),
                "sensitivity_include": "", "specificity": "",
                "note": "papers that both reviewers screened (status ok)"})
    out.append({"comparison": "A vs B", "decisions": "include / exclude only", "n": len(two),
                "agreement": _shown_number(percent_agreement(two)), "kappa": _shown_number(cohen_kappa(two)),
                "sensitivity_include": "", "specificity": "",
                "note": "papers where both reviewers decided include or exclude (no unsure)"})
    for name, reviewer_rows in (("A", a_rows), ("B", b_rows)):
        pairs = [(decision(reviewer_rows.get(p)), final[p]) for p in ids if final[p] in ("include", "exclude")]
        pairs = [(d, f) for d, f in pairs if d]
        final_include = [d for d, f in pairs if f == "include"]
        final_exclude = [d for d, f in pairs if f == "exclude"]
        out.append({"comparison": f"{name} vs final", "decisions": "reviewer include / exclude / unsure vs final "
                                                                    "include / exclude",
                    "n": len(pairs), "agreement": _shown_number(percent_agreement(pairs)),
                    "kappa": _shown_number(cohen_kappa(pairs)),
                    "sensitivity_include": _shown_number(_share(final_include.count("include"), len(final_include))),
                    "specificity": _shown_number(_share(sum(1 for d in final_exclude if d != "include"),
                                                        len(final_exclude))),
                    "note": "unsure counts as not include for sensitivity and specificity; papers the reviewer "
                            "could not screen, and pending papers, are left out"})
    # how often the two reviewers exclude for the same first criterion (the flow-diagram code)
    codes = [(_text(a_rows[p].get("exclusion_code")), _text(b_rows[p].get("exclusion_code"))) for p in ids
             if decision(a_rows.get(p)) == "exclude" and decision(b_rows.get(p)) == "exclude"]
    same = sum(1 for a, b in codes if a == b)
    out.append({"comparison": "A vs B", "decisions": "exclusion code, when both exclude", "n": len(codes),
                "agreement": _shown_number(_share(same, len(codes))), "kappa": "", "sensitivity_include": "",
                "specificity": "", "note": "the same first failing code; the others go to a person for the code"})
    # the random check of agreed decisions as an error estimate for the agreed decisions nobody checked
    for kind in ("include", "exclude"):
        checked = [r for r in rows if SAMPLED_REASON in _text(r.get("check_reason"))
                   and r["final_outcome"] in ("include", "exclude") and _text(r.get("screener_A_outcome")) == kind]
        wrong = sum(1 for r in checked if r["final_outcome"] != kind)
        unchecked = sum(1 for r in rows if _text(r.get("agreement")) == "agree" and _text(r.get("human_check")) == "no"
                        and r["final_outcome"] == kind)
        ci = wilson_interval(wrong, len(checked))
        upper = (1 - 0.05 ** (1 / len(checked))) if checked and not wrong else (ci[1] if ci else None)
        out.append({"comparison": f"random check of agreed {kind}s", "decisions": f"agreed {kind} vs the person",
                    "n": len(checked), "agreement": _shown_number(_share(len(checked) - wrong, len(checked))),
                    "kappa": "", "sensitivity_include": "", "specificity": "",
                    "note": (f"{wrong} of {len(checked)} overturned (the seeded draw, including drawn papers a "
                             f"person checked for another reason); upper 95% bound of the error rate "
                             f"{_shown_number(upper)} (exact when 0 overturned, else Wilson), so at most about "
                             f"{round(upper * unchecked) if upper is not None else 'n/a'} of the {unchecked} unchecked "
                             f"agreed {kind}s may be wrong")})
    return pd.DataFrame(out, columns=AGREEMENT_COLUMNS)


KEYWORD_CHECK_FILE = "screening_keyword_check.csv"
_DL_TERMS = re.compile(r"\b(?:deep[- ]learning|neural networks?|convolutional|cnns?|u-?net\w*|yolo\w*|r-cnn|"
                       r"resnet\w*|resnext\w*|convnext\w*|vgg\w*|densenet\w*|efficientnet\w*|mobilenet\w*|"
                       r"inception\w*|xception|alexnet|googlenet|squeezenet|shufflenet|darknet\w*|retinanet|detr|"
                       r"deeplab\w*|stardist|cellpose|mask r-cnn|transformers?|vit|swin|lstm|autoencoders?|gans?|"
                       r"pytorch|tensorflow|keras)\b", re.I)


def keyword_check(rows, text_dir):
    """screening_keyword_check.csv: for every paper, how often the text the reviewers read (without the reference
    list) uses deep-learning terms (network names, "neural network", frameworks such as PyTorch): a cheap
    cross-check of the screening, independent of the AI. Papers excluded under E7 (no neural network) whose text
    uses such terms 10 times or more, and included papers whose text uses them fewer than 3 times, are marked for a
    person to look at. A hint only; it never changes a decision."""
    out = []
    for r in rows:
        path = Path(text_dir) / f"{r['paper_id']}.md"
        try:   # the text the reviewers read: the reference list after the cut mark is not counted
            n = len(_DL_TERMS.findall(path.read_text(encoding="utf-8").split(p2t.MODEL_TEXT_ENDS)[0]))
        except OSError:
            n = None
        hint = ""
        if n is not None and r["final_outcome"] == "exclude" and r.get("first_failing_code") == "E7" and n >= 10:
            hint = f"excluded as having no neural network (E7), but the text uses deep-learning terms {n} times"
        elif n is not None and r["final_outcome"] == "include" and n < 3:
            hint = f"included, but the text uses deep-learning terms only {n} time{'' if n == 1 else 's'}"
        out.append({"paper_id": r["paper_id"], "final_outcome": r["final_outcome"],
                    "first_failing_code": r.get("first_failing_code", ""), "dl_terms": "" if n is None else n,
                    "check_hint": hint})
    return pd.DataFrame(out, columns=["paper_id", "final_outcome", "first_failing_code", "dl_terms", "check_hint"])


def finalize_screening(out_root=None, *, allow_pending=False):
    """After the human check: the final decision for every paper, the counts, and the included PDFs.

    Stops (HumanCheckNeeded, naming the rows) if an entry cannot be used, or if rows still need a decision
    (unless allow_pending=True: then they are listed as pending and left out of the included folder).
    Writes the screening log (screening_final, review plan §9.6), screening_summary.csv, screening_near_misses.csv and
    screening_agreement.csv. Excluded papers without a first_failing_code are listed (warning, event
    "exclusions_without_code"), not refused. Returns {"included": [ids], "excluded": [ids], "pending": [ids],
    "pdf_dir": Path, "final_sheet": Path, "summary": Path, "manifest": Path, "near_misses": Path, "near_miss_ids": [ids],
    "agreement": Path, "excluded_without_code": [ids], "mock", "ignored_edits"}."""
    paths = rs.run_paths(out_root)
    check = _check_human_sheet(paths)
    sheet = check["sheet"]
    if not check["exists"]:
        raise FileNotFoundError(f"The sheet for the human check is missing ({_rel(sheet)}): run the screening first.")
    if check["ignored_edits"]:
        _log(paths, "human_sheet_edits_ignored", edits=check["ignored_edits"])
        _say(f"WARNING: changes in columns that are not for the person were ignored (they are computed from the "
             f"reviewer sheets; only human_decision, human_exclusion_code, human_notes and human_flags are read): "
             f"{_ignored_edits_text(check['ignored_edits'])}")
    if check["invalid"] or (check["pending"] and not allow_pending):
        _log(paths, "human_sheet_problems", invalid=check["invalid"], pending=check["pending"],
             allow_pending=allow_pending)
        raise HumanCheckNeeded(_problem_message(sheet, check["invalid"], check["pending"], allow_pending),
                               pending=check["pending"], invalid=check["invalid"])
    rows = sorted(check["rows"], key=lambda r: r["paper_id"])
    final = pd.DataFrame([{c: r[c] for c in FINAL_COLUMNS} for r in rows], columns=FINAL_COLUMNS)
    mock = _is_mock(paths)
    note = "\n".join(([MOCK_NOTE, ""] if mock else []) + [
        "The screening log (review plan §9.6): one row per paper.",
        "screener_A/B_outcome and _code: each AI reviewer's decision and exclusion code (empty if it could not screen the "
        "paper). final_outcome: include / exclude (pending: no decision yet, finalized with --allow-pending).",
        f"decided_by: {DECIDED_BY_HUMAN} (a decision or an exclusion code typed in {MERGED_FILE}) | "
        f"{DECIDED_BY_REVIEWERS} (both AI reviewers made the same decision and no person check was needed).",
        "first_failing_code: the person's code if given, else the reviewers' code if both excluded for the same "
        "criterion. reason / page_section: that criterion's reason and page from a reviewer with that code (A first), "
        "else the person's note.",
        f"flags: human_flags if typed ({NO_FLAGS} = no flag), else the union of both reviewers' flags "
        f"({FLAG_NOT_DETERMINABLE} only for excluded papers). partly_eligible_note: the deciding reviewer's note when "
        "partly_eligible is a flag.",
        "near_miss (excluded papers): yes when not_determinable is a flag, or a reviewer whose code is "
        "first_failing_code answered only one criterion 'no', or the reviewers disagreed, or one was unsure (this "
        f"pipeline's rule; the reasons are in {NEAR_MISS_FILE}).",
        f"criteria_version: the version the reviewers screened with. Agreement measures: {AGREEMENT_FILE}.",
        f"made by pipeline code {rs.code_fingerprint()}"])
    colours = [{"include": "green", "pending": "yellow"}.get(d) for d in final["final_outcome"]]
    written = sheets.write_sheet(final, paths.screening_dir / FINAL_STEM, row_colours=colours, note=note,
                                 sheet_name="final", wrap_columns=("reason", "notes", "partly_eligible_note",
                                                                   "check_reason", "flags"))
    _log(paths, "sheet_written", sheet=FINAL_STEM, files=[str(p) for p in written], n_rows=len(final))
    m = _compute_merge(paths, require_papers=False)
    summary = sheets.write_sheet(_summary(rows, m.codes, _allowed_flags()),
                                 paths.screening_dir / Path(SUMMARY_FILE).stem, formats=("csv",))[0]
    _log(paths, "sheet_written", sheet=Path(SUMMARY_FILE).stem, path=summary)
    near = pd.DataFrame([{c: r[c] for c in NEAR_MISS_COLUMNS} for r in rows
                         if r["final_outcome"] == "exclude" and r["near_miss"] == "yes"], columns=NEAR_MISS_COLUMNS)
    near_path = sheets.write_sheet(near, paths.screening_dir / Path(NEAR_MISS_FILE).stem, formats=("csv",))[0]
    _log(paths, "sheet_written", sheet=Path(NEAR_MISS_FILE).stem, path=near_path, n_rows=len(near))
    agreement_path = sheets.write_sheet(agreement_table(rows, m.a_rows, m.b_rows),
                                        paths.screening_dir / Path(AGREEMENT_FILE).stem, formats=("csv",))[0]
    _log(paths, "sheet_written", sheet=Path(AGREEMENT_FILE).stem, path=agreement_path)
    kw = keyword_check(rows, paths.text_dir)
    kw_path = sheets.write_sheet(kw, paths.screening_dir / Path(KEYWORD_CHECK_FILE).stem, formats=("csv",))[0]
    _log(paths, "sheet_written", sheet=Path(KEYWORD_CHECK_FILE).stem, path=kw_path,
         n_hints=int((kw["check_hint"] != "").sum()))
    included = [r["paper_id"] for r in rows if r["final_outcome"] == "include"]
    excluded = [r["paper_id"] for r in rows if r["final_outcome"] == "exclude"]
    pending = [r["paper_id"] for r in rows if r["final_outcome"] == "pending"]
    # the screening log needs the first failing code of every exclusion (§9.6, the flow diagram): list the gaps
    no_code = [r["paper_id"] for r in rows if r["final_outcome"] == "exclude" and not r["first_failing_code"]]
    if no_code:
        _log(paths, "exclusions_without_code", paper_ids=no_code)
        _say(f"WARNING: {len(no_code)} excluded paper(s) have no first_failing_code (the reviewers did not exclude them "
             f"for the same criterion, and no human_exclusion_code was typed): {', '.join(no_code)}. The flow diagram "
             f"counts them as '(none given)'. Type the code in human_exclusion_code in {MERGED_FILE} and finalize again.")
    _copy_included_pdfs(paths, included)
    _log(paths, "screening_finalized", n_included=len(included), n_excluded=len(excluded), pending=pending)
    return {"included": included, "excluded": excluded, "pending": pending, "pdf_dir": paths.included_pdf_dir,
            "final_sheet": paths.screening_dir / f"{FINAL_STEM}.xlsx", "summary": summary,
            "manifest": paths.included_pdf_dir / MANIFEST_FILE, "mock": mock, "ignored_edits": check["ignored_edits"],
            "near_misses": near_path, "near_miss_ids": list(near["paper_id"]), "agreement": agreement_path,
            "excluded_without_code": no_code}


# --- validation against a person's blind screening (decision D80) ------------------------------------------------------
TO_PERSON = "to a person"
VALIDATION_COLUMNS = ["screener", "n", "n_reference_include", "n_reference_exclude", "sensitivity_include",
                      "sensitivity_ci95", "specificity", "agreement", "agreement_ci95", "kappa",
                      "n_unsure_or_to_person", "missed_includes", "not_compared",
                      "min_sensitivity", "min_agreement", "result", "in_reference_not_screened",
                      "screened_not_in_reference"]


def _read_reference(path):
    """{paper_id: "include" | "exclude"} from the reference file (columns paper_id, decision); every problem is listed."""
    if not path.is_file():
        raise FileNotFoundError(f"Reference file not found: {path}")
    df = sheets.read_sheet(path)
    missing = [c for c in ("paper_id", "decision") if c not in df.columns]
    if missing:
        raise ValueError(f"The reference file {path.name} has no column(s) {missing}; it needs paper_id and decision "
                         f"(include or exclude). Its columns are: {list(df.columns)}")
    ref, problems = {}, []
    for i, r in enumerate(df.to_dict("records"), start=2):
        pid, decision = _text(r["paper_id"]), _text(r["decision"]).lower()
        if not pid:
            if decision:
                problems.append(f"row {i}: a decision without a paper_id")
            continue
        if decision not in ("include", "exclude"):
            problems.append(f"{pid} (row {i}): decision {r['decision']!r} is not include or exclude")
        elif pid in ref:
            problems.append(f"{pid} (row {i}): the paper appears more than once")
        else:
            ref[pid] = decision
    if problems:
        raise ValueError(f"Problems in the reference file {path.name}:\n  - " + "\n  - ".join(problems))
    return ref


def wilson_interval(k, n, z=1.959964):
    """The Wilson score interval (95% by default) for k successes in n trials, as (low, high); None if n = 0.
    Used for the validation measures because the validation set is small (about 40 papers, D80)."""
    if not n:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _ci_text(k, n):
    ci = wilson_interval(k, n)
    return f"{ci[0]:.2f}-{ci[1]:.2f}" if ci else "n/a"


def _validation_row(screener, pairs, not_compared, min_sensitivity, min_agreement):
    ref_include = [ai for ref, ai in pairs if ref == "include"]
    ref_exclude = [ai for ref, ai in pairs if ref == "exclude"]
    sensitivity = _share(ref_include.count("include"), len(ref_include))
    specificity = _share(sum(1 for ai in ref_exclude if ai != "include"), len(ref_exclude))
    agreement = percent_agreement(pairs)
    passed = (sensitivity is not None and agreement is not None
              and sensitivity >= min_sensitivity - 1e-9 and agreement >= min_agreement - 1e-9)
    return {"screener": screener, "n": len(pairs), "n_reference_include": len(ref_include),
            "n_reference_exclude": len(ref_exclude), "sensitivity_include": _shown_number(sensitivity),
            "sensitivity_ci95": _ci_text(ref_include.count("include"), len(ref_include)),
            "specificity": _shown_number(specificity), "agreement": _shown_number(agreement),
            "agreement_ci95": _ci_text(sum(1 for ref, ai in pairs if ref == ai), len(pairs)),
            "kappa": _shown_number(cohen_kappa(pairs)),
            "n_unsure_or_to_person": sum(1 for _, ai in pairs if ai in ("unsure", TO_PERSON)),
            "missed_includes": "", "not_compared": "; ".join(not_compared), "min_sensitivity": min_sensitivity,
            "min_agreement": min_agreement, "result": "PASS" if passed else "FAIL"}


def validation_report(out_root=None, reference_csv=None):
    """Compare the AI screening of this run with a person's blind screening of the same papers (decision D80) and
    write screening_validation.csv and screening_validation.md.

    reference_csv: a CSV or xlsx with the columns paper_id and decision (include / exclude); None = the configured
    [screening_validation] reference_file (a relative path, given or configured, is read from the pipeline folder).
    Needs the two reviewer sheets of out_root (not the human check). Compared: reviewer A,
    reviewer B, and the AI consensus (the agreed decision; conflicts, unsure and failed papers count as "to a person").
    Measures: sensitivity for includes (AI include / reference include; unsure and "to a person" count as not
    include), specificity, agreement (the same decision), Cohen's kappa, n; PASS when sensitivity >= min_sensitivity
    and agreement >= min_agreement. Papers missing on either side are listed, never guessed; a reviewer's failed
    papers are listed as not compared for that reviewer.
    Returns {"csv", "md", "results": {screener: row}, "passed": {screener: bool}, "missing_in_screening",
             "missing_in_reference"}."""
    paths = rs.run_paths(out_root)
    sv = rs.section("screening_validation")
    chosen = reference_csv or sv["reference_file"]
    if not chosen:
        raise ValueError("No reference file: set [screening_validation] reference_file in config.toml, or give one "
                         "(--reference FILE): a CSV with the columns paper_id and decision (include / exclude), "
                         "screened by a person who did not see the AI's answers.")
    ref_path = Path(chosen) if Path(chosen).is_absolute() else (PIPELINE_DIR / chosen).resolve()
    reference = _read_reference(ref_path)
    m = _compute_merge(paths, require_papers=False)
    merged = {r["paper_id"]: r for r in m.rows}
    common = sorted(set(reference) & set(merged))
    missing_in_screening = sorted(set(reference) - set(merged))
    missing_in_reference = sorted(set(merged) - set(reference))
    min_s, min_a = sv["min_sensitivity"], sv["min_agreement"]
    results = {}
    for name, rows in (("A", m.a_rows), ("B", m.b_rows)):
        pairs, not_compared, missed = [], [], []
        for pid in common:
            r = rows.get(pid)
            status = _text(r.get("status")) if r is not None else "missing"
            if status != "ok":
                not_compared.append(f"{pid} ({status})")
                continue
            pairs.append((reference[pid], _text(r.get("decision"))))
            if reference[pid] == "include" and pairs[-1][1] == "exclude":
                missed.append(pid)
        results[name] = _validation_row(f"reviewer {name}", pairs, not_compared, min_s, min_a)
        results[name]["missed_includes"] = ", ".join(missed)
    pairs, missed = [], []
    for pid in common:
        e = merged[pid]
        ai = e["suggested_decision"] if e["agreement"] == "agree" and e["suggested_decision"] else TO_PERSON
        pairs.append((reference[pid], ai))
        if reference[pid] == "include" and ai == "exclude":
            missed.append(pid)
    results["consensus"] = _validation_row("AI consensus", pairs, [], min_s, min_a)
    results["consensus"]["missed_includes"] = ", ".join(missed)
    for r in results.values():      # the same on every row, so the CSV alone shows what was not compared
        r.update(in_reference_not_screened=", ".join(missing_in_screening),
                 screened_not_in_reference=", ".join(missing_in_reference))
    df = pd.DataFrame(list(results.values()), columns=VALIDATION_COLUMNS)
    csv_path = sheets.write_sheet(df, paths.screening_dir / VALIDATION_STEM, formats=("csv",))[0]
    md_path = paths.screening_dir / f"{VALIDATION_STEM}.md"
    lines = ([f"**{MOCK_NOTE}**", ""] if m.mock else []) + [
        "# Validation of the AI screening against a person's blind screening",
        "",
        f"- Reference: `{_rel(ref_path)}` ({len(reference)} papers; {sum(1 for d in reference.values() if d == 'include')} "
        f"include, {sum(1 for d in reference.values() if d == 'exclude')} exclude)",
        f"- Screening run: `{_rel(paths.out_root)}` ({len(merged)} papers); compared: {len(common)} papers",
        f"- Thresholds ([screening_validation]): sensitivity for includes >= {min_s}, agreement >= {min_a}",
        f"- Made {_now()} by pipeline code {rs.code_fingerprint()}",
        "",
        "| Screener | n | Sensitivity (includes) [95% CI] | Specificity | Agreement [95% CI] | Kappa | Unsure / to a person | Result |",
        "|---|---|---|---|---|---|---|---|"]
    for r in results.values():
        lines.append(f"| {r['screener']} | {r['n']} | {r['sensitivity_include']} [{r['sensitivity_ci95']}] | "
                     f"{r['specificity']} | {r['agreement']} [{r['agreement_ci95']}] | {r['kappa']} | "
                     f"{r['n_unsure_or_to_person']} | **{r['result']}** |")
    lines += ["",
              "95% CI = Wilson score interval; the validation set is small, so read PASS together with the lower "
              "bound (PASS itself follows D80: the point values against the thresholds). "
              "Sensitivity = the AI's includes among the person's includes (unsure and \"to a person\" count as not "
              "include). Specificity = the AI's non-includes among the person's excludes. Agreement = the same decision. "
              "Kappa = Cohen's kappa ((po - pe) / (1 - pe); n/a when pe = 1). The AI consensus is the reviewers' agreed "
              "decision; conflicts, unsure answers and failed papers count as \"to a person\". PASS = sensitivity >= "
              f"{min_s} and agreement >= {min_a}; a measure that cannot be computed (n/a) gives FAIL.",
              ""]
    for r in results.values():
        if r["missed_includes"]:
            lines.append(f"- {r['screener']}: excluded although the person included: {r['missed_includes']}")
        if r["not_compared"]:
            lines.append(f"- {r['screener']}: not compared (no usable answer): {r['not_compared']}")
    lines += [f"- In the reference but not screened in this run: {', '.join(missing_in_screening) or 'none'}",
              f"- Screened in this run but not in the reference: {len(missing_in_reference)} paper(s)"
              + (f" (the validation set is a sample; e.g. {', '.join(missing_in_reference[:10])}, ...)"
                 if len(missing_in_reference) > 10 else f": {', '.join(missing_in_reference) or 'none'}"), ""]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = md_path.with_name(f".{md_path.name}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, md_path)
    _log(paths, "validation_report_written", csv=csv_path, md=md_path, reference=_rel(ref_path),
         results={k: v["result"] for k, v in results.items()}, missing_in_screening=missing_in_screening,
         missing_in_reference=missing_in_reference)
    return {"csv": csv_path, "md": md_path, "results": results,
            "passed": {k: v["result"] == "PASS" for k, v in results.items()},
            "missing_in_screening": missing_in_screening, "missing_in_reference": missing_in_reference}
