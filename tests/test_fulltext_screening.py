"""Tests for helpers/screening/fulltext_screening.py and its command line, main.py screening (helpers/screening/screening_cli.py; stage 3: full-text screening).

Everything is synthetic and stays in tmp_path: PDFs built with PyMuPDF (including a text file with a .pdf name
and a picture-only PDF), small criteria and prompt files written here (so the tests never depend on the review's
real criteria or prompt; the module reads them through fulltext_screening.settings_files, which the tests
replace), and the mock AI provider (no network, no key). Every run names its output folder explicitly; the
real output/ folder is never used. Thresholds come from config.toml, except where a test changes one on purpose
(through the `override` fixture).
"""
import hashlib
import json
import os
import random
import shutil
import stat
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pandas as pd
import pytest

import fulltext_screening as fts
import llm_client
import review_settings as rs
import run_log
import sheets
from conftest import PIPELINE_DIR, make_pdf, standard_paper

CRITERIA_TOML = '''
[review]
title    = "A synthetic test review"
question = "Do the synthetic papers pass the synthetic criteria?"
context  = "Only for tests."

[criteria]
version      = "9.9"
how_to_apply = "Answer every criterion, in order."

[[criterion]]
code     = "C1"
name     = "First"
question = "Is the first condition met?"
yes_when = "It is met."
no_when  = "It is not met."
rules    = ""

[[criterion]]
code     = "C2"
name     = "Second"
question = "Is the second condition met?"
yes_when = "It is met."
no_when  = "It is not met."
rules    = "A rule for C2."

[[criterion]]
code     = "C3"
name     = "Third"
question = "Is the third condition met?"
yes_when = "It is met."
no_when  = "It is not met."
'''

PROMPT_MD = '''# A synthetic prompt for tests (this comment is not sent)
[[SYSTEM]]
You screen papers for "{{review_title}}" (criteria version {{criteria_version}}).
{{how_to_apply}}

{{criteria}}

Answer with one JSON object that follows this schema:
{{output_schema}}
[[USER]]
Question: {{review_question}} Context: {{review_context}} Codes: {{criteria_codes}}.
Paper {{paper_id}}:
{{paper_text}}
'''

CODES = ["C1", "C2", "C3"]
AI = rs.section("ai_calls")
FS = rs.section("fulltext_screening")


# --- fixtures and helpers --------------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def templates(tmp_path_factory):
    """Synthetic PDFs, built once: P01-P12 plain papers, BAD.pdf (a text file with a .pdf name), IMG.pdf (a page
    that is only a picture: no text layer)."""
    d = tmp_path_factory.mktemp("pdf_templates")
    for i in range(1, 13):
        make_pdf(d / f"P{i:02d}.pdf", standard_paper(body_chars=2400, n_refs=10, seed=i))
    (d / "BAD.pdf").write_text("This is not a PDF, only text saved with a .pdf name.\n", encoding="utf-8")
    make_pdf(d / "IMG.pdf", [""], images=(1,))
    return d


@pytest.fixture
def stage(tmp_path, monkeypatch, templates):
    """Synthetic settings files (criteria + prompt; the real output schema), no simulated failures, and the test
    folders. st.pdfs(*names) copies template PDFs into the input folder."""
    sdir = tmp_path / "settings"
    sdir.mkdir()
    (sdir / "criteria.toml").write_text(CRITERIA_TOML, encoding="utf-8")
    (sdir / "prompt.md").write_text(PROMPT_MD, encoding="utf-8")
    files = {"criteria": sdir / "criteria.toml", "prompt": sdir / "prompt.md",
             "schema": rs.settings_path(FS["screening_schema_file"])}
    monkeypatch.setattr(fts, "settings_files", lambda: dict(files))
    monkeypatch.setenv("MOCK_FAILURES", "")
    st = SimpleNamespace(files=files, pdf=tmp_path / "pdfs", out=tmp_path / "out", root=tmp_path)
    st.paths = rs.run_paths(st.out)

    def pdfs(*names, folder=None):
        folder = folder or st.pdf
        folder.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(templates / f"{n}.pdf", folder / f"{n}.pdf")
    st.pdfs = pdfs
    return st


@pytest.fixture
def override(monkeypatch):
    """override("ai_calls", max_input_tokens=10): run with other values for some config.toml settings."""
    real = rs.section
    changes = {}

    def fake(name, path=rs.CONFIG_FILE):
        values = real(name, path)
        values.update(changes.get(name, {}))
        return values
    monkeypatch.setattr(rs, "section", fake)

    def _set(section, **values):
        changes.setdefault(section, {}).update(values)
    return _set


def screen(st, **kw):
    kw.setdefault("mock", True)
    return fts.run_screening(pdf_dir=st.pdf, out_root=st.out, **kw)


def api_log(st):
    return llm_client.read_call_log(st.paths.api_log)


def reviewer_sheet(st, name):
    return {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / f"reviewer_{name}.csv").to_dict("records")}


def merged(st):
    return sheets.read_sheet(st.paths.screening_dir / fts.MERGED_FILE, fts.MERGED_TAB)


def merged_rows(st):
    return {r["paper_id"]: r for r in merged(st).to_dict("records")}


def quote_from(text):
    """(quote, page): the start of the first long line of the paper text."""
    page = None
    for line in text.splitlines():
        if line.startswith("=== PAGE "):
            page = int(line.split()[2])
        elif page and len(line) > 40:
            return line[:60].strip(), page
    return "", None


def scripted(plan, default="include"):
    """A replacement for fts.mock_answer. plan = {paper_id: {"A": spec, "B": spec}}, spec = "include",
    "exclude:C2" (C2 answered no), "exclude:C2+C3" (C2 and C3 answered no), "nd:C2" (C2 "no" as not determinable,
    with the flag), "partly" (include, partly eligible, with a note), "unsure:C3" (C3 unclear) or "violate" (C2 is no,
    but the decision says include)."""
    def answer(paper_id, paper_text, criteria, reviewer_name):
        spec = plan.get(paper_id, {}).get(reviewer_name, default)
        kind, _, code = spec.partition(":")
        codes = criteria["codes"]
        ans = {c: "yes" for c in codes}
        if kind in ("exclude", "violate", "nd"):
            for c in (code or codes[1]).split("+"):
                ans[c] = "no"
        if kind == "unsure":
            ans[code or codes[0]] = "unclear"
        first_no = next((c for c in codes if ans[c] == "no"), "")
        if kind == "violate":
            decision, reason = "include", ""
        elif first_no:
            decision, reason = "exclude", first_no
        elif "unclear" in ans.values():
            decision, reason = "unsure", ""
        else:
            decision, reason = "include", ""
        quote, page = quote_from(paper_text)
        why = {c: (f"not determinable from the report: {c}" if kind == "nd" and ans[c] == "no" else f"why {c} is {ans[c]}")
               for c in codes}
        flags = ["not_determinable"] if kind == "nd" else ["partly_eligible"] if kind == "partly" else []
        return json.dumps({"paper_id": paper_id, "decision": decision, "exclusion_reason": reason, "flags": flags,
                           "partly_eligible_note": f"{reviewer_name}: one analysis is out of scope" if kind == "partly" else "",
                           "criteria": [{"code": c, "answer": ans[c], "reason": why[c], "quote": quote,
                                         "page": page} for c in codes],
                           "supporting_quote": quote, "quote_page": page, "confidence": "high", "notes": ""})
    return answer


def fill_human(xlsx, decide):
    """Type into the human columns like a person in Excel: decide(row) -> (decision, code, notes) or None
    (None values are left as they are)."""
    wb = openpyxl.load_workbook(xlsx)
    ws = wb.worksheets[0]
    header = [c.value for c in ws[1]]
    col = {h: i + 1 for i, h in enumerate(header)}
    for r in range(2, ws.max_row + 1):
        row = {h: ws.cell(r, col[h]).value or "" for h in header}
        values = decide(row)
        if values:
            for name, v in zip(fts.HUMAN_COLUMNS, values):
                if v is not None:
                    ws.cell(r, col[name]).value = v
    wb.save(xlsx)


def edit_cells(xlsx, changes):
    """Change cells like a person in Excel: changes = {paper_id: {column: value}}."""
    wb = openpyxl.load_workbook(xlsx)
    ws = wb.worksheets[0]
    col = {c.value: i + 1 for i, c in enumerate(ws[1])}
    for r in range(2, ws.max_row + 1):
        for name, value in changes.get(ws.cell(r, col["paper_id"]).value, {}).items():
            ws.cell(r, col[name]).value = value
    wb.save(xlsx)


def decide_like_reviewer_a(row):
    """A person's decisions: every row with human_check = yes gets A's decision (exclude if A has none)."""
    if row["human_check"] != "yes":
        return None
    decision = row["A_decision"] if row["A_decision"] in ("include", "exclude") else "exclude"
    return decision, ("C1" if decision == "exclude" and not row["A_exclusion_code"] else None), "checked"


def tree_hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def row_fill(xlsx, paper_id):
    ws = openpyxl.load_workbook(xlsx).worksheets[0]
    for r in range(2, ws.max_row + 1):
        if ws.cell(r, 1).value == paper_id:
            return ws.cell(r, 1).fill.fgColor.rgb if ws.cell(r, 1).fill.fill_type else None
    raise KeyError(paper_id)


# --- settings files ----------------------------------------------------------------------------------------------------
def test_load_criteria_reads_the_file(stage):
    c = fts.load_criteria()
    assert c["codes"] == CODES and c["version"] == "9.9" and c["title"] == "A synthetic test review"
    assert c["criteria"][2]["rules"] == ""              # "rules" may be left out
    assert len(c["sha256"]) == 16


def test_load_criteria_lists_every_problem(tmp_path):
    bad = CRITERIA_TOML.replace('code     = "C2"', 'code     = "C1"').replace('code     = "C3"', 'code     = "C 3"')
    bad = bad.replace('version      = "9.9"', 'version      = ""') + '\n[[criterion]]\ncode = "C4"\nname = "Four"\nyes_whne = "typo"\n'
    path = tmp_path / "bad.toml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError) as e:
        fts.load_criteria(path)
    msg = str(e.value)
    for part in ("version is empty", "'C1' is used twice", "'C 3' may only use", "unknown key(s) ['yes_whne']",
                 "question is missing", "no_when is missing"):
        assert part in msg
    path.write_text("[review\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid TOML"):
        fts.load_criteria(path)


def test_build_prompt_fills_everything_and_checks_placeholders(stage, tmp_path):
    crit = fts.load_criteria()
    system, user = fts.build_prompt(crit, "P01", "=== PAGE 1 ===\nsome text {{not_a_placeholder}}")
    assert "{{" not in system and "C2 – Second" in system and "Coding rules: A rule for C2." in system
    assert '"exclusion_reason"' in system                      # the schema, pretty-printed
    assert "Paper P01:" in user and "Codes: C1, C2, C3." in user
    assert user.endswith("some text {{not_a_placeholder}}")  # the paper text is inserted as it is
    assert (system, user) == fts.build_prompt(crit, "P01", "=== PAGE 1 ===\nsome text {{not_a_placeholder}}")
    bad = tmp_path / "bad_prompt.md"
    bad.write_text("[[SYSTEM]]\n{{reviewer_name}}\n[[USER]]\n{{paper_text}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown placeholder"):
        fts.load_prompt_template(bad)
    bad.write_text("[[SYSTEM]]\nhello\n[[USER]]\n{{paper_id}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="paper_text"):
        fts.load_prompt_template(bad)


# --- the decision rule and the checks of an answer --------------------------------------------------------------------
def _answer(**changes):
    obj = {"paper_id": "P01", "criteria": [{"code": c, "answer": "yes", "reason": "r", "quote": "", "page": None}
                                           for c in CODES],
           "decision": "include", "exclusion_reason": "", "flags": [], "partly_eligible_note": "",
           "supporting_quote": "", "quote_page": None, "confidence": "high", "notes": ""}
    obj.update(changes)
    return obj


def test_decision_rule():
    assert fts.decision_rule([("C1", "yes"), ("C2", "no"), ("C3", "no")]) == ("exclude", "C2")
    assert fts.decision_rule([("C1", "unclear"), ("C2", "no")]) == ("exclude", "C2")
    assert fts.decision_rule([("C1", "yes"), ("C2", "unclear")]) == ("unsure", "")
    assert fts.decision_rule([("C1", "yes"), ("C2", "yes")]) == ("include", "")


def test_check_answer_accepts_a_valid_answer_also_in_fences(stage):
    schema = fts.load_schema()
    text = "Here it is:\n```json\n" + json.dumps(_answer()) + "\n```"
    obj, problems = fts.check_answer(text, "end_turn", "P01", CODES, schema)
    assert problems == [] and obj["decision"] == "include"


def test_check_answer_lists_rule_problems(stage):
    schema = fts.load_schema()

    def problems(obj, stop="end_turn", pid="P01"):
        return fts.check_answer(json.dumps(obj) if isinstance(obj, dict) else obj, stop, pid, CODES, schema)[1]

    crits = _answer()["criteria"]
    no_c2 = [dict(c, answer="no") if c["code"] == "C2" else c for c in crits]
    assert any("decision rule gives 'exclude'" in p for p in problems(_answer(criteria=no_c2)))
    assert any("must be 'C2'" in p for p in problems(_answer(criteria=no_c2, decision="exclude", exclusion_reason="C3")))
    assert problems(_answer(criteria=no_c2, decision="exclude", exclusion_reason="C2")) == []
    assert any("an empty text" in p for p in problems(_answer(exclusion_reason="C1")))
    assert any("in this order: C1, C2, C3" in p for p in problems(_answer(criteria=crits[::-1])))
    assert any("in this order" in p for p in problems(_answer(criteria=crits[:2])))
    assert any("paper_id is 'P01'" in p for p in problems(_answer(), pid="P02"))
    assert any("cut off" in p for p in problems(_answer(), stop="max_tokens"))
    assert any("maybe" in p for p in problems(_answer(decision="maybe")))          # the schema
    assert problems("Sorry, no JSON here")                                          # not JSON at all


def test_mock_answers_are_valid_deterministic_and_sometimes_differ(stage):
    crit, schema = fts.load_criteria(), fts.load_schema()
    text = "=== PAGE 1 ===\n" + standard_paper(1200, 3)[0] + "\n\n=== PAGE 2 ===\n" + standard_paper(1200, 3, seed=5)[1]
    decisions = {}
    for i in range(40):
        pid = f"X{i:03d}"
        for name in ("A", "B"):
            reply = fts.mock_answer(pid, text, crit, name)
            assert reply == fts.mock_answer(pid, text, crit, name)          # deterministic
            obj, problems = fts.check_answer(reply, "end_turn", pid, CODES, schema)
            assert problems == [], problems
            assert all(fts.ai_output.quote_found(c["quote"], text, AI["quote_min_chars"]) for c in obj["criteria"])
            assert fts.ai_output.quote_found(obj["supporting_quote"], text, AI["quote_min_chars"])
            decisions[pid, name] = obj["decision"]
    differ = sum(decisions[f"X{i:03d}", "A"] != decisions[f"X{i:03d}", "B"] for i in range(40))
    assert 0 < differ <= 20                                   # about 1 in 4
    assert {"include", "exclude", "unsure"} <= set(decisions.values())
    flags = Counter()
    for i in range(200):
        for name in ("A", "B"):
            reply = fts.mock_answer(f"Y{i:03d}", text, crit, name)
            assert fts.check_answer(reply, "end_turn", f"Y{i:03d}", CODES, schema)[1] == []   # the flag rules too
            flags.update(json.loads(reply)["flags"])
    assert set(flags) == set(fts.SCREENING_FLAGS)                 # every flag is set sometimes ...
    assert all(n < 200 for n in flags.values())                   # ... but not always


# --- texts ---------------------------------------------------------------------------------------------------------------
def test_prepare_texts_marks_unreadable_and_picture_only_pdfs(stage):
    stage.pdfs("P01", "BAD", "IMG")
    (stage.pdf / "notes.txt").write_text("not a PDF name: ignored", encoding="utf-8")
    papers = fts.prepare_texts(stage.pdf, stage.paths)
    rows = {r["paper_id"]: r for r in papers.to_dict("records")}
    assert sorted(rows) == ["BAD", "IMG", "P01"]
    assert rows["P01"]["text_status"] == "ok" and rows["P01"]["approx_tokens"] > 0 and rows["P01"]["n_pages"] == 3
    assert rows["BAD"]["text_status"] == "no_text" and "not a PDF" in rows["BAD"]["text_problem"]
    assert rows["IMG"]["text_status"] == "no_text" and "no text" in rows["IMG"]["text_problem"]
    assert rows["P01"]["qa_status"] in ("OK", "CHECK")
    events = run_log.read_events(stage.paths.event_log, event="text_failed")
    assert sorted(e["paper_id"] for e in events) == ["BAD", "IMG"]
    assert (stage.paths.screening_dir / fts.PAPERS_FILE).is_file()


# --- the reviewers --------------------------------------------------------------------------------------------------------
def test_end_to_end_screen_merge_human_finalize(stage):
    stage.pdfs("P01", "P02", "P03", "P04", "P05", "P06", "BAD", "IMG")
    before = tree_hashes(stage.pdf)
    result = screen(stage)
    assert result["paths"].out_root == stage.out.resolve()
    a, b = reviewer_sheet(stage, "A"), reviewer_sheet(stage, "B")
    assert sorted(a) == sorted(b) == ["BAD", "IMG", "P01", "P02", "P03", "P04", "P05", "P06"]
    for pid in ("BAD", "IMG"):
        assert a[pid]["status"] == b[pid]["status"] == "no_text" and a[pid]["decision"] == ""
    assert not [c for c in api_log(stage) if c["paper_id"] in ("BAD", "IMG")]      # never sent to the AI
    for rows in (a, b):
        for pid in ("P01", "P02", "P03", "P04", "P05", "P06"):
            r = rows[pid]
            assert r["status"] == "ok" and r["decision"] in fts.DECISIONS and r["provider"] == "mock"
            assert r["quote_found"] == "yes" and r["quotes_not_found"] == "" and r["attempts"] == "1"
            assert r["criteria_evidence"].count("\n") == len(CODES) - 1
    # identical sheets for A and B: columns, order and allowed values
    cols_a = list(sheets.read_sheet(stage.paths.screening_dir / "reviewer_A.csv").columns)
    cols_b = list(sheets.read_sheet(stage.paths.screening_dir / "reviewer_B.csv").columns)
    assert cols_a == cols_b == fts.reviewer_columns(CODES)
    xa = sheets.read_sheet(result["reviewer_sheets"]["A"])
    xb = sheets.read_sheet(result["reviewer_sheets"]["B"])
    assert list(xa.columns) == list(xb.columns) == cols_a
    for rows in (a, b):
        for r in rows.values():
            assert r["status"] in fts.STATUSES and r["decision"] in (*fts.DECISIONS, "")
            assert all(r[c] in (*fts.ANSWERS, "") for c in CODES) and r["quote_found"] in ("yes", "no", "")
    # the merged sheet
    m = merged(stage)
    assert list(m.columns) == fts.MERGED_COLUMNS
    assert (m[list(fts.HUMAN_COLUMNS)] == "").all().all()
    rows = merged_rows(stage)
    for pid in ("BAD", "IMG"):
        assert rows[pid]["agreement"] == "incomplete" and rows[pid]["check_reason"] == "no text could be extracted"
    wb = openpyxl.load_workbook(result["merged_sheet"])
    assert wb.sheetnames == [fts.MERGED_TAB, "About"] and wb["About"]["A1"].value == fts.MOCK_NOTE
    about = "\n".join(str(c.value or "") for c in wb["About"]["A"])
    assert "human_decision" in about and "finalize" in about and "C2 – Second" in about
    for name in ("A", "B"):
        assert openpyxl.load_workbook(result["reviewer_sheets"][name])["About"]["A1"].value == fts.MOCK_NOTE
    assert result["n_need_human"] == (m["human_check"] == "yes").sum() > 0
    # a person fills the sheet, then finalize
    fill_human(result["merged_sheet"], decide_like_reviewer_a)
    assert fts.human_sheet_status(stage.out)["complete"]
    final = fts.finalize_screening(stage.out)
    expected = sorted(pid for pid, r in rows.items()
                      if (r["human_check"] == "yes" and r["A_decision"] == "include")
                      or (r["human_check"] == "no" and r["suggested_decision"] == "include"))
    assert final["included"] == expected and final["pending"] == []
    assert sorted(final["included"] + final["excluded"]) == sorted(rows)
    fsheet = sheets.read_sheet(stage.paths.screening_dir / "screening_final.csv")
    assert list(fsheet.columns) == fts.FINAL_COLUMNS
    by = dict(zip(fsheet["paper_id"], fsheet["decided_by"]))
    assert all(by[pid] == ("human" if rows[pid]["human_check"] == "yes" else "both reviewers agreed") for pid in rows)
    assert openpyxl.load_workbook(final["final_sheet"])["About"]["A1"].value == fts.MOCK_NOTE
    summary = sheets.read_sheet(stage.paths.screening_dir / fts.SUMMARY_FILE)
    counts = {(r["measure"], r["value"]): int(r["n"]) for r in summary.to_dict("records")}
    assert counts["papers", "all"] == 8 and counts.get(("final_outcome", "include"), 0) == len(expected)
    assert sum(n for (m_, _), n in counts.items() if m_ == "agreement") == 8
    # the included PDFs: exact copies, nothing else; the input folder is unchanged
    copied = tree_hashes(final["pdf_dir"])
    assert sorted(copied) == sorted([f"{p}.pdf" for p in expected] + [fts.MANIFEST_FILE])
    for pid in expected:
        assert copied[f"{pid}.pdf"] == before[f"{pid}.pdf"]
    manifest = sheets.read_sheet(final["manifest"])
    assert list(manifest.columns) == ["paper_id", "source_path", "sha256"]
    assert dict(zip(manifest["paper_id"], manifest["sha256"])) == {p: before[f"{p}.pdf"] for p in expected}
    assert tree_hashes(stage.pdf) == before
    events = {e["event"] for e in run_log.read_events(stage.paths.event_log)}
    assert {"text_failed", "sheet_written", "pdf_copied", "manifest_written", "screening_finalized"} <= events


def test_agreement_conflict_incomplete_unsure_and_sorting(stage, override, monkeypatch):
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02", "P03", "P04", "P05", "P06", "P07", "IMG")
    monkeypatch.setattr(fts, "mock_answer", scripted({
        "P02": {"A": "exclude:C2", "B": "exclude:C2"}, "P03": {"B": "exclude:C3"},
        "P04": {"A": "unsure:C1", "B": "unsure:C1"}, "P05": {"A": "unsure:C1"},
        "P07": {"A": "exclude:C1", "B": "exclude:C3"}}))
    monkeypatch.setenv("MOCK_FAILURES", "P06:B:api_error")
    result = screen(stage)
    rows = merged_rows(stage)
    expect = {"P01": ("agree", "no", "", "include"), "P02": ("agree", "no", "", "exclude"),
              "P03": ("conflict", "yes", "conflict: A include, B exclude", ""),
              "P04": ("agree", "yes", "both unsure", ""), "P05": ("conflict", "yes", "conflict: A unsure, B include", ""),
              "P06": ("incomplete", "yes", "reviewer B failed: api_error", ""),
              "IMG": ("incomplete", "yes", "no text could be extracted", ""),
              "P07": ("agree", "yes", f"{fts.CODE_CONFLICT_REASON}: A C1 / B C3 (type the first failing code in "
                                       "human_exclusion_code)", "exclude")}   # §9.6: a person gives the code
    for pid, (agreement, check, reason, suggested) in expect.items():
        r = rows[pid]
        assert (r["agreement"], r["human_check"], r["check_reason"], r["suggested_decision"]) == \
            (agreement, check, reason, suggested), pid
    assert rows["P03"]["criteria_disagreements"] == "C3: A yes / B no"
    assert rows["P07"]["criteria_disagreements"] == "C1: A no / B yes; C3: A yes / B no"
    assert rows["P06"]["A_decision"] == "include" and rows["P06"]["B_status"] == "api_error"
    assert "simulated temporary API error" in rows["P06"]["B_flags"]
    order = list(merged(stage)["paper_id"])
    assert order == ["P03", "P05", "IMG", "P06", "P04", "P07", "P01", "P02"]
    colours = {pid: row_fill(result["merged_sheet"], pid) for pid in order}
    assert colours["P03"].endswith(sheets.COLOURS["red"]) and colours["IMG"].endswith(sheets.COLOURS["grey"])
    assert colours["P04"].endswith(sheets.COLOURS["yellow"]) and colours["P01"].endswith(sheets.COLOURS["green"])
    # reviewer sheets: include green, exclude no colour, unsure yellow, failed grey
    ra = result["reviewer_sheets"]["A"]
    assert row_fill(ra, "P01").endswith(sheets.COLOURS["green"]) and row_fill(ra, "P02") is None
    assert row_fill(ra, "P04").endswith(sheets.COLOURS["yellow"]) and row_fill(ra, "IMG").endswith(sheets.COLOURS["grey"])
    # finalize: the common code when both excluded for the same criterion; else the person's code (here none typed: "")
    fill_human(result["merged_sheet"], decide_like_reviewer_a)
    fts.finalize_screening(stage.out)
    final = {r["paper_id"]: r for r in sheets.read_sheet(stage.paths.screening_dir / "screening_final.csv").to_dict("records")}
    assert final["P02"]["first_failing_code"] == "C2" and final["P07"]["first_failing_code"] == ""
    assert final["P02"]["decided_by"] == "both reviewers agreed" and final["P03"]["decided_by"] == "human"


def test_random_sample_of_agreed_papers_is_reproducible(stage, override, monkeypatch):
    override("fulltext_screening", human_check_agreed_include=2, human_check_agreed_exclude=1)
    ids = [f"P{i:02d}" for i in range(1, 10)]
    stage.pdfs(*ids)
    monkeypatch.setattr(fts, "mock_answer", scripted({p: {"A": "exclude:C2", "B": "exclude:C2"} for p in ids[6:]}))
    screen(stage)
    seed = FS["human_check_seed"]
    expected = set(random.Random(seed).sample(ids[:6], 2)) | set(random.Random(seed).sample(ids[6:], 1))
    rows = merged_rows(stage)
    sampled = {p for p, r in rows.items() if r["check_reason"] == "random check of agreed decisions"}
    assert sampled == expected and all(rows[p]["human_check"] == "yes" for p in sampled)
    assert all(rows[p]["human_check"] == "no" for p in set(ids) - sampled)
    order = list(merged(stage)["paper_id"])
    assert set(order[:3]) == sampled                         # sampled rows come before the other agreed rows
    fts.merge_reviews(stage.paths)                           # merging again draws the same sample
    assert {p for p, r in merged_rows(stage).items() if r["check_reason"].startswith("random")} == expected


def test_rule_violation_gets_exactly_the_configured_format_retries(stage, monkeypatch):
    stage.pdfs("P01", "P02")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P01": {"A": "violate"}}))
    seen = []
    real = llm_client.call_model

    def spy(reviewer, system, user, **kw):
        seen.append({"reviewer": reviewer["name"], **kw, "system": system, "user": user})
        return real(reviewer, system, user, **kw)
    monkeypatch.setattr(llm_client, "call_model", spy)
    screen(stage)
    calls = [c for c in seen if c["reviewer"] == "A" and c["paper_id"] == "P01"]
    assert [c["purpose"] for c in calls] == ["initial"] + ["format_retry"] * AI["format_retries"]
    first, retry = calls[0], calls[-1]
    assert retry["system"] == first["system"] and retry["user"].startswith(first["user"])
    correction = retry["user"][len(first["user"]):]
    assert "Your previous answer could not be used" in correction and "decision rule gives 'exclude'" in correction
    assert "Your previous answer was:" in correction
    assert correction.rstrip().endswith("Reply again with only the corrected JSON object.")
    row = reviewer_sheet(stage, "A")["P01"]
    assert row["status"] == "invalid_output" and row["decision"] == "" and "decision rule" in row["flags"]
    assert row["attempts"] == str(1 + AI["format_retries"])
    assert reviewer_sheet(stage, "B")["P01"]["status"] == "ok"
    logged = [c for c in api_log(stage) if c["reviewer"] == "A" and c["paper_id"] == "P01"]
    assert [c["purpose"] for c in logged] == ["initial"] + ["format_retry"] * AI["format_retries"]
    assert merged_rows(stage)["P01"]["check_reason"] == "reviewer A failed: invalid_output"


def test_simulated_failures_are_flagged_and_the_run_goes_on(stage, monkeypatch):
    stage.pdfs("P01", "P02", "P03", "P04", "P05")
    monkeypatch.setenv("MOCK_FAILURES", "P01:A:malformed_once; P02:A:malformed; P03:B:api_error; P04:B:refusal")
    screen(stage)
    a, b = reviewer_sheet(stage, "A"), reviewer_sheet(stage, "B")
    assert a["P01"]["status"] == "ok" and a["P01"]["attempts"] == "2" and "accepted after 1 format retry" in a["P01"]["flags"]
    assert a["P02"]["status"] == "invalid_output" and a["P02"]["attempts"] == str(1 + AI["format_retries"])
    assert b["P03"]["status"] == "api_error" and b["P03"]["attempts"] == str(1 + AI["api_retries"])
    assert "API error" in b["P03"]["flags"] and b["P03"]["decision"] == ""
    assert b["P03"]["flags"].startswith("temporary API error, gave up")          # llm_client's text, no prefix added
    assert b["P04"]["status"] == "api_error" and "refused" in b["P04"]["flags"]
    assert not b["P04"]["flags"].startswith("API error: API error")
    assert a["P05"]["status"] == b["P05"]["status"] == "ok"
    saved = json.loads((stage.paths.screening_dir / "raw" / "A" / "P02.json").read_text(encoding="utf-8"))
    assert saved["status"] == "invalid_output" and saved["answer"] is None
    assert len(saved["raw_texts"]) == 1 + AI["format_retries"]
    events = run_log.read_events(stage.paths.event_log, event="paper_not_screened")
    assert {(e["reviewer"], e["paper_id"]) for e in events} == {("A", "P02"), ("B", "P03"), ("B", "P04")}


def test_too_long_texts_are_not_sent(stage, override):
    override("ai_calls", max_input_tokens=10)
    stage.pdfs("P01")
    screen(stage)
    assert api_log(stage) == []
    assert reviewer_sheet(stage, "A")["P01"]["status"] == reviewer_sheet(stage, "B")["P01"]["status"] == "too_long"
    assert "too long" in reviewer_sheet(stage, "A")["P01"]["flags"]
    assert merged_rows(stage)["P01"]["check_reason"] == "reviewer A: text too long to send; reviewer B: text too long to send"


def test_saved_answers_are_reused_and_failures_retried(stage, monkeypatch):
    stage.pdfs("P01", "P02", "P03")
    monkeypatch.setenv("MOCK_FAILURES", "P02:B:api_error")
    first = screen(stage)
    assert first["calls"]["A"] == 3 and reviewer_sheet(stage, "B")["P02"]["status"] == "api_error"
    saved = json.loads((stage.paths.screening_dir / "raw" / "A" / "P01.json").read_text(encoding="utf-8"))
    assert {"paper_id", "reviewer", "provider", "model", "prompt_sha256", "criteria_sha256", "prompt_version",
            "criteria_version", "status", "answer", "raw_texts", "problems", "calls", "screened_at"} <= set(saved)
    assert saved["calls"][0]["purpose"] == "initial" and saved["prompt_version"] == FS["screening_prompt_version"]
    monkeypatch.setenv("MOCK_FAILURES", "")
    n = len(api_log(stage))
    second = screen(stage)                                   # only the failed outcome is tried again
    new = api_log(stage)[n:]
    assert {(c["reviewer"], c["paper_id"]) for c in new} == {("B", "P02")} and second["calls"] == {"A": 0, "B": 1}
    assert reviewer_sheet(stage, "B")["P02"]["status"] == "ok"
    n = len(api_log(stage))
    assert screen(stage)["calls"] == {"A": 0, "B": 0} and len(api_log(stage)) == n
    shutil.rmtree(stage.paths.screening_dir / "raw" / "B")   # B's saved answers gone: A is not affected
    assert screen(stage)["calls"] == {"A": 0, "B": 3}
    assert screen(stage, force=True)["calls"] == {"A": 3, "B": 3}
    prompt = stage.files["prompt"]
    prompt.write_text(prompt.read_text(encoding="utf-8").replace("[[USER]]", "Be careful.\n[[USER]]"), encoding="utf-8")
    assert screen(stage)["calls"] == {"A": 3, "B": 3}         # another prompt: asked again


def test_only_screens_the_named_papers_and_keeps_the_others(stage):
    stage.pdfs("P01", "P02", "P03")
    screen(stage)
    n = len(api_log(stage))
    screen(stage, only=["P02"], force=True)
    assert {c["paper_id"] for c in api_log(stage)[n:]} == {"P02"}
    assert sorted(reviewer_sheet(stage, "A")) == ["P01", "P02", "P03"]
    with pytest.raises(ValueError, match="Not in the PDF folder: P99"):
        screen(stage, only=["P99"])
    fresh = SimpleNamespace(**{**vars(stage), "out": stage.root / "out2"})
    fresh.paths = rs.run_paths(fresh.out)
    screen(fresh, only=["P01"])
    assert sorted(reviewer_sheet(fresh, "A")) == ["P01"] and sorted(merged_rows(fresh)) == ["P01"]


def test_reviewers_run_side_by_side_with_identical_prompts(stage):
    ids = [f"P{i:02d}" for i in range(1, 9)]
    stage.pdfs(*ids)
    screen(stage)
    log = [c for c in api_log(stage) if c["purpose"] == "initial"]
    spans = {name: [(datetime.fromisoformat(c["time_start"]), datetime.fromisoformat(c["time_end"]))
                    for c in log if c["reviewer"] == name] for name in ("A", "B")}
    assert len(spans["A"]) == len(spans["B"]) == len(ids)
    assert any(s1 < e2 and s2 < e1 for s1, e1 in spans["A"] for s2, e2 in spans["B"])     # A and B at the same time
    if AI["max_parallel_papers"] > 1:                                                       # papers in parallel
        a = spans["A"]
        assert any(a[i][0] < a[j][1] and a[j][0] < a[i][1] for i in range(len(a)) for j in range(i + 1, len(a)))
    for pid in ids:
        sha = {name: {c["prompt_sha256"] for c in log if c["reviewer"] == name and c["paper_id"] == pid}
               for name in ("A", "B")}
        assert len(sha["A"]) == 1 and sha["A"] == sha["B"]
        assert reviewer_sheet(stage, "A")[pid]["prompt_sha256"] == reviewer_sheet(stage, "B")[pid]["prompt_sha256"]


# --- the exact requests: look at them, rebuild them, replay them --------------------------------------------------------------
def test_saved_requests_are_exactly_what_both_reviewers_got(stage):
    stage.pdfs("P01", "P02", "IMG")
    screen(stage)
    prompt = fts.prompt_for_paper("P01", stage.out)
    assert set(prompt) >= {"paper_id", "system", "user", "prompt_sha256", "n_chars", "approx_tokens", "text_file"}
    assert prompt["n_chars"] == len(prompt["system"]) + len(prompt["user"]) and prompt["approx_tokens"] == prompt["n_chars"] // 4
    assert Path(prompt["text_file"]).is_file() and prompt["too_long"] is False
    files = fts.request_files(stage.out, paper_id="P01")
    assert [f.relative_to(stage.paths.screening_dir).as_posix() for f in files] == \
        ["requests/A/P01.initial.json", "requests/B/P01.initial.json"]
    docs = {f.parent.name: llm_client.load_request(f) for f in files}
    for name, doc in docs.items():
        assert (doc["system"], doc["user"], doc["prompt_sha256"]) == (prompt["system"], prompt["user"], prompt["prompt_sha256"])
        assert doc["request"] == fts.api_request_for_paper("P01", name, stage.out, mock=True)
        saved = json.loads((stage.paths.screening_dir / "raw" / name / "P01.json").read_text(encoding="utf-8"))
        assert saved["calls"][0]["request_file"] == f"requests/{name}/P01.initial.json"
        assert saved["prompt_sha256"] == prompt["prompt_sha256"]
    assert docs["A"]["model"] != docs["B"]["model"]                       # same texts, different reviewer
    logged = {c["prompt_sha256"] for c in api_log(stage) if c["paper_id"] == "P01"}
    assert logged == {prompt["prompt_sha256"]}
    assert len(fts.request_files(stage.out)) == 4 and len(fts.request_files(stage.out, reviewer="B")) == 2
    with pytest.raises(ValueError, match="no text could be extracted"):
        fts.prompt_for_paper("IMG", stage.out)                            # never sent: no request either
    with pytest.raises(ValueError, match="not one of the papers"):
        fts.prompt_for_paper("P99", stage.out)


def test_format_retries_have_their_own_request_files(stage, monkeypatch):
    stage.pdfs("P01")
    monkeypatch.setenv("MOCK_FAILURES", "P01:A:malformed_once")
    screen(stage)
    names = [f.name for f in fts.request_files(stage.out, paper_id="P01", reviewer="A")]
    assert names == ["P01.format_retry_1.json", "P01.initial.json"]
    first, retry = (llm_client.load_request(stage.paths.screening_dir / "requests" / "A" / n)
                    for n in ("P01.initial.json", "P01.format_retry_1.json"))
    assert retry["purpose"] == "format_retry" and retry["system"] == first["system"]
    assert retry["user"].startswith(first["user"]) and "Your previous answer could not be used" in retry["user"]
    saved = json.loads((stage.paths.screening_dir / "raw" / "A" / "P01.json").read_text(encoding="utf-8"))
    assert [c["request_file"] for c in saved["calls"]] == ["requests/A/P01.initial.json",
                                                           "requests/A/P01.format_retry_1.json"]
    monkeypatch.setenv("MOCK_FAILURES", "")
    screen(stage, force=True)                       # screened again without a retry: the old retry file is gone
    assert [f.name for f in fts.request_files(stage.out, paper_id="P01", reviewer="A")] == ["P01.initial.json"]


def test_run_reviewers_is_its_own_step(stage):
    stage.pdfs("P01", "P02")
    with pytest.raises(FileNotFoundError, match="run prepare_texts first"):
        fts.run_reviewers(stage.out, mock=True)
    fts.prepare_texts(stage.pdf, stage.paths)
    result = fts.run_reviewers(stage.out, mock=True)
    assert set(result) == {"paths", "reviewer_sheets", "calls", "status_counts", "reviewer_rows", "mock"}
    assert result["calls"] == {"A": 2, "B": 2} and result["mock"] is True
    assert all(p.is_file() for p in result["reviewer_sheets"].values())
    assert not (stage.paths.screening_dir / fts.MERGED_FILE).exists()      # no merge in this step
    assert fts.merge_reviews(stage.paths).is_file()
    assert fts.run_reviewers(stage.out, mock=True)["calls"] == {"A": 0, "B": 0}   # saved answers reused


def test_replaying_a_saved_mock_request(stage):
    stage.pdfs("P01", "P02")
    result = screen(stage)
    request = fts.request_files(stage.out, paper_id="P01", reviewer="A")[0]
    watched = [*result["reviewer_sheets"].values(), result["merged_sheet"],
               stage.paths.screening_dir / "reviewer_A.csv", stage.paths.screening_dir / "raw" / "A" / "P01.json"]
    before = {p: p.read_bytes() for p in watched}
    n = len(api_log(stage))
    replayed = fts.replay_request(request, stage.out)
    assert replayed.ok and json.loads(replayed.text)["paper_id"] == "P01"
    new = api_log(stage)[n:]
    assert len(new) == 1 and new[0]["purpose"] == "replay" and new[0]["paper_id"] == "P01" and new[0]["reviewer"] == "A"
    assert new[0]["prompt_sha256"] == fts.prompt_for_paper("P01", stage.out)["prompt_sha256"]
    assert {p: p.read_bytes() for p in watched} == before                   # nothing written into the sheets


def _as_before_requests_were_kept(st):
    """Make the saved answers look like answers saved before request files were kept: no requests/ folder, and no
    request_file or per-call prompt_sha256 in the call records."""
    shutil.rmtree(st.paths.screening_dir / "requests")
    for f in (st.paths.screening_dir / "raw").glob("*/*.json"):
        saved = json.loads(f.read_text(encoding="utf-8"))
        for c in saved["calls"]:
            c.pop("request_file", None)
            c.pop("prompt_sha256", None)
        f.write_text(json.dumps(saved), encoding="utf-8")


def _comparable(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("saved_at", "rebuilt_from_saved_answer", "original_call_time"):
        doc.pop(key, None)
    return doc


def test_missing_request_files_are_rebuilt_for_reused_answers(stage, monkeypatch):
    stage.pdfs("P01", "P02")
    monkeypatch.setenv("MOCK_FAILURES", "P01:A:malformed_once")
    screen(stage)
    sd = stage.paths.screening_dir
    fresh = {f.relative_to(sd).as_posix(): _comparable(f) for f in fts.request_files(stage.out)}
    assert len(fresh) == 5 and "requests/A/P01.format_retry_1.json" in fresh
    started = [c["started_at"] for c in json.loads((sd / "raw" / "A" / "P01.json").read_text(encoding="utf-8"))["calls"]]
    _as_before_requests_were_kept(stage)
    monkeypatch.setenv("MOCK_FAILURES", "")
    n = len(api_log(stage))
    assert screen(stage)["calls"] == {"A": 0, "B": 0} and len(api_log(stage)) == n      # reused, no API call
    rebuilt = {f.relative_to(sd).as_posix(): _comparable(f) for f in fts.request_files(stage.out)}
    assert rebuilt == fresh                                       # the same requests a fresh call saved
    retry = sd / "requests" / "A" / "P01.format_retry_1.json"
    doc = json.loads(retry.read_text(encoding="utf-8"))
    assert doc["rebuilt_from_saved_answer"] is True and doc["original_call_time"] == started[1]
    saved = json.loads((sd / "raw" / "A" / "P01.json").read_text(encoding="utf-8"))
    assert [c["request_file"] for c in saved["calls"]] == ["requests/A/P01.initial.json",
                                                           "requests/A/P01.format_retry_1.json"]
    assert llm_client.load_request(retry)["purpose"] == "format_retry"
    assert fts.replay_request(retry, stage.out).ok                # a rebuilt request can be replayed
    assert len(run_log.read_events(stage.paths.event_log, event="request_rebuilt")) == 5


def test_a_request_that_cannot_be_rebuilt_exactly_is_not_written(stage, monkeypatch):
    stage.pdfs("P01")
    monkeypatch.setenv("MOCK_FAILURES", "P01:A:malformed_once")
    screen(stage)
    _as_before_requests_were_kept(stage)
    raw = stage.paths.screening_dir / "raw" / "A" / "P01.json"
    saved = json.loads(raw.read_text(encoding="utf-8"))
    saved["raw_texts"][0] = "another previous answer"        # so the rebuilt correction differs from what was sent
    raw.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setenv("MOCK_FAILURES", "")
    n = len(api_log(stage))
    screen(stage)
    assert len(api_log(stage)) == n
    assert [f.name for f in fts.request_files(stage.out, paper_id="P01", reviewer="A")] == ["P01.initial.json"]
    events = run_log.read_events(stage.paths.event_log, event="request_not_rebuilt")
    assert [e["request"] for e in events] == ["requests/A/P01.format_retry_1.json"]
    assert "not the one that was sent" in events[0]["reason"]
    calls = json.loads(raw.read_text(encoding="utf-8"))["calls"]
    assert calls[0]["request_file"] == "requests/A/P01.initial.json" and "request_file" not in calls[1]


# --- the plan before the AI step, and the code fingerprint -----------------------------------------------------------------
def _files_now(st):
    return sorted((str(f.relative_to(st.out)), f.stat().st_mtime_ns) for f in st.out.rglob("*") if f.is_file())


def _plan_then_run(st, **kw):
    """The plan, then the run: returns (plan rows, {(reviewer, paper_id)} actually sent, run result). Checks that
    planning wrote nothing."""
    before = _files_now(st)
    plan = fts.plan_reviewers(st.out, mock=True, **kw)
    assert _files_now(st) == before                                   # the plan writes nothing
    n = len(api_log(st))
    result = fts.run_reviewers(st.out, mock=True, **kw)
    sent = {(c["reviewer"], c["paper_id"]) for c in api_log(st)[n:] if c["purpose"] == "initial" and c["attempt"] == 1}
    rows = {(r["reviewer"], r["paper_id"]): r for r in plan.to_dict("records")}
    assert sent == {k for k, r in rows.items() if r["action"] == "send"}
    return plan, rows, result


def test_the_plan_matches_what_the_run_does(stage, monkeypatch):
    stage.pdfs("P01", "P02", "P03", "IMG")
    with pytest.raises(FileNotFoundError, match="run prepare_texts first"):
        fts.plan_reviewers(stage.out, mock=True)
    fts.prepare_texts(stage.pdf, stage.paths)
    monkeypatch.setenv("MOCK_FAILURES", "P02:B:api_error")
    plan, rows, result = _plan_then_run(stage)                       # 1. everything new
    assert list(plan.columns) == fts.PLAN_COLUMNS and len(plan) == 8
    for name in ("A", "B"):
        for pid in ("P01", "P02", "P03"):
            assert (rows[name, pid]["action"], rows[name, pid]["reason"]) == ("send", "new paper")
            assert rows[name, pid]["approx_input_tokens"] == fts.prompt_for_paper(pid, stage.out)["approx_tokens"]
        assert rows[name, "IMG"]["action"] == "skip: no_text" and pd.isna(rows[name, "IMG"]["approx_input_tokens"])
    summary = fts.plan_summary(plan).set_index("reviewer")
    assert summary.loc["A", "n_send"] == 3 and summary.loc["A", "n_skip"] == 1 and summary.loc["A", "n_reuse"] == 0
    assert summary.loc["A", "approx_input_tokens_to_send"] == plan.loc[plan["reviewer"] == "A", "approx_input_tokens"].sum()
    assert plan.attrs["summary"]["B"]["n_send"] == 3 and result["calls"]["A"] == 3
    # 2. reused, rebuild request only, changed prompt (another text for P03), failed before (B P02)
    stage.pdfs("P05")
    (stage.pdf / "P05.pdf").replace(stage.pdf / "P03.pdf")
    fts.prepare_texts(stage.pdf, stage.paths)
    (stage.paths.screening_dir / "requests" / "A" / "P01.initial.json").unlink()
    monkeypatch.setenv("MOCK_FAILURES", "")
    plan, rows, result = _plan_then_run(stage)
    expected = {("A", "P01"): "rebuild request only", ("A", "P02"): "reuse", ("A", "P03"): "send",
                ("B", "P01"): "reuse", ("B", "P02"): "send", ("B", "P03"): "send",
                ("A", "IMG"): "skip: no_text", ("B", "IMG"): "skip: no_text"}
    assert {k: r["action"] for k, r in rows.items()} == expected
    assert rows["A", "P03"]["reason"] == "prompt changed since the saved answer"
    assert rows["B", "P02"]["reason"] == "saved answer failed: api_error"
    assert rows["A", "P02"]["reason"] == "saved answer is up to date (same provider, model and prompt)"
    assert "1 missing request file(s) will be rebuilt" in rows["A", "P01"]["reason"]
    assert (stage.paths.screening_dir / "requests" / "A" / "P01.initial.json").is_file()
    assert result["calls"] == {"A": 1, "B": 2}
    # 3. force, and only=
    plan = fts.plan_reviewers(stage.out, mock=True, force=True)
    assert set(plan.loc[plan["paper_id"] != "IMG", "reason"]) == {"force=True"}
    plan = fts.plan_reviewers(stage.out, mock=True, only=["P01"])
    kept = plan[plan["paper_id"] == "P02"]
    assert set(kept["action"]) == {"reuse"} and kept["reason"].str.startswith("not among the papers of this run").all()
    plan, rows, _ = _plan_then_run(stage, only=["P01"], force=True)
    assert {k for k, r in rows.items() if r["action"] == "send"} == {("A", "P01"), ("B", "P01")}


def test_the_plan_shows_too_long_papers(stage, override):
    stage.pdfs("P01")
    fts.prepare_texts(stage.pdf, stage.paths)
    override("ai_calls", max_input_tokens=10)
    plan, rows, _ = _plan_then_run(stage)
    assert set(plan["action"]) == {"skip: too_long"} and "too long to send" in rows["A", "P01"]["reason"]
    assert api_log(stage) == []


def test_the_code_fingerprint_is_recorded_but_never_decides_reuse(screened, monkeypatch):
    st = screened
    fp = rs.code_fingerprint()
    saved = json.loads((st.paths.screening_dir / "raw" / "A" / "P01.json").read_text(encoding="utf-8"))
    assert saved["code_fingerprint"] == fp
    for event in ("screening_started", "reviewers_started"):
        assert run_log.read_events(st.paths.event_log, event=event)[-1]["code_fingerprint"] == fp
    fill_human(st.sheet, decide_like_reviewer_a)
    final = fts.finalize_screening(st.out)
    for xlsx in (st.sheet, final["final_sheet"], st.result["reviewer_sheets"]["A"]):
        about = [c.value for c in openpyxl.load_workbook(xlsx)["About"]["A"]]
        assert f"made by pipeline code {fp}" in about
    monkeypatch.setattr(rs, "code_fingerprint", lambda: "0123456789abcdef")    # other code: answers are still reused
    assert screen(st)["calls"] == {"A": 0, "B": 0}


def test_reviewers_override_and_mock_output_root(stage):
    assert fts.default_out_root(mock=True) == rs.run_paths().out_root / fts.MOCK_OUT_DIR
    stage.pdfs("P01")
    screen(stage, reviewers_override={"B": {"model": "another-mock"}})
    assert reviewer_sheet(stage, "B")["P01"]["model"] == "another-mock"
    with pytest.raises(ValueError, match="reviewers_override"):
        screen(stage, reviewers_override={"C": {}})


# --- the human check and finalize ---------------------------------------------------------------------------------------------
@pytest.fixture
def screened(stage, monkeypatch, override):
    """Four papers screened: P01 agreed include, P02 agreed exclude (C2), P03 conflict, P04 both unsure.
    No random sample (so P01 and P02 need no person)."""
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02", "P03", "P04")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P02": {"A": "exclude:C2", "B": "exclude:C2"},
                                                      "P03": {"B": "exclude:C3"},
                                                      "P04": {"A": "unsure:C1", "B": "unsure:C1"}}))
    stage.result = screen(stage)
    stage.sheet = stage.result["merged_sheet"]
    return stage


def test_human_entries_survive_a_new_merge(screened):
    st = screened
    fill_human(st.sheet, lambda r: (" Include ", None, "looked at the PDF") if r["paper_id"] == "P03" else None)
    n = len(api_log(st))
    again = screen(st)                                            # the whole run again (saved answers reused)
    assert len(api_log(st)) == n and again["merged_sheet"] == st.sheet
    row = merged_rows(st)["P03"]
    assert (row["human_decision"], row["human_notes"]) == (" Include ", "looked at the PDF")
    assert (st.paths.screening_dir / fts.MERGED_BACKUP).is_file()
    events = run_log.read_events(st.paths.event_log, event="human_entries_carried_over")
    assert events and events[-1]["paper_ids"] == ["P03"]
    fts.merge_reviews(st.paths)
    assert merged_rows(st)["P03"]["human_decision"] == " Include "


def test_finalize_ignores_changes_to_columns_not_for_the_person(screened, capsys):
    st = screened
    edit_cells(st.sheet, {"P01": {"suggested_decision": "exclude"},                      # a green row: no effect
                          "P02": {"A_exclusion_code": "C3", "B_exclusion_code": "C3", "agreement": "conflict"},
                          "P03": {"human_check": "no", "suggested_decision": "include"},   # a conflict: still a check
                          "P04": {"human_decision": "exclude", "human_exclusion_code": "C1"}})
    status = fts.human_sheet_status(st.out)
    assert status["pending"] == ["P03"] and status["invalid"] == []
    assert set(status["ignored_edits"]) == {("P01", "suggested_decision"), ("P02", "A_exclusion_code"),
                                            ("P02", "B_exclusion_code"), ("P02", "agreement"),
                                            ("P03", "human_check"), ("P03", "suggested_decision")}
    with pytest.raises(fts.HumanCheckNeeded) as e:
        fts.finalize_screening(st.out)
    assert e.value.pending == ["P03"]
    warning = capsys.readouterr().out
    assert "WARNING" in warning and "P01 (suggested_decision)" in warning and "P03 (human_check, suggested_decision)" in warning
    assert run_log.read_events(st.paths.event_log, event="human_sheet_edits_ignored")
    edit_cells(st.sheet, {"P03": {"human_decision": "include"}})
    result = fts.finalize_screening(st.out)
    final = {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / "screening_final.csv").to_dict("records")}
    assert (final["P01"]["final_outcome"], final["P01"]["decided_by"]) == ("include", "both reviewers agreed")
    assert (final["P02"]["first_failing_code"], final["P02"]["agreement"]) == ("C2", "agree")
    assert result["included"] == ["P01", "P03"] and result["ignored_edits"]


def test_a_sampled_row_stays_a_check_when_its_human_check_is_changed(stage, override, monkeypatch):
    override("fulltext_screening", human_check_agreed_include=1, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02", "P03")
    monkeypatch.setattr(fts, "mock_answer", scripted({}))                 # all three: agreed include
    result = screen(stage)
    sampled = [p for p, r in merged_rows(stage).items() if r["check_reason"] == "random check of agreed decisions"]
    assert len(sampled) == 1
    edit_cells(result["merged_sheet"], {sampled[0]: {"human_check": "no", "check_reason": "", "suggested_decision": "include"}})
    status = fts.human_sheet_status(stage.out)
    assert status["pending"] == sampled and (sampled[0], "human_check") in status["ignored_edits"]
    with pytest.raises(fts.HumanCheckNeeded):
        fts.finalize_screening(stage.out)
    fts.merge_reviews(stage.paths)                                          # a re-merge shows the same check again
    assert merged_rows(stage)[sampled[0]]["human_check"] == "yes"


def test_an_exclusion_code_typed_by_a_person_makes_it_a_human_decision(screened):
    st = screened
    edit_cells(st.sheet, {"P02": {"human_exclusion_code": "C1"}, "P03": {"human_decision": "include"},
                          "P04": {"human_decision": "exclude"}})
    fts.finalize_screening(st.out)
    final = {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / "screening_final.csv").to_dict("records")}
    assert (final["P02"]["final_outcome"], final["P02"]["first_failing_code"], final["P02"]["decided_by"]) == \
        ("exclude", "C1", "human")
    assert final["P01"]["decided_by"] == "both reviewers agreed" and final["P04"]["decided_by"] == "human"


def test_files_written_by_stage_3_follow_the_umask(screened):
    st = screened
    mask = os.umask(0)
    os.umask(mask)
    fill_human(st.sheet, decide_like_reviewer_a)
    result = fts.finalize_screening(st.out)
    written = [st.paths.screening_dir / "raw" / "A" / "P01.json", st.paths.screening_dir / "raw" / "B" / "P04.json",
               *(result["pdf_dir"] / f"{pid}.pdf" for pid in result["included"])]
    for path in written:
        assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~mask, path


@pytest.mark.parametrize("column, change", [("human_decision", "rename"), ("human_decision", "delete"),
                                            ("human_exclusion_code", "rename"), ("human_notes", "delete"),
                                            ("human_flags", "rename")])
def test_a_renamed_or_deleted_human_column_stops_everything(screened, column, change):
    st = screened
    fill_human(st.sheet, lambda r: ("include", None, "seen the PDF") if r["paper_id"] == "P03" else None)
    wb = openpyxl.load_workbook(st.sheet)
    ws = wb.worksheets[0]
    col = [c.value for c in ws[1]].index(column) + 1
    if change == "rename":
        ws.cell(1, col).value = column.replace("_", " ").capitalize()
    else:
        ws.delete_cols(col)
    wb.save(st.sheet)
    before = st.sheet.read_bytes()
    for call in (lambda: fts.human_sheet_status(st.out), lambda: fts.finalize_screening(st.out),
                 lambda: fts.merge_reviews(st.paths), lambda: screen(st)):
        with pytest.raises(ValueError, match=rf"no column\(s\) {column}") as e:
            call()
        assert "Do not rename or delete columns" in str(e.value)
    assert st.sheet.read_bytes() == before                     # the person's entries are never dropped
    assert not (st.paths.screening_dir / "screening_final.csv").exists()


def test_mock_and_real_answers_are_never_mixed_in_one_folder(stage, monkeypatch):
    stage.pdfs("P01")
    screen(stage)                                                  # a mock run

    def no_call(*args, **kwargs):
        raise AssertionError("no AI call may be made")
    monkeypatch.setattr(llm_client, "call_model", no_call)
    n = len(api_log(stage))
    with pytest.raises(ValueError, match="already holds a mock screening") as e:
        fts.run_screening(pdf_dir=stage.pdf, out_root=stage.out, mock=False)
    assert "--out" in str(e.value) and len(api_log(stage)) == n
    # the reverse: a folder with real answers (only saved raw answers so far, no sheet yet)
    real = rs.run_paths(stage.root / "real_out")
    raw = real.screening_dir / "raw" / "B"
    raw.mkdir(parents=True)
    (raw / "P01.json").write_text(json.dumps({"paper_id": "P01", "provider": "bedrock", "status": "ok"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"already holds a real screening \(reviewer B: provider bedrock\)"):
        fts.run_screening(pdf_dir=stage.pdf, out_root=real.out_root, mock=True)
    assert not real.text_dir.exists()                              # nothing was done


def test_an_unreadable_human_sheet_is_never_replaced(screened):
    st = screened
    st.sheet.write_bytes(b"not an xlsx any more")
    with pytest.raises(ValueError, match="could not be read"):
        fts.merge_reviews(st.paths)
    assert st.sheet.read_bytes() == b"not an xlsx any more"
    with pytest.raises(ValueError, match="could not be read"):
        fts.finalize_screening(st.out)


def test_invalid_human_entries_stop_finalize(screened):
    st = screened
    entries = {"P03": ("maybe", None, None), "P04": ("exclude", "C9", None), "P01": (None, "C1", None)}
    fill_human(st.sheet, lambda r: entries.get(r["paper_id"]))
    status = fts.human_sheet_status(st.out)
    assert not status["complete"] and {pid for pid, _ in status["invalid"]} == {"P01", "P03", "P04"}
    with pytest.raises(fts.HumanCheckNeeded) as e:
        fts.finalize_screening(st.out, allow_pending=True)          # invalid entries stop even with allow_pending
    msg = str(e.value)
    assert "P03: human_decision 'maybe' is not include or exclude" in msg
    assert "P04: human_exclusion_code 'C9' is not a criterion code (C1, C2, C3)" in msg
    assert "P01: human_exclusion_code is filled but the decision is include" in msg
    assert not (st.paths.screening_dir / "screening_final.csv").exists()


def test_pending_rows_stop_finalize_unless_allowed(screened):
    st = screened
    fill_human(st.sheet, lambda r: ("INCLUDE", None, None) if r["paper_id"] == "P03" else None)
    status = fts.human_sheet_status(st.out)
    assert status["pending"] == ["P04"] and status["invalid"] == [] and status["n_rows"] == 4
    with pytest.raises(fts.HumanCheckNeeded) as e:
        fts.finalize_screening(st.out)
    assert e.value.pending == ["P04"] and "P04" in str(e.value) and "--allow-pending" in str(e.value)
    result = fts.finalize_screening(st.out, allow_pending=True)
    assert result["included"] == ["P01", "P03"] and result["excluded"] == ["P02"] and result["pending"] == ["P04"]
    final = {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / "screening_final.csv").to_dict("records")}
    assert final["P04"]["final_outcome"] == "pending" and final["P03"]["decided_by"] == "human"
    assert (final["P04"]["decided_by"], final["P04"]["near_miss"], final["P04"]["first_failing_code"]) == ("", "", "")
    assert final["P04"]["screener_A_outcome"] == "unsure" and final["P04"]["criteria_version"] == "9.9"
    assert sorted(tree_hashes(result["pdf_dir"])) == ["P01.pdf", "P03.pdf", fts.MANIFEST_FILE]


def test_included_folder_holds_exactly_the_included_pdfs(screened):
    st = screened
    before = tree_hashes(st.pdf)
    dest = st.paths.included_pdf_dir
    dest.mkdir(parents=True)
    (dest / "OLD.pdf").write_bytes(b"%PDF-1.4 a paper from an earlier run")
    (dest / "readme.txt").write_text("a note someone left here", encoding="utf-8")
    fill_human(st.sheet, lambda r: {"P03": ("include", None, None), "P04": ("exclude", "c1", None)}.get(r["paper_id"]))
    result = fts.finalize_screening(st.out)
    assert result["included"] == ["P01", "P03"]
    files = tree_hashes(dest)
    assert sorted(files) == ["P01.pdf", "P03.pdf", fts.MANIFEST_FILE, "readme.txt"]   # OLD.pdf removed
    assert files["P01.pdf"] == before["P01.pdf"] and files["P03.pdf"] == before["P03.pdf"]
    final = {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / "screening_final.csv").to_dict("records")}
    assert final["P04"]["first_failing_code"] == "C1"                 # the code typed in lower case is accepted
    # a person changes a decision: the folder follows
    fill_human(st.sheet, lambda r: ("exclude", "C2", None) if r["paper_id"] == "P03" else None)
    assert fts.finalize_screening(st.out)["included"] == ["P01"]
    assert sorted(tree_hashes(dest)) == ["P01.pdf", fts.MANIFEST_FILE, "readme.txt"]
    assert tree_hashes(st.pdf) == before                                # the input folder is never changed
    # a PDF that changed after it was screened is not copied
    (st.pdf / "P01.pdf").write_bytes((st.pdf / "P01.pdf").read_bytes() + b"\n% changed")
    with pytest.raises(ValueError, match="changed after they were screened: P01"):
        fts.finalize_screening(st.out)


def test_finalize_needs_the_sheet(stage):
    with pytest.raises(FileNotFoundError, match="run the screening first"):
        fts.finalize_screening(stage.out)
    assert fts.human_sheet_status(stage.out)["exists"] is False


# --- the review plan's screening log (§9): flags, the log, near misses, agreement, validation -------------------------
def test_flag_rules_of_an_answer(stage):
    schema = fts.load_schema()

    def problems(**changes):
        return fts.answer_problems(_answer(**changes), "P01", CODES, schema)

    crits = _answer()["criteria"]
    nd = [dict(c, answer="no", reason="Not determinable from the report: no date") if c["code"] == "C1" else c for c in crits]
    plain_no = [dict(c, answer="no") if c["code"] == "C1" else c for c in crits]
    excl = {"decision": "exclude", "exclusion_reason": "C1"}
    assert problems(criteria=nd, flags=["not_determinable"], **excl) == []
    assert any("so flags must contain 'not_determinable'" in p for p in problems(criteria=nd, **excl))
    assert any("no criterion is answered 'no' with a reason that starts with 'not determinable from the report'" in p
               for p in problems(criteria=plain_no, flags=["not_determinable"], **excl))
    assert problems(flags=["partly_eligible"], partly_eligible_note="the counting analysis is out of scope") == []
    assert any("partly_eligible_note must say" in p for p in problems(flags=["partly_eligible"]))
    assert any("does not contain 'partly_eligible'" in p for p in problems(partly_eligible_note="something"))
    assert any("flags" in p for p in problems(flags=["maybe"]))                       # the schema's list
    no_flags = _answer()
    del no_flags["flags"]
    assert any("'flags' is a required property" in p for p in fts.answer_problems(no_flags, "P01", CODES, schema))


def test_the_real_criteria_and_prompt_explain_the_flags_as_the_schema_does():
    """The review's own settings files (only read): the criteria and the prompt ask for the schema's structured flags
    (design record §7.1-7.3, §9.6), with the wording the code checks, and never for flags in
    notes. The criteria stay version 2.0."""
    crit_path, prompt_path = rs.settings_path(FS["screening_criteria_file"]), rs.settings_path(FS["screening_prompt_file"])
    crit = fts.load_criteria(crit_path)
    schema = fts.load_schema(rs.settings_path(FS["screening_schema_file"]))
    flags = schema["properties"]["flags"]["items"]["enum"]
    assert flags == list(fts.SCREENING_FLAGS) and {"flags", "partly_eligible_note"} <= set(schema["required"])
    assert crit["version"] == "2.0"
    how = crit["how_to_apply"]
    assert all(flag in how for flag in flags) and "partly_eligible_note" in how
    assert f'start the reason with "{fts.NOT_DETERMINABLE_REASON}" and add the flag not_determinable' in how
    e4b = {c["code"]: c for c in crit["criteria"]}["E4b"]["rules"]
    assert "add the flag validation_possibly_used_for_tuning" in e4b and "add the flag results_not_usable" in e4b
    system_t, user_t = fts.load_prompt_template(prompt_path)
    notes_line = next(line for line in user_t.splitlines() if line.startswith("- notes:"))
    assert "flag" not in notes_line.lower()
    assert "- flags:" in user_t and "Do not write flags in notes" in user_t and "- partly_eligible_note:" in user_t
    sent = crit_path.read_text(encoding="utf-8") + system_t + user_t
    assert "Flags:" not in sent and '"partly eligible"' not in sent and '"results not usable"' not in sent
    system, user = fts.build_prompt(crit, "R1", "=== PAGE 1 ===\nsome text", template=(system_t, user_t), schema=schema)
    assert all(f'"{flag}"' in system + user for flag in flags)          # the schema with the flag list is sent


@pytest.fixture
def logged(stage, monkeypatch, override):
    """Six papers for the screening log. P01 agreed include; P02 agreed exclude with two "no" (C2, C3); P03 agreed
    exclude with one "no" (C2); P04 not determinable (C1) for both; P05 conflict (A include, B exclude C3); P06 partly
    eligible include (both). No random sample."""
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02", "P03", "P04", "P05", "P06")
    monkeypatch.setattr(fts, "mock_answer", scripted({
        "P02": {"A": "exclude:C2+C3", "B": "exclude:C2+C3"}, "P03": {"A": "exclude:C2", "B": "exclude:C2"},
        "P04": {"A": "nd:C1", "B": "nd:C1"}, "P05": {"B": "exclude:C3"}, "P06": {"A": "partly", "B": "partly"}}))
    stage.result = screen(stage)
    stage.sheet = stage.result["merged_sheet"]
    return stage


def final_log(st):
    return {r["paper_id"]: r for r in sheets.read_sheet(st.paths.screening_dir / "screening_final.csv").to_dict("records")}


def test_new_reviewer_and_merged_columns(logged):
    st = logged
    a = reviewer_sheet(st, "A")
    cols = list(sheets.read_sheet(st.paths.screening_dir / "reviewer_A.csv").columns)
    assert cols[cols.index("exclusion_reason") + 1: cols.index("exclusion_reason") + 4] == \
        ["screening_flags", "partly_eligible_note", "exclusion_page"]
    assert (a["P04"]["screening_flags"], a["P04"]["exclusion_code"]) == ("not_determinable", "C1")
    assert a["P04"]["exclusion_page"] == "1" and a["P01"]["exclusion_page"] == "" and a["P01"]["screening_flags"] == ""
    assert (a["P06"]["screening_flags"], a["P06"]["partly_eligible_note"]) == ("partly_eligible", "A: one analysis is out of scope")
    rows = merged_rows(st)
    assert (rows["P04"]["A_screening_flags"], rows["P04"]["B_screening_flags"]) == ("not_determinable", "not_determinable")
    assert (rows["P03"]["A_exclusion_page"], rows["P03"]["human_flags"]) == ("1", "")
    about = "\n".join(str(c.value or "") for c in openpyxl.load_workbook(st.sheet)["About"]["A"])
    assert "human_flags" in about and "not_determinable" in about and "or none (no flag applies)" in about
    assert "A_exclusion_page" in about and "A_screening_flags" in about and "not screening-log flags" in about


def test_the_screening_log_follows_the_plan(logged):
    st = logged
    fill_human(st.sheet, lambda r: {"P05": ("exclude", "C3", "the person read the PDF")}.get(r["paper_id"]))
    edit_cells(st.sheet, {"P01": {"human_flags": "Results not usable"}})
    result = fts.finalize_screening(st.out)
    log = sheets.read_sheet(st.paths.screening_dir / "screening_final.csv")
    assert list(log.columns) == fts.FINAL_COLUMNS
    r = final_log(st)
    assert r["P01"]["criteria_version"] == "9.9" and (r["P01"]["screener_A_outcome"], r["P01"]["screener_A_code"]) == ("include", "")
    assert (r["P01"]["final_outcome"], r["P01"]["first_failing_code"], r["P01"]["reason"], r["P01"]["page_section"]) == \
        ("include", "", "", "")
    assert r["P01"]["flags"] == "results_not_usable" and r["P01"]["decided_by"] == "both reviewers agreed"   # human_flags wins
    assert (r["P02"]["first_failing_code"], r["P02"]["reason"], r["P02"]["page_section"], r["P02"]["near_miss"]) == \
        ("C2", "why C2 is no", "p. 1", "no")                                    # two criteria "no": not a near miss
    assert (r["P03"]["near_miss"], r["P04"]["near_miss"], r["P05"]["near_miss"]) == ("yes", "yes", "yes")
    assert r["P04"]["flags"] == "not_determinable" and r["P04"]["reason"].startswith("not determinable from the report")
    assert (r["P05"]["screener_B_outcome"], r["P05"]["screener_B_code"], r["P05"]["first_failing_code"]) == ("exclude", "C3", "C3")
    assert (r["P05"]["reason"], r["P05"]["decided_by"], r["P05"]["notes"]) == ("why C3 is no", "human", "the person read the PDF")
    assert r["P05"]["agreement"] == "conflict" and r["P05"]["check_reason"] == "conflict: A include, B exclude"
    assert (r["P06"]["flags"], r["P06"]["partly_eligible_note"]) == ("partly_eligible", "A: one analysis is out of scope")
    near = sheets.read_sheet(result["near_misses"])
    assert list(near.columns) == fts.NEAR_MISS_COLUMNS and list(near["paper_id"]) == ["P03", "P04", "P05"]
    because = dict(zip(near["paper_id"], near["near_miss_because"]))
    assert because["P03"] == "reviewer A answered only one criterion 'no'; reviewer B answered only one criterion 'no'"
    assert because["P04"].startswith("not determinable from the report")
    assert "the reviewers disagreed" in because["P05"] and result["near_miss_ids"] == ["P03", "P04", "P05"]
    counts = {(x["measure"], x["value"]): int(x["n"]) for x in
              sheets.read_sheet(st.paths.screening_dir / fts.SUMMARY_FILE).to_dict("records")}
    assert counts["first_failing_code", "C2"] == 2 and counts["near_miss", "yes"] == 3
    assert counts["flags", "not_determinable"] == 1 and counts["final_outcome", "include"] == 2


def test_a_near_miss_because_a_reviewer_was_unsure(stage, monkeypatch, override):
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P01": {"A": "unsure:C1", "B": "unsure:C1"}}))
    result = screen(stage)
    fill_human(result["merged_sheet"], lambda r: ("exclude", "C1", None))
    fts.finalize_screening(stage.out)
    r = final_log(stage)["P01"]
    assert (r["near_miss"], r["first_failing_code"], r["reason"]) == ("yes", "C1", "")    # no reviewer excluded with C1
    near = sheets.read_sheet(stage.paths.screening_dir / fts.NEAR_MISS_FILE)
    assert near.iloc[0]["near_miss_because"] == "reviewer A was unsure; reviewer B was unsure"
    # agreement: both unsure; against the final exclude, unsure counts as "not include"
    t = {(r["comparison"], r["decisions"]): r for r in
         sheets.read_sheet(stage.paths.screening_dir / fts.AGREEMENT_FILE).to_dict("records")}
    ab = t["A vs B", "include / exclude / unsure"]
    assert (ab["n"], ab["agreement"], ab["kappa"]) == ("1", "1.0", "n/a")              # pe = 1: kappa not defined
    two = t["A vs B", "include / exclude only"]
    assert (two["n"], two["agreement"], two["kappa"]) == ("0", "n/a", "n/a")
    a_final = t["A vs final", "reviewer include / exclude / unsure vs final include / exclude"]
    assert (a_final["n"], a_final["agreement"], a_final["sensitivity_include"], a_final["specificity"]) == \
        ("1", "0.0", "n/a", "1.0")


def test_near_misses_with_one_no_from_either_reviewer_and_a_code_no_reviewer_gave(stage, monkeypatch, override):
    """P01: A has two "no" (C2, C3), B one (C2), same code: a near miss because of B. P02: both two "no" (C1, C2), the
    person excludes with C3 (no reviewer's code): the person's note is the reason, not a near miss. P03: agreed
    exclusion with different codes (A C1, B C2): it goes to a person for the code (§9.6); if the person leaves the
    code empty, there is no first_failing_code, and it is not a near miss."""
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02", "P03")
    monkeypatch.setattr(fts, "mock_answer", scripted({
        "P01": {"A": "exclude:C2+C3", "B": "exclude:C2"}, "P02": {"A": "exclude:C1+C2", "B": "exclude:C1+C2"},
        "P03": {"A": "exclude:C1+C3", "B": "exclude:C2+C3"}}))
    result = screen(stage)
    assert merged_rows(stage)["P03"]["human_check"] == "yes"                  # both excluded, different codes
    edit_cells(result["merged_sheet"], {"P02": {"human_exclusion_code": "C3", "human_notes": "C3 fails clearly"},
                                        "P03": {"human_decision": "exclude"}})
    final = fts.finalize_screening(stage.out)
    assert final["excluded_without_code"] == ["P03"]                         # listed (and logged) for the person
    assert run_log.read_events(stage.paths.event_log, event="exclusions_without_code")[-1]["paper_ids"] == ["P03"]
    log = final_log(stage)
    assert (log["P01"]["first_failing_code"], log["P01"]["near_miss"]) == ("C2", "yes")
    near = {r["paper_id"]: r for r in sheets.read_sheet(stage.paths.screening_dir / fts.NEAR_MISS_FILE).to_dict("records")}
    assert near["P01"]["near_miss_because"] == "reviewer B answered only one criterion 'no'"
    assert (log["P02"]["first_failing_code"], log["P02"]["reason"], log["P02"]["page_section"]) == \
        ("C3", "C3 fails clearly", "")
    assert (log["P02"]["decided_by"], log["P02"]["near_miss"]) == ("human", "no")
    assert (log["P03"]["first_failing_code"], log["P03"]["reason"], log["P03"]["near_miss"]) == ("", "", "no")
    assert (log["P03"]["screener_A_code"], log["P03"]["screener_B_code"]) == ("C1", "C2")
    assert sorted(near) == ["P01"]


def test_not_determinable_is_never_a_flag_of_an_included_paper(stage, monkeypatch, override):
    """P01/P02: A includes, B excludes because C1 is not determinable (a conflict). Included, the paper does not carry
    B's not_determinable (it means "no", i.e. exclude); excluded, it does (and is a near miss)."""
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01", "P02")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P01": {"B": "nd:C1"}, "P02": {"B": "nd:C1"}}))
    result = screen(stage)
    assert merged_rows(stage)["P01"]["B_screening_flags"] == "not_determinable"
    fill_human(result["merged_sheet"], lambda r: {"P01": ("include", None, None), "P02": ("exclude", "C1", None)}[r["paper_id"]])
    assert fts.finalize_screening(stage.out)["excluded_without_code"] == []
    log = final_log(stage)
    assert (log["P01"]["final_outcome"], log["P01"]["flags"], log["P01"]["near_miss"]) == ("include", "", "no")
    assert (log["P02"]["first_failing_code"], log["P02"]["flags"], log["P02"]["near_miss"]) == ("C1", "not_determinable", "yes")
    assert log["P02"]["reason"] == "not determinable from the report: C1"
    edit_cells(result["merged_sheet"], {"P01": {"human_flags": "not_determinable"}})
    status = fts.human_sheet_status(stage.out)
    assert status["invalid"] == [("P01", "human_flags has not_determinable, but the decision is include (a criterion "
                                         "that is not determinable from the report is answered 'no', so the paper is "
                                         "excluded)")]


def test_the_log_shows_the_criteria_version_the_reviewers_used(screened):
    st = screened
    for name, version in (("A", "9.8"), ("B", "")):           # e.g. B's row from before versions were recorded
        path = st.paths.screening_dir / f"reviewer_{name}.csv"
        df = sheets.read_sheet(path)
        df.loc[df["paper_id"] == "P01", "criteria_version"] = version
        df.loc[df["paper_id"] == "P02", "criteria_version"] = "" if name == "A" else "9.7"
        df.loc[df["paper_id"] == "P03", "criteria_version"] = ""
        sheets.write_sheet(df, path.with_suffix(""), formats=("csv",))
    fill_human(st.sheet, lambda r: ("include", None, None) if r["paper_id"] in ("P03", "P04") else None)
    fts.finalize_screening(st.out)
    log = final_log(st)
    assert (log["P01"]["criteria_version"], log["P02"]["criteria_version"]) == ("9.8", "9.7")
    assert log["P03"]["criteria_version"] == "9.9"                # none recorded: the criteria file's version
    assert log["P04"]["criteria_version"] == "9.9"
    df = sheets.read_sheet(st.paths.screening_dir / "reviewer_B.csv")
    df.loc[df["paper_id"] == "P04", "criteria_version"] = "9.6"
    sheets.write_sheet(df, (st.paths.screening_dir / "reviewer_B.csv").with_suffix(""), formats=("csv",))
    fts.finalize_screening(st.out)
    assert final_log(st)["P04"]["criteria_version"] == "9.9; 9.6"      # A and B differ: both are shown


def test_human_flags_are_checked_and_carried_over(logged):
    st = logged
    edit_cells(st.sheet, {"P01": {"human_flags": "partly eligible; not-a-flag"}, "P02": {"human_flags": "Not-Determinable"}})
    status = fts.human_sheet_status(st.out)
    assert ("P01", "human_flags 'not-a-flag' is not one of: partly_eligible, results_not_usable, "
                   "validation_possibly_used_for_tuning, not_determinable (or none for no flag)") in status["invalid"]
    assert not any(pid == "P02" for pid, _ in status["invalid"])        # spaces, "-" and letter case do not matter
    with pytest.raises(fts.HumanCheckNeeded, match="P01: human_flags 'not-a-flag' is not one of"):
        fts.finalize_screening(st.out)
    fts.merge_reviews(st.paths)                                          # carried over on a re-merge
    rows = merged_rows(st)
    assert (rows["P01"]["human_flags"], rows["P02"]["human_flags"]) == ("partly eligible; not-a-flag", "Not-Determinable")
    assert any(e["event"] == "human_entries_carried_over" and "P01" in e["paper_ids"]
               for e in run_log.read_events(st.paths.event_log))
    edit_cells(st.sheet, {"P01": {"human_flags": ""}, "P05": {"human_decision": "include"}, "P04": {"human_decision": "exclude"},
                          "P06": {"human_flags": "none"}})                # "none": the reviewers' partly_eligible is dropped
    fts.finalize_screening(st.out)
    log = final_log(st)
    assert log["P02"]["flags"] == "not_determinable" and log["P02"]["near_miss"] == "yes"
    assert (log["P06"]["flags"], log["P06"]["partly_eligible_note"]) == ("", "")
    assert log["P01"]["flags"] == "" and log["P04"]["flags"] == "not_determinable"   # empty: the reviewers' flags


def test_human_flags_none_cannot_be_combined_with_flags():
    allowed = list(fts.SCREENING_FLAGS)
    assert fts._parse_flags("None", allowed) == ([], [])
    assert fts._parse_flags("not determinable, Partly-Eligible", allowed) == (["partly_eligible", "not_determinable"], [])
    flags, problems = fts._parse_flags("none; results_not_usable", allowed)
    assert problems == ["human_flags has both 'none' and flags; write either the flags or none"]


def test_cohen_kappa_by_hand():
    pairs = [("include", "include")] * 4 + [("exclude", "exclude")] * 3 + [("include", "exclude")] + \
        [("exclude", "include")] * 2
    # po = 7/10; pe = 0.5 * 0.6 + 0.5 * 0.4 = 0.5; kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
    assert fts.percent_agreement(pairs) == pytest.approx(0.7) and fts.cohen_kappa(pairs) == pytest.approx(0.4)
    assert fts.cohen_kappa([("include", "include")] * 5) is None          # pe = 1: not defined
    assert fts.cohen_kappa([]) is None and fts.percent_agreement([]) is None
    assert fts.cohen_kappa([("a", "b"), ("b", "a")]) == pytest.approx(-1.0)


def test_the_agreement_table(logged):
    st = logged
    fill_human(st.sheet, lambda r: {"P05": ("exclude", "C3", None)}.get(r["paper_id"]))
    edit_cells(st.sheet, {"P04": {"human_decision": "exclude"}})
    result = fts.finalize_screening(st.out)
    t = {(r["comparison"], r["decisions"]): r for r in sheets.read_sheet(result["agreement"]).to_dict("records")}
    ab = t["A vs B", "include / exclude / unsure"]
    assert ab["n"] == "6" and float(ab["agreement"]) == pytest.approx(5 / 6, abs=1e-4)      # shown with 4 decimals
    # A: include P01, P05, P06; exclude P02, P03, P04. B: include P01, P06; exclude P02-P05.
    pairs = [("include", "include"), ("exclude", "exclude"), ("exclude", "exclude"), ("exclude", "exclude"),
             ("include", "exclude"), ("include", "include")]
    assert float(ab["kappa"]) == pytest.approx(round(fts.cohen_kappa(pairs), 4))
    a_final = t["A vs final", "reviewer include / exclude / unsure vs final include / exclude"]
    # final: include P01, P06; exclude P02-P05. A's sensitivity 2/2, specificity 3/4.
    assert (float(a_final["sensitivity_include"]), float(a_final["specificity"])) == (1.0, 0.75)
    b_final = t["B vs final", "reviewer include / exclude / unsure vs final include / exclude"]
    assert (float(b_final["agreement"]), b_final["kappa"]) == (1.0, "1.0")


def _reference(st, rows):
    path = st.root / "reference.csv"
    path.write_text("paper_id,decision\n" + "".join(f"{p},{d}\n" for p, d in rows), encoding="utf-8")
    return path


def test_validation_against_a_reference(logged, override):
    st = logged
    # A: include P01, P05, P06; B: include P01, P06; consensus: P01, P06 include, P05 to a person, P02-P04 exclude
    ref = _reference(st, [("P01", "include"), ("P02", "exclude"), ("P03", "exclude"), ("P05", "include"),
                          ("P06", "include"), ("P99", "include")])
    override("screening_validation", min_sensitivity=2 / 3, min_agreement=0.8)
    report = fts.validation_report(st.out, ref)
    res = report["results"]
    assert (res["A"]["sensitivity_include"], res["A"]["agreement"], res["A"]["result"]) == (1.0, 1.0, "PASS")
    assert (res["B"]["sensitivity_include"], res["B"]["agreement"]) == (round(2 / 3, 4), 0.8)
    assert res["B"]["result"] == "PASS" and res["B"]["missed_includes"] == "P05"          # exactly at both limits
    assert res["consensus"]["n_unsure_or_to_person"] == 1 and res["consensus"]["missed_includes"] == ""
    assert res["consensus"]["result"] == "PASS"
    assert report["missing_in_screening"] == ["P99"] and report["missing_in_reference"] == ["P04"]
    md = report["md"].read_text(encoding="utf-8")
    assert "P99" in md and "P04" in md and "| reviewer B | 5 |" in md and fts.MOCK_NOTE in md
    csv = sheets.read_sheet(report["csv"])
    assert list(csv.columns) == fts.VALIDATION_COLUMNS and list(csv["screener"]) == ["reviewer A", "reviewer B", "AI consensus"]
    assert set(csv["in_reference_not_screened"]) == {"P99"} and set(csv["screened_not_in_reference"]) == {"P04"}
    override("screening_validation", min_sensitivity=0.67, min_agreement=0.8)            # just above 2/3
    assert fts.validation_report(st.out, ref)["passed"] == {"A": True, "B": False, "consensus": False}
    override("screening_validation", min_sensitivity=0.5, min_agreement=0.81)            # just above B's 0.8
    assert fts.validation_report(st.out, ref)["passed"]["B"] is False


def test_validation_lists_failed_papers_and_refuses_bad_references(stage, monkeypatch, override):
    stage.pdfs("P01", "P02")
    monkeypatch.setenv("MOCK_FAILURES", "P02:B:api_error")
    screen(stage)
    report = fts.validation_report(stage.out, _reference(stage, [("P01", "include"), ("P02", "exclude")]))
    assert report["results"]["B"]["n"] == 1 and report["results"]["B"]["not_compared"] == "P02 (api_error)"
    assert report["results"]["consensus"]["n_unsure_or_to_person"] == 1
    # no include in the reference: sensitivity cannot be computed, so no screener can pass
    only_excludes = fts.validation_report(stage.out, _reference(stage, [("P01", "exclude"), ("P02", "Exclude ")]))
    assert {r["sensitivity_include"] for r in only_excludes["results"].values()} == {"n/a"}
    assert only_excludes["passed"] == {"A": False, "B": False, "consensus": False}
    with pytest.raises(ValueError, match="P02 \\(row 3\\): decision 'maybe' is not include or exclude"):
        fts.validation_report(stage.out, _reference(stage, [("P01", "include"), ("P02", "maybe")]))
    with pytest.raises(ValueError, match="P01 \\(row 3\\): the paper appears more than once"):
        fts.validation_report(stage.out, _reference(stage, [("P01", "include"), ("P01", "exclude")]))
    no_column = stage.root / "no_column.csv"
    no_column.write_text("paper_id,outcome\nP01,include\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no column\\(s\\) \\['decision'\\]"):
        fts.validation_report(stage.out, no_column)
    assert not (stage.paths.screening_dir / "screening_validation.md").read_text(encoding="utf-8").count("P01 (row")
    override("screening_validation", reference_file="")
    with pytest.raises(ValueError, match="No reference file"):
        fts.validation_report(stage.out)                                   # none configured
    override("screening_validation", reference_file=str(_reference(stage, [("P01", "include")])))
    assert fts.validation_report(stage.out)["results"]["A"]["n"] == 1     # the configured file
    with pytest.raises(FileNotFoundError, match="Reference file not found"):
        fts.validation_report(stage.out, stage.root / "nothing.csv")


def test_old_saved_answers_without_flags_are_asked_again(stage):
    stage.pdfs("P01", "P02")
    screen(stage)
    raw = stage.paths.screening_dir / "raw" / "A" / "P01.json"
    saved = json.loads(raw.read_text(encoding="utf-8"))
    del saved["answer"]["flags"], saved["answer"]["partly_eligible_note"]     # as saved before flags existed
    raw.write_text(json.dumps(saved), encoding="utf-8")
    plan = fts.plan_reviewers(stage.out, mock=True).set_index(["reviewer", "paper_id"])
    assert plan.loc[("A", "P01"), "action"] == "send"
    assert plan.loc[("A", "P01"), "reason"].startswith("the saved answer does not pass the current answer checks")
    assert plan.loc[("A", "P02"), "action"] == "reuse"
    n = len(api_log(stage))
    assert screen(stage)["calls"] == {"A": 1, "B": 0} and len(api_log(stage)) == n + 1


# --- the command line -------------------------------------------------------------------------------------------------------
WRAPPER = r'''
import json, runpy, sys
from pathlib import Path
sys.dont_write_bytecode = True
setup = json.loads(sys.argv[1])
sys.path[:0] = [setup["helpers"], setup["helpers"] + "/screening"]
import fulltext_screening, pdf_quality_check, pdf_to_text
# the test's own criteria and prompt; no record file from the real project
fulltext_screening.settings_files = lambda: {k: Path(v) for k, v in setup["files"].items()}
pdf_quality_check.C.RECORDS_CSV = Path(setup["records"])
sys.argv = ["main.py", "screening", *sys.argv[2:]]
runpy.run_path(setup["cli"], run_name="__main__")
'''


def run_cli(st, *args):
    setup = {"helpers": str(PIPELINE_DIR / "helpers"), "cli": str(PIPELINE_DIR / "main.py"),
             "files": {k: str(v) for k, v in st.files.items()}, "records": str(st.root / "no_records.csv")}
    env = {k: v for k, v in os.environ.items() if k != "MOCK_FAILURES"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-c", WRAPPER, json.dumps(setup), *map(str, args)], cwd=PIPELINE_DIR,
                          env=env, capture_output=True, text=True, timeout=300)


def test_command_line_exit_codes(stage):
    stage.pdfs("P01", "P02", "P03", "IMG")
    r = run_cli(stage, "screen", "--pdf-dir", stage.pdf, "--out", stage.out, "--mock")
    assert r.returncode == 2, r.stdout + r.stderr                       # stopped for the human step
    out = r.stdout
    for part in ("Reviewers:", "provider mock", "Settings files used:", "input/settings/config.toml", "sha256",
                 "Output folder:", fts.MOCK_NOTE, "Summary:", "agreement:", "Next step", "finalize --out"):
        assert part in out, part
    assert str(stage.files["criteria"].name) in out
    r = run_cli(stage, "finalize", "--out", stage.out)
    assert r.returncode == 2 and "STOPPED" in r.stdout and "IMG" in r.stdout
    r = run_cli(stage, "finalize", "--out", stage.out, "--allow-pending")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pending" in r.stdout and "nothing for stage 4" in r.stdout          # every row is still pending
    sheet = stage.paths.screening_dir / fts.MERGED_FILE
    fill_human(sheet, lambda row: ("weird", None, None) if row["paper_id"] == "IMG" else None)
    r = run_cli(stage, "finalize", "--out", stage.out)
    assert r.returncode == 2 and "'weird' is not include or exclude" in r.stdout
    fill_human(sheet, lambda row: ("include", None, None) if row["paper_id"] == "P01" else decide_like_reviewer_a(row))
    r = run_cli(stage, "finalize", "--out", stage.out)
    assert r.returncode == 0 and "included: 1" in r.stdout, r.stdout + r.stderr
    assert "main.py step0" in r.stdout and "near-miss exclusions:" in r.stdout
    ref = _reference(stage, [("P01", "include"), ("P02", "exclude"), ("P03", "exclude"), ("P77", "include")])
    r = run_cli(stage, "validate", "--out", stage.out, "--reference", ref)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "AI consensus" in r.stdout and ("PASS" in r.stdout or "FAIL" in r.stdout)
    assert "in the reference but not screened: P77" in r.stdout and "screened but not in the reference: IMG" in r.stdout
    assert (stage.paths.screening_dir / "screening_validation.md").is_file()
    if not rs.section("screening_validation")["reference_file"]:          # no reference configured (yet)
        r = run_cli(stage, "validate", "--out", stage.out)
        assert r.returncode == 1 and "No reference file" in r.stdout
    r = run_cli(stage, "screen", "--pdf-dir", stage.root / "missing", "--out", stage.out, "--mock")
    assert r.returncode == 1 and "ERROR" in r.stdout and "PDF folder not found" in r.stdout
    r = run_cli(stage, "finalize", "--out", stage.root / "never_screened")
    assert r.returncode == 1 and "run the screening first" in r.stdout


def test_a_trailing_repeated_criterion_is_removed_without_a_correction_call():
    import fulltext_screening as fs2
    codes = ["E1", "E2"]
    obj = {"criteria": [{"code": "E1"}, {"code": "E2"}, {"code": "E2", "reason": "duplicate guard", "quote": ""}],
           "notes": ""}
    assert fs2.repair_answer(obj, codes) and [c["code"] for c in obj["criteria"]] == ["E1", "E2"]
    assert fs2.REPAIRED_MARK in obj["notes"]
    other = {"criteria": [{"code": "E1"}, {"code": "E3"}, {"code": "E2"}], "notes": ""}   # not a clean repeat: kept
    assert fs2.repair_answer(other, codes) == [] and len(other["criteria"]) == 3


def test_exclusions_for_different_criteria_go_to_a_person_for_the_code():
    """§9.6: every exclusion needs one first failing code (the flow diagram). Both reviewers exclude, but A says E6
    and B says E7: a person types the code; the agreed decision is suggested."""
    import fulltext_screening as fs2
    base = {"status": "ok", "decision": "exclude", "file_name": "P1.pdf"}
    row, group = fs2._merge_row("P1", {**base, "exclusion_code": "E6"}, {**base, "exclusion_code": "E7"}, {}, ["E6", "E7"])
    assert group == "code" and row["human_check"] == "yes" and row["suggested_decision"] == "exclude"
    assert row["check_reason"].startswith(fs2.CODE_CONFLICT_REASON) and "A E6 / B E7" in row["check_reason"]
    row, group = fs2._merge_row("P1", {**base, "exclusion_code": "E6"}, {**base, "exclusion_code": "E6"}, {}, ["E6", "E7"])
    assert group == "agreed" and row["human_check"] == "no"


def test_code_agreement_and_the_error_bound_of_the_random_check():
    """The agreement table adds how often both reviewers exclude with the same code, and the random check of agreed
    decisions as an upper bound of the error rate among the agreed decisions nobody checked."""
    def reviewer(decision, code=""):
        return {"decision": decision, "status": "ok", "exclusion_code": code}
    rows, a_rows, b_rows = [], {}, {}
    for i in range(30):                    # 30 agreed includes, 10 of them checked, none overturned
        pid = f"I{i:02d}"
        a_rows[pid] = b_rows[pid] = reviewer("include")
        rows.append({"paper_id": pid, "final_outcome": "include", "screener_A_outcome": "include", "agreement": "agree",
                     "human_check": "yes" if i < 10 else "no", "check_reason": fts.SAMPLED_REASON if i < 10 else ""})
    for i in range(20):                    # 20 agreed excludes; 10 checked, 1 overturned; 4 with different codes
        pid = f"X{i:02d}"
        a_rows[pid], b_rows[pid] = reviewer("exclude", "C1"), reviewer("exclude", "C2" if i < 4 else "C1")
        rows.append({"paper_id": pid, "final_outcome": "include" if i == 10 else "exclude",
                     "screener_A_outcome": "exclude", "agreement": "agree",
                     "human_check": "yes" if i < 4 or 10 <= i < 20 else "no",
                     "check_reason": fts.CODE_CONFLICT_REASON if i < 4 else fts.SAMPLED_REASON if i >= 10 else ""})
    t = {r["comparison"]: r for r in fts.agreement_table(rows, a_rows, b_rows).to_dict("records")}
    code = [r for r in fts.agreement_table(rows, a_rows, b_rows).to_dict("records")
            if r["decisions"] == "exclusion code, when both exclude"][0]
    assert (code["n"], code["agreement"]) == (20, 0.8)
    inc, exc = t["random check of agreed includes"], t["random check of agreed excludes"]
    assert (inc["n"], inc["agreement"]) == (10, 1.0)
    upper = 1 - 0.05 ** (1 / 10)          # exact one-sided 95% bound when 0 of 10 are wrong (about 0.26)
    assert f"{round(upper, 4)}" in inc["note"] and f"about {round(upper * 20)} of the 20 unchecked" in inc["note"]
    assert (exc["n"], exc["agreement"]) == (10, 0.9) and "1 of 10 overturned" in exc["note"]
    lo, hi = fts.wilson_interval(1, 10)
    assert f"{round(hi, 4)}" in exc["note"] and "of the 6 unchecked agreed excludes" in exc["note"]


def test_wilson_interval():
    assert fts.wilson_interval(0, 0) is None
    lo, hi = fts.wilson_interval(19, 20)
    assert lo == pytest.approx(0.7639, abs=1e-3) and hi == pytest.approx(0.9911, abs=1e-3)
    assert fts.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_keyword_check_marks_e7_exclusions_and_includes_for_a_look(tmp_path):
    (tmp_path / "P1.md").write_text("We trained a convolutional neural network (CNN). " * 8, encoding="utf-8")
    (tmp_path / "P2.md").write_text("Colonies were counted by hand. A CNN was mentioned once.", encoding="utf-8")
    (tmp_path / "P3.md").write_text("U-Net and ResNet-50 and YOLOv5 deep learning " * 2, encoding="utf-8")
    rows = [{"paper_id": "P1", "final_outcome": "exclude", "first_failing_code": "E7"},
            {"paper_id": "P2", "final_outcome": "include", "first_failing_code": ""},
            {"paper_id": "P3", "final_outcome": "include", "first_failing_code": ""},
            {"paper_id": "P4", "final_outcome": "include", "first_failing_code": ""}]          # no text
    kw = {r["paper_id"]: r for r in fts.keyword_check(rows, tmp_path).to_dict("records")}
    assert kw["P1"]["dl_terms"] == 24 and "E7" in kw["P1"]["check_hint"]
    assert kw["P2"]["dl_terms"] == 1 and "only 1 time" in kw["P2"]["check_hint"]
    assert kw["P3"]["check_hint"] == "" and kw["P4"]["dl_terms"] == "" and kw["P4"]["check_hint"] == ""


def test_a_drawn_paper_excluded_for_different_criteria_counts_in_the_random_check(stage, override, monkeypatch):
    """The seeded draw of agreed excludes takes from all papers both reviewers excluded. A drawn paper whose codes
    differ is checked by a person anyway; its check reason says it was also drawn, so the random check (and its
    error bound) has the full number of drawn papers."""
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=3)
    stage.pdfs("P01", "P02", "P03")
    monkeypatch.setattr(fts, "mock_answer", scripted({
        "P01": {"A": "exclude:C1", "B": "exclude:C3"}, "P02": {"A": "exclude:C2", "B": "exclude:C2"},
        "P03": {"A": "exclude:C1", "B": "exclude:C2"}}))
    screen(stage)
    rows = merged_rows(stage)
    assert rows["P02"]["check_reason"] == fts.SAMPLED_REASON
    for pid in ("P01", "P03"):
        reason = rows[pid]["check_reason"]
        assert reason.startswith(fts.CODE_CONFLICT_REASON) and reason.endswith(f"also drawn in the {fts.SAMPLED_REASON}")


def test_a_settings_change_during_the_screening_stops_the_whole_run(stage, monkeypatch):
    stage.pdfs("P01", "P02", "P03")
    real = fts._decide

    def decide(name, reviewer, paper_row, *a, **k):
        if paper_row["paper_id"] == "P02":
            raise rs.SettingsChanged("input/settings/config.toml was changed after the pipeline loaded its settings.")
        return real(name, reviewer, paper_row, *a, **k)

    monkeypatch.setattr(fts, "_decide", decide)
    with pytest.raises(RuntimeError, match="was changed"):
        screen(stage)


def test_a_decision_typed_for_an_earlier_pdf_is_not_reused(stage, monkeypatch):
    """The person decided P01 (a conflict); then its PDF is replaced and screened again: the old decision is not used
    (moved into human_notes with the mark), so the person decides again on the new PDF. P02 keeps its entry."""
    stage.pdfs("P01", "P02")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P01": {"B": "exclude:C3"}, "P02": {"B": "exclude:C3"}}))
    result = screen(stage)
    fill_human(result["merged_sheet"], lambda r: ("include", None, "checked p. 3"))
    shutil.copy(stage.pdf / "P02.pdf", stage.pdf / "P01.pdf")          # another file under the same name
    screen(stage, only=["P01"])
    rows = merged_rows(stage)
    assert rows["P01"]["human_decision"] == "" and rows["P01"]["human_notes"].startswith(fts.EARLIER_PDF_MARK)
    assert "human_decision=include" in rows["P01"]["human_notes"] and rows["P01"]["human_notes"].endswith("checked p. 3")
    assert rows["P02"]["human_decision"] == "include"


def test_only_the_code_typed_settles_an_exclusion_for_different_criteria(stage, monkeypatch, override):
    override("fulltext_screening", human_check_agreed_include=0, human_check_agreed_exclude=0)
    stage.pdfs("P01")
    monkeypatch.setattr(fts, "mock_answer", scripted({"P01": {"A": "exclude:C1", "B": "exclude:C3"}}))
    result = screen(stage)
    fill_human(result["merged_sheet"], lambda r: (None, "C3", None))      # as the check reason asks: the code only
    fts.finalize_screening(stage.out)
    r = final_log(stage)["P01"]
    assert (r["final_outcome"], r["first_failing_code"], r["decided_by"]) == ("exclude", "C3", fts.DECIDED_BY_HUMAN)


def test_a_wrong_mock_failures_value_stops_the_screening_with_its_message(stage, monkeypatch):
    stage.pdfs("P01")
    monkeypatch.setenv("MOCK_FAILURES", "P01:A:explode")
    with pytest.raises(ValueError, match="the kind must be one of"):
        screen(stage)


def test_a_mistyped_option_exits_with_code_1(stage):
    r = run_cli(stage, "screen", "--bogus")
    assert r.returncode == 1 and "ERROR" in r.stderr


def test_retry_failed_false_keeps_a_saved_failure(stage, monkeypatch):
    """The notebook runs the reviewers with retry_failed=False: running all cells again never sends a failed paper
    again (each attempt is paid). The default (the commands' screen) still retries it."""
    stage.pdfs("P01", "P02")
    monkeypatch.setenv("MOCK_FAILURES", "P01:B:api_error")
    screen(stage)
    n = len(api_log(stage))
    plan = fts.plan_reviewers(stage.out, mock=True, retry_failed=False)
    assert set(plan.loc[plan["paper_id"] == "P01"].set_index("reviewer")["action"].items()) >= {("B", fts.ACTION_KEEP_FAILED)}
    res = fts.run_reviewers(stage.out, mock=True, retry_failed=False)
    assert len(api_log(stage)) == n and res["status_counts"]["B"].get("api_error") == 1
    monkeypatch.setenv("MOCK_FAILURES", "")
    fts.run_reviewers(stage.out, mock=True)                        # the default sends it again
    assert len(api_log(stage)) == n + 1
