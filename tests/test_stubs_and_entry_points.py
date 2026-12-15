"""Tests for the stage-1/2 stubs, the entry point main.py and the delivery files (.env.example, .gitignore, README).

- The stubs raise NotImplementedError with a TODO list; their small helpers work.
- main.py search and main.py tiab print what is missing and exit with code 3; main.py lists every step and passes
  the stage commands' own options through, from any folder.
- .env.example names the reviewers' key variables with empty values; .gitignore keeps keys, PDFs and the papers' text
  out of git, and keeps the results and the AI's answers.
"""
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

import literature_search as ls
import review_settings
import tiab_screening as tiab

PIPELINE_DIR = Path(__file__).resolve().parent.parent


def _run_script(name, *args, cwd):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-B", str(PIPELINE_DIR / name), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def _records(n=3, **extra):
    cols = ls.record_columns()
    rows = [{c: f"{c} {i}" for c in cols} for i in range(1, n + 1)]
    for i, r in enumerate(rows, 1):
        r[cols[0]] = f"R{i:05d}"
    df = pd.DataFrame(rows)
    for k, v in extra.items():
        df[k] = v
    return df


# --- stage 1 stub -------------------------------------------------------------------------------------------------
def test_run_search_is_a_stub_with_todo_list(tmp_path):
    with pytest.raises(NotImplementedError) as e:
        ls.run_search()
    msg = str(e.value)
    assert "not built yet" in msg and "TODO" in msg
    for word in ("database connectors", "deduplication", "export"):
        assert word in msg
    with pytest.raises(NotImplementedError):
        ls.run_search("search_strategy.toml", out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []   # nothing written


def test_record_columns_follow_config():
    rec = review_settings.section("records")
    configured = [rec[k] for k in ("id_column", "title_column", "doi_column", "journal_column") if rec[k]]
    cols = ls.record_columns()
    assert cols[:len(configured)] == configured
    assert cols[len(configured):] == list(ls.EXTRA_COLUMNS)


def test_write_and_read_records_round_trip(tmp_path):
    df = _records(extra_note=["a", "é", ""])
    path = ls.write_records(df, tmp_path / "sub" / ls.RECORDS_FILE)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")            # UTF-8 with BOM
    back = ls.read_records(path)
    assert list(back.columns) == ls.record_columns() + ["extra_note"]   # record columns first, others kept
    assert back["extra_note"].tolist() == ["a", "é", ""]
    assert back[ls.record_columns()[0]].tolist() == ["R00001", "R00002", "R00003"]
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("change, expected", [
    (lambda d: d.drop(columns=[ls.record_columns()[1]]), "missing column"),
    (lambda d: d.assign(**{ls.record_columns()[0]: ["R1", "R1", "R2"]}), "more than once"),
    (lambda d: d.assign(**{ls.record_columns()[0]: ["R1", " ", "R2"]}), "empty"),
    (lambda d: d.assign(**{ls.record_columns()[0]: ["R1", "a/b", "R 3"]}), "file name"),
])
def test_bad_records_are_refused(tmp_path, change, expected):
    df = change(_records())
    assert any(expected in p for p in ls.check_records(df))
    with pytest.raises(ValueError, match=expected):
        ls.write_records(df, tmp_path / "records.csv")
    assert not (tmp_path / "records.csv").exists()
    df.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match=expected):
        ls.read_records(tmp_path / "bad.csv")


def test_read_records_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Records file not found"):
        ls.read_records(tmp_path / "nope.csv")


def test_example_strategy_is_marked_stub_and_valid():
    name = review_settings.section("search")["search_strategy_file"]
    s = ls.load_strategy(name)
    assert s["strategy"]["status"] == "stub"
    assert "STUB" in review_settings.load_text(name)
    assert s["database"] and s["block"]
    q = ls.generic_query(s)
    assert q.count(" AND ") == len(s["block"]) - 1 and '"deep learning"' in q
    lines = ls.describe_strategy(s)
    assert any(line.startswith("databases: ") for line in lines)


def test_bad_strategy_is_refused(tmp_path):
    bad = tmp_path / "strategy.toml"
    bad.write_text('[strategy]\nstatus = "stub"\n[limits]\ndate_from = ""\ndate_to = ""\nlanguages = []\n'
                   'document_types = []\n[[block]]\nname = "x"\nterms = []\n', encoding="utf-8")
    with pytest.raises(ValueError) as e:
        ls.load_strategy(bad)
    assert "no [[database]]" in str(e.value) and "non-empty list" in str(e.value)
    bad.write_text("not = [valid", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid TOML"):
        ls.load_strategy(bad)


# --- stage 2 stub -------------------------------------------------------------------------------------------------
def test_tiab_screening_and_retrieval_are_stubs(tmp_path):
    with pytest.raises(NotImplementedError) as e:
        tiab.run_tiab_screening(tmp_path / "records.csv", tmp_path, mock=True)
    msg = str(e.value)
    assert "not built yet" in msg and "TODO" in msg and "tiab_screening" in msg
    with pytest.raises(NotImplementedError) as e:
        tiab.retrieve_pdfs(tmp_path / "included_records.csv", tmp_path / "pdfs")
    assert "TODO" in str(e.value) and "open-access" in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_lenient_decision():
    assert tiab.lenient_decision([("E1", "yes"), ("E2", "unclear"), ("E3", "unclear")]) == ("include", "")
    assert tiab.lenient_decision([("E1", "yes"), ("E2", "no"), ("E3", "no")]) == ("exclude", "E2")
    assert tiab.lenient_decision([("E1", "unclear"), ("E2", "no")]) == ("exclude", "E2")
    with pytest.raises(ValueError):
        tiab.lenient_decision([("E1", "maybe")])
    with pytest.raises(ValueError):
        tiab.lenient_decision([])


def test_missing_pdfs(tmp_path):
    path = ls.write_records(_records(3), tmp_path / tiab.INCLUDED_RECORDS_FILE)
    pdfs = tmp_path / "pdfs"
    assert tiab.missing_pdfs(path, pdfs) == ["R00001", "R00002", "R00003"]   # folder not there yet
    pdfs.mkdir()
    (pdfs / "R00001.pdf").write_bytes(b"%PDF-1.4")
    (pdfs / "R00003.PDF").write_bytes(b"%PDF-1.4")
    (pdfs / "R00002.txt").write_text("not a pdf")
    assert tiab.missing_pdfs(path, pdfs) == ["R00002"]


# --- stage 1 and 2 entry points -----------------------------------------------------------------------------------
def test_run_stage1_prints_plan_and_exits_3(tmp_path):
    r = _run_script("main.py", "search", cwd=tmp_path)   # works from any folder
    assert r.returncode == 3, r.stdout + r.stderr
    assert "NOT BUILT YET" in r.stdout and "TODO" in r.stdout and "generic query" in r.stdout
    assert ls.RECORDS_FILE in r.stdout and "main.py screening screen" in r.stdout
    assert list(tmp_path.iterdir()) == []


def test_run_stage2_prints_plan_and_exits_3(tmp_path):
    r = _run_script("main.py", "tiab", "--records", str(tmp_path / "records.csv"), "--mock",
                    "--out", str(tmp_path / "out"), cwd=tmp_path)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "NOT BUILT YET" in r.stdout and "TODO" in r.stdout and "mock" in r.stdout.lower()
    assert tiab.INCLUDED_RECORDS_FILE in r.stdout and "Full-text retrieval" in r.stdout
    assert list(tmp_path.iterdir()) == []


# --- main.py ------------------------------------------------------------------------------------------------------
def test_main_lists_every_step_from_any_folder(tmp_path):
    r = _run_script("main.py", "--help", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    for step in ("search", "tiab", "screening", "cost", "step0", "step1", "compare", "step2", "reassemble", "step3",
                 "finalize", "check", "--set"):
        assert step in r.stdout, step
    assert list(tmp_path.iterdir()) == []


def test_main_passes_the_screening_options_through(tmp_path):
    r = _run_script("main.py", "screening", "screen", "--help", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "--pdf-dir" in r.stdout and "--out" in r.stdout and "--mock" in r.stdout and "--only" in r.stdout
    r = _run_script("main.py", "screening", "nonsense", cwd=tmp_path)
    assert r.returncode == 1 and "ERROR" in r.stderr       # a wrong command line: exit code 1, as stage 3 promises


def test_main_set_must_be_known_when_main_starts(tmp_path):
    """--set chooses the folders before the helpers are imported (main.py reads it first); when main is imported, a
    --set that differs from the folders already chosen (PAPER_SET) stops at once, before any step runs."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PAPER_SET": "one"}
    code = (f"import sys; sys.path.insert(0, {str(PIPELINE_DIR)!r}); import main; "
            "sys.exit(main.main(['check', '--set', 'other']))")
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 1 and "PAPER_SET=other" in r.stderr, r.stdout + r.stderr
    assert list(tmp_path.iterdir()) == []


# --- delivery files -----------------------------------------------------------------------------------------------
def test_env_example_names_both_keys_with_empty_values():
    lines = (PIPELINE_DIR / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(line.split("=", 1) for line in lines if line.strip() and not line.lstrip().startswith("#"))
    names = {r["api_key_env"] for r in review_settings.reviewers().values()}
    assert names == {"REVIEWER_A_API_KEY", "REVIEWER_B_API_KEY"}
    assert set(values) == names
    assert all(v.strip() == "" for v in values.values())
    text = "\n".join(lines).lower()
    for word in ("bedrock", "anthropic", "openai", "aws credentials", "never committed"):
        assert word in text


def _git(*args, cwd, stdin=None):
    return subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=60)


def test_gitignore_keeps_keys_and_pdfs_out_of_git():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    top = _git("rev-parse", "--show-toplevel", cwd=PIPELINE_DIR)
    if top.returncode != 0:
        pytest.skip("the pipeline folder is not inside a git repository")
    repo = Path(top.stdout.strip())
    own = os.path.relpath(PIPELINE_DIR / ".gitignore", repo)
    ignored = ["output/test/screening/logs/api_calls.jsonl",
               "output/test/extraction/1_page_reading/200dpi/comparison.md",
               "output/extraction/1_page_reading/api_calls.jsonl",
               "output/screening/logs/api_calls.jsonl",
               "output/test/extraction/1_page_reading/200dpi/R00001/A_p1.json",
               "output/extraction/1_page_reading/200dpi/R00001/A_p1.json",
               "output/screening/stage3_fulltext_screening/requests/B/R00001.json",
               ".env", ".env.local", "input/pdfs/R04141.pdf", "input/pdfs/X.PDF", "output/mock_run/logs/api_calls.jsonl",
               ".venv/bin/python", "helpers/__pycache__/x.pyc", ".pytest_cache/v", "output/screening/01_text/R1.json.tmp",
               "output/screening/stage3_fulltext_screening/pdfs_included/R00001.pdf",
               "output/test/screening/stage3_fulltext_screening/pdfs_included/R00001.pdf",
               "output/test/mock_run/logs/api_calls.jsonl"]
    kept = [  # the AI's answers are kept; what holds the papers' text is not
            "output/screening/stage3_fulltext_screening/raw/A/R00001.json",
            "output/test/screening/stage3_fulltext_screening/raw/B/R00001.json",
            "output/test/extraction/2_extraction/R00001/B_extracted.json",
            ".env.example", "input/pdfs/.gitkeep", "input/settings/paper_sets.toml", "README.md", "main.py", "eda_extracted_data.ipynb",
            "input/settings/config.toml", "input/prompts/page_reading.md", "output/screening/01_qa/qa_report.csv",
            "output/screening/stage3_fulltext_screening/screening_final.csv", "output/test/extraction/3_merge/R00065/merged_ids.json", "output/test/extraction/3_merge/decisions/carried.csv",
            "output/test/extraction/4_final/extraction_final.xlsx", "output/test/screening/stage3_fulltext_screening/screening_final.csv", "output/test/eda/tables/T01.csv"]
    rel = {p: os.path.relpath(PIPELINE_DIR / p, repo) for p in ignored + kept}
    r = _git("check-ignore", "--no-index", "-v", "-n", "-z", "--stdin", cwd=repo, stdin="\0".join(rel.values()) + "\0")
    fields = r.stdout.split("\0")
    result = {fields[i + 3]: (fields[i], fields[i + 2]) for i in range(0, len(fields) - 3, 4)}
    for p in ignored:
        source, pattern = result[rel[p]]
        assert source == own and not pattern.startswith("!"), f"{p} is not ignored by the pipeline's .gitignore"
    for p in kept:
        source, pattern = result[rel[p]]
        assert source == "" or pattern.startswith("!"), f"{p} should not be ignored (matched {pattern!r})"


def test_readme_has_no_key_and_names_the_commands():
    text = (PIPELINE_DIR / "README.md").read_text(encoding="utf-8")
    for cmd in ("main.py screening screen", "main.py screening finalize", "main.py step0", "main.py step1",
                "main.py step2", "main.py step3", "main.py finalize", "main.py check", "main.py search", "main.py tiab",
                "--set test", 'cd Auto-Systematic-Review-pipeline', "cp .env.example .env", "--mock"):
        assert cmd in text
    for name in ("REVIEWER_A_API_KEY", "REVIEWER_B_API_KEY"):
        assert name in text and not re.search(rf"{name}\s*=\s*[A-Za-z0-9]", text)   # the name, never a value
    config = tomllib.loads((PIPELINE_DIR / "input" / "settings" / "config.toml").read_text(encoding="utf-8"))
    assert config["fulltext_screening"]["included_pdf_folder"] in text
