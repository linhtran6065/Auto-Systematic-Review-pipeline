"""Tests for helpers/run_log.py (the event log for non-AI events), and for the one change made to
helpers/screening/pdf_quality_check.py: the record file is optional (design contract section 4). All files in tmp_path."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import pdf_quality_check as qa
import review_settings
import run_log
from conftest import prose


# =====================================================================================================================
# run_log
# =====================================================================================================================
def test_log_event_writes_one_json_line(tmp_path):
    log = tmp_path / "logs" / "run_events.jsonl"
    run_log.log_event(log, "fulltext_screening", "no_text", paper_id="R00012", problem="image-only PDF", pages=3)
    (line,) = log.read_text(encoding="utf-8").splitlines()
    event = json.loads(line)
    assert list(event)[:3] == ["time", "stage", "event"]
    assert event["stage"] == "fulltext_screening" and event["event"] == "no_text"
    assert event["paper_id"] == "R00012" and event["problem"] == "image-only PDF" and event["pages"] == 3
    assert event["time"].endswith("+00:00") and "T" in event["time"]


def test_events_are_appended_and_read_back_in_order(tmp_path):
    log = tmp_path / "events.jsonl"
    assert run_log.read_events(log) == []
    for i in range(5):
        run_log.log_event(log, "extraction" if i % 2 else "fulltext_screening", "sheet_written", n=i)
    events = run_log.read_events(log)
    assert [e["n"] for e in events] == [0, 1, 2, 3, 4]
    assert [e["n"] for e in run_log.read_events(log, stage="extraction")] == [1, 3]
    assert run_log.read_events(log, event="other") == []
    assert [e["n"] for e in run_log.read_events(log, stage="fulltext_screening", event="sheet_written")] == [0, 2, 4]


def test_values_json_does_not_know_are_written_as_text(tmp_path):
    log = tmp_path / "e.jsonl"
    run_log.log_event(log, "fulltext_screening", "pdfs_copied", path=tmp_path / "pdfs" / "R1.pdf",
                      ids={"R2", "R1"}, pair=("a", 1), count=np.int64(7), share=np.float64(0.5),
                      when=pd.Timestamp("2026-11-26"), text="naïve – µL", nothing=None)
    (event,) = run_log.read_events(log)
    assert event["path"] == str(tmp_path / "pdfs" / "R1.pdf") and event["ids"] == ["R1", "R2"]
    assert event["pair"] == ["a", 1] and event["count"] == 7 and event["share"] == 0.5
    assert event["when"].startswith("2026-11-26") and event["text"] == "naïve – µL" and event["nothing"] is None
    assert "naïve – µL" in log.read_text(encoding="utf-8")   # readable, not \\u-escaped


@pytest.mark.parametrize("stage, event, fields, message", [
    ("", "x", {}, "stage name"), (None, "x", {}, "stage name"), ("s", "", {}, "event name"),
    ("s", "x", {"time": "now"}, '"time" is filled in')])
def test_bad_arguments(stage, event, fields, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        run_log.log_event(tmp_path / "e.jsonl", stage, event, **fields)
    assert not (tmp_path / "e.jsonl").exists()


def test_damaged_lines_are_skipped(tmp_path):
    log = tmp_path / "e.jsonl"
    run_log.log_event(log, "s", "first")
    with open(log, "a", encoding="utf-8") as f:
        f.write('\n[1, 2]\n{"time": "x", "stage": "s", "ev')   # a list, and a line cut off by a crash
    run_log.log_event(log, "s", "after")   # starts on a new line, so it is not lost with the cut-off line
    run_log.log_event(log, "s", "last")
    assert [e["event"] for e in run_log.read_events(log)] == ["first", "after", "last"]


def test_append_line_starts_a_new_line_after_a_cut_off_line(tmp_path):
    path = tmp_path / "sub" / "x.jsonl"
    run_log.append_line(path, "one")
    path.write_bytes(path.read_bytes() + b'{"cut')
    run_log.append_line(path, "two")
    assert path.read_text(encoding="utf-8") == 'one\n{"cut\ntwo\n'


def test_default_log_is_the_run_event_log(monkeypatch, tmp_path):
    target = tmp_path / "default" / "run_events.jsonl"
    monkeypatch.setattr(review_settings, "run_paths", lambda out_root=None: SimpleNamespace(event_log=target))
    run_log.log_event(None, "extraction", "started")
    assert run_log.read_events(target)[0]["event"] == "started"


def test_logging_from_many_threads(tmp_path):
    log = tmp_path / "e.jsonl"

    def work(t):
        for i in range(100):
            run_log.log_event(log, "fulltext_screening", "paper_done", thread=t, i=i, filler="x" * 300)
    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 800 and all(json.loads(l)["filler"] == "x" * 300 for l in lines)
    assert {(e["thread"], e["i"]) for e in run_log.read_events(log)} == {(t, i) for t in range(8) for i in range(100)}


def test_now_iso():
    stamp = run_log.now_iso()
    assert len(stamp) == len("2026-11-26T10:15:02.123+00:00") and stamp.endswith("+00:00")


# =====================================================================================================================
# pdf_quality_check: the record file is optional (contract section 4)
# =====================================================================================================================
TITLE = "Rapid identification of pathogenic bacteria by hyperspectral imaging and deep learning"


def _paper_pdf(kit, dirs, rid):
    kit.make_pdf(dirs.pdf / f"{rid}.pdf", [f"Journal of Testing\n{TITLE}\nA. Author, B. Author\n\n" + prose(2500),
                                           prose(3000, seed=1)])


def _flags(row, kind):
    text = row[f"{kind}_flags"] or ""
    return [f.split(":")[0].strip() for f in text.split("; ") if f]


@pytest.mark.parametrize("records", ["not set", "missing file"])
def test_quality_check_works_without_a_record_file(records, kit, dirs, run):
    _paper_pdf(kit, dirs, "NR1")
    run()
    records_csv = None if records == "not set" else dirs.root / "no_such_records.csv"
    assert not Path(qa.C.RECORDS_CSV).exists()   # the (redirected) default record file does not exist either
    df = qa.run_quality_check(None, text_dir=dirs.out, qa_dir=dirs.qa, save=True, records_csv=records_csv,
                              pdf_dir=dirs.pdf)
    row = df.set_index("record_id").loc["NR1"]
    assert "no_record" not in _flags(row, "check") and row["status"] == "OK"
    assert "record_checks_skipped" in _flags(row, "info")
    assert pd.isna(row["title_match"]) and pd.isna(row["doi_found"]) and pd.isna(row["doi_evidence"])
    assert (dirs.qa / "qa_report.csv").exists() and (dirs.qa / "qa_report.xlsx").exists()


def test_with_a_record_file_the_checks_still_run(kit, dirs, run, write_records):
    _paper_pdf(kit, dirs, "HR1")
    _paper_pdf(kit, dirs, "NR2")
    run()
    csv = write_records([("HR1", TITLE, "")], dirs.root / "records.csv")
    df = qa.run_quality_check(None, text_dir=dirs.out, qa_dir=dirs.qa, save=False, records_csv=csv,
                              pdf_dir=dirs.pdf).set_index("record_id")
    assert df.loc["HR1", "title_match"] == "exact" and "record_checks_skipped" not in _flags(df.loc["HR1"], "info")
    assert "no_record" in _flags(df.loc["NR2"], "check") and df.loc["NR2", "status"] == "CHECK"


def test_check_paper_ignores_a_record_when_records_are_not_checked(kit, tmp_path):
    from conftest import make_pdf
    import pdf_to_text as p2t
    paper = p2t.convert_pdf(make_pdf(tmp_path / "P1.pdf", [f"Journal\n{TITLE}\n" + prose(2000)]), "P1")
    row = qa.check_paper(paper, {"title": "something else entirely, not in the paper at all", "doi": "10.1/x"},
                         records_checked=False)
    assert row["title_match"] is None and row["doi_evidence"] is None
    assert "title_not_found" not in row["check_flags"] and "doi_not_found" not in row["check_flags"]
    assert row["info_flags"].split("; ")[-1] == "record_checks_skipped"
    assert "no_record" not in qa.check_paper(paper, None, records_checked=False)["check_flags"]
    assert "no_record" in qa.check_paper(paper, None)["check_flags"]          # the default is unchanged


def test_load_records_still_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="record file was not found"):
        qa.load_records(tmp_path / "nope.csv")


def test_log_files_follow_the_umask(tmp_path, monkeypatch):
    import os
    import llm_client
    old = os.umask(0o002)
    try:
        events = tmp_path / "logs" / "run_events.jsonl"
        run_log.log_event(events, "fulltext_screening", "started")
        monkeypatch.delenv("MOCK_FAILURES", raising=False)
        api = tmp_path / "logs" / "api_calls.jsonl"
        reviewer = {"name": "A", "provider": "mock", "model": "mock-A", "api_key_env": "X", "max_tokens": 10}
        llm_client.call_model(reviewer, "s", "u", stage="extraction", paper_id="R1", mock_reply=lambda: "{}",
                              log_path=api)
        assert events.stat().st_mode & 0o777 == 0o664 and api.stat().st_mode & 0o777 == 0o664
        assert (tmp_path / "logs").stat().st_mode & 0o777 == 0o775
    finally:
        os.umask(old)
