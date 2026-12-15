"""Tests for helpers/sheets.py: csv + formatted xlsx written atomically, and read back as text, including values
a person typed in Excel (numbers, dates, booleans). Every file is written into tmp_path."""
import datetime as dt
import math

import numpy as np
import openpyxl
import pandas as pd
import pytest

import sheets


def frame():
    return pd.DataFrame({
        "paper_id": ["R00001", "R00002", "R00003"],
        "decision": ["include", "exclude", ""],
        "supporting_quote": ["a long quote " * 20, "short", None],
        "attempts": [1, 2, np.nan],
        "confidence": [0.85, np.float64(0.5), None],
        "notes": ["=SUM(A1:A2) is text, not a formula", "naïve café – 5 µL ≥ 3", "control\x01char"],
    })


def test_write_both_formats_and_round_trip(tmp_path):
    paths = sheets.write_sheet(frame(), tmp_path / "out" / "reviewer_A")
    assert paths == [tmp_path / "out" / "reviewer_A.csv", tmp_path / "out" / "reviewer_A.xlsx"]
    for path in paths:
        df = sheets.read_sheet(path)
        assert list(df.columns) == list(frame().columns)
        assert df["paper_id"].tolist() == ["R00001", "R00002", "R00003"]
        assert df["decision"].tolist() == ["include", "exclude", ""]
        assert df["supporting_quote"].tolist()[2] == "" and df["attempts"].tolist()[2] == ""
        assert df["confidence"].tolist() == ["0.85", "0.5", ""]
        assert df["notes"][0] == "=SUM(A1:A2) is text, not a formula"
        assert df["notes"][1] == "naïve café – 5 µL ≥ 3"
        assert all(isinstance(v, str) for v in df.to_numpy().ravel())
    csv_df, xlsx_df = (sheets.read_sheet(p) for p in paths)
    assert csv_df["attempts"].tolist()[:2] in (["1.0", "2.0"], ["1", "2"])   # pandas writes a float column as 1.0
    assert xlsx_df["attempts"].tolist()[:2] == ["1", "2"]
    assert csv_df["notes"][2] == "control\x01char" and xlsx_df["notes"][2] == "control�char"


def test_csv_is_utf8_with_bom_and_no_index(tmp_path):
    (path,) = sheets.write_sheet(frame(), tmp_path / "s", formats=("csv",))
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbfpaper_id,decision,")
    assert "naïve café".encode("utf-8") in raw
    assert not (tmp_path / "s.xlsx").exists()


def test_xlsx_formatting(tmp_path):
    colours = ["green", None, "FFC7CE"]
    (path,) = sheets.write_sheet(frame(), tmp_path / "s", formats=("xlsx",), row_colours=colours,
                                 wrap_columns=("supporting_quote", "not_a_column"), widths={"notes": 33},
                                 sheet_name="screening")
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["screening"]
    ws = wb["screening"]
    assert [c.value for c in ws[1]] == list(frame().columns)
    assert all(c.font.bold for c in ws[1])
    assert ws.freeze_panes == "A2"
    assert ws.auto_filter.ref == "A1:F4"
    assert ws.column_dimensions["F"].width == 33                         # set by hand
    assert ws.column_dimensions["C"].width == sheets.WRAP_WIDTH          # wrapped column
    assert ws.column_dimensions["A"].width == len("paper_id") + 2      # the longest of header and values, + 2
    assert ws["C2"].alignment.wrap_text and not ws["B2"].alignment.wrap_text
    fills = [ws.cell(r, 1).fill.fgColor.rgb[-6:] if ws.cell(r, 1).fill.fill_type == "solid" else None
             for r in (2, 3, 4)]
    assert fills == [sheets.COLOURS["green"], None, "FFC7CE"]
    assert all(ws.cell(2, c).fill.fgColor.rgb.endswith(sheets.COLOURS["green"]) for c in range(1, 7))  # whole row
    assert ws["F2"].data_type == "s" and ws["F2"].value.startswith("=SUM")   # never a formula
    assert ws["D2"].value == 1 and ws["E2"].value == 0.85                    # numbers stay numbers in Excel
    assert ws["D4"].value is None


def test_column_widths_follow_the_content_within_limits(tmp_path):
    df = pd.DataFrame({"a": ["x"], "medium_header": ["y"], "long": ["z" * 500], "lines": ["short\nshort"]})
    (path,) = sheets.write_sheet(df, tmp_path / "w", formats=("xlsx",))
    ws = openpyxl.load_workbook(path).active
    widths = [ws.column_dimensions[c].width for c in "ABCD"]
    assert widths == [sheets.MIN_WIDTH, len("medium_header") + 2, sheets.MAX_WIDTH, sheets.MIN_WIDTH]


def test_note_sheet(tmp_path):
    note = "MOCK RUN: not real AI output\nFill human_decision with include or exclude.\n=not a formula"
    (path,) = sheets.write_sheet(frame(), tmp_path / "m", formats=("xlsx",), note=note)
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["sheet", "About"]
    about = wb["About"]
    assert [r[0] for r in about.iter_rows(values_only=True)] == note.splitlines()
    assert about["A1"].font.bold and about["A3"].data_type == "s"
    assert sheets.read_sheet(path)["paper_id"].tolist() == ["R00001", "R00002", "R00003"]   # the data sheet comes first
    about_df = sheets.read_sheet(path, sheet_name="About")
    assert list(about_df.columns) == ["MOCK RUN: not real AI output"]
    with pytest.raises(ValueError, match="has no sheet 'Missing'"):
        sheets.read_sheet(path, sheet_name="Missing")


def test_values_typed_in_excel_come_back_as_text(tmp_path):
    (path,) = sheets.write_sheet(pd.DataFrame({"paper_id": ["R1", "R2", "R3", "R4", "R5", "R6"],
                                               "human_decision": [""] * 6, "human_notes": [""] * 6}),
                                 tmp_path / "human", formats=("xlsx",))
    wb = openpyxl.load_workbook(path)        # a person edits the sheet in Excel
    ws = wb.active
    typed = [5, 5.0, 0.1 + 0.2, dt.datetime(2026, 11, 26), dt.datetime(2026, 11, 26, 10, 30), True]
    expected = ["5", "5", "0.3", "2026-11-26", "2026-11-26 10:30:00", "TRUE"]
    for r, value in enumerate(typed, start=2):
        ws.cell(r, 2, value)
    ws.cell(2, 3, dt.date(2026, 1, 2))
    ws.cell(3, 3, 1234567.125)
    ws.cell(4, 3, "  include  ")
    ws.cell(10, 1, None)                    # formatting left on a row below the data
    ws.cell(1, 6).value = None              # an empty column far to the right
    ws.cell(5, 6).fill = openpyxl.styles.PatternFill("solid", fgColor="FFEB9C")
    wb.save(path)
    df = sheets.read_sheet(path)
    assert list(df.columns) == ["paper_id", "human_decision", "human_notes"]
    assert df["human_decision"].tolist() == expected
    assert df["human_notes"].tolist()[:3] == ["2026-01-02", "1234567.125", "  include  "]
    assert len(df) == 6 and all(isinstance(v, str) for v in df.to_numpy().ravel())


def test_empty_rows_and_unnamed_columns(tmp_path):
    path = tmp_path / "edited.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["paper_id", None, "paper_id", "notes"])
    ws.append(["R1", "value under no header", "dup", ""])
    ws.append([None, None, None, None])
    ws.append(["R2", None, None, "n"])
    wb.save(path)
    df = sheets.read_sheet(path)
    assert list(df.columns) == ["paper_id", "column_2", "paper_id.1", "notes"]
    assert df.values.tolist() == [["R1", "value under no header", "dup", ""], ["R2", "", "", "n"]]


def test_cell_text():
    assert [sheets.cell_text(v) for v in (None, "", "x", 0, -3, 2.0, 1e20, 0.1, float("nan"), math.inf, False)] == [
        "", "", "x", "0", "-3", "2", "1e+20", "0.1", "", "inf", "FALSE"]
    assert sheets.cell_text(dt.time(9, 5)) == "09:05:00"
    assert sheets.cell_text(dt.timedelta(hours=1)) == "1:00:00"
    assert sheets.cell_text(pd.NA) == "" and sheets.cell_text(pd.NaT) == ""


def test_empty_frame(tmp_path):
    df = pd.DataFrame(columns=["paper_id", "decision"])
    csv_path, xlsx_path = sheets.write_sheet(df, tmp_path / "empty")
    for path in (csv_path, xlsx_path):
        back = sheets.read_sheet(path)
        assert list(back.columns) == ["paper_id", "decision"] and len(back) == 0
    ws = openpyxl.load_workbook(xlsx_path).active
    assert ws.auto_filter.ref == "A1:B1" and ws.freeze_panes == "A2"


def test_special_values_are_written(tmp_path):
    df = pd.DataFrame({"when": [pd.Timestamp("2026-11-26 10:00", tz="UTC"), pd.Timestamp("2026-11-26")],
                       "list": [["a", "b"], ("c",)], "flag": [True, np.bool_(False)],
                       "big": [np.int64(3), "x" * 40000]})
    (path,) = sheets.write_sheet(df, tmp_path / "special", formats=("xlsx",))
    back = sheets.read_sheet(path)
    assert back["when"].tolist() == ["2026-11-26T10:00:00+00:00", "2026-11-26"]
    assert back["list"].tolist() == ["a; b", "c"] and back["flag"].tolist() == ["TRUE", "FALSE"]
    assert back["big"][0] == "3" and len(back["big"][1]) == sheets.EXCEL_CELL_LIMIT
    assert "full text (40,000 characters) is in the .csv file" in back["big"][1]


def test_writes_are_atomic_and_replace_old_files(tmp_path, monkeypatch):
    stem = tmp_path / "s"
    real_save = openpyxl.Workbook.save
    sheets.write_sheet(frame(), stem)
    before = (tmp_path / "s.xlsx").read_bytes()

    def broken_save(self, filename):
        with open(filename, "wb") as f:
            f.write(b"half a file")
        raise OSError("disk full")
    monkeypatch.setattr(openpyxl.Workbook, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        sheets.write_sheet(frame().head(1), stem, formats=("xlsx",))
    assert (tmp_path / "s.xlsx").read_bytes() == before                 # the old sheet is untouched
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.csv", "s.xlsx"]   # no temporary file left behind
    monkeypatch.setattr(openpyxl.Workbook, "save", real_save)
    sheets.write_sheet(frame().head(1), stem)
    assert len(sheets.read_sheet(tmp_path / "s.xlsx")) == 1 and len(sheets.read_sheet(tmp_path / "s.csv")) == 1


def test_locked_file_gives_a_clear_message(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(sheets.os, "replace", locked)
    with pytest.raises(PermissionError, match="If the file is open in Excel, close it"):
        sheets.write_sheet(frame(), tmp_path / "locked", formats=("csv",))
    assert list(tmp_path.iterdir()) == []


def test_given_suffix_is_ignored(tmp_path):
    assert sheets.write_sheet(frame(), tmp_path / "a.xlsx") == [tmp_path / "a.csv", tmp_path / "a.xlsx"]
    assert sheets.write_sheet(frame(), tmp_path / "R00004.v2", formats=("csv",)) == [tmp_path / "R00004.v2.csv"]


@pytest.mark.parametrize("kwargs, message", [
    ({"formats": ("pdf",)}, "formats must be"), ({"formats": ()}, "formats must be"),
    ({"row_colours": ["green"]}, "row_colours has 1 entries but the sheet has 3 rows"),
    ({"row_colours": ["green", "purple", None]}, "Unknown row colour 'purple'"),
    ({"widths": {"notes": 0}}, "should be a positive number"),
    ({"sheet_name": "a/b"}, "not allowed by Excel"), ({"sheet_name": "x" * 32}, "not allowed by Excel"),
    ({"sheet_name": "About", "note": "n"}, 'cannot be "About"')])
def test_bad_arguments(kwargs, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        sheets.write_sheet(frame(), tmp_path / "bad", **kwargs)
    assert list(tmp_path.iterdir()) == []


def test_formats_as_a_single_text_and_colour_names(tmp_path):
    (path,) = sheets.write_sheet(frame(), tmp_path / "one", formats="xlsx",
                                 row_colours=["RED", "#ddebf7", float("nan")])
    ws = openpyxl.load_workbook(path).active
    assert ws["A2"].fill.fgColor.rgb.endswith("FFC7CE") and ws["A3"].fill.fgColor.rgb.endswith("DDEBF7")
    assert ws["A4"].fill.fill_type is None


def test_read_sheet_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Sheet not found"):
        sheets.read_sheet(tmp_path / "missing.xlsx")
    (tmp_path / "x.txt").write_text("a")
    with pytest.raises(ValueError, match="reads .csv and .xlsx"):
        sheets.read_sheet(tmp_path / "x.txt")


def test_csv_typed_values_stay_text(tmp_path):
    path = tmp_path / "typed.csv"
    path.write_text("paper_id,human_decision,n\nR1,include,007\nR2,,NaN\nR3,NA,1e5\n", encoding="utf-8")
    df = sheets.read_sheet(path)
    assert df.values.tolist() == [["R1", "include", "007"], ["R2", "", "NaN"], ["R3", "NA", "1e5"]]


# --- permissions: sheets follow the umask like any new file (regression: F8, they were 0600) --------------------------
@pytest.fixture
def set_umask():
    """set_umask(mask): run the rest of the test with this umask; the old one is put back afterwards."""
    import os
    old = os.umask(0o022)
    os.umask(old)
    yield lambda mask: os.umask(mask)
    os.umask(old)


@pytest.mark.parametrize("mask, mode", [(0o002, 0o664), (0o022, 0o644), (0o077, 0o600)])
def test_sheets_get_the_usual_file_permissions(mask, mode, tmp_path, set_umask):
    set_umask(mask)
    assert sheets.current_umask() == mask
    for path in sheets.write_sheet(frame(), tmp_path / "perm", note="About"):
        assert path.stat().st_mode & 0o777 == mode, path.name


def test_replaced_sheet_gets_the_usual_permissions_too(tmp_path, set_umask):
    set_umask(0o002)
    (path,) = sheets.write_sheet(frame(), tmp_path / "again", formats=("xlsx",))
    path.chmod(0o600)
    sheets.write_sheet(frame(), tmp_path / "again", formats=("xlsx",))
    assert path.stat().st_mode & 0o777 == 0o664


def test_current_umask_without_proc(monkeypatch, set_umask):
    set_umask(0o027)
    import builtins
    real_open = builtins.open

    def no_proc(file, *a, **kw):
        if str(file) == "/proc/self/status":
            raise OSError("no /proc here")
        return real_open(file, *a, **kw)
    monkeypatch.setattr(builtins, "open", no_proc)
    assert sheets.current_umask() == 0o027
    import os
    assert os.umask(0o027) == 0o027   # the fallback put the umask back


def test_a_percent_typed_in_excel_is_read_as_shown(tmp_path):
    """Excel stores 88.03% as 0.8803 with a percent format: it is read as "88.03%" (what the person sees), never as
    0.8803, so a number field asks for a plain number instead of keeping a value 100 times too small."""
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["field", "final_value"])
    ws.append(["value", 0.8803])
    ws.append(["value", 0.5])
    ws.append(["note", '5 "%" text'])
    ws["B2"].number_format = "0.00%"
    ws["B3"].number_format = '0.0" %"'     # a literal "%" in quotes is not a percent format
    path = tmp_path / "s.xlsx"
    wb.save(path)
    df = sheets.read_sheet(path)
    assert list(df["final_value"]) == ["88.03%", "0.5", '5 "%" text']
