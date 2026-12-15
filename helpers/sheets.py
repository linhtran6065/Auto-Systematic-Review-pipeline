"""Write and read the pipeline's sheets: a .csv for the code and a formatted .xlsx for people.

write_sheet(df, folder / "reviewer_A")   writes reviewer_A.csv and reviewer_A.xlsx
read_sheet(folder / "screening_for_human_review.xlsx")   reads a sheet back, every cell as text

The .xlsx copy is made for reading and editing in Excel: the header row is bold and stays visible when
scrolling, every column has a filter button, columns get a sensible width, long texts wrap, and rows can be
coloured (e.g. red = the two reviewers disagree). An optional second sheet "About" explains the sheet (for
example "MOCK RUN: not real AI output", or how to fill the columns meant for a person).

Files are written "atomically": first to a temporary file next to the target, then renamed. So a sheet is
never left half-written, and a sheet a person is editing is only replaced by a complete new file.

read_sheet() returns every cell as text ("" for an empty cell). A person editing the .xlsx may type numbers
or dates that Excel stores as numbers; they come back as the text Excel shows (5 -> "5", 0.5 -> "0.5",
a date -> "2026-11-26"), so the code that checks the sheet always sees what the person typed.
"""
import math
import re
import os
import tempfile
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

COLOURS = {"red": "FFC7CE", "yellow": "FFEB9C", "green": "C6EFCE", "grey": "D9D9D9", "blue": "DDEBF7"}
FORMATS = ("csv", "xlsx")
EXCEL_CELL_LIMIT = 32767          # Excel cannot show more characters than this in one cell
MIN_WIDTH, MAX_WIDTH, WRAP_WIDTH = 8, 60, 60
_WIDTH_SAMPLE_ROWS = 500          # column widths are measured on the first rows only (fast for big sheets)


def _targets(path_stem):
    """<folder>/<name> without .csv/.xlsx (a given .csv or .xlsx ending is ignored)."""
    path_stem = Path(path_stem)
    if path_stem.suffix.lower() in (".csv", ".xlsx"):
        path_stem = path_stem.with_suffix("")
    return path_stem


def _fill_colour(colour):
    """A colour name from COLOURS or a 6-digit hex code -> the hex code; None/"" -> None."""
    if colour is None or colour == "" or (isinstance(colour, float) and math.isnan(colour)):
        return None
    if isinstance(colour, str):
        if colour.lower() in COLOURS:
            return COLOURS[colour.lower()]
        code = colour.lstrip("#").upper()
        if len(code) == 6 and all(ch in "0123456789ABCDEF" for ch in code):
            return code
    raise ValueError(f"Unknown row colour {colour!r}: use one of {sorted(COLOURS)}, a 6-digit hex code, or None")


def _excel_value(value):
    """A cell value openpyxl can write: plain Python numbers/texts/dates; empty for None/NaN."""
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)) and callable(value.item):
        try:
            value = value.item()   # numpy number -> Python number
        except (TypeError, ValueError):
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):   # lists and other containers
        pass
    if isinstance(value, (datetime, time)) and value.tzinfo is not None:
        return value.isoformat()   # Excel cannot store time zones: keep the exact time as text
    if isinstance(value, (bool, int, float, str, datetime, date, time)):
        return value
    if isinstance(value, (list, tuple, set)):
        return "; ".join(map(str, value))
    return str(value)


def _clean_text(text):
    """Remove characters Excel cannot store, and cut texts that are too long for one Excel cell."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    text = ILLEGAL_CHARACTERS_RE.sub("\ufffd", text)
    if len(text) > EXCEL_CELL_LIMIT:
        note = f" … [cut here: the full text ({len(text):,} characters) is in the .csv file]"
        text = text[: EXCEL_CELL_LIMIT - len(note)] + note
    return text


_UMASK_LOCK = threading.Lock()


def current_umask():
    """The process's umask (which permission bits new files do NOT get), read without changing it where possible."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:   # Linux: read it without touching it
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    with _UMASK_LOCK:   # elsewhere: the only way is to set it and put it back at once
        mask = os.umask(0o022)
        os.umask(mask)
    return mask


def _atomic_write(path, write):
    """Call write(temporary_path), then rename the temporary file to path (same folder, so the rename is atomic).
    The file gets the usual permissions for a new file (0666 minus the umask), like any file the user creates:
    a temporary file is private (0600) at first, which would stop colleagues in the same group from opening it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix + ".tmp", dir=path.parent)
    os.close(fd)
    try:
        write(Path(tmp))
        os.chmod(tmp, 0o666 & ~current_umask())
        os.replace(tmp, path)
    except PermissionError as e:
        Path(tmp).unlink(missing_ok=True)
        raise PermissionError(f"Could not write {path}: {e}. If the file is open in Excel, close it and run again.") from None
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _write_csv(df, path):
    _atomic_write(path, lambda tmp: df.to_csv(tmp, index=False, encoding="utf-8-sig"))


def _column_width(header, values):
    longest = len(str(header))
    for v in values[:_WIDTH_SAMPLE_ROWS]:
        if v is None:
            continue
        text = v if isinstance(v, str) else str(v)
        longest = max(longest, max((len(line) for line in text.split("\n")), default=0))
    return max(MIN_WIDTH, min(MAX_WIDTH, longest + 2))


def _write_xlsx(df, path, row_fills, note, wrap_columns, widths, sheet_name):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)   # the default sheet is called "Sheet": renaming it to "sheet" would give "sheet1"
    ws = wb.create_sheet(sheet_name)
    columns = [str(c) for c in df.columns]
    ws.append(columns)
    bold = Font(bold=True)
    for cell in ws[1]:
        cell.font = bold
        cell.alignment = Alignment(vertical="top")
    data = [[_excel_value(v) for v in row] for row in df.itertuples(index=False, name=None)]
    wrap = set(wrap_columns) & set(columns)
    wrap_idx = {i for i, c in enumerate(columns, start=1) if c in wrap}
    wrap_style = Alignment(wrap_text=True, vertical="top")
    fills = {}
    for r, row in enumerate(data, start=2):
        fill_code = row_fills[r - 2] if row_fills else None
        if fill_code and fill_code not in fills:
            fills[fill_code] = PatternFill("solid", fgColor=fill_code)
        for c, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c)
            if isinstance(value, str):
                cell.value = _clean_text(value)
                cell.data_type = "s"   # a text starting with "=" stays a text, never a formula
            else:
                cell.value = value
            if c in wrap_idx:
                cell.alignment = wrap_style
            if fill_code:
                cell.fill = fills[fill_code]
    if columns:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(1, len(data) + 1)}"
    widths = widths or {}
    for i, col in enumerate(columns, start=1):
        if col in widths:
            width = widths[col]
        elif col in wrap:
            width = WRAP_WIDTH
        else:
            width = _column_width(col, [row[i - 1] for row in data])
        ws.column_dimensions[get_column_letter(i)].width = width
    if note:
        about = wb.create_sheet("About")
        about.column_dimensions["A"].width = 120
        for line in str(note).splitlines() or [""]:
            about.append([_clean_text(line)])
            about.cell(row=about.max_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
            about.cell(row=about.max_row, column=1).data_type = "s"
        about["A1"].font = bold
    _atomic_write(path, wb.save)


def write_sheet(df, path_stem, *, row_colours=None, note=None, wrap_columns=(), widths=None,
                formats=FORMATS, sheet_name="sheet"):
    """Write df as <path_stem>.csv (UTF-8 with BOM, so Excel shows accents correctly) and/or <path_stem>.xlsx.

    row_colours  one entry per row: a name from COLOURS ("red", "yellow", "green", "grey", "blue"), a hex code
                 such as "FFC7CE", or None for no colour (xlsx only)
    note         if given, the xlsx gets a second sheet "About" with this text (one line per row)
    wrap_columns columns whose long texts wrap inside the cell (names not in df are ignored)
    widths       {column: width} to set some column widths by hand; the others are sized to their content
    formats      ("csv", "xlsx"), ("xlsx",) or ("csv",)
    Returns the paths written, in the order of `formats`."""
    if isinstance(formats, str):
        formats = (formats,)
    formats = tuple(formats)
    unknown = [f for f in formats if f not in FORMATS]
    if not formats or unknown:
        raise ValueError(f"formats must be some of {FORMATS}, got {formats!r}")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("write_sheet needs a pandas DataFrame")
    if not isinstance(sheet_name, str) or not sheet_name or len(sheet_name) > 31 or any(ch in sheet_name for ch in "[]:*?/\\"):
        raise ValueError(f"sheet_name {sheet_name!r} is not allowed by Excel (1-31 characters, none of []:*?/\\)")
    if note and sheet_name == "About":
        raise ValueError('sheet_name cannot be "About" when a note is given (the note goes on a sheet "About")')
    row_fills = None
    if row_colours is not None:
        row_colours = list(row_colours)
        if len(row_colours) != len(df):
            raise ValueError(f"row_colours has {len(row_colours)} entries but the sheet has {len(df)} rows")
        row_fills = [_fill_colour(c) for c in row_colours]
    for col, width in (widths or {}).items():
        if not isinstance(width, (int, float)) or isinstance(width, bool) or width <= 0:
            raise ValueError(f"widths[{col!r}] = {width!r} should be a positive number")
    stem = _targets(path_stem)
    written = []
    for fmt in formats:
        path = stem.parent / f"{stem.name}.{fmt}"
        if fmt == "csv":
            _write_csv(df, path)
        else:
            _write_xlsx(df, path, row_fills, note, tuple(wrap_columns or ()), widths, sheet_name)
        written.append(path)
    return written


# --- reading ---------------------------------------------------------------------------------------------------------
def cell_text(value):
    """A cell value as the text a person sees in Excel: None/NaN -> "", 5 -> "5", 5.0 -> "5", 0.25 -> "0.25",
    TRUE -> "TRUE", a date -> "2026-11-26", a date and time -> "2026-11-26 10:30:00"."""
    if value is None or value is pd.NaT or value is pd.NA:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return format(value, ".15g")   # Excel shows at most 15 significant digits: 0.1 + 0.2 -> "0.3"
    if isinstance(value, datetime):
        if value.time() == time(0, 0):
            return value.date().isoformat()
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _unique_headers(headers):
    out, seen = [], {}
    for i, h in enumerate(headers, start=1):
        name = h if h else f"column_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def _percent_format(number_format):
    """True for an Excel percent format (0%, 0.00%, ...), not for a literal "%" in quotes."""
    return "%" in re.sub(r'"[^"]*"', "", str(number_format or ""))


def _shown_text(cell):
    """A cell as the person sees it. A number in a percent format (Excel stores 88.03% as 0.8803) comes back as
    "88.03%", so it is never read as 0.8803 without a word: the checks of a number field then ask for a plain number."""
    value = getattr(cell, "value", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and \
            _percent_format(getattr(cell, "number_format", "")):
        return cell_text(value * 100) + "%"
    return cell_text(value)


def _read_xlsx(path, sheet_name):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name is None:
            ws = wb.worksheets[0]
        elif sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            raise ValueError(f"{Path(path).name} has no sheet {sheet_name!r}; its sheets are {wb.sheetnames}")
        rows = [[_shown_text(c) for c in row] for row in ws.iter_rows()]
    finally:
        wb.close()
    if not rows:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    # columns without a header and without any value (Excel often keeps such formatted columns) are dropped
    keep = [i for i in range(width) if header[i] != "" or any(r[i] != "" for r in body)]
    header = _unique_headers([header[i] for i in keep])
    body = [[r[i] for i in keep] for r in body]
    body = [r for r in body if any(v != "" for v in r)]   # empty rows (e.g. left after deleting rows in Excel)
    return pd.DataFrame(body, columns=header, dtype=object)


def read_sheet(path, sheet_name=None):
    """Read a .csv or .xlsx sheet; every cell comes back as text ("" for an empty cell).
    sheet_name (xlsx only): which sheet; None = the first sheet (the data; "About" is the second)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sheet not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return df.astype(object)
    if suffix in (".xlsx", ".xlsm"):
        return _read_xlsx(path, sheet_name)
    raise ValueError(f"read_sheet reads .csv and .xlsx files, not {path.name}")
