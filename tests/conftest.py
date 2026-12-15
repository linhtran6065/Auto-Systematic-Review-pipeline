"""Shared fixtures for the step-1 tests (pdf_to_text.py, pdf_quality_check.py).

Rules kept by every test:
- Every PDF is synthetic, built here with PyMuPDF inside pytest's tmp_path. The project's real PDFs,
  record file and output/ folders are never read or written.
- Every call passes explicit folders (pdf_dir, out_dir, text_dir, qa_dir). As a safety
  net, the default folders in both modules' settings are also redirected into tmp_path, and a session
  check fails if anything in the real output/ folder changed during the run.
- Thresholds and word lists are read from the loaded settings (config.toml), never copied here, so the
  tests follow the configuration instead of one particular set of values.
"""
import csv
import importlib
import random
import re
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True   # importing the modules must not write helpers/__pycache__ (helpers/ is read-only for tests)
sys.path.insert(0, str(PIPELINE_DIR / "helpers" / "screening"))   # stages 1-3
sys.path.insert(0, str(PIPELINE_DIR / "helpers" / "extraction"))  # stage 4
sys.path.insert(0, str(PIPELINE_DIR / "helpers"))

import settings_loader  # noqa: E402
import pdf_to_text as p2t  # noqa: E402
import pdf_quality_check as qa  # noqa: E402

pymupdf.TOOLS.mupdf_display_errors(False)   # damaged test files would otherwise print MuPDF warnings

UNICODE_FONT = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                 "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
                                 "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                                 "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",   # macOS
                                 "/Library/Fonts/Arial Unicode.ttf") if Path(p).is_file()), None)

# Words for body text that contain no reference marker (no year, "et al", "doi", web address, "[n]"),
# no caption word and no back-matter or reference heading word.
_VOCAB = ("bacterial cells were imaged using a custom microscope and the signal was recorded for each sample "
          "under controlled conditions with high spatial resolution results show clear differences between "
          "strains in this study we measured intensity spectra growth rate membrane potential method analysis "
          "model features classifier accuracy species identification light scattering pattern culture medium "
          "colony morphology optical setup camera exposure lens objective").split()


def prose(n_nonspace, seed=0, width=90, vocab=_VOCAB):
    """Body text with exactly n_nonspace non-space characters, no reference markers, wrapped into lines."""
    rnd = random.Random(seed)
    words, count = [], 0
    while count < n_nonspace:
        w = rnd.choice(vocab)
        if count + len(w) > n_nonspace:
            w = w[: n_nonspace - count]
        words.append(w)
        count += len(w)
    return textwrap.fill(" ".join(words), width=width)


def plain_prose(n_nonspace, seed=0, width=90):
    """Like prose(), but without the configured "prose words" (we, is, was, ...): text that only the
    long-stretch rule can recognise, so that rule can be tested on its own."""
    words = {w.lower() for w in p2t.C.PROSE_WORDS}
    return prose(n_nonspace, seed, width, vocab=tuple(w for w in _VOCAB if w not in words))


def references(n, start=1, year0=2000):
    """n reference entries, one per line, each with a year (a reference marker)."""
    return "\n".join(f"{k}. Author{chr(65 + k % 26)} J, Writer K. A study of topic number {k}. "
                     f"J Microbiol. {year0 + k % 20};{k}:1-9." for k in range(start, start + n))


def nonspace(s):
    return len(re.sub(r"\s", "", s))


def make_pdf(path, pages, images=(), fontsize=7, width=612, min_height=792, fontfile=UNICODE_FONT,
             encryption=None, user_pw=None, owner_pw=None):
    """Write a PDF with one page per string in `pages` (lines separated by "\\n"), drawn top to bottom.
    `images` = page numbers (1-based) that get one embedded picture. Pages grow taller when the text
    needs it. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    line_h = fontsize * 1.25
    for i, text in enumerate(pages, start=1):
        n_lines = text.count("\n") + 1
        height = max(min_height, 72 + n_lines * line_h * 1.2)
        page = doc.new_page(width=width, height=height)
        if text:
            kw = {"fontfile": fontfile, "fontname": "testfont"} if fontfile else {"fontname": "helv"}
            page.insert_text((36, 36 + fontsize), text, fontsize=fontsize, lineheight=1.25, **kw)
        if i in images:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40 + i, 40), False)
            pix.clear_with(60 + i)
            page.insert_image(pymupdf.Rect(100, height - 300, 400, height - 60), pixmap=pix)
    kw = {}
    if encryption is not None:
        kw = {"encryption": encryption, "user_pw": user_pw, "owner_pw": owner_pw}
    doc.save(path, **kw)
    doc.close()
    return path


def standard_paper(body_chars=6000, n_refs=25, after_refs="", heading="References", seed=0):
    """Pages of a plain paper: two body pages, then a page with the reference heading and the references,
    then optionally `after_refs` appended after the reference entries on the same page."""
    half = body_chars // 2
    p1 = "A study title for testing\n" + prose(half, seed)
    p2 = prose(body_chars - half, seed + 1)
    p3 = f"{heading}\n{references(n_refs)}" + (f"\n{after_refs}" if after_refs else "")
    return [p1, p2, p3]


@pytest.fixture
def kit():
    """Helpers for building test PDFs and texts."""
    return SimpleNamespace(prose=prose, plain_prose=plain_prose, references=references, nonspace=nonspace, make_pdf=make_pdf,
                           standard_paper=standard_paper, unicode_font=UNICODE_FONT)


@pytest.fixture
def dirs(tmp_path):
    """Separate input and output folders for one test (all inside tmp_path)."""
    d = SimpleNamespace(pdf=tmp_path / "pdfs", out=tmp_path / "text", qa=tmp_path / "qa", root=tmp_path)
    d.pdf.mkdir()
    return d


@pytest.fixture
def run(dirs):
    """convert_folder pointed at the test folders; returns {record_id: summary row}."""
    def _run(record_ids=None, overwrite=False):
        rows = p2t.convert_folder(record_ids, overwrite=overwrite, pdf_dir=dirs.pdf, out_dir=dirs.out)
        return {r["record_id"]: r for r in rows}
    return _run


@pytest.fixture
def write_records():
    """Write a records CSV with every configured column; rows are (id, title, doi) or (id, title, doi,
    journal). Written to the (redirected) default path unless `path` is given; returns the path."""
    def _write(rows, path=None):
        path = Path(path or qa.C.RECORDS_CSV)
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = [c for c in (qa.C.ID_COLUMN, qa.C.TITLE_COLUMN, qa.C.DOI_COLUMN, qa.C.JOURNAL_COLUMN) if c]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in rows:
                rid, title, doi, journal = (tuple(row) + ("",))[:4]
                values = {qa.C.ID_COLUMN: rid, qa.C.TITLE_COLUMN: title, qa.C.DOI_COLUMN: doi, qa.C.JOURNAL_COLUMN: journal}
                w.writerow([values[c] for c in cols])
        return path
    return _write


# --- isolation from the real project folders ----------------------------------------------------------
_PATH_KEYS = ("PDF_DIR", "TEXT_DIR", "QA_DIR", "OUTPUT_DIR", "RECORDS_CSV")


def _redirect_defaults(monkeypatch, base):
    for mod in (p2t, qa):
        for key in _PATH_KEYS:
            if hasattr(mod.C, key):
                target = base / ("records.csv" if key == "RECORDS_CSV" else key.lower())
                monkeypatch.setattr(mod.C, key, target)


@pytest.fixture(autouse=True)
def _isolate_default_paths(tmp_path, monkeypatch):
    """Safety net: if any function falls back to a default folder, it lands in tmp_path/_defaults."""
    _redirect_defaults(monkeypatch, tmp_path / "_defaults")
    yield


def _snapshot(folder):
    folder = Path(folder)
    if not folder.exists():
        return None
    return sorted((str(p.relative_to(folder)), p.stat().st_mtime_ns, p.stat().st_size)
                  for p in folder.rglob("*") if p.is_file())


@pytest.fixture(scope="session", autouse=True)
def _real_folders_untouched():
    """Fail the session if any file under the real output/ or input/ folder changed during the tests."""
    watched = [PIPELINE_DIR / "output", PIPELINE_DIR / "input"]
    before = [_snapshot(f) for f in watched]
    yield
    after = [_snapshot(f) for f in watched]
    changed = sorted({x[0] for b, a in zip(before, after) for x in set(b or ()) ^ set(a or ())})
    assert before == after, ("the tests changed files in the real output/ or input/ folder (if a pipeline run "
                             f"was writing there at the same time, that is the cause): {changed[:10]}")


# --- running the modules with different settings ---------------------------------------------------------
@pytest.fixture
def reload_with_settings(monkeypatch, tmp_path):
    """Re-import pdf_to_text (and pdf_quality_check) as if config.toml held other values.
    Usage: m = reload_with_settings({"conversion": {"back_matter_headings": []}}). Restored afterwards."""
    real_read = settings_loader._read_toml

    def _apply(overrides):
        def fake_read(path=settings_loader.CONFIG_FILE):
            raw = real_read(path)
            for section, values in overrides.items():
                raw.setdefault(section, {}).update(values)
            return raw
        monkeypatch.setattr(settings_loader, "_read_toml", fake_read)
        importlib.reload(p2t)
        importlib.reload(qa)
        _redirect_defaults(monkeypatch, tmp_path / "_defaults")
        return p2t

    yield _apply
    monkeypatch.setattr(settings_loader, "_read_toml", real_read)
    importlib.reload(p2t)
    importlib.reload(qa)
