"""Step 1b: check each converted paper for problems the conversion cannot fix by itself.

Input : TEXT_DIR/<RecordID>.json (from pdf_to_text.py); the input PDFs (only to confirm the conversion is
        up to date); RECORDS_CSV, optional (only the ID, title, DOI and journal columns, to confirm each PDF
        is the right paper and the published version; without a record file these checks are skipped and
        every paper gets the INFO flag record_checks_skipped)
Output: QA_DIR/qa_report.csv and QA_DIR/qa_report.xlsx, one row per input PDF.

status: "ERROR" if the PDF could not be converted (or its text is missing or unreadable); "CHECK" if any
CHECK flag is raised (a person should look at the PDF); otherwise "OK". INFO flags are notes for later
steps. The notebook's Reading guide explains every flag and column in plain language.

CHECK flags
  conversion_out_of_date  the text was made from another PDF / converter / settings: run convert_folder()
  no_record          the PDF's name is not a record ID in the record file: title and DOI not checked
  pdf_damaged        the PDF may be damaged (PyMuPDF repaired it, or gave a warning that is not known to be harmless)
  text_may_be_lost   PyMuPDF warned that some text on these pages may be lost or misplaced
  actualtext_conflict  a page read without the PDF's replacement text (to recover dropped text) lacks some words
                     that only the normal reading had: compare the page with the PDF
  image_only_pages   pages with (almost) no text: probably scanned or a picture
  garbled            many unreadable characters: the text may be wrong
  garbled_words      many words with a digit or a symbol between letters ("Characteriza7on", "Arti¯cial")
  title_not_found    the record's title is not in the first pages: the PDF may not be the right paper
  doi_not_found      the record's DOI is not in the PDF (text, links, metadata), and neither is the
                     journal name: it may be a preprint, author manuscript or other version
  preprint_marker    preprint words on page 1 (shown in the flag): may be a preprint version
  version_marker     "Article in press", "Journal pre-proof", "unedited", ... on page 1: an early version
  same_pdf_as        the identical file is also used for another record
INFO flags
  image_heavy_pages  pages with little text but with images
  table_text_missing pages with a table caption but no numbers after it: the table is probably a picture
  symbols_unreliable pages with unknown symbols ("�") or symbols inside words
  references_kept    the reference list stays in the models' text (the reasons are shown)
  no_references      no reference-list heading found: the whole text is sent to the models
  no_table_caption   no "Table n" caption anywhere: results may be only in figures or supplements
  title_partial_match  most of the title matches (e.g. a typo in the record)
  doi_not_printed    the DOI is not in the PDF, but the journal name (or the DOI's number) is: probably
                     the published version of a journal that does not print DOIs (weaker evidence)
  cover_page         page 1 (and maybe 2) is a cover page added by a website or repository
  actualtext_ignored pages read without the PDF's replacement text (ActualText), because that gave clearly more
                     text (PyMuPDF's normal reading dropped some of it)
  record_checks_skipped  there is no record file (records_csv not set or not found): title and DOI were not
                     checked, and the title/DOI columns stay empty
"""
import html
import io
import re
import unicodedata
from pathlib import Path

import pandas as pd

from settings_loader import load_config

C = load_config()   # all settings come from input/settings/config.toml
from pdf_to_text import (GARBLED_WORD, SUPERSCRIPT_MARK, SYMBOL_IN_WORD, UNKNOWN_SYMBOL, _alternatives,
                         assert_settings_unchanged, damaged_pages, file_damaged, image_page_reasons, model_pages, text_loss_pages, list_pdf_ids, load_error,
                         load_paper, paper_text, repeated_lines, _edge_lines, _line_key, why_out_of_date)

def _phrases(words):
    """Whole words or phrases only: "hal id" does not match inside "lethal identification"."""
    return re.compile(rf"(?<!\w)(?:{_alternatives(words)})(?!\w)", re.I)


PREPRINT = _phrases(C.PREPRINT_MARKERS)
VERSION = _phrases(C.VERSION_MARKERS)
COVER = _phrases(C.COVER_PAGE_MARKERS)
WORD = re.compile(r"[^\W\d_]{2,}")
NEAR_NUMBER = re.compile(r"\d[^\S\n]?[\ufffd\ue000-\uf8ff]|[\ufffd\ue000-\uf8ff][^\S\n]?[\d.]")   # an unknown symbol right before or after a number
HYPHENS = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")   # hyphen look-alikes -> "-"
# markup found in titles exported from bibliographic databases (only these tags are removed, so "p < 0.05" stays)
TITLE_TAGS = re.compile(r"</?(?:i|b|u|em|strong|sup|sub|sc|scp|small|span|inf|br|p|mml:[a-z]+)(?:\s[^<>]*)?/?>", re.I)


def _norm(s):
    """Letters and digits only (any script), lower case, accents and ligatures reduced to plain letters:
    so titles can be compared despite spacing and punctuation."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(s)).casefold() if ch.isalnum())


def _norm_words(s):
    """Like _norm, but keeps single spaces between words (to match whole phrases)."""
    s = unicodedata.normalize("NFKD", str(s)).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s).split())


def _clean_title(title):
    return html.unescape(TITLE_TAGS.sub("", str(title)))


def _norm_doi(d):
    d = HYPHENS.sub("-", re.sub(r"\s+", "", str(d)).lower())
    return re.sub(r"^(?:(?:https?://)?(?:www\.)?(?:dx\.)?doi\.org/|doi:?)", "", d)


def _first_pages_text(paper):
    """Text of the first title_search_pages pages, plus the running headers/footers of all pages."""
    pages = paper["pages"]
    repeated = repeated_lines(pages)
    headers = [l for p in pages for _, l in _edge_lines(p["text"]) if _line_key(l) in repeated]
    return "\n".join([p["text"] for p in pages[: C.TITLE_SEARCH_PAGES]] + headers)


def doi_evidence(doi, journal, paper, other_version=False):
    """How the PDF supports being the published version with this DOI:
    'doi' (the DOI is in the text, a link or the metadata); 'journal' (the DOI is not, but the journal name
    or the DOI's article number is, on the first pages or in the running headers); 'none'; or None (no
    DOI in the record). With other_version=True (a preprint or early-version marker was found), 'journal'
    is not accepted as evidence and becomes 'none'."""
    doi = _norm_doi(doi)
    if not doi:
        return None
    own_text = "\n".join(p["text"] for p in paper["pages"])   # the whole text: many publishers print the DOI in footers or a box at the end
    extra = " ".join(paper.get("link_uris", [])) + " " + " ".join(map(str, paper.get("pdf_metadata", {}).values()))
    haystack = HYPHENS.sub("-", SUPERSCRIPT_MARK.sub("", own_text + " " + extra).lower())
    # the DOI may be broken across lines (any spaces/line breaks between its characters), and must not
    # continue with more letters or digits (so 10.1/abc1 does not match 10.1/abc12)
    if re.search(r"\s*".join(map(re.escape, doi)) + r"(?![0-9a-z])", haystack):
        return "doi"
    if other_version:
        return "none"
    head = _first_pages_text(paper)
    head_words = f" {_norm_words(head)} "
    jwords = _norm_words(journal)
    if len(jwords) >= 6:
        if " " in jwords:
            if f" {jwords} " in head_words:
                return "journal"
        else:   # a one-word journal name ("Sensors") is an ordinary word: it counts only in a running header
            repeated = repeated_lines(paper["pages"])
            headers = [l for p in paper["pages"] for _, l in _edge_lines(p["text"]) if _line_key(l) in repeated]
            if f" {jwords} " in f" {_norm_words(' '.join(headers))} ":
                return "journal"
    # the article number of the DOI (not a year), as a whole token
    numbers = [t for t in re.split(r"[^a-z0-9]+", doi.split("/", 1)[-1])
               if len(t) >= 4 and re.search(r"\d", t) and not re.fullmatch(r"(?:19|20)\d\d", t)]
    head_l = head.lower()
    if numbers and all(re.search(rf"(?<![0-9a-z]){re.escape(t)}(?![0-9a-z])", head_l) for t in numbers):
        return "journal"
    return "none"


def load_records(records_csv=None):
    """Record ID -> {"title", "doi", "journal"}, from the record file (only these columns are read)."""
    path = Path(records_csv or C.RECORDS_CSV)
    if not path.is_file():
        raise FileNotFoundError(f"The record file was not found: {path} (setting records_csv in config.toml)")
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    cols = [c for c in (C.ID_COLUMN, C.TITLE_COLUMN, C.DOI_COLUMN, C.JOURNAL_COLUMN) if c]
    head = pd.read_csv(io.StringIO(text), dtype=str, nrows=0)
    missing = [c for c in cols if c not in head.columns]
    if missing:
        raise ValueError(f"The record file {path.name} has no column(s) {missing}. Its columns are: "
                         f"{list(head.columns)}. Fix the column names in the [records] section of config.toml "
                         f"(or set doi_column / journal_column to \"\" to skip those checks).")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, usecols=cols)
    df = df[df[C.ID_COLUMN].str.strip() != ""]   # empty rows (e.g. from a spreadsheet export) are ignored
    ids = df[C.ID_COLUMN].str.strip()
    dups = sorted(set(ids[ids.duplicated()]))
    if dups:
        raise ValueError(f"The record file {path.name} has the same ID more than once: {dups[:10]}. "
                         f"Each record needs its own ID.")
    get = lambda r, col: r.get(col, "") if col else ""
    return {r[C.ID_COLUMN].strip(): {"title": get(r, C.TITLE_COLUMN), "doi": get(r, C.DOI_COLUMN),
                                     "journal": get(r, C.JOURNAL_COLUMN)}
            for r in df.to_dict("records")}


def title_match(title, pages):
    """'exact', 'partial' (2 of 3 thirds of the title's first characters found), 'not found', or None if no title."""
    key = _norm(_clean_title(title))[: C.TITLE_MATCH_CHARS]
    if not key:
        return None
    head = _norm(SUPERSCRIPT_MARK.sub("", " ".join(p["text"] for p in pages[: C.TITLE_SEARCH_PAGES])))
    if key in head:
        return "exact"
    if len(key) >= 30:   # partial matching only for titles long enough not to match by chance
        third = len(key) // 3
        pieces = [key[:third], key[third:2 * third], key[2 * third:]]
        if sum(piece in head for piece in pieces) >= 2:
            return "partial"
    return "not found"


def _snippets(pattern, text, n=2, width=25):
    """Up to n distinct matches of pattern in text, each with a little context, for display in a flag."""
    out = []
    for m in pattern.finditer(text):
        s = " ".join(text[max(0, m.start() - width): m.end() + width].split()).replace(";", ",").replace('"', "'")
        if s not in out:
            out.append(s)
        if len(out) == n:
            break
    return " | ".join(f'"…{s}…"' for s in out)


def cover_pages(pages):
    """Leading pages (at most 2) that are cover pages added by a website or repository: short pages
    (fewer than cover_page_max_chars characters) with a cover phrase (cover_page_markers)."""
    covers = []
    for p in pages[:2]:
        if p["n_chars"] < C.COVER_PAGE_MAX_CHARS and COVER.search(p["text"]):
            covers.append(p["page"])
        else:
            break
    return covers if len(covers) < len(pages) else []


def check_paper(paper, record=None, out_of_date=None, records_checked=True):
    """Return one dict of quality metrics and flags for a converted paper.
    record = {"title", "doi", "journal"} from the record file, or None if the ID is not in it.
    out_of_date = the reason the conversion is out of date (from pdf_to_text.why_out_of_date), or None.
    records_checked = False when there is no record file at all: then a missing record is not a problem
    (no no_record flag); the INFO flag record_checks_skipped says that title and DOI were not checked."""
    if not records_checked:
        record = None
    pages = paper["pages"]
    all_text = "\n".join(p["text"] for p in pages)
    plain_text = SUPERSCRIPT_MARK.sub("", all_text)
    n_non_space = len(re.sub(r"\s", "", plain_text))
    garbled_share = len(UNKNOWN_SYMBOL.findall(all_text)) / max(1, n_non_space)
    n_words = len(WORD.findall(plain_text))
    garbled_words_share = len(GARBLED_WORD.findall(plain_text)) / max(1, n_words)
    image_only = [p["page"] for p in pages if p["n_chars"] < C.IMAGE_ONLY_CHARS]
    image_heavy = [p["page"] for p in pages
                   if C.IMAGE_ONLY_CHARS <= p["n_chars"] < C.LOW_TEXT_CHARS and p["n_images"]]
    n_images = sum(p["n_images"] for p in pages)
    n_fig = sum(p["figure_captions"] for p in pages)
    n_tab = sum(p["table_captions"] for p in pages)
    covers = cover_pages(pages)
    front = "\n".join(p["text"] for p in pages[: len(covers) + 1])   # the cover page(s) and the first article page
    preprint = PREPRINT.search(front)
    version = VERSION.search(front)
    t_match = title_match(record.get("title", ""), pages) if record else None
    doi_ev = doi_evidence(record.get("doi", ""), record.get("journal", ""), paper,
                          other_version=bool(preprint or version)) if record else None
    images = image_page_reasons(paper)
    sent = model_pages(paper)   # page signals only from the text the models receive (not the cut reference list)
    symbol_pages = [p["page"] for p, t in sent if UNKNOWN_SYMBOL.search(t) or SYMBOL_IN_WORD.search(t)]
    no_table_text = [p["page"] for p, _ in sent if p.get("tables_without_numbers")]
    near_numbers = len(NEAR_NUMBER.findall(plain_text))
    damaged = damaged_pages(paper)
    text_loss = text_loss_pages(paper)

    check, info = [], []
    if out_of_date:
        check.append(f"conversion_out_of_date: {out_of_date}")
    if record is None and records_checked:
        check.append("no_record")
    if file_damaged(paper) or damaged:
        check.append("pdf_damaged" + (f": pages {','.join(map(str, damaged))}" if damaged else ": the file itself"))
    if text_loss:
        check.append(f"text_may_be_lost: pages {','.join(map(str, text_loss))}")
    conflict = [p["page"] for p in pages if p.get("actualtext_lost_letters", 0) > 0]
    if conflict:
        check.append(f"actualtext_conflict: pages {','.join(map(str, conflict))}")
    if image_only:
        check.append(f"image_only_pages: {','.join(map(str, image_only))}")
    if garbled_share > C.MAX_GARBLED_SHARE:
        check.append(f"garbled: {garbled_share:.1%}")
    if garbled_words_share > C.MAX_GARBLED_WORDS_SHARE:
        check.append(f"garbled_words: {garbled_words_share:.1%} ({_snippets(GARBLED_WORD, plain_text, width=0)})")
    if t_match == "not found":
        check.append("title_not_found")
    if doi_ev == "none":
        check.append("doi_not_found")
    if preprint:
        check.append(f"preprint_marker: {_snippets(PREPRINT, front)}")
    if version:
        check.append(f"version_marker: {_snippets(VERSION, front)}")
    if image_heavy:
        info.append(f"image_heavy_pages: {','.join(map(str, image_heavy))}")
    if no_table_text:
        info.append(f"table_text_missing: pages {','.join(map(str, no_table_text))}")
    if symbol_pages:
        near = f"{near_numbers} next to numbers, " if near_numbers else ""
        info.append(f"symbols_unreliable: {near}pages {','.join(map(str, symbol_pages))}")
    if paper["references_start"]["page"] is None:
        info.append("no_references")
    elif not paper["references_cut"]:
        info.append("references_kept: " + ", ".join(paper["references_kept_because"]))
    if n_tab == 0:
        info.append("no_table_caption")
    if t_match == "partial":
        info.append("title_partial_match")
    if doi_ev == "journal":
        info.append("doi_not_printed")
    if covers:
        info.append(f"cover_page: {','.join(map(str, covers))}")
    recovered = [p["page"] for p in pages if str(p.get("actualtext", "")).startswith("ignored")]
    if recovered:
        info.append(f"actualtext_ignored: pages {','.join(map(str, recovered))}")
    if not records_checked:
        info.append("record_checks_skipped")

    return {
        "record_id": paper["record_id"],
        "status": "CHECK" if check else "OK",
        "check_flags": "; ".join(check),
        "info_flags": "; ".join(info),
        "n_pages": paper["n_pages"],
        "n_chars": n_non_space,
        "approx_tokens_sent": len(paper_text(paper)) // 4,
        "references_page": paper["references_start"]["page"],
        "references_cut": paper["references_cut"],
        "image_only_pages": len(image_only),
        "image_heavy_pages": len(image_heavy),
        "garbled_share": round(garbled_share, 4),
        "garbled_words_share": round(garbled_words_share, 4),
        "chars_replaced": sum(p.get("control_replaced", 0) for p in pages),
        "unknown_next_to_numbers": near_numbers,
        "symbol_font_chars": sum(p.get("symbol_font_chars", 0) for p in pages),
        "superscripts_marked": sum(p.get("superscripts_marked", 0) for p in pages),
        "n_table_captions": n_tab,
        "n_figure_captions": n_fig,
        "n_images": n_images,
        "pages_as_images_at_extraction": ",".join(map(str, sorted(images))),
        "n_pages_as_images": len(images),
        "figures_present": n_fig > 0 or n_images > 0,
        "title_match": t_match,
        "doi_found": {"doi": True, "journal": False, "none": False}.get(doi_ev),
        "doi_evidence": doi_ev,
        "source_sha256": paper["source_sha256"],
        "converter_version": paper["converter_version"],
    }


def _error_row(record_id, flag):
    return {"record_id": record_id, "status": "ERROR", "check_flags": flag, "info_flags": ""}


def run_quality_check(record_ids=None, text_dir=None, qa_dir=None, save=True,
                      records_csv=None, pdf_dir=None):
    """Check many papers (all input PDFs if record_ids is None). Papers whose conversion failed, is
    missing or is unreadable get status ERROR, and so do converted texts whose PDF is no longer in the
    input folders. Returns a DataFrame; with save=True also writes qa_report.csv and a colour-coded
    qa_report.xlsx.
    The record file (records_csv, else the setting records_csv) is optional: if it is not set or does not
    exist, the title and DOI checks are skipped (INFO flag record_checks_skipped instead of no_record)."""
    assert_settings_unchanged()
    text_dir = Path(text_dir or C.TEXT_DIR)
    inputs = list_pdf_ids(pdf_dir)
    if record_ids is None:
        record_ids = inputs
    records_path = records_csv or C.RECORDS_CSV
    records_checked = bool(records_path) and Path(records_path).is_file()
    records = load_records(records_path) if records_checked else {}
    rows = []
    for rid in record_ids:
        if rid not in inputs:
            rows.append(_error_row(rid, "pdf_missing: no PDF with this name in the input folders"))
        elif (text_dir / f"{rid}.json").exists():
            try:
                paper = load_paper(rid, text_dir)
            except (OSError, ValueError):
                rows.append(_error_row(rid, "not_converted: the converted text is unreadable (run convert_folder again)"))
                continue
            stale = why_out_of_date(rid, pdf_dir, text_dir)
            rows.append(check_paper(paper, records.get(rid), stale, records_checked=records_checked))
        else:
            err = load_error(rid, text_dir)
            rows.append(_error_row(rid, "not_converted: " + (err["error"] if err else "no conversion found (run convert_folder first)")))
    # converted texts whose PDF has been removed from the input folders
    converted = {p.name[:-5] for p in text_dir.glob("*.json") if not p.name.endswith(".error.json")}
    for stray in sorted(converted - set(inputs)):
        rows.append(_error_row(stray, "pdf_missing: a converted text exists, but its PDF is no longer in the input folders"))
    df = pd.DataFrame(rows, columns=None if rows else ["record_id", "status", "check_flags", "info_flags"])
    # the same file used for more than one record
    if "source_sha256" in df:
        groups = df.dropna(subset=["source_sha256"]).groupby("source_sha256")["record_id"].apply(list)
        for ids in groups[groups.str.len() > 1]:
            for rid in ids:
                i = df.index[df["record_id"] == rid][0]
                flag = "same_pdf_as: " + ",".join(x for x in ids if x != rid)
                df.at[i, "check_flags"] = "; ".join(f for f in (df.at[i, "check_flags"], flag) if f)
                df.at[i, "status"] = "CHECK"
    if save:
        qa_dir = Path(qa_dir or C.QA_DIR)
        qa_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(qa_dir / "qa_report.csv", index=False)
        _write_xlsx(df, qa_dir / "qa_report.xlsx")
    return df


def _write_xlsx(df, path):
    """Excel copy of the report: CHECK rows yellow, ERROR rows red, filters on, first row frozen."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font, PatternFill
    fills = {"CHECK": PatternFill("solid", fgColor="FFF2CC"), "ERROR": PatternFill("solid", fgColor="F4CCCC")}
    safe = df.map(lambda v: ILLEGAL_CHARACTERS_RE.sub("\ufffd", v) if isinstance(v, str) else v)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        safe.to_excel(xw, index=False, sheet_name="QA")
        ws = xw.sheets["QA"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws[1]:
            c.font = Font(bold=True)
        if "status" in safe.columns:
            status_col = list(safe.columns).index("status") + 1
            for r in range(2, ws.max_row + 1):
                fill = fills.get(ws.cell(r, status_col).value)
                if fill:
                    for c in ws[r]:
                        c.fill = fill
        widths = {"check_flags": 50, "info_flags": 50, "record_id": 11, "source_sha256": 16}
        for i, col in enumerate(safe.columns, start=1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = widths.get(col, 14)
