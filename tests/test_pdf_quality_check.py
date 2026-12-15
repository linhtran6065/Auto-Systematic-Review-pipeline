"""Tests for helpers/screening/pdf_quality_check.py (step 1b: per-paper QA flags and the report).

Every PDF is synthetic (built in tmp_path); the record file is written into tmp_path too. Tests marked
xfail with a reason starting "BUG:" document a problem found in round 1.
"""
import hashlib
import shutil

import openpyxl
import pandas as pd
import pytest

import pdf_quality_check as qa
import pdf_to_text as p2t
from conftest import prose, references

TITLE = "Rapid identification of pathogenic bacteria by hyperspectral imaging and deep learning"
DOI = "10.1016/j.bios.2021.113456"


def flags(row, kind="check"):
    """Flag names (text before ':') in check_flags / info_flags."""
    text = row[f"{kind}_flags"] or ""
    return [f.split(":")[0].strip() for f in text.split("; ") if f]


def flag_text(row, name, kind="check"):
    return next(f for f in row[f"{kind}_flags"].split("; ") if f.startswith(name))


def convert(kit, tmp_path, pages, name="Q1", **kw):
    return p2t.convert_pdf(kit.make_pdf(tmp_path / f"{name}.pdf", pages, **kw), name)


def title_page(title=TITLE, extra=""):
    return f"Journal of Testing\n{title}\nA. Author, B. Author\n{extra}\n" + prose(2500)


def fake_paper(texts, rid="F1", images=None):
    """A converted-paper dict built from page texts with the converter's own functions (for text that
    cannot be put into a PDF, such as control codes or private-use symbols)."""
    pages = []
    for i, raw in enumerate(texts, start=1):
        t, counts = p2t.clean_text(raw)
        pages.append({"page": i, "text": t, "n_chars": len(t.strip()), "n_images": (images or {}).get(i, 0),
                      "figure_captions": len(p2t.FIGURE_CAPTION.findall(t)),
                      "table_captions": len(p2t.TABLE_CAPTION.findall(t)),
                      "tables_without_numbers": p2t.tables_without_numbers(t), "superscripts_marked": 0,
                      **p2t.page_font_signals([]), **counts, "pdf_warnings": ""})
    ref_page, offset, heading = p2t.find_reference_start(pages)
    reasons = p2t.reasons_to_keep_references(pages, ref_page, offset) if ref_page else ["no reference heading found"]
    cut = ref_page is not None and not reasons
    return {"record_id": rid, "source_file": f"{rid}.pdf",
            "source_sha256": hashlib.sha256("".join(texts).encode()).hexdigest(), "n_pages": len(pages),
            "references_start": {"page": ref_page, "offset": offset, "heading": heading}, "references_cut": cut,
            "references_kept_because": [] if cut else reasons, "pages": pages,
            "converter_version": p2t.C.CONVERTER_VERSION, "conversion_settings": p2t.SETTINGS,
            "pymupdf_version": "test", "converted_at": "2026-01-01T00:00:00+00:00"}


@pytest.fixture
def qa_run(dirs, run, write_records):
    """Convert the PDFs in the test folders, write the records, run the QA; returns {record_id: row}."""
    def _go(records, record_ids=None, save=False, convert=True):
        csv = write_records(records, dirs.root / "records.csv")
        if convert:
            run()
        df = qa.run_quality_check(record_ids, text_dir=dirs.out, qa_dir=dirs.qa, save=save, records_csv=csv,
                                  pdf_dir=dirs.pdf)
        return {r["record_id"]: r for r in df.to_dict("records")}, df
    return _go


# =========================================================================================================
# Title
# =========================================================================================================
def test_title_exact_despite_line_break_ligature_and_hyphenation(kit, tmp_path):
    pdf_title = "Rapid identiﬁcation of pathogenic bac-\nteria by hyperspectral imaging and deep learning"
    paper = convert(kit, tmp_path, [title_page(pdf_title), prose(3000)])
    row = qa.check_paper(paper, {"title": TITLE, "doi": ""})
    assert row["title_match"] == "exact"
    assert "title_not_found" not in flags(row) and "title_partial_match" not in flags(row, "info")


def test_title_exact_with_accents_and_case(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page("RÉSISTANCE OF BACTERIA TO PHAGES IN CAFÉ SURFACES"), prose(500)])
    assert qa.title_match("Résistance of bacteria to phages in café surfaces", paper["pages"]) == "exact"


def test_title_partial(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(), prose(3000)])
    typo = TITLE.replace("pathogenic", "pathogenik")
    row = qa.check_paper(paper, {"title": typo, "doi": ""})
    assert row["title_match"] == "partial"
    assert "title_partial_match" in flags(row, "info") and "title_not_found" not in flags(row)
    assert row["status"] == "OK"


def test_title_not_found(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(), prose(3000)])
    row = qa.check_paper(paper, {"title": "Machine learning for detecting fungal spores in indoor air", "doi": ""})
    assert row["title_match"] == "not found" and "title_not_found" in flags(row) and row["status"] == "CHECK"


@pytest.mark.parametrize("title", ["", "   ", "—", None])
def test_no_title(kit, tmp_path, title):
    paper = convert(kit, tmp_path, [title_page(), prose(3000)])
    row = qa.check_paper(paper, {"title": title or "", "doi": ""})
    assert row["title_match"] is None
    assert "title_not_found" not in flags(row) and "title_partial_match" not in flags(row, "info")


def test_short_title_exact_and_never_partial(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page("Bacterial imaging"), prose(500)])
    assert qa.title_match("Bacterial imaging", paper["pages"]) == "exact"
    assert qa.title_match("Bacterail imaging", paper["pages"]) == "not found"     # a typo: short titles get no partial


def test_title_only_beyond_search_pages_is_not_found(kit, tmp_path):
    n = qa.C.TITLE_SEARCH_PAGES
    pages = [prose(1500, seed=i) for i in range(n)] + [title_page()]
    paper = convert(kit, tmp_path, pages)
    assert qa.title_match(TITLE, paper["pages"]) == "not found"
    pages = [prose(1500, seed=i) for i in range(n - 1)] + [title_page()]
    assert qa.title_match(TITLE, convert(kit, tmp_path, pages, name="Q2")["pages"]) == "exact"


def test_title_with_html_markup_in_record(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page("Escherichia coli detection by Raman imaging of single cells"), prose(500)])
    assert qa.title_match("<i>Escherichia coli</i> detection by Raman imaging of single cells", paper["pages"]) == "exact"


def test_non_latin_title_is_checked(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page("Совсем другая статья о грибах"), prose(500)])
    row = qa.check_paper(paper, {"title": "Визуализация бактерий методом спектроскопии", "doi": ""})
    assert row["title_match"] == "not found" and "title_not_found" in flags(row)


# =========================================================================================================
# DOI
# =========================================================================================================
@pytest.mark.parametrize("record_doi", [DOI, DOI.upper(), f"https://doi.org/{DOI}", f"http://dx.doi.org/{DOI}",
                                        f"https://dx.doi.org/{DOI}", f"doi:{DOI}", f"DOI: {DOI}", f"  {DOI}  ",
                                        f"HTTPS://DOI.ORG/{DOI.upper()}"])
def test_doi_found_in_any_written_form(kit, tmp_path, record_doi):
    paper = convert(kit, tmp_path, [title_page(extra=f"https://doi.org/{DOI}"), prose(500)])
    row = qa.check_paper(paper, {"title": TITLE, "doi": record_doi})
    assert row["doi_found"] is True and "doi_not_found" not in flags(row)


def test_doi_printed_in_upper_case_with_label(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(extra=f"DOI: {DOI.upper()}"), prose(500)])
    assert qa.check_paper(paper, {"title": TITLE, "doi": DOI})["doi_found"] is True


def test_doi_split_across_a_line_break(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(extra="https://doi.org/10.1016/j.bios.\n2021.113456"), prose(500)])
    assert "\n2021.113456" in paper["pages"][0]["text"]
    assert qa.check_paper(paper, {"title": TITLE, "doi": DOI})["doi_found"] is True


def test_doi_not_found(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(extra=f"https://doi.org/{DOI}"), prose(500)])
    row = qa.check_paper(paper, {"title": TITLE, "doi": "10.1016/j.bios.2021.999999"})
    assert row["doi_found"] is False and "doi_not_found" in flags(row) and row["status"] == "CHECK"


def test_no_doi(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(), prose(500)])
    row = qa.check_paper(paper, {"title": TITLE, "doi": ""})
    assert row["doi_found"] is None and "doi_not_found" not in flags(row)


def test_doi_column_can_be_switched_off(tmp_path, monkeypatch):
    csv = tmp_path / "records.csv"
    csv.write_text("Rec,T,Extra\nA,Some title,ignored\n", encoding="utf-8")
    for k, v in (("ID_COLUMN", "Rec"), ("TITLE_COLUMN", "T"), ("DOI_COLUMN", ""), ("JOURNAL_COLUMN", "")):
        monkeypatch.setattr(qa.C, k, v)
    assert qa.load_records(csv) == {"A": {"title": "Some title", "doi": "", "journal": ""}}


# =========================================================================================================
# Preprint marker
# =========================================================================================================
@pytest.mark.parametrize("marker", qa.C.PREPRINT_MARKERS)
def test_preprint_marker_on_page_1_with_snippet(kit, tmp_path, marker):
    shown = marker.title() if marker.islower() else marker
    paper = convert(kit, tmp_path, [title_page(extra=f"Posted on {shown} as a version of this work"), prose(500)])
    row = qa.check_paper(paper, {"title": TITLE, "doi": ""})
    assert "preprint_marker" in flags(row) and row["status"] == "CHECK"
    text = flag_text(row, "preprint_marker")
    assert shown in text and text.startswith('preprint_marker: "…')


def test_preprint_marker_only_after_page_1_is_ignored(kit, tmp_path):
    paper = convert(kit, tmp_path, [title_page(), "As shown on bioRxiv earlier\n" + prose(500)])
    assert "preprint_marker" not in flags(qa.check_paper(paper, {"title": TITLE, "doi": ""}))


# =========================================================================================================
# Garbled text
# =========================================================================================================
def _garbled_paper(n_marks, token="�", total=4000):
    body = prose(total - n_marks * len(token))
    return fake_paper([body + "\n" + " ".join([token] * n_marks)])


def test_garbled_share_above_and_below_threshold():
    limit = qa.C.MAX_GARBLED_SHARE
    above = int(limit * 4000) + 5
    below = max(0, int(limit * 4000) - 5)
    row = qa.check_paper(_garbled_paper(above))
    assert "garbled" in flags(row) and row["garbled_share"] == pytest.approx(above / 4000, abs=1e-3)
    assert flag_text(row, "garbled").startswith("garbled: ")
    assert "garbled" not in flags(qa.check_paper(_garbled_paper(below)))


@pytest.mark.parametrize("token", ["(cid:12)", "\ue000", "\uf8ff"], ids=["cid", "private-use-E000", "private-use-F8FF"])
def test_garbled_counts_unmapped_glyphs_and_private_use_symbols(token):
    n = int(qa.C.MAX_GARBLED_SHARE * 3000) + 10
    assert "garbled" in flags(qa.check_paper(fake_paper([prose(3000) + "\n" + " ".join([token] * n)])))


@pytest.mark.parametrize("bad", ["Characteriza7on", "informa7on", "applica�on"])
def test_garbled_words_flagged_with_example(bad):
    words = len(prose(3000).split())
    n = int(qa.C.MAX_GARBLED_WORDS_SHARE * words) + 10
    row = qa.check_paper(fake_paper([prose(3000) + "\n" + " ".join([bad] * n)]))
    assert "garbled_words" in flags(row)
    assert bad in flag_text(row, "garbled_words")


def test_few_garbled_words_not_flagged():
    row = qa.check_paper(fake_paper([prose(3000) + "\nCharacteriza7on informa7on"]))
    assert "garbled_words" not in flags(row)


def test_chars_replaced_is_reported():
    row = qa.check_paper(fake_paper([prose(500) + "\x01\x02\x03"]))
    assert row["chars_replaced"] == 3


# =========================================================================================================
# Image-only and image-heavy pages
# =========================================================================================================
def test_image_only_and_image_heavy_pages(kit, tmp_path):
    only, low = qa.C.IMAGE_ONLY_CHARS, qa.C.LOW_TEXT_CHARS
    pages = [title_page() + "\nTable 1 Strains",   # 1 normal page
             "",                                   # 2 image, no text            -> image-only
             "a" * only,                           # 3 image, exactly the limit  -> image-heavy
             "a" * (low - 1),                      # 4 image, just below low     -> image-heavy
             "a" * (only - 1),                     # 5 no image, almost no text  -> image-only
             "a" * low]                            # 6 image, enough text        -> neither
    paper = convert(kit, tmp_path, pages, images=(2, 3, 4, 6), width=1800)
    row = qa.check_paper(paper, {"title": TITLE, "doi": ""})
    assert flag_text(row, "image_only_pages") == "image_only_pages: 2,5"
    assert flag_text(row, "image_heavy_pages", "info") == "image_heavy_pages: 3,4"
    assert row["image_only_pages"] == 2 and row["image_heavy_pages"] == 2 and row["status"] == "CHECK"
    assert row["pages_as_images_at_extraction"] == "1,2,3,4,5"     # v1.4: page 5 ("almost no text") is sent too
    assert qa.image_page_reasons(paper) == {1: ["table caption", "table text missing"], 2: ["almost no text"], 3: ["little text, has images"],
                                            4: ["little text, has images"], 5: ["almost no text"]}


# =========================================================================================================
# INFO flags and the OK status
# =========================================================================================================
def test_clean_paper_is_ok_without_flags(kit, tmp_path):
    pages = [title_page(extra=f"https://doi.org/{DOI}") + "\nTable 1 Strains used\nA 12.5 3.4\nB 11.0 2.9", prose(3000),
             "References\n" + references(25)]
    row = qa.check_paper(convert(kit, tmp_path, pages), {"title": TITLE, "doi": DOI})
    assert (row["status"], row["check_flags"], row["info_flags"]) == ("OK", "", "")
    assert row["references_cut"] is True and row["references_page"] == 3


def test_info_flags(kit, tmp_path):
    no_refs = convert(kit, tmp_path, [title_page(), prose(3000)], name="I1")
    row = qa.check_paper(no_refs, {"title": TITLE, "doi": ""})
    assert "no_references" in flags(row, "info") and "no_table_caption" in flags(row, "info")
    kept = convert(kit, tmp_path, [title_page(), prose(3000), "References\n" + references(25) + "\nAppendix A\nMore."],
                   name="I2")
    row = qa.check_paper(kept, {"title": TITLE, "doi": ""})
    assert flag_text(row, "references_kept", "info").startswith("references_kept: back-matter heading on page 3")


# =========================================================================================================
# The report: duplicates, ERROR rows, files
# =========================================================================================================
def test_duplicates_flagged_same_pdf_as(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "D1.pdf", [title_page(), prose(3000)])
    shutil.copy(dirs.pdf / "D1.pdf", dirs.pdf / "D2.pdf")
    shutil.copy(dirs.pdf / "D1.pdf", dirs.pdf / "D4.pdf")
    kit.make_pdf(dirs.pdf / "D3.pdf", [title_page(), prose(3000, seed=5)])
    rows, _ = qa_run([(r, TITLE, "") for r in ("D1", "D2", "D3", "D4")])
    assert flag_text(rows["D1"], "same_pdf_as") == "same_pdf_as: D2,D4"
    assert flag_text(rows["D2"], "same_pdf_as") == "same_pdf_as: D1,D4"
    assert rows["D1"]["status"] == rows["D2"]["status"] == "CHECK"
    assert "same_pdf_as" not in flags(rows["D3"]) and rows["D3"]["status"] == "OK"


def test_error_rows_for_failed_and_missing_conversions(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "G1.pdf", [title_page(), prose(3000)])
    (dirs.pdf / "BAD.pdf").write_bytes(b"not a pdf at all")
    kit.make_pdf(dirs.pdf / "NOTYET.pdf", [title_page(), prose(3000, seed=2)])
    rows, df = qa_run([("G1", TITLE, ""), ("BAD", "x", ""), ("NEVER", "y", ""), ("NOTYET", TITLE, "")],
                      record_ids=["G1", "BAD", "NEVER"])
    rows, df = qa_run([("G1", TITLE, ""), ("BAD", "x", ""), ("NEVER", "y", ""), ("NOTYET", TITLE, "")],
                      record_ids=["G1", "BAD", "NEVER"], convert=False)
    assert rows["G1"]["status"] == "OK"
    assert rows["BAD"]["status"] == "ERROR" and rows["BAD"]["check_flags"].startswith("not_converted: ")
    assert "not a PDF" in rows["BAD"]["check_flags"]
    assert rows["NEVER"]["status"] == "ERROR" and rows["NEVER"]["check_flags"].startswith("pdf_missing: ")
    p2t.save_error("NOTYET", "x", "test", dirs.out)   # a PDF that was never converted
    (dirs.out / "NOTYET.error.json").unlink()
    rows, _ = qa_run([("NOTYET", TITLE, "")], record_ids=["NOTYET"], convert=False)
    assert rows["NOTYET"]["status"] == "ERROR" and "no conversion found" in rows["NOTYET"]["check_flags"]


def test_report_files_written_and_open(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "W1.pdf", [title_page(), prose(3000)])                          # OK
    kit.make_pdf(dirs.pdf / "W2.pdf", [title_page(), prose(3000, seed=4)])                  # CHECK (title)
    (dirs.pdf / "W3.pdf").write_bytes(b"")                                                    # ERROR
    _, df = qa_run([("W1", TITLE, ""), ("W2", "A completely different title of another paper", ""), ("W3", "t", "")],
                   save=True)
    csv = pd.read_csv(dirs.qa / "qa_report.csv", dtype=str, keep_default_na=False)
    assert list(csv["record_id"]) == list(df["record_id"])          # (the extra "W3.error" row: see T2-1 below)
    status = dict(zip(csv["record_id"], csv["status"]))
    assert {k: status[k] for k in ("W1", "W2", "W3")} == {"W1": "OK", "W2": "CHECK", "W3": "ERROR"}
    wb = openpyxl.load_workbook(dirs.qa / "qa_report.xlsx")
    ws = wb["QA"]
    header = [c.value for c in ws[1]]
    assert header == list(df.columns) and ws.max_row == len(df) + 1 and ws.freeze_panes == "A2"
    status_col = header.index("status") + 1
    colour = {ws.cell(r, status_col).value: ws.cell(r, 1).fill.fgColor.rgb for r in range(2, ws.max_row + 1)}
    assert colour["CHECK"].endswith("FFF2CC") and colour["ERROR"].endswith("F4CCCC")
    assert colour["OK"] in (None, "00000000")


# =========================================================================================================
# Silent failures found in round 1
# =========================================================================================================
def test_pdf_without_a_record_is_flagged(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "R0001.pdf", [title_page(), prose(3000)])
    rows, _ = qa_run([("R00001", TITLE, DOI)])                 # the record ID differs from the file name
    assert rows["R0001"]["status"] == "CHECK" and "no_record" in flags(rows["R0001"])


def test_stale_conversion_is_flagged(kit, dirs, run, write_records, monkeypatch):
    kit.make_pdf(dirs.pdf / "ST1.pdf", ["First version\n" + title_page(), prose(3000)])
    run()
    kit.make_pdf(dirs.pdf / "ST1.pdf", ["Second version\n" + title_page(), prose(3000, seed=9)])
    csv = write_records([("ST1", TITLE, "")], dirs.root / "records.csv")
    row = qa.run_quality_check(["ST1"], text_dir=dirs.out, qa_dir=dirs.qa, save=False, records_csv=csv,
                               pdf_dir=dirs.pdf).iloc[0]
    assert row["status"] == "CHECK"
    assert "conversion_out_of_date: PDF changed" in row["check_flags"]


def test_html_landing_page_saved_as_pdf_is_not_ok(dirs, qa_run):
    html = (f"<html><body><h1>{TITLE}</h1><p>A. Author, B. Author</p><p>https://doi.org/{DOI}</p>"
            "<p>Abstract. We imaged bacterial cells under controlled conditions and trained a classifier.</p>"
            "<p>Purchase this article or sign in through your institution to read the full text.</p></body></html>")
    (dirs.pdf / "LP1.pdf").write_text(html, encoding="utf-8")
    rows, _ = qa_run([("LP1", TITLE, DOI)])
    assert rows["LP1"]["status"] != "OK"


def test_truncated_pdf_is_not_ok(kit, dirs, run, qa_run):
    from test_pdf_to_text import truncated_pdf
    truncated_pdf(kit, dirs.pdf, "TR1")
    rows, _ = qa_run([("TR1", "", "")])
    assert rows["TR1"]["status"] == "CHECK" and "pdf_damaged" in flags(rows["TR1"])


def test_no_papers_gives_clear_result(dirs, write_records):
    csv = write_records([], dirs.root / "records.csv")
    df = qa.run_quality_check([], text_dir=dirs.out, qa_dir=dirs.qa, save=True, records_csv=csv,
                              pdf_dir=dirs.pdf)
    assert len(df) == 0 and (dirs.qa / "qa_report.xlsx").exists()


def test_report_with_control_characters_in_flags(dirs, write_records, monkeypatch):
    monkeypatch.setattr(p2t.C, "REPLACE_CONTROL_CHARACTERS", False)
    p2t.save_paper(fake_paper([title_page(extra="arXiv\x01 version"), prose(500)], rid="CC1"), dirs.out)
    (dirs.pdf / "CC1.pdf").write_bytes(b"%PDF-1.7 placeholder")   # so the record is an input; its text is the saved one
    csv = write_records([("CC1", TITLE, "")], dirs.root / "records.csv")
    qa.run_quality_check(["CC1"], text_dir=dirs.out, qa_dir=dirs.qa, save=True, records_csv=csv,
                         pdf_dir=dirs.pdf)
    assert (dirs.qa / "qa_report.xlsx").exists()


# =========================================================================================================
# Round 2 (converter v1.4)
# =========================================================================================================
import json  # noqa: E402

import pymupdf  # noqa: E402

from conftest import UNICODE_FONT  # noqa: E402


def doc_paper(texts, links=(), meta=None):
    paper = fake_paper(texts)
    paper["link_uris"], paper["pdf_metadata"] = list(links), dict(meta or {})
    return paper


BODY = "Journal of Testing\nA study of bacteria\n" + prose(1500)


# --- doi_evidence ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("record_doi,printed", [
    (DOI, f"https://doi.org/{DOI}"),
    (DOI, "https://doi.org/10.1016/j.bios.\n2021.113456"),                  # broken across a line
    (DOI, "doi: 10.1016/j. bios.2021.113456"),                              # a stray space inside
    (DOI, f"({DOI})."),                                                    # punctuation after it
    (DOI.upper(), f"DOI {DOI}"),
    ("10.1007/s00216-019-01234-5", "10.1007/s00216‐019‐012345".replace("012345", "01234‐5")),  # U+2010
    ("10.1007/s00216-019-01234-5", "10.1007/s00216–019–01234–5"),                          # en dash
    ("10.1007/s00216‑019‑01234‑5", "10.1007/s00216-019-01234-5"),                          # in the record
    (f"doi.org/{DOI}", DOI), (f"https://doi.org/{DOI}", DOI), (f"http://dx.doi.org/{DOI}", DOI), (f"doi:{DOI}", DOI),
])
def test_doi_evidence_doi_in_text(record_doi, printed):
    assert qa.doi_evidence(record_doi, "", doc_paper([BODY + "\n" + printed])) == "doi"


def test_doi_evidence_boundary():
    assert qa.doi_evidence("10.1234/abc1", "", doc_paper([BODY + "\nhttps://doi.org/10.1234/abc12"])) != "doi"
    assert qa.doi_evidence("10.1234/abc1", "", doc_paper([BODY + "\nhttps://doi.org/10.1234/abc1\n"])) == "doi"


def test_doi_evidence_in_link_or_metadata_only():
    assert qa.doi_evidence(DOI, "", doc_paper([BODY], links=[f"https://doi.org/{DOI}"])) == "doi"
    assert qa.doi_evidence(DOI, "", doc_paper([BODY], meta={"subject": f"Biosens Bioelectron 2021 doi:{DOI}"})) == "doi"


def test_doi_evidence_from_a_real_pdf_link(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((36, 50), BODY.split("\n")[0], fontsize=8)
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(36, 60, 200, 80), "uri": f"https://doi.org/{DOI}"})
    doc.set_metadata({"subject": "nothing useful"})
    doc.save(tmp_path / "l.pdf")
    paper = p2t.convert_pdf(tmp_path / "l.pdf")
    assert paper["link_uris"] == [f"https://doi.org/{DOI}"]
    assert qa.doi_evidence(DOI, "", paper) == "doi"


def test_doi_evidence_journal_and_number():
    journal = "Biosensors and Bioelectronics"
    assert qa.doi_evidence(DOI, journal, doc_paper([BODY + f"\n{journal} 172 (2021) 1-9"])) == "journal"
    assert qa.doi_evidence(DOI, "", doc_paper([BODY + "\nArticle 113456, 2021"])) == "journal"
    late = [BODY] * qa.C.TITLE_SEARCH_PAGES + [f"{journal}"]
    assert qa.doi_evidence(DOI, journal, doc_paper(late)) == "none"            # only on a later page
    assert qa.doi_evidence(DOI, "Cell", doc_paper([BODY + "\nCell"])) == "none"   # too short to be evidence


def test_doi_evidence_none_and_no_doi():
    assert qa.doi_evidence(DOI, "Some Journal Name", doc_paper([BODY])) == "none"
    assert qa.doi_evidence("", "Some Journal Name", doc_paper([BODY])) is None
    assert qa.doi_evidence("   ", "", doc_paper([BODY])) is None


@pytest.mark.parametrize("evidence_text,expected_found,check,info", [
    (f"https://doi.org/{DOI}", True, None, None),
    ("Biosensors and Bioelectronics 172 (2021)", False, None, "doi_not_printed"),
    ("", False, "doi_not_found", None),
])
def test_check_paper_doi_columns_and_flags(evidence_text, expected_found, check, info):
    row = qa.check_paper(doc_paper([BODY + "\n" + evidence_text]),
                         {"title": "", "doi": DOI, "journal": "Biosensors and Bioelectronics"})
    assert row["doi_found"] is expected_found
    assert row["doi_evidence"] == {True: "doi", False: "journal" if info else "none"}[expected_found]
    assert ("doi_not_found" in flags(row)) == (check == "doi_not_found")
    assert ("doi_not_printed" in flags(row, "info")) == (info == "doi_not_printed")


def test_doi_number_found_only_by_chance_is_not_evidence():
    paper = doc_paper([BODY + "\nThe mean value was 0.1234 and the ratio 18.5 in all strains."])
    assert qa.doi_evidence("10.1128/JCM.01234-18", "Journal of Clinical Microbiology", paper) == "none"


def test_ordinary_word_journal_name_is_not_evidence():
    paper = doc_paper(["Accepted manuscript\nOptical sensors for the rapid detection of bacteria\nA. Author, B. Author\n"
                       + prose(1500)])
    assert qa.doi_evidence("10.3390/s21010001", "Sensors", paper) == "none"


def test_one_word_journal_name_only_counts_near_the_top():
    late = doc_paper(["A study of bacteria\n" + "\n".join(prose(1500).split("\n")[:12]) + "\nOptical sensors were used.\n"])
    assert qa.doi_evidence("10.3390/s21010001", "Sensors", late) == "none"          # line 14 of page 1
    header = doc_paper([f"Sensors 2021, 21, {100 + i}\n" + prose(1200, seed=i) for i in range(4)])
    assert qa.doi_evidence("10.3390/s21010001", "Sensors", header) == "journal"   # in the running header


# --- CHECK / ERROR rows -------------------------------------------------------------------------------------
def test_pdf_missing_rows(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "M1.pdf", [title_page(), prose(3000)])
    kit.make_pdf(dirs.pdf / "M2.pdf", [title_page(), prose(3000, seed=2)])
    qa_run([("M1", TITLE, ""), ("M2", TITLE, "")])
    (dirs.pdf / "M2.pdf").unlink()                                   # removed after conversion
    rows, _ = qa_run([("M1", TITLE, ""), ("M2", TITLE, ""), ("M3", TITLE, "")], convert=False)
    assert rows["M1"]["status"] == "OK"
    assert rows["M2"]["status"] == "ERROR" and rows["M2"]["check_flags"].startswith("pdf_missing: a converted text")
    rows, _ = qa_run([("M1", TITLE, "")], record_ids=["M1", "M3"], convert=False)
    assert rows["M3"]["status"] == "ERROR" and rows["M3"]["check_flags"].startswith("pdf_missing: no PDF")


def test_failed_conversion_gives_exactly_one_row(dirs, qa_run):
    (dirs.pdf / "F1.pdf").write_bytes(b"not a pdf")
    rows, df = qa_run([("F1", "t", "")])
    assert list(df["record_id"]) == ["F1"]


def test_conversion_out_of_date_rows(kit, dirs, qa_run, monkeypatch):
    kit.make_pdf(dirs.pdf / "O1.pdf", [title_page(), prose(3000)])
    kit.make_pdf(dirs.pdf / "O2.pdf", [title_page(), prose(3000, seed=3)])
    rows, _ = qa_run([("O1", TITLE, ""), ("O2", TITLE, "")])
    assert rows["O1"]["status"] == rows["O2"]["status"] == "OK"
    (dirs.out / "O2.md").unlink()
    monkeypatch.setattr(p2t, "_pymupdf_version", lambda: "0.0-test")
    rows, _ = qa_run([("O1", TITLE, ""), ("O2", TITLE, "")], convert=False)
    assert flag_text(rows["O1"], "conversion_out_of_date").startswith("conversion_out_of_date: PyMuPDF updated")
    assert rows["O1"]["status"] == "CHECK"
    monkeypatch.undo()
    rows, _ = qa_run([("O1", TITLE, ""), ("O2", TITLE, "")], convert=False)
    assert "conversion_out_of_date" not in flags(rows["O1"])
    assert flag_text(rows["O2"], "conversion_out_of_date") == "conversion_out_of_date: readable copy (.md) missing"


def test_damaged_json_does_not_stop_the_quality_check(kit, dirs, qa_run):
    kit.make_pdf(dirs.pdf / "DJ1.pdf", [title_page(), prose(3000)])
    kit.make_pdf(dirs.pdf / "DJ2.pdf", [title_page(), prose(3000, seed=2)])
    qa_run([("DJ1", TITLE, ""), ("DJ2", TITLE, "")])
    text = (dirs.out / "DJ1.json").read_text(encoding="utf-8")
    (dirs.out / "DJ1.json").write_text(text[: len(text) // 3], encoding="utf-8")
    rows, _ = qa_run([("DJ1", TITLE, ""), ("DJ2", TITLE, "")], convert=False)
    assert rows["DJ1"]["status"] in ("ERROR", "CHECK") and rows["DJ2"]["status"] == "OK"


def test_pdf_damaged_and_no_record_flags(kit, dirs, qa_run):
    from test_pdf_to_text import truncated_pdf
    truncated_pdf(kit, dirs.pdf, "DM1")
    kit.make_pdf(dirs.pdf / "NR1.pdf", [title_page(), prose(3000)])
    rows, _ = qa_run([("DM1", "", "")])
    assert "pdf_damaged" in flags(rows["DM1"]) and "no_record" not in flags(rows["DM1"])
    assert flags(rows["NR1"])[:1] == ["no_record"] and rows["NR1"]["title_match"] is None


# --- pages to send as images, symbols -----------------------------------------------------------------------
def test_image_page_reasons_each_kind():
    paper = fake_paper([prose(1000),                                   # 1 nothing
                        prose(1000) + "\nthe value was 5 � 3 mg",       # 2 unknown symbol
                        prose(1000) + "\nArti¯cial intelligence",       # 3 symbol inside a word
                        prose(1000),                                    # 4 symbol-font text (set below)
                        "Table 1 Strains\n" + prose(500) + "\nFigure 2 Images",   # 5 both captions
                        "x" * 10])                                      # 6 almost no text
    paper["pages"][3]["symbol_font_chars"] = 12
    assert p2t.image_page_reasons(paper) == {2: ["unknown symbols"], 3: ["symbols inside words"],
                                             4: ["symbol-font text"],
                                             5: ["table caption", "table text missing", "figure caption"],
                                             6: ["almost no text"]}
    assert p2t.pages_to_send_as_images(paper) == [2, 3, 4, 5, 6]
    row = qa.check_paper(paper, {"title": "", "doi": "", "journal": ""})
    assert flag_text(row, "symbols_unreliable", "info") == "symbols_unreliable: 1 next to numbers, pages 2,3"
    assert row["pages_as_images_at_extraction"] == "2,3,4,5,6" and row["n_pages_as_images"] == 5


def test_symbol_font_page_from_a_real_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((36, 50), prose(800), fontsize=7)
    page.insert_text((36, 300), "a b c", fontsize=10, fontname="symb")     # Base-14 'Symbol' font
    doc.save(tmp_path / "sym.pdf")
    p = p2t.convert_pdf(tmp_path / "sym.pdf")["pages"][0]
    assert p["symbol_fonts"] == ["Symbol"] and p["symbol_font_chars"] == 3
    assert "symbol-font text" in p2t.image_page_reasons({"pages": [p]})[1]


@pytest.mark.parametrize("word", ["naïve", "café", "µmol", "Ångström", "señal", "Øresund"])
def test_normal_letters_are_not_symbols_inside_words(word):
    assert not p2t.SYMBOL_IN_WORD.search(f"the {word} test")


# --- title and records ---------------------------------------------------------------------------------------
def test_title_with_less_than_sign(kit, tmp_path):
    title = "Detection of bacteria at <10 CFU per mL with imaging"
    page = f"Journal of Tests\n{title}\nAbstract: sensitivity was high (p < 0.05) and specificity > 90%.\n" + prose(500)
    assert qa.title_match(title, convert(kit, tmp_path, [page])["pages"]) == "exact"


def test_load_records_messages_and_encodings(tmp_path, write_records):
    cols = [c for c in (qa.C.ID_COLUMN, qa.C.TITLE_COLUMN, qa.C.DOI_COLUMN, qa.C.JOURNAL_COLUMN) if c]
    missing = tmp_path / "missing.csv"
    missing.write_text(",".join(cols[:-1]) + "\nA,t,d\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"no column\(s\) \['{cols[-1]}'\]. Its columns are"):
        qa.load_records(missing)
    with pytest.raises(FileNotFoundError, match="record file was not found"):
        qa.load_records(tmp_path / "nope.csv")
    cp = tmp_path / "cp1252.csv"
    cp.write_bytes((",".join(cols) + "\n R7 ,Caf\xe9 \u2013 study,10.1/x,J\n").encode("cp1252"))
    assert qa.load_records(cp) == {"R7": {"title": "Café – study", "doi": "10.1/x", "journal": "J"}}
    bom = tmp_path / "bom.csv"
    bom.write_text(",".join(cols) + "\nR8,T,D,J\n", encoding="utf-8-sig")
    assert list(qa.load_records(bom)) == ["R8"]


def test_load_records_large_cp1252_file(tmp_path):
    cols = [c for c in (qa.C.ID_COLUMN, qa.C.TITLE_COLUMN, qa.C.DOI_COLUMN, qa.C.JOURNAL_COLUMN) if c]
    body = "".join(",".join([f"R{i:05d}", f"Plain title {i}", f"10.1/x{i}", "J"][: len(cols)]) + "\n" for i in range(20000))
    last = ",".join(["R99999", "Caf\xe9 study", "10.1/y", "J"][: len(cols)]) + "\n"
    path = tmp_path / "big.csv"
    path.write_bytes((",".join(cols) + "\n" + body).encode() + last.encode("cp1252"))
    assert qa.load_records(path)["R99999"]["title"] == "Café study"


def damaged_stream_pdf(kit, folder, name):
    """A 2-page PDF whose 2nd page has a damaged content stream (the xref is fine, so nothing is 'repaired'):
    MuPDF warns 'encountered syntax errors; page may not be correct' and about 2/3 of the page's text is lost."""
    path = kit.make_pdf(folder / f"{name}.pdf", [prose(3000, 1), prose(3000, 2)], fontfile=None)
    doc = pymupdf.open(path)
    for xref in doc[1].get_contents():
        raw = doc.xref_stream(xref)
        if b"Tj" in raw or b"TJ" in raw:
            doc.update_stream(xref, raw[: len(raw) // 3] + b"\n) ] garbage <<< (")
    data = doc.tobytes()
    doc.close()
    path.write_bytes(data)
    return path


def test_damaged_page_content_is_flagged(kit, dirs, qa_run):
    damaged_stream_pdf(kit, dirs.pdf, "DS1")
    rows, _ = qa_run([("DS1", "", "")])
    paper = p2t.load_paper("DS1", dirs.out)
    assert paper["pages"][1]["n_chars"] < 2000 and "syntax error" in paper["pages"][1]["pdf_warnings"]   # text really lost
    assert rows["DS1"]["status"] == "CHECK" and flag_text(rows["DS1"], "pdf_damaged") == "pdf_damaged: pages 2"


# =========================================================================================================
# Round 3 (converter v1.5)
# =========================================================================================================
COVER_LINE = "This content was downloaded from IP address 10.0.0.1 on 01/01/2024"
REC = {"title": "", "doi": "", "journal": ""}


@pytest.mark.parametrize("marker", qa.C.VERSION_MARKERS)
def test_version_marker_on_page_1(marker):
    row = qa.check_paper(fake_paper([f"{marker.title()}\nA study of bacteria\n" + prose(800), prose(800)]), REC)
    assert row["status"] == "CHECK" and flag_text(row, "version_marker").startswith('version_marker: "…')
    assert marker.title() in flag_text(row, "version_marker")


def test_version_marker_on_page_2_only_counts_after_a_cover_page():
    plain = fake_paper(["A study of bacteria\n" + prose(800), "Journal Pre-proof\n" + prose(800)])
    assert "version_marker" not in flags(qa.check_paper(plain, REC))
    covered = fake_paper([COVER_LINE + "\n" + prose(300), "Journal Pre-proof\n" + prose(800)])
    row = qa.check_paper(covered, REC)
    assert "version_marker" in flags(row) and "cover_page" in flags(row, "info")
    assert flag_text(row, "cover_page", "info") == "cover_page: 1"


@pytest.mark.parametrize("marker", qa.C.COVER_PAGE_MARKERS)
def test_cover_page_markers(marker):
    row = qa.check_paper(fake_paper([f"{marker.upper()} something\n" + prose(300), prose(800)]), REC)
    assert "cover_page" in flags(row, "info")


def test_preprint_marker_on_page_2_after_a_cover_page():
    row = qa.check_paper(fake_paper([COVER_LINE + "\n" + prose(300), "bioRxiv preprint\n" + prose(800)]), REC)
    assert "preprint_marker" in flags(row) and "bioRxiv" in flag_text(row, "preprint_marker")
    row = qa.check_paper(fake_paper(["A study\n" + prose(300), "bioRxiv preprint\n" + prose(800)]), REC)
    assert "preprint_marker" not in flags(row)


def test_journal_evidence_does_not_count_with_a_version_marker():
    journal = "Biosensors and Bioelectronics"
    text = f"Journal Pre-proof\n{journal} 172 (2021)\nA study of bacteria\n" + prose(800)
    row = qa.check_paper(fake_paper([text]), {"title": "", "doi": DOI, "journal": journal})
    assert row["doi_evidence"] == "none" and "doi_not_found" in flags(row) and "version_marker" in flags(row)
    assert qa.doi_evidence(DOI, journal, fake_paper([text])) == "journal"            # without the marker check
    printed = fake_paper([text + f"\nhttps://doi.org/{DOI}"])
    assert qa.doi_evidence(DOI, journal, printed, other_version=True) == "doi"       # a printed DOI still counts


@pytest.mark.parametrize("record_doi", [f"https://www.doi.org/{DOI}", f"DOI 10{DOI[2:]}", f"DOI:{DOI}", f"www.doi.org/{DOI}"])
def test_more_doi_prefixes_in_the_record(record_doi):
    assert qa.doi_evidence(record_doi, "", doc_paper([BODY + f"\nDOI: {DOI}"])) == "doi"


def test_doi_article_number_whole_token_and_not_a_year():
    assert qa.doi_evidence(DOI, "", doc_paper([BODY + "\nArticle 113456"])) == "journal"
    assert qa.doi_evidence(DOI, "", doc_paper([BODY + "\nArticle 1134567"])) == "none"     # a longer number
    assert qa.doi_evidence("10.1016/j.x.2021.01.001", "", doc_paper([BODY + "\n2021"])) == "none"   # only a year


def test_near_number_count_ignores_superscript_markers():
    row = qa.check_paper(fake_paper([prose(800) + "\nthe dose was 10^{�} cells"]), REC)
    assert row["unknown_next_to_numbers"] == 1


def test_table_text_missing_info():
    row = qa.check_paper(fake_paper([prose(500) + "\nTable 1 Strains used\nAlpha\nBeta", prose(500)]), REC)
    assert flag_text(row, "table_text_missing", "info") == "table_text_missing: pages 1"
    row = qa.check_paper(fake_paper([prose(500) + "\nTable 1 Strains used\nA 1.5 2.5 3.5", prose(500)]), REC)
    assert "table_text_missing" not in flags(row, "info")


def test_text_may_be_lost_and_pdf_damaged_rows(kit, dirs, qa_run):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), title_page(), fontsize=6)
    xref = page.get_contents()[0]
    doc.update_stream(xref, doc.xref_stream(xref) + b"\n/Span <</ActualText (Hidden text)>> BDC EMC\n")
    doc.save(dirs.pdf / "TL1.pdf")
    damaged_stream_pdf(kit, dirs.pdf, "DS2")
    rows, _ = qa_run([("TL1", TITLE, ""), ("DS2", "", "")])
    assert flag_text(rows["TL1"], "text_may_be_lost") == "text_may_be_lost: pages 1" and rows["TL1"]["status"] == "CHECK"
    assert "pdf_damaged" not in flags(rows["TL1"])
    assert flag_text(rows["DS2"], "pdf_damaged") == "pdf_damaged: pages 2"


def test_repaired_file_is_reported_as_such(kit, dirs, qa_run):
    from test_pdf_to_text import truncated_pdf
    truncated_pdf(kit, dirs.pdf, "TR2")
    rows, _ = qa_run([("TR2", "", "")])
    assert flag_text(rows["TR2"], "pdf_damaged").startswith("pdf_damaged")


def test_duplicate_record_ids_are_an_error(tmp_path, write_records):
    path = write_records([("A", "t", "d", "j"), (" A ", "t2", "d2", "j2")], tmp_path / "r.csv")
    with pytest.raises(ValueError, match=r"same ID more than once: \['A'\]"):
        qa.load_records(path)


def test_empty_rows_in_the_record_file_are_ignored(tmp_path):
    cols = [c for c in (qa.C.ID_COLUMN, qa.C.TITLE_COLUMN, qa.C.DOI_COLUMN, qa.C.JOURNAL_COLUMN) if c]
    path = tmp_path / "r.csv"
    path.write_text(",".join(cols) + "\n" + ",".join(["A", "t", "d", "j"][: len(cols)]) + "\n"
                    + ("," * (len(cols) - 1) + "\n") * 2, encoding="utf-8")
    assert list(qa.load_records(path)) == ["A"]


def missing_stream_pdf(kit, folder, name):
    """Page 2 has two content streams; the second (holding the last line of text) points to a missing object.
    MuPDF warns 'format error: object is not a stream / cannot load content stream part 2/2' and drops it."""
    path = kit.make_pdf(folder / f"{name}.pdf", [prose(2000, 1), prose(2000, 2)], fontfile=None)
    doc = pymupdf.open(path)
    page = doc[1]
    page.insert_text((36, 700), "Second content stream with the conclusions of the study.", fontsize=8)
    first = page.get_contents()[0]
    doc.xref_set_key(page.xref, "Contents", f"[{first} 0 R {doc.xref_length() + 50} 0 R]")
    data = doc.tobytes()
    doc.close()
    path.write_bytes(data)
    return path


def test_missing_content_stream_is_flagged(kit, dirs, qa_run):
    missing_stream_pdf(kit, dirs.pdf, "MS1")
    rows, _ = qa_run([("MS1", "", "")])
    paper = p2t.load_paper("MS1", dirs.out)
    assert "conclusions" not in paper["pages"][1]["text"] and "cannot load" in paper["pages"][1]["pdf_warnings"]
    assert rows["MS1"]["status"] == "CHECK"


# =========================================================================================================
# Round 4 (converter v1.6)
# =========================================================================================================
def test_cover_pages_rules():
    short_cover = COVER_LINE + "\n" + prose(300)
    long_with_phrase = COVER_LINE + "\n" + prose(qa.C.COVER_PAGE_MAX_CHARS + 200)
    hal = "HAL Id: hal-01234567\nhttps://hal.science/hal-01234567\n" + prose(200)
    pages = fake_paper([short_cover, hal, "bioRxiv preprint\n" + prose(800), prose(800)])["pages"]
    assert qa.cover_pages(pages) == [1, 2]                                    # at most two leading cover pages
    row = qa.check_paper(fake_paper([short_cover, hal, "bioRxiv preprint\n" + prose(800), prose(800)]), REC)
    assert flag_text(row, "cover_page", "info") == "cover_page: 1,2" and "preprint_marker" in flags(row)
    assert qa.cover_pages(fake_paper([long_with_phrase, prose(800)])["pages"]) == []        # too long for a cover
    assert qa.cover_pages(fake_paper([prose(500), short_cover])["pages"]) == []             # not a leading page
    assert qa.cover_pages(fake_paper([short_cover])["pages"]) == []                         # the only page: the article
    assert qa.cover_pages(fake_paper([short_cover, short_cover, short_cover, prose(500)])["pages"]) == [1, 2]


@pytest.mark.parametrize("text,cover,version", [
    ("the lethal identification of strains", False, False),
    ("unedited raw images were used", False, False),
    ("HAL Id: hal-01234567", True, False),
    ("This is a PDF file of an unedited manuscript", False, True),
    ("Journal Pre-proof", False, True),
])
def test_markers_match_whole_words(text, cover, version):
    assert bool(qa.COVER.search(text)) is cover and bool(qa.VERSION.search(text)) is version


def test_one_word_journal_name_counts_only_in_running_headers():
    first_line = doc_paper(["Sensors\nA study of bacteria\n" + prose(1500)])
    assert qa.doi_evidence("10.3390/s21010001", "Sensors", first_line) == "none"            # page 1 masthead only
    header = doc_paper([f"Sensors 2021, 21, {100 + i}\n" + prose(1200, seed=i) for i in range(4)])
    assert qa.doi_evidence("10.3390/s21010001", "Sensors", header) == "journal"


def test_file_level_damage_in_the_report():
    paper = fake_paper([prose(500)])
    paper["pdf_warnings"] = "format error: cannot find startxref"
    assert flag_text(qa.check_paper(paper, REC), "pdf_damaged") == "pdf_damaged: the file itself"
    paper["pdf_warnings"] = "bogus font ascent/descent values (0 / 0)"
    assert "pdf_damaged" not in flags(qa.check_paper(paper, REC))


# =========================================================================================================
# Round 5 (converter v1.7)
# =========================================================================================================
@pytest.mark.parametrize("cover", [
    "Follow this and additional works at: https://repository.example.edu/papers\nThis Research Paper is available in "
    "the Example University Repository.",
    "Recommended Citation\nSmith J. Rapid detection of bacteria. 2020.\nThis article is brought to you by the library.",
])
def test_new_cover_phrases(cover):
    row = qa.check_paper(fake_paper([cover, "A study of bacteria\n" + prose(1500)]), REC)
    assert flag_text(row, "cover_page", "info") == "cover_page: 1"


@pytest.mark.parametrize("phrase", ["this research paper is available in", "recommended citation"])
def test_new_cover_phrases_are_configured(phrase):
    assert phrase in qa.C.COVER_PAGE_MARKERS
