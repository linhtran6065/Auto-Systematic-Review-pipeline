"""Tests for helpers/screening/pdf_to_text.py (step 1a: PDF -> page-tagged text).

Every PDF is synthetic (built in tmp_path). Tests marked xfail with a reason starting "BUG:" document a
problem found in round 1; they must keep failing until the code is fixed (then remove the mark).
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pymupdf
import pytest

import pdf_to_text as p2t
from conftest import PIPELINE_DIR, UNICODE_FONT, plain_prose, prose, references

MARKER_RE = re.compile(r"^=== PAGE (\d+) ===$", re.M)
REMOVED = "[REFERENCE LIST REMOVED"


def markers(text):
    return [int(n) for n in MARKER_RE.findall(text)]


def pages_of(*texts):
    """Page dicts as find_reference_start / reasons_to_keep_references expect them."""
    return [{"page": i, "text": t} for i, t in enumerate(texts, start=1)]


def convert(kit, tmp_path, pages, name="X1", **kw):
    return p2t.convert_pdf(kit.make_pdf(tmp_path / f"{name}.pdf", pages, **kw), name)


# =========================================================================================================
# Page markers
# =========================================================================================================
def test_page_markers_one_per_page_in_order(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "P1.pdf", [f"Page{i} start\n" + prose(400, seed=i) for i in range(1, 6)])
    assert run()["P1"]["status"] == "converted"
    paper = p2t.load_paper("P1", dirs.out)
    md = (dirs.out / "P1.md").read_text(encoding="utf-8")
    for text in (p2t.paper_text(paper), p2t.paper_text(paper, include_references=True), md):
        assert markers(text) == [1, 2, 3, 4, 5]
    model = p2t.paper_text(paper)
    for i in range(1, 6):   # each page's own text directly follows its marker
        assert model.split(f"=== PAGE {i} ===\n", 1)[1].startswith(f"Page{i} start")


def test_page_markers_when_references_cut(kit, dirs, run):
    pages = [prose(3000, 1), prose(3000, 2), "References\n" + references(20), references(20, start=21)]
    kit.make_pdf(dirs.pdf / "P2.pdf", pages)
    run()
    paper = p2t.load_paper("P2", dirs.out)
    assert paper["references_cut"]
    assert markers(p2t.paper_text(paper)) == [1, 2, 3]            # models' text stops on page 3
    assert markers(p2t.paper_text(paper, include_references=True)) == [1, 2, 3, 4]
    assert markers((dirs.out / "P2.md").read_text(encoding="utf-8")) == [1, 2, 3, 4]


# =========================================================================================================
# Clean-up
# =========================================================================================================
CONTROL_CODES = [chr(c) for c in [*range(0x00, 0x09), *range(0x0B, 0x20), *range(0x7F, 0xA0)]]
NO_CHANGE = {"control_replaced": 0, "control_codes": {}, "invisible_removed": 0, "ligatures_split": 0}


@pytest.mark.parametrize("ch", CONTROL_CODES, ids=lambda c: f"U+{ord(c):04X}")
def test_control_code_becomes_unknown_mark(ch):
    text, counts = p2t.clean_text(f"ab{ch}cd")
    assert text == "ab�cd"
    assert counts["control_replaced"] == 1
    assert counts["control_codes"] == {f"U+{ord(ch):04X}": 1}


def test_tab_and_line_break_kept():
    assert p2t.clean_text("a\tb\nc\n") == ("a\tb\nc\n", NO_CHANGE)


@pytest.mark.parametrize("ch", ["\u00ad", "\u200b", "\u2060", "\ufeff"],
                         ids=["soft-hyphen", "zero-width-space", "word-joiner", "byte-order-mark"])
def test_invisible_characters_removed(ch):
    text, counts = p2t.clean_text(f"classi{ch}fication")
    assert text == "classification"
    assert counts["invisible_removed"] == 1


LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


def test_ligatures_split():
    text, counts = p2t.clean_text(" ".join(LIGATURES))
    assert text == " ".join(LIGATURES.values())
    assert counts["ligatures_split"] == len(LIGATURES)


NORMAL_TEXT = [
    "Café naïve façade Ångström Øresund São Paulo Łódź Dvořák",
    "αβγδε ΔΣΩ λ = 532 nm, Ελληνικά",
    "5 µm and 5 μm, ± 0.2, ≤ 10, ≥ 3, 37 °C, × 10⁶, 3‰, Å, ∑ ∫ √ ∞ ≈ ≠",
    "中文测试 日本語のテキスト 한국어 텍스트",
    "Кириллица и русский текст",
    "العربية والنص",
    "עברית וטקסט",
    "हिन्दी पाठ",
    "Persian with a zero-width non-joiner: می\u200cخواهم",
    "dashes – — ‐ and quotes “ ” ‘ ’ … « »",
    "plain fi fl ff ffi ffl st",
]


@pytest.mark.parametrize("s", NORMAL_TEXT)
def test_normal_text_unchanged(s):
    assert p2t.clean_text(s) == (s, NO_CHANGE)


@pytest.mark.parametrize("setting,src", [("REPLACE_CONTROL_CHARACTERS", "a\x01b"),
                                         ("REMOVE_INVISIBLE_FORMATTING", "a\u200bb"),
                                         ("SPLIT_LIGATURES", "ﬁnal")])
def test_each_cleanup_can_be_switched_off(monkeypatch, setting, src):
    monkeypatch.setattr(p2t.C, setting, False)
    assert p2t.clean_text(src)[0] == src


@pytest.mark.skipif(UNICODE_FONT is None, reason="no Unicode TrueType font on this machine")
def test_pdf_text_layer_kept_exactly_and_ligatures_split(kit, tmp_path):
    line = "Café naïve αβγ Δ 5 µm ± 0.2 ≤ 10 °C Кириллица ﬁnal ﬂow oﬀer"
    paper = convert(kit, tmp_path, [line])
    page = paper["pages"][0]
    assert page["text"] == "Café naïve αβγ Δ 5 µm ± 0.2 ≤ 10 °C Кириллица final flow offer\n"
    assert page["ligatures_split"] == 3 and page["control_replaced"] == 0 and page["invisible_removed"] == 0


def test_non_latin_scripts_survive_conversion(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(pymupdf.Rect(36, 36, 576, 300), "<p>中文测试 日本語 한국어 עברית</p>")
    doc.save(tmp_path / "cjk.pdf")
    text = p2t.convert_pdf(tmp_path / "cjk.pdf")["pages"][0]["text"]
    for word in ("中文测试", "日本語", "한국어", "עברית"):
        assert word in text


# =========================================================================================================
# Reference heading
# =========================================================================================================
def with_heading(line, body=3000, refs=10):
    return pages_of(prose(body) + "\n", f"{line}\n{references(refs)}\n")


HEADING_VARIANTS = (
    [h for h in p2t.C.REFERENCE_HEADINGS] + [h.upper() for h in p2t.C.REFERENCE_HEADINGS]
    + [h.title() for h in p2t.C.REFERENCE_HEADINGS]
    + ["7. References", "7 References", "4.2. References", "12 REFERENCES", "VII. REFERENCES", "iv. References",
       "■REFERENCES", "■ References", "• References", "References:", "REFERENCES :",
       "  References  ", "\tReferences", "References ", "7. References:"]
)


@pytest.mark.parametrize("line", HEADING_VARIANTS)
def test_reference_heading_found(line):
    page, offset, heading = p2t.find_reference_start(with_heading(line))
    assert (page, offset, heading) == (2, 0, line.strip())


@pytest.mark.parametrize("line", [
    "As discussed in the references below, the method is robust.",
    "References were screened by two reviewers.",
    "see references",
    "List of references",
    "References 1. Smith J. Title. J Microbiol. 2019;1:1-9.",
    "The bibliography of this field is large",
])
def test_reference_word_inside_a_sentence_not_taken(line):
    assert p2t.find_reference_start(with_heading(line)) == (None, None, None)


def test_heading_before_min_position_not_taken():
    pages = pages_of("References\n" + references(3) + "\n" + prose(400), prose(5000, 2))
    assert p2t.find_reference_start(pages) == (None, None, None)


def test_min_position_boundary():
    total = 2000
    pos = p2t.C.REFERENCE_MIN_POSITION
    for k, expected in ((int(pos * total) - 5, None), (int(pos * total) + 5, 1)):
        text = "a" * (k - 1) + "\nReferences\nSmith J. 2001.\n"     # v1.5: a heading needs a reference marker after it
        text += "b" * (total - len(text))
        assert len(text) == total
        assert p2t.find_reference_start(pages_of(text))[0] == expected, k


def test_last_heading_wins():
    pages = pages_of(prose(3000), "References\n" + references(5) + "\n",
                     "Supplementary material\n" + prose(300) + "\nREFERENCES\n" + references(5))
    page, offset, heading = p2t.find_reference_start(pages)
    assert page == 3 and heading == "REFERENCES"
    assert pages[2]["text"][offset:].startswith("REFERENCES\n")


@pytest.mark.parametrize("line", ["References", "7. References", "VII. REFERENCES", "■REFERENCES", "References:"])
def test_reference_heading_found_in_a_real_pdf(kit, tmp_path, line):
    paper = convert(kit, tmp_path, kit.standard_paper(heading=line))
    assert paper["references_start"] == {"page": 3, "offset": 0, "heading": line}
    assert paper["references_cut"] is True


# =========================================================================================================
# Cut or keep
# =========================================================================================================
def test_cut_when_only_references_follow(kit, dirs, run):
    pages = [prose(3000, 1), prose(1500, 2) + "\nReferences\n" + references(12), references(15, start=13)]
    kit.make_pdf(dirs.pdf / "C1.pdf", pages)
    run()
    paper = p2t.load_paper("C1", dirs.out)
    assert paper["references_start"]["page"] == 2 and paper["references_start"]["heading"] == "References"
    assert paper["references_cut"] is True and paper["references_kept_because"] == []

    model = p2t.paper_text(paper)
    assert "topic number 1." not in model and "topic number 27." not in model     # no reference entry sent
    assert prose(1500, 2) in model and prose(3000, 1) in model                     # all body text sent
    assert model.rstrip().endswith("[REFERENCE LIST REMOVED: from here to the end of the paper, pages 2–3]")
    assert model.count(REMOVED) == 1

    full = p2t.paper_text(paper, include_references=True)
    assert "topic number 27." in full and REMOVED not in full and p2t.MODEL_TEXT_ENDS not in full

    md = (dirs.out / "C1.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    i = lines.index(p2t.MODEL_TEXT_ENDS)
    assert md.count(p2t.MODEL_TEXT_ENDS) == 1
    assert lines[i + 1] == "References"                                  # marker right before the heading ...
    assert [l for l in lines[:i] if l.strip()][-1] == prose(1500, 2).splitlines()[-1]   # ... and after the last body line
    assert "Reference list: starts on page 2 ('References'); cut" in md


def test_cut_on_heading_at_top_of_page(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "C2.pdf", kit.standard_paper())
    run()
    paper = p2t.load_paper("C2", dirs.out)
    assert paper["references_cut"]
    assert p2t.paper_text(paper).endswith("=== PAGE 3 ===\n[REFERENCE LIST REMOVED: from here to the end of the paper, page 3]")
    lines = (dirs.out / "C2.md").read_text(encoding="utf-8").splitlines()
    i = lines.index(p2t.MODEL_TEXT_ENDS)
    assert lines[i - 1] == "=== PAGE 3 ===" and lines[i + 1] == "References"


def _assert_kept(paper, reason_start, page=3):
    assert paper["references_start"]["page"] is not None
    assert paper["references_cut"] is False
    assert any(r.startswith(f"{reason_start} on page {page}") for r in paper["references_kept_because"]), \
        paper["references_kept_because"]
    model = p2t.paper_text(paper)
    assert REMOVED not in model
    assert model == p2t.paper_text(paper, include_references=True)     # whole text, reference list included


@pytest.mark.parametrize("label", ["3", "IV", "S1"])
@pytest.mark.parametrize("word", p2t.C.TABLE_CAPTION_WORDS)
def test_kept_when_table_caption_follows(kit, tmp_path, word, label):
    caption = f"{word.capitalize()} {label} Primer sequences used for strain typing"
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=caption))
    _assert_kept(paper, "table/figure caption")
    assert caption[:20] in "; ".join(paper["references_kept_because"])


@pytest.mark.parametrize("label", ["3", "IV", "S1"])
@pytest.mark.parametrize("word", p2t.C.FIGURE_CAPTION_WORDS)
def test_kept_when_figure_caption_follows(kit, tmp_path, word, label):
    caption = f"{word.upper()} {label} Growth curves of the strains"
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=caption))
    _assert_kept(paper, "table/figure caption")


@pytest.mark.parametrize("style", ["plain", "numbered", "colon"])
@pytest.mark.parametrize("word", p2t.C.BACK_MATTER_HEADINGS)
def test_kept_when_back_matter_heading_follows(kit, tmp_path, word, style):
    heading = {"plain": word.title(), "numbered": f"8. {word.upper()}", "colon": f"{word.capitalize()}: none"}[style]
    after = f"{heading}\nThe authors thank the staff of the imaging core."
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=after))
    _assert_kept(paper, "back-matter heading")


def test_kept_when_long_unmarked_stretch_follows(kit, tmp_path):
    gap = p2t.C.REFERENCE_MAX_GAP_CHARS
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=plain_prose(gap + 50, seed=7)))
    assert paper["references_cut"] is False and REMOVED not in p2t.paper_text(paper)
    reasons = paper["references_kept_because"]
    assert len(reasons) == 1 and re.match(r"\d+ characters without a reference marker from page 3 \(", reasons[0])
    assert int(reasons[0].split()[0]) > gap


def test_cut_when_unmarked_stretch_is_short(kit, tmp_path):
    gap = p2t.C.REFERENCE_MAX_GAP_CHARS
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=plain_prose(gap - 100, seed=7)))
    assert paper["references_cut"] is True


def test_kept_when_unmarked_stretch_crosses_a_page_break(kit, tmp_path):
    gap = p2t.C.REFERENCE_MAX_GAP_CHARS
    part = int(gap * 0.6)                    # below the limit on each page, above it together
    pages = kit.standard_paper(after_refs=plain_prose(part, seed=8))
    pages.append(plain_prose(part, seed=9) + "\n" + references(5, start=26))
    paper = convert(kit, tmp_path, pages)
    reasons = paper["references_kept_because"]
    assert paper["references_cut"] is False
    assert len(reasons) == 1 and "characters without a reference marker from page 3" in reasons[0]


def test_keep_reason_recorded_in_json_and_md(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "K1.pdf", kit.standard_paper(after_refs="Appendix A\nDetailed protocol."))
    run()
    data = json.loads((dirs.out / "K1.json").read_text(encoding="utf-8"))
    assert data["references_cut"] is False
    assert data["references_kept_because"] == ["back-matter heading on page 3 (1×, first: 'Appendix A')"]
    md = (dirs.out / "K1.md").read_text(encoding="utf-8")
    assert "Reference list: kept in the models' text, because: back-matter heading on page 3 (1×, first: 'Appendix A')." in md
    assert p2t.MODEL_TEXT_ENDS not in md and REMOVED not in md


def test_no_reference_heading_sends_whole_text(kit, dirs, run):
    heading = "Sources consulted"
    assert heading.lower() not in p2t.C.REFERENCE_HEADINGS
    kit.make_pdf(dirs.pdf / "N1.pdf", kit.standard_paper(heading=heading))
    row = run()["N1"]
    paper = p2t.load_paper("N1", dirs.out)
    assert row["references_page"] is None and row["references_cut"] is False
    assert paper["references_start"] == {"page": None, "offset": None, "heading": None}
    assert paper["references_kept_because"] == ["no reference heading found"]
    model = p2t.paper_text(paper)
    assert model == p2t.paper_text(paper, include_references=True) and "topic number 25." in model
    assert "because: no reference heading found." in (dirs.out / "N1.md").read_text(encoding="utf-8")


def test_cut_switched_off_keeps_everything(kit, tmp_path, monkeypatch):
    monkeypatch.setattr(p2t.C, "CUT_REFERENCES", False)
    paper = convert(kit, tmp_path, kit.standard_paper())
    assert paper["references_start"]["page"] == 3 and paper["references_cut"] is False
    assert paper["references_kept_because"][0] == "cut_references is switched off"
    assert REMOVED not in p2t.paper_text(paper)


def test_short_unlisted_section_after_references_is_not_cut(kit, tmp_path):
    after = "Methods\n" + prose(p2t.C.REFERENCE_MAX_GAP_CHARS // 2, seed=11)
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=after))
    assert paper["references_cut"] is False


def test_citation_dense_prose_after_references_is_not_cut(kit, tmp_path):
    chunks = [prose(250, seed=s) + f" (Novak et al., {2001 + s})." for s in range(8)]
    after = "Supporting discussion\n" + "\n".join(chunks)
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=after))
    assert paper["references_cut"] is False


# --- the internals of the rule -------------------------------------------------------------------------------
def test_reasons_unit_crossing_page_break_and_page_reported():
    gap = p2t.C.REFERENCE_MAX_GAP_CHARS
    pages = pages_of(prose(3000), "References\n" + references(5) + "\n" + "x" * (gap // 2),
                     "y" * (gap // 2 + 10) + "\n" + references(3))
    reasons = p2t.reasons_to_keep_references(pages, 2, 0)
    assert len(reasons) == 1 and "characters without a reference marker from page 2" in reasons[0]
    assert int(reasons[0].split()[0]) > gap


def test_reasons_unit_nothing_after_heading():
    assert p2t.reasons_to_keep_references(pages_of(prose(3000) + "\nReferences"), 1, 3000) == []


@pytest.mark.parametrize("offset,expected", [(0, 1), (2, 1), (3, 1), (4, 2), (6, 2), (7, 2), (8, 3), (100, 3)])
def test_page_of(offset, expected):
    parts = [(1, "abc"), (2, "def"), (3, "gh")]     # joined: "abc\ndef\ngh"
    assert p2t._page_of(parts, offset) == expected


def test_page_of_empty():
    assert p2t._page_of([], 0) is None


def test_paper_text_unit():
    paper = {"pages": [{"page": 1, "text": "Intro text\n"}, {"page": 2, "text": "More text\nReferences\nA 2001\n"},
                       {"page": 3, "text": "B 2002\n"}],
             "references_start": {"page": 2, "offset": 10, "heading": "References"}, "references_cut": True}
    assert p2t.paper_text(paper) == ("=== PAGE 1 ===\nIntro text\n\n=== PAGE 2 ===\nMore text\n\n"
                                     "[REFERENCE LIST REMOVED: from here to the end of the paper, pages 2–3]")
    assert p2t.paper_text(paper, include_references=True) == (
        "=== PAGE 1 ===\nIntro text\n\n=== PAGE 2 ===\nMore text\nReferences\nA 2001\n\n=== PAGE 3 ===\nB 2002")
    assert p2t.paper_text(paper, include_references=True, mark_cut=True) == (
        f"=== PAGE 1 ===\nIntro text\n\n=== PAGE 2 ===\nMore text\n\n{p2t.MODEL_TEXT_ENDS}\nReferences\nA 2001"
        "\n\n=== PAGE 3 ===\nB 2002")
    paper["references_cut"] = False
    assert p2t.paper_text(paper) == p2t.paper_text(paper, include_references=True, mark_cut=True)


# =========================================================================================================
# Image-only and image-heavy pages (as recorded by the converter)
# =========================================================================================================
def test_page_counts_and_pages_sent_as_images(kit, tmp_path):
    low = p2t.C.LOW_TEXT_CHARS
    pages = [prose(2000),                     # 1 normal page
             "",                              # 2 image only, no text
             "a" * (low - 1),                 # 3 image + little text -> image-heavy
             "a" * low,                       # 4 image + enough text -> not listed
             "a" * (low - 1),                 # 5 little text, no image -> not listed
             "Table 2 Strains used\n" + prose(500),   # 6 table caption
             "Figure 4 Images\n" + prose(500)]        # 7 figure caption
    paper = convert(kit, tmp_path, pages, images=(2, 3, 4), width=1800)
    got = {p["page"]: (p["n_chars"], p["n_images"]) for p in paper["pages"]}
    assert got[2] == (0, 1) and got[3] == (low - 1, 1) and got[4] == (low, 1) and got[5] == (low - 1, 0)
    assert paper["pages"][5]["table_captions"] == 1 and paper["pages"][6]["figure_captions"] == 1
    assert p2t.image_page_reasons(paper) == {2: ["almost no text"], 3: ["little text, has images"],
                                             6: ["table caption", "table text missing"], 7: ["figure caption"]}
    assert p2t.pages_to_send_as_images(paper) == [2, 3, 6, 7]


@pytest.mark.parametrize("line,kind", [("Table 1 Strains", "table"), ("TABLE IV Results", "table"), ("Table S1 Data", "table"),
                                       ("Tab. 2 Values", "table"), ("Figure 3 Images", "figure"), ("FIG. 10 Plot", "figure"),
                                       ("Fig 2a Spectra", "figure"), ("Figure S12 More", "figure")])
def test_caption_lines_counted(line, kind):
    pattern = p2t.TABLE_CAPTION if kind == "table" else p2t.FIGURE_CAPTION
    assert len(pattern.findall(f"Body text\n{line}\nmore text")) == 1


@pytest.mark.parametrize("line", ["Table A1 Strain list", "Figure B.2 Extra images"])
def test_appendix_caption_labels_counted(line):
    assert p2t.ANY_CAPTION.search(f"Body\n{line}\n")


# =========================================================================================================
# Error handling
# =========================================================================================================
def test_bad_files_are_errors_and_do_not_stop_the_run(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "A_GOOD.pdf", kit.standard_paper(seed=1))
    (dirs.pdf / "B_EMPTY.pdf").write_bytes(b"")
    (dirs.pdf / "C_JUNK.pdf").write_bytes(random.Random(1).randbytes(5000))
    (dirs.pdf / "D_TEXT.pdf").write_text("this is a plain text file, not a PDF at all\n" * 5)
    kit.make_pdf(dirs.pdf / "E_LOCKED.pdf", kit.standard_paper(seed=2), encryption=pymupdf.PDF_ENCRYPT_AES_256,
                 user_pw="secret", owner_pw="owner")
    kit.make_pdf(dirs.pdf / "F_GOOD.pdf", kit.standard_paper(seed=3))
    rows = run()
    assert list(rows) == ["A_GOOD", "B_EMPTY", "C_JUNK", "D_TEXT", "E_LOCKED", "F_GOOD"]
    for rid in ("A_GOOD", "F_GOOD"):
        assert rows[rid]["status"] == "converted"
        assert (dirs.out / f"{rid}.json").exists() and (dirs.out / f"{rid}.md").exists()
    for rid in ("B_EMPTY", "C_JUNK", "D_TEXT", "E_LOCKED"):
        assert rows[rid]["status"] == "error" and rows[rid]["reason"]
        assert not (dirs.out / f"{rid}.json").exists() and not (dirs.out / f"{rid}.md").exists()
        err = p2t.load_error(rid, dirs.out)
        assert err["record_id"] == rid and err["error"] == rows[rid]["reason"]
    assert "password" in rows["E_LOCKED"]["reason"]


def test_owner_password_only_pdf_converts(kit, dirs, run):
    """A PDF with only an owner (permissions) password opens without a password: it must convert."""
    kit.make_pdf(dirs.pdf / "OWN.pdf", kit.standard_paper(), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner")
    assert run()["OWN"]["status"] == "converted"


def test_stale_outputs_removed_on_failure_and_error_removed_on_success(kit, dirs, run):
    pdf = dirs.pdf / "S1.pdf"
    kit.make_pdf(pdf, kit.standard_paper(seed=1))
    run()
    assert (dirs.out / "S1.json").exists() and (dirs.out / "S1.md").exists()
    pdf.write_bytes(b"%PDF-1.7\n garbage that is not a PDF")
    row = run()["S1"]
    assert row["status"] == "error"
    assert not (dirs.out / "S1.json").exists() and not (dirs.out / "S1.md").exists()
    assert (dirs.out / "S1.error.json").exists()
    kit.make_pdf(pdf, kit.standard_paper(seed=2))
    assert run()["S1"]["status"] == "converted"
    assert not (dirs.out / "S1.error.json").exists()
    assert (dirs.out / "S1.json").exists() and (dirs.out / "S1.md").exists()


def test_missing_pdf_is_an_error_and_removes_stale_outputs(dirs, run):
    dirs.out.mkdir()
    (dirs.out / "GONE.json").write_text("{}")
    (dirs.out / "GONE.md").write_text("old text")
    row = run(["GONE"])["GONE"]
    assert row["status"] == "error" and "not found" in row["reason"]
    assert not (dirs.out / "GONE.json").exists() and not (dirs.out / "GONE.md").exists()
    assert p2t.load_error("GONE", dirs.out)["error"] == row["reason"]


def test_html_saved_as_pdf_is_an_error(dirs, run):
    html = ("<html><head><title>Rapid detection of bacteria</title></head><body><h1>Rapid detection of bacteria "
            "by Raman imaging</h1><p>Abstract: we describe a method to detect bacteria quickly using imaging.</p>"
            "<p>https://doi.org/10.1234/abcd.5678</p><p>Sign in to read the full text.</p></body></html>")
    (dirs.pdf / "H1.pdf").write_text(html, encoding="utf-8")
    row = run()["H1"]
    assert row["status"] == "error" and "not a PDF" in row["reason"]


def test_image_saved_as_pdf_is_an_error(dirs, run):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), False)
    pix.clear_with(200)
    (dirs.pdf / "I1.pdf").write_bytes(pix.tobytes("png"))
    assert run()["I1"]["status"] == "error"


def truncated_pdf(kit, folder, name, fraction=0.85):
    """A 6-page PDF cut short (as by an interrupted download): MuPDF repairs it silently and the last page
    keeps only part of its text."""
    good = kit.make_pdf(folder / f"{name}_full.pdf", [prose(3000, s) for s in range(6)], fontfile=None)
    data = good.read_bytes()
    good.unlink()
    path = folder / f"{name}.pdf"
    path.write_bytes(data[: int(len(data) * fraction)])
    return path


def test_truncated_pdf_is_reported(kit, dirs, run):
    truncated_pdf(kit, dirs.pdf, "T1")
    row = run()["T1"]
    if row["status"] == "error":
        return
    paper = p2t.load_paper("T1", dirs.out)
    assert paper["pdf_repaired"] is True and paper["pdf_warnings"]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can read any file")
def test_unreadable_file_does_not_stop_the_run(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "U1.pdf", kit.standard_paper())
    kit.make_pdf(dirs.pdf / "U2.pdf", kit.standard_paper())
    os.chmod(dirs.pdf / "U1.pdf", 0)
    try:
        rows = run()
    finally:
        os.chmod(dirs.pdf / "U1.pdf", 0o644)
    assert rows["U1"]["status"] == "error" and rows["U2"]["status"] == "converted"


def test_damaged_previous_output_is_reconverted(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "J1.pdf", kit.standard_paper())
    kit.make_pdf(dirs.pdf / "J2.pdf", kit.standard_paper())
    run()
    text = (dirs.out / "J1.json").read_text(encoding="utf-8")
    (dirs.out / "J1.json").write_text(text[: len(text) // 3], encoding="utf-8")
    rows = run()
    assert rows["J1"]["status"] == "converted" and rows["J2"]["status"] == "already converted"


# =========================================================================================================
# Re-conversion logic
# =========================================================================================================
@pytest.fixture
def converted_once(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "V1.pdf", kit.standard_paper(seed=1))
    row = run()["V1"]
    assert row["status"] == "converted" and row["reason"] == "new"
    return dirs.pdf / "V1.pdf"


def test_already_converted_when_nothing_changed(converted_once, dirs, run):
    before = (dirs.out / "V1.json").stat().st_mtime_ns
    row = run()["V1"]
    assert row["status"] == "already converted"
    assert row["n_pages"] == 3 and row["references_cut"] is True       # summary still filled in
    assert (dirs.out / "V1.json").stat().st_mtime_ns == before


def test_redone_when_pdf_bytes_change(converted_once, kit, dirs, run):
    kit.make_pdf(converted_once, kit.standard_paper(seed=2))
    row = run()["V1"]
    assert row["status"] == "converted" and row["reason"] == "PDF changed"
    assert run()["V1"]["status"] == "already converted"


def test_redone_when_converter_version_changes(converted_once, dirs, run, monkeypatch):
    monkeypatch.setattr(p2t.C, "CONVERTER_VERSION", "999-test")
    row = run()["V1"]
    assert row["status"] == "converted" and "converter updated" in row["reason"]
    assert p2t.load_paper("V1", dirs.out)["converter_version"] == "999-test"
    assert run()["V1"]["status"] == "already converted"


def test_redone_when_conversion_settings_change(converted_once, dirs, run, monkeypatch):
    monkeypatch.setattr(p2t, "SETTINGS", {**p2t.SETTINGS, "reference_max_gap_chars": 1})
    row = run()["V1"]
    assert row["status"] == "converted" and row["reason"] == "conversion settings changed"
    assert run()["V1"]["status"] == "already converted"


def test_overwrite_forces_reconversion(converted_once, run):
    row = run(overwrite=True)["V1"]
    assert row["status"] == "converted" and "overwrite" in row["reason"]


def test_missing_md_is_rewritten(converted_once, dirs, run):
    (dirs.out / "V1.md").unlink()
    run()
    assert (dirs.out / "V1.md").exists()


def test_empty_record_list_converts_nothing(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "Z1.pdf", kit.standard_paper())
    assert run([]) == {}


# =========================================================================================================
# The PDF folder
# =========================================================================================================
def test_pdf_comes_from_the_pdf_folder(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "B2.pdf", ["Original\n" + prose(500)])
    assert p2t.source_pdf("B2", dirs.pdf) == dirs.pdf / "B2.pdf"
    assert run()["B2"]["status"] == "converted"
    assert p2t.load_paper("B2", dirs.out)["source_file"].endswith("B2.pdf")


def test_upper_case_extension_is_listed(kit, dirs):
    kit.make_pdf(dirs.pdf / "UPPER.PDF", ["x" * 100])
    assert p2t.list_pdf_ids(dirs.pdf) == ["UPPER"]


# =========================================================================================================
# Robustness
# =========================================================================================================
def test_page_without_any_text(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "E1.pdf", [prose(3000, 1), "", prose(2000, 2) + "\nReferences\n" + references(10)])
    assert run()["E1"]["status"] == "converted"
    paper = p2t.load_paper("E1", dirs.out)
    assert paper["pages"][1]["text"] == "" and paper["pages"][1]["n_chars"] == 0
    assert markers(p2t.paper_text(paper)) == [1, 2, 3]
    assert paper["references_cut"]


def test_one_page_pdf(kit, tmp_path):
    paper = convert(kit, tmp_path, ["A short note\n" + prose(2500) + "\nReferences\n" + references(6)])
    assert paper["n_pages"] == 1 and paper["references_start"]["page"] == 1 and paper["references_cut"]
    model = p2t.paper_text(paper)
    assert model.endswith("[REFERENCE LIST REMOVED: from here to the end of the paper, page 1]")
    assert prose(2500) in model


def test_very_long_page(kit, tmp_path):
    body = prose(150_000, seed=3)
    t0 = time.perf_counter()
    paper = convert(kit, tmp_path, [body], fontsize=3)
    assert time.perf_counter() - t0 < 30
    assert kit.nonspace(paper["pages"][0]["text"]) == 150_000
    assert markers(p2t.paper_text(paper)) == [1]


@pytest.mark.parametrize("name", ["Smith 2019 – bacteria (v2)", "Müller_研究_αβ", "naïve.paper.v1", "R 00 01"])
def test_file_names_with_spaces_and_unicode(kit, dirs, run, name):
    kit.make_pdf(dirs.pdf / f"{name}.pdf", kit.standard_paper())
    rows = run()
    assert rows[name]["status"] == "converted"
    assert (dirs.out / f"{name}.json").exists() and (dirs.out / f"{name}.md").exists()
    assert p2t.load_paper(name, dirs.out)["record_id"] == name
    assert run()[name]["status"] == "already converted"


def test_heading_on_last_line_of_a_page(kit, dirs, run):
    pages = [prose(3000, 1), prose(2500, 2) + "\nReferences", references(25)]
    kit.make_pdf(dirs.pdf / "L1.pdf", pages)
    run()
    paper = p2t.load_paper("L1", dirs.out)
    assert paper["references_start"]["page"] == 2 and paper["references_cut"]
    model = p2t.paper_text(paper)
    assert prose(2500, 2) in model and "topic number 1." not in model and markers(model) == [1, 2]
    lines = (dirs.out / "L1.md").read_text(encoding="utf-8").splitlines()
    i = lines.index(p2t.MODEL_TEXT_ENDS)
    assert lines[i + 1] == "References"
    assert [l for l in lines[i + 2:] if l.strip()][0] == "=== PAGE 3 ==="


def test_heading_is_the_very_last_line_of_the_pdf(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "L2.pdf", [prose(3000, 1), prose(2500, 2) + "\nReferences"])
    row = run()["L2"]
    assert row["status"] == "converted"
    paper = p2t.load_paper("L2", dirs.out)
    # v1.5: nothing reference-like follows, so the heading is rejected and the whole text is sent
    assert paper["references_start"]["page"] is None and paper["references_cut"] is False
    assert paper["reference_headings_rejected"] == ["'References' on page 2: nothing reference-like follows"]
    assert paper["references_kept_because"] == [f"no usable reference heading ({paper['reference_headings_rejected'][0]})"]
    assert prose(2500, 2) in p2t.paper_text(paper)


# =========================================================================================================
# Settings robustness and regex speed
# =========================================================================================================
def test_empty_back_matter_list(reload_with_settings, kit, tmp_path):
    m = reload_with_settings({"conversion": {"back_matter_headings": []}})
    assert m.convert_pdf(kit.make_pdf(tmp_path / "E.pdf", kit.standard_paper()))["references_cut"] is True


def test_empty_figure_caption_list(reload_with_settings, kit, tmp_path):
    m = reload_with_settings({"conversion": {"figure_caption_words": []}})
    paper = m.convert_pdf(kit.make_pdf(tmp_path / "E.pdf", kit.standard_paper()))
    assert sum(p["figure_captions"] for p in paper["pages"]) == 0


def test_empty_reference_heading_list(reload_with_settings, kit, tmp_path):
    m = reload_with_settings({"conversion": {"reference_headings": []}})
    pages = kit.standard_paper(heading="Sources")
    pages[2] = "14\n" + pages[2]                       # a page number printed at the top of the page
    paper = m.convert_pdf(kit.make_pdf(tmp_path / "E.pdf", pages))
    assert paper["references_start"]["page"] is None


SCRIPTS = str(PIPELINE_DIR / "helpers" / "screening")
HELPERS = str(PIPELINE_DIR / "helpers")
SLOW_CASES = {
    "heading_search_leading_spaces": "m.find_reference_start([{'page': 1, 'text': 'x\\n' + ' ' * 20000 + 'y\\n'}])",
    "heading_search_trailing_spaces": "m.find_reference_start([{'page': 1, 'text': 'x\\nReferences' + ' ' * 100000 + 'y\\n'}])",
    "back_matter_search": "m.reasons_to_keep_references([{'page': 1, 'text': 'References\\n' + ' ' * 20000 + 'y\\n'}], 1, 0)",
}


@pytest.mark.parametrize("case", list(SLOW_CASES))
def test_long_run_of_spaces_is_fast(case):
    code = f"import sys; sys.path[:0] = [{HELPERS!r}, {SCRIPTS!r}]; import pdf_to_text as m; {SLOW_CASES[case]}"
    try:
        subprocess.run([sys.executable, "-c", code], timeout=5, check=True, capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{case}: more than 5 s")


def test_one_megabyte_of_normal_text_is_fast():
    entry = "Smith J, Jones K, et al. Rapid detection of bacteria by imaging. Anal Chem. 2019;91:1234-40.\n"
    pages = [{"page": i, "text": prose(250_000, seed=i) if i < 3 else entry * 2500} for i in range(1, 5)]
    pages[2]["text"] = "References\n" + pages[2]["text"]
    t0 = time.perf_counter()
    for p in pages:
        p2t.clean_text(p["text"])
    ref = p2t.find_reference_start(pages)
    p2t.reasons_to_keep_references(pages, ref[0], ref[1])
    assert time.perf_counter() - t0 < 10


# =========================================================================================================
# Round 2 (converter v1.4)
# =========================================================================================================
import copy  # noqa: E402

import pdf_quality_check as qa  # noqa: E402
import settings_loader  # noqa: E402


def sp(t, sup=False, size=10.0, font="Body", baseline=None, horizontal=True):
    """One span as _page_lines() gives it (a dict); flags bit 0 = superscript. v1.6: a superscript must be
    raised, so a flagged span sits 4 points above the line (baseline 96) unless a baseline is given."""
    if baseline is None:
        baseline = 96.0 if sup else 100.0
    return {"text": t, "flags": 1 if sup else 0, "font": font, "size": size, "baseline": baseline,
            "horizontal": horizontal}


UNMARK = re.compile(r"\^\{([^{}]*)\}")


# --- superscripts ----------------------------------------------------------------------------------------
def test_superscript_basic():
    marked, n = p2t.mark_superscripts("Cells 106 per mL\n", [[sp("Cells 10"), sp("6", True, 6), sp(" per mL")]])
    assert (marked, n) == ("Cells 10^{6} per mL\n", 1)


@pytest.mark.parametrize("seed", range(300))
def test_superscript_marking_is_purely_additive(seed):
    """Random spans, flags and sizes, and (for every third case) a plain text that does not match the spans
    exactly: removing the markers must always give back the input, character for character."""
    rnd = random.Random(seed)
    alphabet = "ab1,2{}^ \t-ﬁ�"
    lines, text_lines = [], []
    for _ in range(rnd.randint(1, 6)):
        spans = [sp("".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 9))), rnd.random() < 0.4,
                    rnd.choice([4.0, 6.0, 8.5, 10.0, 12.0]), baseline=rnd.choice([94.0, 97.0, 100.0, 103.0]))
                 for _ in range(rnd.randint(1, 7))]
        lines.append(spans)
        text_lines.append("".join(s["text"] for s in spans))
    text = "\n".join(text_lines) + "\n"
    if seed % 3 == 0:
        chars = list(text)
        for _ in range(rnd.randint(1, 5)):
            chars.insert(rnd.randrange(len(chars) + 1), rnd.choice("xy \n"))
        text = "".join(chars)
    marked, n = p2t.mark_superscripts(text, lines, open_mark="\x02", close_mark="\x03")
    assert marked.replace("\x02", "").replace("\x03", "") == text
    assert marked.count("\x02") == marked.count("\x03") == n
    assert "\x02\x03" not in marked and not re.search("\x02\\s", marked) and not re.search("\\s\x03", marked)
    default, n_default = p2t.mark_superscripts(text, lines)
    assert n_default == n and len(default) == len(text) + 3 * n


def test_literal_braces_next_to_a_superscript():
    text = "x {x}2 and {y}^z\n"
    marked, n = p2t.mark_superscripts(text, [[sp("x {x}"), sp("2", True, 6), sp(" and {y}^z")]])
    assert (marked, n) == ("x {x}^{2} and {y}^z\n", 1)
    assert UNMARK.sub(r"\1", marked) == text


def test_touching_superscripts_merge():
    text = "refs1,2 and x3\n"
    lines = [[sp("refs"), sp("1,", True, 6), sp("2", True, 6), sp(" and x"), sp("3", True, 6)]]
    assert p2t.mark_superscripts(text, lines) == ("refs^{1,2} and x^{3}\n", 2)


def test_superscripts_apart_do_not_merge():
    text = "a1 2\nb3\n4c\n"
    lines = [[sp("a"), sp("1", True, 6), sp(" "), sp("2", True, 6)], [sp("b"), sp("3", True, 6)],
             [sp("4", True, 6), sp("c")]]
    assert p2t.mark_superscripts(text, lines) == ("a^{1} ^{2}\nb^{3}\n^{4}c\n", 4)


def test_superscript_size_rule():
    r = p2t.C.SUPERSCRIPT_MAX_SIZE
    assert p2t.mark_superscripts("base1\n", [[sp("base", size=10.0), sp("1", True, 10.0 * r)]])[1] == 1
    assert p2t.mark_superscripts("base1\n", [[sp("base", size=10.0), sp("1", True, 10.0 * r + 0.01)]])[1] == 0
    # the reference size is the LARGEST other text on the line, and raised text never counts as reference
    line = [sp("Big", size=14.0), sp("small", size=8.0), sp("1", True, 10.0)]
    assert p2t.mark_superscripts("Bigsmall1\n", [line])[1] == 1
    line = [sp("x", size=10.0), sp("HUGE", True, 20.0), sp("1", True, 10.0 * r)]
    assert p2t.mark_superscripts("xHUGE1\n", [line]) == ("xHUGE^{1}\n", 1)


def test_no_marks_when_no_other_text_on_the_line():
    text = "1,2\n   3\n"
    lines = [[sp("1,", True, 6), sp("2", True, 6)], [sp("   ", False, 10), sp("3", True, 6)]]
    assert p2t.mark_superscripts(text, lines) == (text, 0)


def test_superscript_spaces_stay_outside_the_marker():
    assert p2t.mark_superscripts("x 6 y\n", [[sp("x"), sp(" 6 ", True, 6), sp("y")]]) == ("x ^{6} y\n", 1)


def test_span_not_found_is_left_unmarked_and_text_kept():
    text = "ab6c\n"
    marked, n = p2t.mark_superscripts(text, [[sp("ab"), sp("ZZZZZZ"), sp("6", True, 6), sp("c")]])
    assert UNMARK.sub(r"\1", marked) == text and n == 1
    far = "ab      6c\n"                                     # the span is found, but too far from where it should be
    assert p2t.mark_superscripts(far, [[sp("ab"), sp("6", True, 6), sp("c")]]) == (far, 0)


def test_superscripts_in_a_real_pdf(tmp_path):
    path = tmp_path / "sup.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_htmlbox(pymupdf.Rect(36, 36, 576, 400),
                                  "<p>EfficientDet-D2<sup>55</sup> and 10<sup>6</sup> cells {x}<sup>2</sup> "
                                  "and refs<sup>1,</sup><sup>2</sup></p>")
    doc.save(path)
    page = p2t.convert_pdf(path)["pages"][0]
    for piece in ("EfficientDet-D2^{55}", "10^{6}", "{x}^{2}", "refs^{1,2}"):
        assert piece in page["text"]
    assert page["superscripts_marked"] == 4
    raw = pymupdf.open(path)[0].get_text("text")
    assert UNMARK.sub(r"\1", page["text"]) == p2t.clean_text(raw)[0]


def test_superscript_marking_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(p2t.C, "MARK_SUPERSCRIPTS", False)
    doc = pymupdf.open()
    doc.new_page().insert_htmlbox(pymupdf.Rect(36, 36, 576, 400), "<p>10<sup>6</sup> cells</p>")
    doc.save(tmp_path / "s.pdf")
    page = p2t.convert_pdf(tmp_path / "s.pdf")["pages"][0]
    assert "^{" not in page["text"] and "106 cells" in page["text"] and page["superscripts_marked"] == 0


@pytest.mark.parametrize("line", ["■^{REFERENCES}", "^{References}", "7. ^{REFERENCES}", "■ ^{References}:"])
def test_reference_heading_with_superscript_markers(line):
    assert p2t.find_reference_start(with_heading(line))[:2] == (2, 0)


@pytest.mark.skipif(UNICODE_FONT is None, reason="no Unicode TrueType font on this machine")
def test_raised_small_caps_heading_in_a_real_pdf(tmp_path):
    """'■' at full size followed by 'REFERENCES' raised and smaller (as some PDFs print small capitals)."""
    doc = pymupdf.open()
    kw = {"fontfile": UNICODE_FONT, "fontname": "f"}
    for seed in (1, 2):
        doc.new_page().insert_text((36, 43), prose(3000, seed), fontsize=7, lineheight=1.25, **kw)
    page = doc.new_page()
    page.insert_text((36, 50), "■", fontsize=12, **kw)
    page.insert_text((36 + pymupdf.Font(fontfile=UNICODE_FONT).text_length("■", fontsize=12), 47), "REFERENCES",
                     fontsize=8, **kw)
    page.insert_text((36, 70), references(25), fontsize=7, lineheight=1.25, **kw)
    doc.save(tmp_path / "h.pdf")
    paper = p2t.convert_pdf(tmp_path / "h.pdf")
    assert paper["references_start"]["heading"] == "■REFERENCES" and paper["references_cut"] is True
    assert "^{" not in paper["pages"][2]["text"]


# --- soft hyphen -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("src,expected,n", [
    ("classi\u00ad\nfication of cells", "classification of cells", 1),
    ("classi\u00ad  \n   fication", "classification", 1),
    ("a\u00ad\nb\u00ad\nc\n", "abc\n", 2),
    ("co\u00adoperate", "cooperate", 1),
    ("end of page\u00ad", "end of page", 1),
    ("line one\n\u00ad\nline two", "line one\nline two", 1),
])
def test_soft_hyphen(src, expected, n):
    text, counts = p2t.clean_text(src)
    assert text == expected and counts["invisible_removed"] == n


def test_soft_hyphen_join_switched_off(monkeypatch):
    monkeypatch.setattr(p2t.C, "REMOVE_INVISIBLE_FORMATTING", False)
    assert p2t.clean_text("classi\u00ad\nfication")[0] == "classi\u00ad\nfication"


@pytest.mark.skipif(UNICODE_FONT is None, reason="no Unicode TrueType font on this machine")
def test_soft_hyphen_join_in_a_real_pdf(kit, tmp_path):
    assert convert(kit, tmp_path, ["classi\u00ad\nfication of cells"])["pages"][0]["text"] == "classification of cells\n"


def test_soft_hyphen_does_not_swallow_a_caption_line():
    text, _ = p2t.clean_text("bacterial classi\u00ad\nTable 2 Results of typing\n")
    assert p2t.TABLE_CAPTION.search(text)


# --- the running-text ("prose") rule ---------------------------------------------------------------------
def after_heading(text, body=3000):
    """reasons_to_keep_references for a 2-page paper whose text after the reference heading is `text`."""
    return p2t.reasons_to_keep_references(pages_of(prose(body) + "\n", "References\n" + text), 2, 0)


PROSE_REASON = re.compile(r"running text \((\d+) of (\d+) words are words like 'we', 'is', 'which'\) from page (\d+) \(")


def test_prose_rule_finds_a_short_paragraph():
    para = "We show that this method is fast and that it can be used in clinics, which is why we think it will help."
    reasons = after_heading(references(20) + "\n" + para + "\n" + references(5, start=21))
    m = next(filter(None, (PROSE_REASON.match(r) for r in reasons)), None)
    assert m and int(m.group(1)) > p2t.C.REFERENCE_MAX_PROSE_WORDS and m.group(3) == "2"


@pytest.mark.parametrize("extra", [0, 1])
def test_prose_rule_threshold(extra):
    k = p2t.C.REFERENCE_MAX_PROSE_WORDS + extra
    size = p2t.C.PROSE_WINDOW_WORDS
    word = sorted(p2t.PROSE_WORDS)[0]
    assert "alpha" not in p2t.PROSE_WORDS
    tokens = ["alpha"] * (size - k) + [word] * k
    text = "\n".join(" ".join(tokens[i:i + 10]) + f" {2001 + i % 20}." for i in range(0, size, 10))   # years: no long gap
    reasons = after_heading(text)
    assert any(PROSE_REASON.match(r) for r in reasons) == bool(extra), reasons


def test_reference_list_alone_gives_no_reason():
    assert after_heading(references(80)) == []


REALISTIC_REFERENCES = """1. Smith J, Jones K, Lee M, et al. Rapid identification of bacteria using Raman spectroscopy and deep learning. Nat Commun. 2019;10:4927.
2. Ho CS, Jean N, Hogan CA, et al. Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning. Nat Commun 10, 4927 (2019).
3. Zhang Y, et al. Is hyperspectral imaging ready for the clinic? A review of methods that can be used. Analyst 2020;145:1234-50.
4. Brown A, Green B. Why bacteria are hard to see: optical properties of single cells. J Biophotonics. 2018;11(3):e201700123.
5. Lee H, Park S. Label-free detection of Escherichia coli with surface-enhanced Raman scattering. Biosens Bioelectron. 2021;172:112754. doi:10.1016/j.bios.2020.112754
6. Kumar R, Singh P, Chauhan V. Deep convolutional networks for colony classification. Comput Biol Med. 2022;140:105063.
7. Garcia M, Lopez J. Phase-contrast microscopy of bacterial growth: what we have learned. Front Microbiol. 2017;8:1182.
8. Wang X, et al. A dataset of 10,000 microscope images for bacterial species recognition. Sci Data 2023;10:56. https://doi.org/10.1038/s41597-023-01954-1
9. Chen L, Zhao Q. Machine learning in clinical microbiology: current status and future directions. Clin Microbiol Rev. 2021;34(2):e00179-19.
10. Rossi F, Bianchi G. Optical sensors for pathogens in food: a review. Food Chem. 2020;315:126282."""


PLAIN_REFERENCES = "\n".join(line for i, line in enumerate(REALISTIC_REFERENCES.split("\n")) if i not in (2, 3, 6))


def test_realistic_reference_list_is_cut():
    assert after_heading((PLAIN_REFERENCES + "\n") * 4) == []


@pytest.mark.xfail(reason="BUG: (cost only, no text lost) a reference list in which about 3 titles in 10 read like "
                          "sentences ('Is ... ready for the clinic?', '... what we have learned') is taken for running "
                          "text (7 of 100 words) and kept whole; the threshold was measured on this corpus only")
def test_reference_list_with_sentence_like_titles_is_cut():
    assert after_heading((REALISTIC_REFERENCES + "\n") * 3) == []


def test_prose_rule_window_crosses_a_page_break():
    half = "the cells were grown and imaged while it was warm"           # 10 words, several prose words
    assert sum(w in p2t.PROSE_WORDS for w in half.split()) <= p2t.C.REFERENCE_MAX_PROSE_WORDS
    pages = pages_of(prose(3000), "References\n" + references(30) + "\n" + half,
                     half.replace("cells", "strains") + "\n" + references(30, start=31))
    assert any(PROSE_REASON.match(r) for r in p2t.reasons_to_keep_references(pages, 2, 0))


def test_prose_rule_examines_the_last_words():
    size, step = p2t.C.PROSE_WINDOW_WORDS, max(1, p2t.C.PROSE_WINDOW_WORDS // 4)
    tail = ("we were not sure that this is what it can be and there is also such a thing which may "
            "have been seen").split()[: step - 1]                                       # 24 words, mostly prose words
    assert sum(w in p2t.PROSE_WORDS for w in tail) > p2t.C.REFERENCE_MAX_PROSE_WORDS
    lines, n = [], 0
    while True:   # reference-like lines (2 words + a year each) until the tail would fall after the last window
        lines.append(f"Smith J {2001 + len(lines) % 20}.")
        n += 2
        if n + len(tail) >= size and (n + len(tail) - size) % step == step - 1:
            break
    text = "\n".join(lines) + "\n" + " ".join(tail)
    assert any(PROSE_REASON.match(r) for r in after_heading(text))


# --- heading_like() and the strict back-matter list --------------------------------------------------------
@pytest.mark.parametrize("line", ["Methods", "Methods.", "7. Methods", "VII. Methods", "■ Methods", "Online Methods",
                                  "Supplementary data", "SUPPLEMENTARY MATERIAL", "Notes", "Declarations",
                                  "Ethics statement", "  Annex  "])
def test_heading_like_true(line):
    assert p2t.heading_like(line)


@pytest.mark.parametrize("line", ["Methods. 2018;153:66–73.", "Methods Enzymol 2019", "methods", "Methods,",
                                  "Methods;", "Methods 12", "Methods doi", "Notes https://example.org",
                                  "M" + "e" * p2t.C.HEADING_MAX_CHARS, "", "   ", "12."])
def test_heading_like_false(line):
    assert not p2t.heading_like(line)


@pytest.mark.parametrize("word", p2t.C.BACK_MATTER_HEADINGS_STRICT)
def test_strict_back_matter_word_on_a_heading_line_keeps(kit, tmp_path, word):
    after = f"{word.capitalize()}\n" + plain_prose(150, seed=3)
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=after))
    assert paper["references_cut"] is False
    assert any(r.startswith("back-matter heading on page 3") for r in paper["references_kept_because"])


@pytest.mark.parametrize("word", p2t.C.BACK_MATTER_HEADINGS_STRICT)
def test_strict_back_matter_word_inside_a_reference_does_not_keep(kit, tmp_path, word):
    after = f"{word.capitalize()} Mol Biol. 2018;153:66-73.\n" + references(3, start=40)
    paper = convert(kit, tmp_path, kit.standard_paper(after_refs=after))
    assert paper["references_cut"] is True, paper["references_kept_because"]


# --- running headers/footers -----------------------------------------------------------------------------
def _paper_with_running_line(kit, tmp_path, line, after_refs, n_body=4, name="RH"):
    pages = [f"{line}\n" + prose(1800, seed=i) for i in range(n_body)]
    pages.append(f"{line}\nReferences\n" + references(20))
    pages.append(f"{line}\n" + references(20, start=21) + ("\n" + after_refs if after_refs else ""))
    return convert(kit, tmp_path, pages, name=name)


def test_running_header_with_prose_words_is_ignored(kit, tmp_path):
    header = "This is an article that has been accepted and it is not the final version of record"
    assert sum(w in p2t.PROSE_WORDS for w in header.lower().split()) > p2t.C.REFERENCE_MAX_PROSE_WORDS
    paper = _paper_with_running_line(kit, tmp_path, header, "")
    assert paper["references_cut"] is True, paper["references_kept_because"]


@pytest.mark.parametrize("kind", ["Table", "Figure"])
def test_running_header_filter_never_hides_captions(kit, tmp_path, kind):
    """Regression: 'Table 3' and 'Table 4' share the key 'table #'; label lines on most pages look repeated."""
    pages = [f"{kind} {i + 1}\nResults of strain typing\n" + prose(1800, seed=i) for i in range(4)]
    pages.append(f"{kind} 5\nMore results\nReferences\n" + references(20))
    pages.append(references(20, start=21) + f"\n{kind} 6\nAdditional strain data")
    paper = convert(kit, tmp_path, pages)
    assert paper["references_start"]["page"] == 5
    assert any(r.startswith("table/figure caption on page 6") for r in paper["references_kept_because"])


def test_running_header_filter_never_hides_back_matter_headings(kit, tmp_path):
    paper = _paper_with_running_line(kit, tmp_path, "Acknowledgements", "Acknowledgements\nWe thank the core.")
    assert paper["references_cut"] is False


def test_running_header_filter_never_hides_strict_headings(kit, tmp_path):
    paper = _paper_with_running_line(kit, tmp_path, "Supplementary Information",
                                     "Supplementary Information\n" + plain_prose(150, seed=4))
    assert paper["references_cut"] is False


def test_repeated_lines_needs_three_pages():
    assert p2t.repeated_lines(pages_of("Header\nx", "Header\ny")) == set()
    assert p2t.repeated_lines(pages_of("Page 1\nx", "Page 2\ny", "Page 3\nz")) == {"page #"}


# --- re-conversion: code fingerprint, PyMuPDF version, why_out_of_date --------------------------------------
def test_code_fingerprint_is_the_script_checksum():
    import hashlib
    code = Path(p2t.__file__).read_bytes() + Path(settings_loader.__file__).read_bytes()
    assert p2t.CODE_FINGERPRINT == hashlib.sha256(code).hexdigest()[:16]


def test_redone_when_converter_code_changes(converted_once, dirs, run, monkeypatch):
    assert p2t.load_paper("V1", dirs.out)["converter_code"] == p2t.CODE_FINGERPRINT
    monkeypatch.setattr(p2t, "CODE_FINGERPRINT", "0123456789abcdef")
    row = run()["V1"]
    assert (row["status"], row["reason"]) == ("converted", "converter code changed")
    assert p2t.load_paper("V1", dirs.out)["converter_code"] == "0123456789abcdef"
    assert run()["V1"]["status"] == "already converted"


def test_redone_when_pymupdf_changes(converted_once, dirs, run, monkeypatch):
    old = p2t._pymupdf_version()
    assert p2t.load_paper("V1", dirs.out)["pymupdf_version"] == old
    monkeypatch.setattr(p2t, "_pymupdf_version", lambda: "0.0-test")
    row = run()["V1"]
    assert (row["status"], row["reason"]) == ("converted", f"PyMuPDF updated ({old} -> 0.0-test)")
    assert run()["V1"]["status"] == "already converted"


def test_why_out_of_date_reasons(converted_once, kit, dirs):
    w = lambda rid="V1": p2t.why_out_of_date(rid, dirs.pdf, dirs.out)
    assert w() is None
    assert w("NOPDF") == "PDF file not found"
    kit.make_pdf(dirs.pdf / "NEW1.pdf", ["x" * 100])
    assert w("NEW1") == "new"
    (dirs.out / "V1.md").unlink()
    assert w() == "readable copy (.md) missing"
    (dirs.out / "V1.json").write_text("{not json", encoding="utf-8")
    assert w() == "previous conversion is unreadable"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can read any file")
def test_why_out_of_date_unreadable_pdf(converted_once, dirs):
    os.chmod(converted_once, 0)
    try:
        reason = p2t.why_out_of_date("V1", dirs.pdf, dirs.out)
    finally:
        os.chmod(converted_once, 0o644)
    assert reason.startswith("PDF cannot be read")


def test_interrupted_save_does_not_leave_a_stale_md(converted_once, kit, dirs, run, monkeypatch):
    kit.make_pdf(converted_once, ["Second version of the text\n" + prose(3000, 5), prose(3000, 6),
                                  "References\n" + references(25)])
    real = p2t._write_atomic

    def failing(path, text):
        if path.suffix == ".md":
            raise OSError(28, "No space left on device")
        real(path, text)
    monkeypatch.setattr(p2t, "_write_atomic", failing)
    try:
        run()
    except OSError:
        pass
    monkeypatch.setattr(p2t, "_write_atomic", real)
    run()
    assert "Second version of the text" in (dirs.out / "V1.md").read_text(encoding="utf-8")


def test_two_files_for_one_record_are_reported(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "A.pdf", ["lower-case file " + prose(300)])
    if (dirs.pdf / "A.PDF").exists():   # a file system that ignores case (macOS) cannot hold the two files
        pytest.skip("the file system ignores case in file names")
    kit.make_pdf(dirs.pdf / "A.PDF", ["upper-case file " + prose(300)])
    row = run()["A"]
    blob = json.dumps(row, default=str)
    assert row["status"] == "error" or ("A.pdf" in blob and "A.PDF" in blob)


# --- settings: edits after import, validation ---------------------------------------------------------------
def test_settings_edit_after_import_stops_the_run(monkeypatch, dirs, run):
    changed = copy.deepcopy(p2t.read_config_file())
    changed["conversion"]["reference_max_gap_chars"] += 1
    monkeypatch.setattr(p2t, "read_config_file", lambda: changed)
    with pytest.raises(RuntimeError, match="Restart the notebook kernel"):
        run()
    with pytest.raises(RuntimeError, match="config.toml was changed"):
        qa.run_quality_check([], text_dir=dirs.out, qa_dir=dirs.qa, save=False, pdf_dir=dirs.pdf)


def test_settings_file_edits_detected_but_comments_ignored(tmp_path, monkeypatch, dirs, run):
    original = settings_loader.CONFIG_FILE.read_text(encoding="utf-8")
    copy_path = tmp_path / "config.toml"
    monkeypatch.setattr(p2t, "read_config_file", lambda: settings_loader._read_toml(copy_path))
    copy_path.write_text(original + "\n# a comment added later\n", encoding="utf-8")
    run()                                                         # only a comment changed: fine
    copy_path.write_text(original.replace("reference_max_gap_chars = 600", "reference_max_gap_chars = 601"),
                         encoding="utf-8")
    assert copy_path.read_text(encoding="utf-8") != original
    with pytest.raises(RuntimeError):
        run()


def raw_settings():
    return copy.deepcopy(settings_loader._read_toml())


def test_real_settings_are_valid():
    settings_loader.check_settings(raw_settings())


@pytest.mark.parametrize("section,key,value,expected", [
    ("conversion", "cut_references", "yes", "[conversion] cut_references = 'yes' should be true or false"),
    ("conversion", "reference_min_position", 40, "[conversion] reference_min_position = 40 should be a number from 0 to 1"),
    ("conversion", "reference_min_position", True, "should be a number from 0 to 1"),
    ("conversion", "reference_max_gap_chars", -1, "[conversion] reference_max_gap_chars = -1 should be a whole number, 1 or more"),
    ("conversion", "reference_max_gap_chars", 0, "should be a whole number, 1 or more (0 would switch the check off)"),
    ("conversion", "reference_max_gap_chars", 6.5, "should be a whole number"),
    ("conversion", "reference_max_gap_chars", True, "should be a whole number"),
    ("conversion", "reference_max_prose_words", -1, "should be a whole number, 0 or more"),
    ("quality_check", "title_match_chars", 0, "[quality_check] title_match_chars = 0 should be a whole number, 1 or more"),
    ("conversion", "header_footer_lines", 0, "[conversion] header_footer_lines = 0 should be a whole number, 1 or more"),
    ("conversion", "superscript_min_raise", 2, "[conversion] superscript_min_raise = 2 should be a number from 0 to 1"),
    ("conversion", "boilerplate_phrases", "creative commons", "should be a list of texts"),
    ("conversion", "harmless_warning_words", [1], "should be a list of texts"),
    ("conversion", "placeholder_markers", "inline-eq", "should be a list of texts"),
    ("conversion", "table_header_window_chars", 0, "should be a whole number, 1 or more"),
    ("quality_check", "cover_page_max_chars", 0, "should be a whole number, 1 or more"),
    ("quality_check", "version_markers", None, "should be a list of texts"),
    ("paths", "pdf_dir", "  ", "[paths] pdf_dir is empty; it must name a file or folder"),
    ("paths", "text_dir", "", "[paths] text_dir is empty"),
    ("conversion", "reference_headings", "references", "should be a list of texts"),
    ("conversion", "reference_headings", ["references", 3], "should be a list of texts"),
    ("records", "id_column", 5, "[records] id_column = 5 should be a text in quotes"),
    ("quality_check", "max_garbled_share", 1.5, "[quality_check] max_garbled_share = 1.5 should be a number from 0 to 1"),
])
def test_check_settings_messages(section, key, value, expected):
    raw = raw_settings()
    raw[section][key] = value
    with pytest.raises(ValueError) as e:
        settings_loader.check_settings(raw)
    assert expected in str(e.value) and str(e.value).startswith("Problems in input/settings/config.toml")


def test_check_settings_missing_and_several_problems():
    raw = raw_settings()
    del raw["conversion"]["cut_references"]
    raw["quality_check"]["title_search_pages"] = "three"
    del raw["records"]
    with pytest.raises(ValueError) as e:
        settings_loader.check_settings(raw)
    msg = str(e.value)
    assert "[conversion] cut_references is missing" in msg and "[records] id_column is missing" in msg
    assert "[quality_check] title_search_pages = 'three' should be a whole number" in msg


def test_load_config_refuses_a_bad_file(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text(settings_loader.CONFIG_FILE.read_text(encoding="utf-8").replace(
        "cut_references = true", 'cut_references = "true"'), encoding="utf-8")
    with pytest.raises(ValueError, match="cut_references"):
        settings_loader.load_config(bad)


def test_missing_pdf_folder_is_reported(dirs):
    try:
        rows = p2t.convert_folder(pdf_dir=dirs.root / "pdfs_typo", out_dir=dirs.out)
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        assert "pdfs_typo" in str(e)
        return
    pytest.fail(f"no error for a missing PDF folder; summary = {rows}")


# =========================================================================================================
# Round 3 (converter v1.5)
# =========================================================================================================
def is_sup(spans, i):
    return p2t._is_superscript(spans, i)


# --- _is_superscript --------------------------------------------------------------------------------------
def test_flagged_span_needs_a_reference_with_letters_or_digits():
    # '■' has no letters or digits, so it is not a reference size: small-caps 'REFERENCES' after it is not raised
    assert not is_sup([sp("■", size=12.0), sp("REFERENCES", True, 8.0)], 1)
    assert p2t.mark_superscripts("■REFERENCES\n", [[sp("■", size=12.0), sp("REFERENCES", True, 8.0)]]) == ("■REFERENCES\n", 0)
    assert is_sup([sp("10", size=10.0), sp("6", True, 6.0)], 1)


def test_small_caps_on_the_same_baseline_are_not_marked():
    line = [sp("■", size=12.0), sp("R", size=12.0), sp("EFERENCES", size=9.0)]       # not flagged, same baseline
    assert p2t.mark_superscripts("■REFERENCES\n", [line]) == ("■REFERENCES\n", 0)


def test_raised_but_unflagged_span():
    r, raise_ = p2t.C.SUPERSCRIPT_MAX_SIZE, p2t.C.SUPERSCRIPT_MIN_RAISE
    base = sp("Value", size=10.0, baseline=100.0)
    assert is_sup([base, sp("a", size=7.0, baseline=100.0 - raise_ * 10.0)], 1)              # raised exactly enough
    assert not is_sup([base, sp("a", size=7.0, baseline=100.0 - raise_ * 10.0 + 0.01)], 1)   # not quite
    assert is_sup([base, sp("a", size=10.0 * r, baseline=95.0)], 1)                          # small enough
    assert not is_sup([base, sp("a", size=10.0 * r + 0.01, baseline=95.0)], 1)               # too big
    text = "Value3 and more\n"
    line = [base, sp("3", size=6.0, baseline=96.0), sp(" and more", size=10.0, baseline=100.0)]
    assert p2t.mark_superscripts(text, [line]) == ("Value^{3} and more\n", 1)


def test_unflagged_span_compares_with_next_then_previous_plain_neighbour():
    # next neighbour is a symbol without letters -> compare with the previous one
    assert is_sup([sp("x", size=10.0, baseline=100.0), sp("2", size=6.0, baseline=97.0), sp("■", size=12.0)], 1)
    # no neighbour with letters or digits -> never raised
    assert not is_sup([sp("■", size=12.0), sp("2", size=6.0, baseline=97.0), sp("  ", size=10.0)], 1)
    # whitespace is never a superscript
    assert not is_sup([sp("x"), sp("  ", True, 5.0)], 1)


def test_subscripts_are_never_marked():
    line = [sp("Water H", baseline=100.0), sp("2", size=6.0, baseline=103.0), sp("O", baseline=100.0)]
    assert not is_sup(line, 1)
    assert p2t.mark_superscripts("Water H2O\n", [line]) == ("Water H2O\n", 0)


@pytest.mark.skipif(UNICODE_FONT is None, reason="no Unicode TrueType font on this machine")
def test_subscript_superscript_and_small_caps_in_a_real_pdf(tmp_path):
    font = pymupdf.Font(fontfile=UNICODE_FONT)
    doc = pymupdf.open()
    page = doc.new_page()

    def put(x, y, t, size):
        page.insert_text((x, y), t, fontsize=size, fontfile=UNICODE_FONT, fontname="f")
        return x + font.text_length(t, fontsize=size)
    x = put(50, 100, "Water H", 10); x = put(x, 103, "2", 6); put(x, 100, "O and CO", 10)            # subscript
    x = put(50, 150, "Cells 10", 10); x = put(x, 146, "6", 6); put(x, 150, " per mL", 10)              # superscript
    x = put(50, 200, "R", 12); put(x, 200, "EFERENCES", 9)                                             # small caps
    doc.save(tmp_path / "s.pdf")
    assert p2t.convert_pdf(tmp_path / "s.pdf")["pages"][0]["text"] == "Water H2O and CO\nCells 10^{6} per mL\nREFERENCES\n"


def test_resync_on_a_longer_span():
    text = "abXXXXXXXXdefghij6\n"
    line = [sp("ab"), sp("ZZZ"), sp("defghij"), sp("6", True, 6.0)]        # 'ZZZ' is not in the text
    assert p2t.mark_superscripts(text, [line]) == ("abXXXXXXXXdefghij^{6}\n", 1)


def test_page_lines_gives_dict_spans(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 100), "Hello", fontsize=10)
    doc.save(tmp_path / "d.pdf")
    span = p2t._page_lines(pymupdf.open(tmp_path / "d.pdf")[0])[0][0]
    assert set(span) == {"text", "flags", "font", "size", "baseline", "horizontal"} and span["text"] == "Hello"
    assert span["horizontal"] is True
    assert span["baseline"] == pytest.approx(100.0, abs=0.5)


def test_reference_heading_is_matched_without_markers_and_stored_as_is():
    assert p2t.REFERENCE_HEADING.match("■^{REFERENCES}") is None          # the pattern itself has no markers
    assert p2t.find_reference_start(with_heading("■^{REFERENCES}")) == (2, 0, "■^{REFERENCES}")


# --- find_reference_start: rejected candidates ---------------------------------------------------------------
def test_table_column_header_is_rejected():
    table = "Table 2 Studies included\nOrganism\nMethod\nReferences\nE. coli\nRaman\n95.0\nS. aureus\nSERS\n91.2"
    pages = pages_of(prose(3000), "References\n" + references(20) + "\n", table + "\n" + references(3, start=30))
    rejected = []
    page, offset, heading = p2t.find_reference_start(pages, rejected)
    assert page == 2 and heading == "References"
    assert [(r["page"], r["line"], r["why"]) for r in rejected] == [
        (3, "References", "a table's column header (after a table caption, and no reference entry follows)")]
    assert pages[2]["text"][rejected[0]["offset"]:].startswith("References\n")


NARROW_REFERENCES = "\n".join(["1. Smith J,", "Jones K.", "Rapid typing", "of bacteria.", "J Microbiol.", "2019;1:1-9.",
                               "2. Lee M.", "Imaging", "cells. Anal", "Chem. 2020;", "5:3-4."])


def test_real_heading_right_after_a_figure_caption_is_not_rejected():
    """Only a TABLE caption before the heading can make it a column header; narrow reference lines are fine."""
    pages = pages_of(prose(3000), prose(1500) + "\nFigure 5 Growth curves of the strains\nReferences\n" + NARROW_REFERENCES)
    rejected = []
    assert p2t.find_reference_start(pages, rejected)[0] == 2 and rejected == []


def test_real_heading_after_a_table_caption_is_kept_when_references_follow():
    pages = pages_of(prose(3000), prose(1500) + "\nTable 3 Summary\nA 1.0\nB 2.0\nReferences\n" + references(20))
    rejected = []
    assert p2t.find_reference_start(pages, rejected)[0] == 2 and rejected == []


def test_heading_with_nothing_reference_like_after_it_is_rejected():
    pages = pages_of(prose(3000), "References\n" + references(20) + "\n",
                     "References\n" + plain_prose(p2t.C.REFERENCE_MAX_GAP_CHARS + 100))
    rejected = []
    assert p2t.find_reference_start(pages, rejected)[0] == 2
    assert [(r["page"], r["offset"], r["line"], r["why"]) for r in rejected] == [
        (3, 0, "References", "nothing reference-like follows")]


def _end_table(year_first):
    rows = []
    for i in range(16):
        yr, org, meth, ref = [("2019", "E. coli", "SERS", "[12]"), ("2020", "S. aureus", "Raman", "[13]"),
                              ("2021", "P. aeruginosa", "HSI", "[14]"), ("2018", "K. pneumoniae", "FTIR", "[15]")][i % 4]
        cells = [yr, org, meth, f"{97 - i}.{i}", ref] if year_first else [org, meth, f"{97 - i}.{i}", yr, ref]
        rows += cells
    header = ["Year", "Organism", "Technique", "Accuracy (%)"] if year_first else ["Organism", "Technique", "Accuracy (%)", "Year"]
    return "Table 1 Summary of imaging studies included in this review\n" + "\n".join(header) + "\nReferences\n" + "\n".join(rows)


def test_table_after_the_reference_list_is_kept(kit, tmp_path):
    """Author-manuscript layout: the tables come after the reference list; 'References' is a column header."""
    paper = convert(kit, tmp_path, [prose(3000, 1), prose(3000, 2), "References\n" + references(25), _end_table(False)])
    assert "S. aureus" in p2t.paper_text(paper) and "96.1" in p2t.paper_text(paper)


def test_table_after_the_reference_list_is_kept_when_a_year_follows_the_header(kit, tmp_path):
    paper = convert(kit, tmp_path, [prose(3000, 1), prose(3000, 2), "References\n" + references(25), _end_table(True)])
    model = p2t.paper_text(paper)
    assert "S. aureus" in model and "96.1" in model


# --- running headers/footers: only the edge lines of a page ----------------------------------------------------
def _page_with(top, middle, bottom, seed):
    """A page whose `middle` line has more than header_footer_lines non-empty lines above and below it."""
    n = p2t.C.HEADER_FOOTER_LINES
    body = prose(3000, seed=seed).split("\n")
    assert len(body) >= 2 * n + 4
    half = len(body) // 2
    return "\n".join([top] + body[:half] + [middle] + body[half:] + [bottom])


def test_lone_word_or_number_in_mid_page_is_never_filtered():
    pages = pages_of(*[_page_with("Journal of Tests", "42", f"Page {i}", i) for i in range(6)])
    pages[0]["text"] = "References\n" + pages[0]["text"]
    parts = p2t._text_after_heading(pages, 1, 0)
    joined = "\n".join(t for _, t in parts)
    assert joined.count("\n42\n") == 6                                       # mid-page '42' kept on every page
    assert "Journal of Tests" not in joined and "Page 3" not in joined       # real header/footer removed


def test_edge_zone_size():
    n = p2t.C.HEADER_FOOTER_LINES

    def page(position, seed):   # the repeated line is the position-th non-empty line from the top
        body = prose(2500, seed=seed).split("\n")
        assert len(body) > 2 * n + 2
        return "\n".join(body[: position - 1] + ["Repeated line"] + body[position - 1:])
    for position, filtered in ((n, True), (n + 1, False)):
        pages = pages_of(*[page(position, s) for s in range(4)])
        assert (p2t._line_key("Repeated line") in p2t.repeated_lines(pages)) is filtered, position


@pytest.mark.parametrize("line", ["Table 1", "Figure 2", "Acknowledgements", "References", "Supplementary Information"])
def test_protected_lines_are_never_filtered(line):
    pages = pages_of(*[f"{line}\n" + prose(1200, seed=i) for i in range(5)])
    pages[0]["text"] = "References\n" + pages[0]["text"]
    joined = "\n".join(t for _, t in p2t._text_after_heading(pages, 1, 0))
    assert joined.count(line) >= 4


# --- prose rule: boilerplate and last window -------------------------------------------------------------------
PUBLISHER_NOTE = ("Disclaimer/Publisher’s Note: The statements, opinions and data contained in all publications are "
                  "solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). "
                  "MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting "
                  "from any ideas, methods, instructions or products referred to in the content.")
CONTENT = ("We show here that this method is fast and that it can be used in clinics, which is why we think it will be "
           "helpful; it has been tested and it was found that there is also a benefit that we had not expected.")


def test_publisher_boilerplate_alone_does_not_keep_the_list():
    assert after_heading(references(40) + "\n" + PUBLISHER_NOTE) == []


@pytest.mark.parametrize("order", ["content first", "note first"])
def test_content_next_to_boilerplate_is_still_found(order):
    tail = CONTENT + "\n" + PUBLISHER_NOTE if order == "content first" else PUBLISHER_NOTE + "\n" + CONTENT
    assert any(PROSE_REASON.match(r) for r in after_heading(references(40) + "\n" + tail))


# --- soft hyphen: join only before a lower-case letter ----------------------------------------------------------
@pytest.mark.parametrize("src,expected", [("Staphylo\u00ad\ncoccus", "Staphylococcus"),
                                          ("anti\u00ad\nEGFR", "anti-\nEGFR"),          # v1.6: the hyphen stays visible
                                          ("CD\u00ad\n4 cells", "CD-\n4 cells"), ("x\u00ad\n^{1}", "x-\n^{1}")])
def test_soft_hyphen_join_only_before_lower_case(src, expected):
    assert p2t.clean_text(src)[0] == expected


def test_removed_soft_hyphen_is_always_counted():
    assert p2t.clean_text("anti\u00ad\nEGFR")[1]["invisible_removed"] == 1


# --- font signals and tables without numbers -------------------------------------------------------------------
def fs(t, font="Times-Roman", sup=False):
    return sp(t, sup, font=font)


def test_font_switch_letters():
    signals = p2t.page_font_signals
    assert signals([[fs("50 "), fs("m", "Symbol"), fs("L")]])["font_switch_letters"] == 1        # '50 µL' shown as 'mL'
    assert signals([[fs("the "), fs("p", "Times-Italic"), fs("-value")]])["font_switch_letters"] == 0
    assert signals([[fs("where "), fs("x", "CMMI10"), fs(" is")]])["font_switch_letters"] == 0
    assert signals([[fs("50 "), fs("m", "Symbol", sup=True), fs("L")]])["font_switch_letters"] == 0   # superscript
    assert signals([[fs("50 "), fs("m"), fs("L", "Symbol")]])["font_switch_letters"] == 0           # same font as a neighbour
    assert signals([[fs("ab"), fs("mmm", "Symbol"), fs("cd")]])["font_switch_letters"] == 0          # 3 letters: not a symbol
    assert signals([[fs("m", "Symbol"), fs("L")]])["font_switch_letters"] == 0                       # needs both neighbours
    assert signals([[fs("ABCDEF+Times"), fs("m", "XYZABC+Symbol"), fs("L", "QRSTUV+Times")]])["font_switch_letters"] == 1


def test_font_names_counts_and_fonts_with_unknown():
    out = p2t.page_font_signals([[fs("Hello ", "ABCDEF+Times-Roman"), fs("\x01\x02", "CMSY10"), fs("x\ue000", "Odd")]])
    assert out["fonts"] == {"Times-Roman": 5, "CMSY10": 2, "Odd": 2}
    assert out["symbol_fonts"] == ["CMSY10"] and out["symbol_font_chars"] == 2
    assert out["fonts_with_unknown"] == ["CMSY10", "Odd"]


def test_font_switch_in_a_real_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    x = 50
    for t, f in (("Add 50 ", "helv"), ("m", "cour"), ("L of the culture", "helv")):
        page.insert_text((x, 100), t, fontsize=10, fontname=f)
        x += pymupdf.get_text_length(t, fontname=f, fontsize=10)
    doc.save(tmp_path / "f.pdf")
    paper = p2t.convert_pdf(tmp_path / "f.pdf")
    assert paper["pages"][0]["font_switch_letters"] == 1
    assert "font change inside a word" in p2t.image_page_reasons(paper)[1]


@pytest.mark.parametrize("text,expected", [
    ("Table 1 Strains\nA 12.5 3.4\nB 11.0 2.9\n", 0),
    ("Table 1 Strains\nE. coli\nS. aureus\n", 1),
    ("Table 1 First\nTable 2 Second\n1.0 2.0 3.0\n", 1),             # table 1 has no numbers before table 2
    ("Table 1 Strains\nFigure 1 Images 1 2 3\n", 1),                 # the next caption of any kind ends the table
    ("Table 1 Strains\n" + "word " * 200 + "\n1 2 3\n", 1),          # numbers only after 800 characters
    ("No caption here 1 2\n", 0),
])
def test_tables_without_numbers(text, expected):
    assert p2t.tables_without_numbers(text) == expected


# --- pages sent as images ------------------------------------------------------------------------------------
def test_image_page_reasons_new_kinds_and_cut_reference_pages():
    def page(n, text, **kw):
        base = {"page": n, "text": text, "n_chars": len(text.strip()), "n_images": 0, "table_captions": 0,
                "figure_captions": 0, "tables_without_numbers": 0, "fonts": {}, "symbol_font_chars": 0,
                "font_switch_letters": 0}
        return {**base, **kw}
    pages = [page(1, prose(500), fonts={"OddFont": 10}), page(2, prose(500), font_switch_letters=2),
             page(3, "Table 1 Strains used\nAlpha strain\nBeta strain\nGamma strain", table_captions=1,
                  tables_without_numbers=1),
             page(4, "References\n" + references(5)), page(5, references(5) + "\n�", fonts={"OddFont": 3})]
    paper = {"pages": pages, "fonts_with_unknown_symbols": ["OddFont"],
             "references_start": {"page": 4, "offset": 0, "heading": "References"}, "references_cut": True}
    got = p2t.image_page_reasons(paper)
    assert got == {1: ["text in a font with unknown symbols"], 2: ["font change inside a word"],
                   3: ["table caption", "table text missing"]}            # page 5: only the cut reference list
    paper["references_cut"] = False
    assert p2t.image_page_reasons(paper)[5] == ["unknown symbols", "text in a font with unknown symbols"]


# --- warnings: damage and possible text loss -------------------------------------------------------------------
def test_text_may_be_lost_from_a_real_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Normal text on the page with enough characters to be a page.", fontsize=10)
    xref = page.get_contents()[0]
    doc.update_stream(xref, doc.xref_stream(xref) + b"\n/Span <</ActualText (Hidden text)>> BDC EMC\n")
    doc.save(tmp_path / "a.pdf")
    paper = p2t.convert_pdf(tmp_path / "a.pdf")
    assert "text may be lost" in paper["pages"][0]["pdf_warnings"].lower()
    assert p2t.text_loss_pages(paper) == [1] and p2t.damaged_pages(paper) == []


@pytest.mark.parametrize("warning,damaged,loss", [
    ("syntax error: syntax error in content stream", True, False), ("encountered syntax errors; page may not be correct", True, False),
    ("trying to repair broken xref", True, False), ("ActualText with no position. Text may be lost or mispositioned.", False, True),
    ("unknown cid collection", False, False), ("", False, False)])
def test_warning_words(warning, damaged, loss):
    paper = {"pages": [{"page": 1, "pdf_warnings": warning}]}
    assert (p2t.damaged_pages(paper) == [1]) is damaged and (p2t.text_loss_pages(paper) == [1]) is loss


# --- settings: optional and required paths ---------------------------------------------------------------------
def test_pdf_folder_is_listed_and_converted(kit, dirs):
    kit.make_pdf(dirs.pdf / "NR1.pdf", kit.standard_paper())
    assert p2t.list_pdf_ids(dirs.pdf) == ["NR1"] and p2t.source_pdf("NR1", dirs.pdf) == dirs.pdf / "NR1.pdf"
    assert p2t.convert_folder(pdf_dir=dirs.pdf, out_dir=dirs.out)[0]["status"] == "converted"


def test_mistyped_folder_with_explicit_ids_keeps_existing_outputs(kit, dirs, run):
    kit.make_pdf(dirs.pdf / "K1.pdf", kit.standard_paper())
    run()
    with pytest.raises(FileNotFoundError):
        p2t.convert_folder(["K1"], pdf_dir=dirs.root / "pdfs_typo", out_dir=dirs.out)
    assert (dirs.out / "K1.json").exists()


def test_new_fields_are_recorded(kit, tmp_path):
    paper = convert(kit, tmp_path, kit.standard_paper())
    page_keys = {"fonts", "symbol_font_chars", "symbol_fonts", "font_switch_letters", "fonts_with_unknown",
                 "tables_without_numbers", "pdf_warnings", "superscripts_marked", "control_codes"}
    for p in paper["pages"]:
        assert page_keys <= set(p), page_keys - set(p)
        assert isinstance(p["fonts"], dict) and isinstance(p["pdf_warnings"], str)
    assert {"fonts_with_unknown_symbols", "reference_headings_rejected", "pdf_repaired", "pdf_warnings",
            "converter_code"} <= set(paper)
    assert sum(paper["pages"][0]["fonts"].values()) == kit.nonspace(paper["pages"][0]["text"])


# =========================================================================================================
# Round 4 (converter v1.6)
# =========================================================================================================
# --- superscripts must be raised relative to the line's main text ---------------------------------------
def test_flagged_superscript_needs_half_the_raise():
    half = p2t.C.SUPERSCRIPT_MIN_RAISE / 2 * 10.0
    main = sp("Cells 10", size=10.0, baseline=100.0)
    assert is_sup([main, sp("6", True, 6.0, baseline=100.0 - half)], 1)               # flagged, raised exactly enough
    assert not is_sup([main, sp("6", True, 6.0, baseline=100.0 - half + 0.01)], 1)
    assert not is_sup([main, sp("6", True, 6.0, baseline=100.0)], 1)                  # flagged but not raised


def test_unflagged_superscript_needs_the_full_raise():
    full = p2t.C.SUPERSCRIPT_MIN_RAISE * 10.0
    main = sp("Value", size=10.0, baseline=100.0)
    assert is_sup([main, sp("a", size=7.0, baseline=100.0 - full)], 1)
    assert not is_sup([main, sp("a", size=7.0, baseline=100.0 - full / 2)], 1)        # enough only if flagged


def test_main_text_is_the_largest_plain_span():
    # the raise is measured from the largest plain span, not from a neighbour
    line = [sp("Big", size=14.0, baseline=100.0), sp("small", size=8.0, baseline=97.0), sp("1", True, 8.0, baseline=99.0)]
    assert not is_sup(line, 2)            # raised above 'small' but only 1 pt above the main text (needs 1.4)


def test_consecutive_raised_pieces_are_both_marked():
    """R3-4: '10' with '−' and '3' raised and unflagged: both are compared with the main text and merged."""
    line = [sp("rate 10", size=10.0, baseline=100.0), sp("−", size=6.0, baseline=96.0), sp("3", size=6.0, baseline=96.0),
            sp(" per day", size=10.0, baseline=100.0)]
    assert p2t.mark_superscripts("rate 10−3 per day\n", [line]) == ("rate 10^{−3} per day\n", 1)


def test_text_on_rotated_lines_is_never_marked():
    line = [sp("Cells 10", horizontal=False), sp("6", True, 6.0, horizontal=False)]
    assert p2t.mark_superscripts("Cells 106\n", [line]) == ("Cells 106\n", 0)


def test_rotated_line_in_a_real_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((100, 400), "Rotated table header 10", fontsize=10, rotate=90)
    doc.save(tmp_path / "r.pdf")
    lines = p2t._page_lines(pymupdf.open(tmp_path / "r.pdf")[0])
    assert lines and all(s["horizontal"] is False for s in lines[0])


# --- soft hyphen: identifiers and visible hyphens -------------------------------------------------------------
@pytest.mark.parametrize("src,expected", [
    ("silva_nr99_v138.1_w\u00ad\nSpecies", "silva_nr99_v138.1_wSpecies"),          # identifier with _ : joined
    ("https://doi.org/10.1016/j.bios.\u00ad\n2021.113456", "https://doi.org/10.1016/j.bios.2021.113456"),
    ("CD4\u00ad\nT cells", "CD4T cells"),                                           # fragment with a digit
    ("Gram\u00ad\nNegative", "Gram-\nNegative"),                                    # a capital: the hyphen stays
    ("end of a word\u00ad\n(see below)", "end of a word-\n(see below)"),             # not alphanumeric
])
def test_soft_hyphen_identifiers_and_visible_hyphen(src, expected):
    text, counts = p2t.clean_text(src)
    assert text == expected and counts["invisible_removed"] == 1


# --- reference heading: entry starts, rejected candidates, the safeguard ------------------------------------
@pytest.mark.parametrize("first", ["[1] Smith J. Title of the work. Journal.", "1. Smith J. Title. Journal.",
                                   "(1) Smith J. Title.", "Smith, J. Title of the work.", "Smith JK, Lee M. Title."])
def test_entry_start_counts_as_reference_like(first):
    """No year, DOI or 'et al' within reference_max_gap_chars, but the first line starts like an entry."""
    pages = pages_of(prose(3000), "References\n" + first + "\n" + plain_prose(800))
    assert p2t.find_reference_start(pages)[0] == 2


def test_rejected_candidate_after_the_heading_blocks_the_cut(kit, tmp_path):
    table = "Table 2 Studies included\nOrganism\nMethod\nReferences\nE. coli\nRaman\n95.0"
    paper = convert(kit, tmp_path, [prose(3000, 1), prose(3000, 2), "References\n" + references(25), table])
    assert paper["references_start"]["page"] == 3 and paper["references_cut"] is False
    assert "a rejected 'References' line comes after the heading (page 4)" in paper["references_kept_because"]
    assert paper["reference_headings_rejected"] == [
        "'References' on page 4: a table's column header (after a table caption, and no reference entry follows)"]


def test_table_header_on_a_page_after_a_caption_at_the_end_of_the_previous_page():
    w = p2t.C.TABLE_HEADER_WINDOW_CHARS
    pages = pages_of(prose(3000), "References\n" + references(20) + "\nTable 3 Strains used", "Organism\nReferences\nE. coli\nRaman")
    rejected = []
    assert p2t.find_reference_start(pages, rejected)[0] == 2 and rejected and rejected[0]["page"] == 3
    far = pages_of(prose(3000), "References\n" + references(20) + "\nTable 3 Strains used\n" + "x " * w,
                   "Organism\nReferences\nE. coli\nRaman")
    rejected = []
    p2t.find_reference_start(far, rejected)
    assert all("column header" not in r["why"] for r in rejected)                 # the caption is too far back


@pytest.mark.parametrize("variant", ["row number", "group cell"])
def test_end_table_with_row_numbers_or_group_cells_is_kept(kit, tmp_path, variant):
    header, row = {"row number": (["No.", "Organism", "Technique", "Accuracy (%)"], ["{i}", "E. coli", "SERS", "{acc}", "[1{i}]"]),
                   "group cell": (["Group", "Organism", "Accuracy (%)"], ["Group A", "E. coli", "{acc}", "[1{i}]"])}[variant]
    rows = [c.format(i=i + 1, acc=f"{97 - i}.{i}") for i in range(16) for c in row]
    table = "Table 1 Summary of imaging studies included in this review\n" + "\n".join(header) + "\nReferences\n" + "\n".join(rows)
    paper = convert(kit, tmp_path, [prose(3000, 1), prose(3000, 2), "References\n" + references(25), table])
    assert "E. coli" in p2t.paper_text(paper).split("Summary of imaging")[-1]


# --- captions are not sentences ------------------------------------------------------------------------------
@pytest.mark.parametrize("line,is_caption", [
    ("Table 3 displays the results", False), ("Figure 2C) shows the cells", False), ("Fig. 4 is a plot", False),
    ("Table 3 Strains used", True), ("Table 3. strains used", True), ("Table 3: list of strains", True),
    ("Figure 2C Growth", True), ("TABLE IV Results", True), ("Table 2 (continued)", True)])
def test_caption_or_sentence(line, is_caption):
    assert bool(p2t.ANY_CAPTION.search(f"Text\n{line}\n")) is is_caption


def test_continued_table_is_a_caption():
    assert p2t.TABLE_CAPTION.search("Text\nTable 3 continued\n")


# --- model_pages, new image reasons ----------------------------------------------------------------------------
def _p(n, text, **kw):
    base = {"page": n, "text": text, "n_chars": len(text.strip()), "n_images": 0, "table_captions": 0,
            "figure_captions": 0, "tables_without_numbers": 0, "fonts": {}, "symbol_font_chars": 0,
            "font_switch_letters": 0, "pdf_warnings": ""}
    return {**base, **kw}


def test_model_pages_and_signals_only_from_the_text_sent():
    ref_page_text = prose(400) + "\nReferences\n" + references(5) + "\nArti¯cial �"
    paper = {"pages": [_p(1, prose(500)), _p(2, ref_page_text), _p(3, references(5) + "\n�")],
             "references_start": {"page": 2, "offset": ref_page_text.index("References"), "heading": "References"},
             "references_cut": True, "record_id": "MP1", "n_pages": 3, "source_sha256": "x", "converter_version": "t",
             "references_kept_because": [], "pdf_warnings": ""}
    sent = p2t.model_pages(paper)
    assert [p["page"] for p, _ in sent] == [1, 2] and sent[1][1] == ref_page_text[: paper["references_start"]["offset"]]
    assert p2t.image_page_reasons(paper) == {}                               # the symbols are only in the cut list
    row = qa.check_paper(paper, {"title": "", "doi": "", "journal": ""})
    assert "symbols_unreliable" not in row["info_flags"]
    paper["references_cut"] = False
    assert [p["page"] for p, _ in p2t.model_pages(paper)] == [1, 2, 3]
    assert set(p2t.image_page_reasons(paper)) == {2, 3}


def test_new_image_reasons():
    paper = {"pages": [_p(1, prose(500), pdf_warnings="ActualText with no position. Text may be lost or mispositioned."),
                       _p(2, prose(500) + "\nwhere inline-eq-IEq15 is the rate"),
                       _p(3, prose(500) + "\nsee display- eq 3")],
             "references_start": {"page": None, "offset": None, "heading": None}, "references_cut": False}
    assert p2t.image_page_reasons(paper) == {1: ["text may be lost"], 2: ["equation placeholders"],
                                             3: ["equation placeholders"]}


# --- strict back-matter words next to one-word lines -----------------------------------------------------------
def test_strict_word_among_one_word_cells_does_not_count():
    cells = "Organism\nMethod\nAccuracy\nE. coli\nRaman\n95.0"
    assert list(p2t._HeadingLike().finditer(cells)) == []
    assert len(list(p2t._HeadingLike().finditer("end of the list.\nMethods\nThe strains were grown at 37 °C."))) == 1


def test_strict_heading_after_a_doi_line_counts(kit, tmp_path):
    refs = references(24) + "\n25. AuthorZ J, Writer K. A study of topic number 25. J Microbiol.\nhttps://doi.org/10.1038/s41586-020-1234-5"
    paper = convert(kit, tmp_path, [prose(3000, 1), prose(3000, 2), "References\n" + refs + "\nNotes\n" + plain_prose(150, seed=3)])
    assert paper["references_cut"] is False


# --- warnings: harmless list (inverted logic), file-level warnings ----------------------------------------------
@pytest.mark.parametrize("warning,damaged", [
    ("format error: object is not a stream\ncannot load content stream part 2/2", True),
    ("some new kind of problem nobody has seen", True),                          # unknown = damage, never silent
    ("syntax error: syntax error in content stream", True),
    ("ActualText with no position. Text may be lost or mispositioned.", False),  # text loss is checked separately
    ("... repeated 3 times...", False), ("", False)] + [(w, False) for w in p2t.C.HARMLESS_WARNING_WORDS])
def test_harmless_and_serious_warnings(warning, damaged):
    paper = {"pages": [{"page": 1, "pdf_warnings": warning}], "pdf_warnings": ""}
    assert (p2t.damaged_pages(paper) == [1]) is damaged


def test_file_level_warnings_count():
    assert p2t.file_damaged({"pages": [], "pdf_warnings": "format error: cannot find startxref", "pdf_repaired": False})
    assert p2t.file_damaged({"pages": [], "pdf_warnings": "", "pdf_repaired": True})
    assert not p2t.file_damaged({"pages": [], "pdf_warnings": "bogus font ascent/descent values", "pdf_repaired": False})


def test_page_warnings_from_get_images_and_links_are_kept(kit, tmp_path, monkeypatch):
    """Warnings raised after get_text (by get_images / get_links) are collected for the page."""
    path = kit.make_pdf(tmp_path / "w.pdf", [prose(500), prose(500)])
    real = pymupdf.Page.get_links

    def noisy(self):
        pymupdf.TOOLS.mupdf_warnings()   # (no-op read) then emit a warning through MuPDF
        pymupdf.mupdf.fz_warn("cannot load link annotation (test)")
        return real(self)
    monkeypatch.setattr(pymupdf.Page, "get_links", noisy)
    paper = p2t.convert_pdf(path)
    assert all("cannot load link annotation" in p["pdf_warnings"] for p in paper["pages"])
    assert p2t.damaged_pages(paper) == [1, 2]


# --- folders ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line", ["Fig. 3 a SEM image of E. coli cells, b TEM image", "Figure 2 a, b Growth curves",
                                  "Table 1 a Strains and b primers"])
def test_panel_letter_captions_are_captions(line):
    assert p2t.ANY_CAPTION.search(f"Text\n{line}\n")
    assert not p2t.ANY_CAPTION.search("Text\nFig. 3 shows the cells\n")     # a sentence stays a sentence


def test_strict_heading_scan_is_fast():
    code = (f"import sys; sys.dont_write_bytecode = True; sys.path[:0] = [{HELPERS!r}, {SCRIPTS!r}]; import pdf_to_text as m; "
            "list(m._HeadingLike().finditer('Methods\\nThe strains were grown at 37 C overnight.\\n' * 16000))")
    try:
        subprocess.run([sys.executable, "-c", code], timeout=5, check=True, capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail("more than 5 s for 800 kB")


# =========================================================================================================
# Round 5 (converter v1.7)
# =========================================================================================================
def actualtext_pdf(path, paragraph):
    """A page whose paragraph is wrapped in /Span <</ActualText (x)>> BDC ... EMC: PyMuPDF's normal reading
    replaces the whole paragraph with 'x' (the loss seen on 67 pages of 24 real papers)."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((36, 50), "A visible title line outside the span", fontsize=9)
    page.insert_text((36, 80), paragraph, fontsize=7)
    xref = page.get_contents()[-1]
    doc.update_stream(xref, b"/Span <</ActualText (x)>> BDC\n" + doc.xref_stream(xref) + b"\nEMC\n")
    doc.save(path)
    return path


def test_actualtext_auto_recovers_a_dropped_paragraph(tmp_path):
    para = prose(1500, seed=4)
    path = actualtext_pdf(tmp_path / "a.pdf", para)
    assert len(pymupdf.open(path)[0].get_text("text").split()) < 10            # the loss is real
    paper = p2t.convert_pdf(path)
    page = paper["pages"][0]
    assert page["actualtext"] == "ignored (more text)"
    assert para.split("\n")[0] in page["text"] and page["text"].startswith("A visible title line")
    row = qa.check_paper(paper, {"title": "", "doi": "", "journal": ""})
    assert "actualtext_ignored: pages 1" in row["info_flags"]


def test_actualtext_spans_come_from_the_same_reading(tmp_path):
    path = actualtext_pdf(tmp_path / "a.pdf", prose(800, seed=5))
    page = pymupdf.open(path)[0]
    text, flags, how = p2t._page_text(page)
    spans_text = "".join(s["text"] for line in p2t._page_lines(page, flags) for s in line)
    assert how.startswith("ignored") and flags == p2t._IGNORE_ACTUALTEXT
    assert prose(800, seed=5).split()[0] in spans_text and len(spans_text.split()) > 100


@pytest.mark.parametrize("mode,expected_how,recovered", [("use", "used", False), ("ignore", "ignored", True),
                                                         ("auto", "ignored (more text)", True)])
def test_actualtext_modes(tmp_path, monkeypatch, mode, expected_how, recovered):
    monkeypatch.setattr(p2t.C, "ACTUALTEXT", mode)
    para = prose(1500, seed=6)
    page = p2t.convert_pdf(actualtext_pdf(tmp_path / "a.pdf", para))["pages"][0]
    assert page["actualtext"] == expected_how
    assert (para.split("\n")[0] in page["text"]) is recovered


def test_actualtext_auto_keeps_the_normal_reading_on_normal_pages(kit, tmp_path):
    paper = convert(kit, tmp_path, kit.standard_paper())
    assert {p["actualtext"] for p in paper["pages"]} == {"used"}


class _StubPage:
    def __init__(self, normal, ignored):
        self.normal, self.ignored = normal, ignored

    def get_text(self, mode, flags=None):
        assert mode == "text"
        return self.ignored if flags is not None else self.normal


@pytest.mark.parametrize("n_normal,n_ignored,switch", [(100, 110, False), (100, 111, True), (0, 5, False), (0, 6, True),
                                                       (1000, 1055, False), (1000, 1056, True), (50, 10, False)])
def test_actualtext_decision_threshold(monkeypatch, n_normal, n_ignored, switch):
    """'ignored' is used only with more than 5% and 5 words more than the normal reading."""
    monkeypatch.setattr(p2t.C, "ACTUALTEXT", "auto")
    page = _StubPage(" ".join(["w"] * n_normal), " ".join(["v"] * n_ignored))
    text, flags, how = p2t._page_text(page)
    assert (how == "ignored (more text)") is switch
    assert text == (page.ignored if switch else page.normal)
    assert (flags is not None) is switch


@pytest.mark.parametrize("value,ok", [("auto", True), ("use", True), ("ignore", True), ("Auto", False), ("yes", False),
                                      (True, False), ("", False)])
def test_actualtext_setting_is_validated(value, ok):
    raw = raw_settings()
    raw["conversion"]["actualtext"] = value
    if ok:
        settings_loader.check_settings(raw)
    else:
        with pytest.raises(ValueError, match='actualtext = .* should be "auto", "use" or "ignore"'):
            settings_loader.check_settings(raw)


# --- tables_without_numbers with cell lines and running headers -------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Table 1 Organisms\nE. coli\nS. aureus\nP. putida\nB. subtilis\nK. oxytoca\nL. lactis\n", 0),   # 6 text cells: a table
    ("Table 1 Organisms\nE. coli\nS. aureus\nP. putida\n", 1),                                       # 3 cells, no numbers
    ("Table 1 Organisms\nE. coli 1.5\nS. aureus 2.5\nP. putida 3.5\n", 0),                         # 3 numbers
    ("Table 1 Organisms\n" + "A long sentence of body text that is not a table cell at all.\n" * 8, 1),
])
def test_tables_without_numbers_cells_rule(text, expected):
    assert p2t.tables_without_numbers(text) == expected


def test_tables_without_numbers_ignores_running_headers():
    text = "Table 1 Organisms\nJ Microbiol Methods\nPage 4\nE. coli\nS. aureus\nP. putida\nB. subtilis\n"
    assert p2t.tables_without_numbers(text) == 0                                   # 6 short lines
    repeated = {p2t._line_key("J Microbiol Methods"), p2t._line_key("Page 4")}
    assert p2t.tables_without_numbers(text, repeated) == 1                          # only 4 real cells


# --- blank pages are still sent as images; only the empty part before a cut is skipped -----------------------
def test_blank_page_is_listed_but_empty_reference_page_is_not(kit, tmp_path):
    pages = [prose(3000, 1), "", prose(3000, 2), "References\n" + references(25), ""]
    paper = convert(kit, tmp_path, pages)
    assert paper["references_cut"] is True and paper["references_start"]["page"] == 4
    reasons = p2t.image_page_reasons(paper)
    assert reasons.get(2) == ["almost no text"]              # a blank (e.g. scanned) page before the references
    assert 4 not in reasons and 5 not in reasons             # the reference page (nothing before the cut) and after


def test_scanned_page_with_an_image_and_no_text_is_listed(kit, tmp_path):
    paper = convert(kit, tmp_path, [prose(3000, 1), "", prose(3000, 2)], images=(2,))
    assert p2t.image_page_reasons(paper)[2] == ["almost no text"]


# --- caption labels are atomic ---------------------------------------------------------------------------
@pytest.mark.parametrize("line,is_caption", [("Table 10 provides the results", False), ("Figure 12 shows the cells", False),
                                             ("Fig. 10a shows", False), ("Table 10 Results", True), ("Table 10", True),
                                             ("Figure 12 Growth", True), ("Table 1 Results", True)])
def test_atomic_caption_labels(line, is_caption):
    assert bool(p2t.ANY_CAPTION.search(f"Text\n{line}\n")) is is_caption


def test_label_is_never_shortened():
    m = p2t.TABLE_CAPTION.search("Text\nTable 10 provides\n")
    assert m is None                                         # not read as 'Table 1' + '0 provides'


# --- reference-entry starts --------------------------------------------------------------------------------
@pytest.mark.parametrize("lines,expected", [
    (["[1] Smith J. Title."], True), (["1. World Health Organization. Report."], True), (["(12) Murray C."], True),
    (["Smith, J. Title."], True), (["Smith JA, Lee M."], True), (["M. Anderson, Title."], True),
    (["J. A. Smith and K. Lee"], True), (["1", "Smith, J. Title."], True),
    (["1", "E. coli"], False), (["12"], False), (["2019"], False), (["Group A"], False), (["E. coli"], False),
    (["Raman MS"], False), (["Organism"], False), ([], False), (["95.0"], False)])
def test_entry_starts(lines, expected):
    assert p2t.entry_starts(lines) is expected


@pytest.mark.xfail(reason="BUG: (minor) on a page with two ActualText spans, one hiding a paragraph and one carrying "
                          "words the glyphs do not show, 'auto' takes the reading without ActualText and drops the second "
                          "span's words; only INFO actualtext_ignored is raised, no CHECK")
def test_actualtext_auto_does_not_drop_words_only_in_the_normal_reading(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((36, 50), "A visible title line outside the spans", fontsize=9)
    page.insert_text((36, 80), prose(1500, seed=4), fontsize=7)
    page.insert_text((36, 600), "E=mc2", fontsize=9)
    c = page.get_contents()
    doc.update_stream(c[1], b"/Span <</ActualText (x)>> BDC\n" + doc.xref_stream(c[1]) + b"\nEMC\n")
    doc.update_stream(c[2], b"/Span <</ActualText (the energy equals the mass times the speed of light squared)>> BDC\n"
                      + doc.xref_stream(c[2]) + b"\nEMC\n")
    doc.save(tmp_path / "m.pdf")
    paper = p2t.convert_pdf(tmp_path / "m.pdf")
    row = qa.check_paper(paper, {"title": "", "doi": "", "journal": ""})
    assert "speed of light" in paper["pages"][0]["text"] or "actualtext" in row["check_flags"]


# --- converter v1.8: two-letter caption labels; tables that continue onto the next page -------------------------
@pytest.mark.parametrize("line, is_caption", [("Figure EV1. Engineered swarm colonies", True), ("Figure EV12 Colonies", True),
                                              ("Table S1 Primer sequences", True), ("Fig. A1 Workflow", True),
                                              ("Figure EV1 shows the colonies", False), ("Table 10 provides", False)])
def test_caption_labels_with_one_or_two_letters(line, is_caption):
    assert bool(p2t.FIGURE_CAPTION.search(line) or p2t.TABLE_CAPTION.search(line)) is is_caption


def _page(n, text, **kw):
    base = {"page": n, "text": text, "n_chars": len(text.strip()), "n_images": 0, "table_captions": 0,
            "figure_captions": 0, "tables_without_numbers": 0, "fonts": {}, "symbol_font_chars": 0,
            "font_switch_letters": 0}
    return {**base, **kw}


def _paper(pages):
    return {"pages": pages, "fonts_with_unknown_symbols": [],
            "references_start": {"page": None, "offset": 0, "heading": ""}, "references_cut": False}


_ROWS = "\n".join(f"Strain {i}\n{90 + i / 10:.1f}\n{80 + i / 10:.1f}" for i in range(12))


def test_a_table_that_continues_onto_the_next_page_is_listed():
    pages = [_page(1, prose(800)), _page(2, prose(300) + "\nTable 2 Results per strain\n" + _ROWS, table_captions=1),
             _page(3, _ROWS + "\n" + prose(300)), _page(4, _ROWS), _page(5, prose(800))]
    got = p2t.image_page_reasons(_paper(pages))
    assert got[2] == ["table caption"]
    assert got[3] == ["table continues from the previous page"]
    assert got[4] == ["table continues from the previous page"]        # a table over three pages
    assert 5 not in got and 1 not in got


def test_number_lines_without_a_table_before_are_not_listed():
    pages = [_page(1, prose(800)), _page(2, _ROWS)]                       # no table caption on page 1
    assert p2t.image_page_reasons(_paper(pages)) == {}


def test_manuscript_line_numbers_are_not_a_table():
    numbered = "\n".join(f"{n}\n{prose(60, seed=n)}" for n in range(120, 150))
    pages = [_page(1, "Table 1 Strains\n" + _ROWS, table_captions=1), _page(2, numbered)]
    assert 2 not in p2t.image_page_reasons(_paper(pages))
    assert not p2t.table_continues(numbered)
    assert p2t.table_continues(_ROWS)


def test_reference_pages_and_algorithms_are_not_table_continuations():
    algorithm = "\n".join(f"{i}: step {i} of the loop" for i in range(1, 20))
    pages = [_page(1, "Table 1 Strains\n" + _ROWS, table_captions=1), _page(2, algorithm)]
    assert 2 not in p2t.image_page_reasons(_paper(pages))
    refs = [_page(1, "Table 1 Strains\n" + _ROWS, table_captions=1), _page(2, _ROWS)]
    paper = _paper(refs)
    paper["references_start"] = {"page": 2, "offset": 0, "heading": "References"}   # a kept (not cut) reference list
    assert 2 not in p2t.image_page_reasons(paper)
