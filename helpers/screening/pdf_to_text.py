"""Step 1a: convert each PDF into page-tagged text (done once, reused for screening and extraction).

Input : PDF_DIR/<RecordID>.pdf (read-only).
Output: TEXT_DIR/<RecordID>.json        for the code: each page's text and counts, where the reference
                                        list starts and whether it is cut, the source file and checksum
        TEXT_DIR/<RecordID>.md          the same text for a person, with "=== PAGE n ===" markers and a
                                        marker where the text sent to the models stops
        TEXT_DIR/<RecordID>.error.json  only when the PDF could not be converted (then no .json/.md)

Text: the PDF's text layer (PyMuPDF; no OCR, nothing summarised or rewritten), with these changes, each
of which can be switched off in config.toml:
  - raised, smaller text (superscripts) is written as ^{...} ("10^{6}", "EfficientDet-D2^{55}"), so that
    it does not merge with the text before it ("106", "EfficientDet-D255");
  - control codes (symbols whose font does not say what they are) become the standard "unknown
    character" mark (U+FFFD), so the position of the lost symbol stays visible;
  - invisible formatting characters are removed; a soft hyphen at the end of a line, followed by a
    lower-case letter, joins the two halves of the word;
  - typographic ligatures are split (U+FB01 -> "fi").
Removing the ^{ } markers gives back the PDF's text exactly (apart from the clean-ups above).

Symbols: many PDFs do not say which symbol a maths/symbol-font character is. The text then shows the
unknown mark, or a wrong but normal-looking character ("µL" as "mL", "+" as "þ"). This cannot be
repaired reliably from the text (fonts differ between papers), so the converter records the signs of
it per page, and image_page_reasons() lists the pages whose content must be read from the page image
at the extraction step (tables, figures, unreliable symbols).

Reference list: removed from the text sent to the models only when everything after the reference
heading looks like a reference list. If a table or figure caption, a back-matter heading, running
text, or a long stretch without any reference marker comes after the heading, the whole text is kept
and the reasons are recorded. Keeping references by mistake only costs tokens; cutting content by
mistake would lose it, so every rule errs towards keeping.

Tables: kept as plain text, in reading order (one cell per line). Automatic table detection was tested
(PyMuPDF find_tables, 10 Nov 2026) and rejected: it reported "tables" in article-info boxes and in
two-column body text, and fused words across cells, while the plain text kept every value. Pages with
tables are sent as page images at extraction, where layout matters.

What this step cannot recover is flagged by pdf_quality_check.py, not hidden.
"""
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

import settings_loader
from settings_loader import PIPELINE_DIR, config_section, load_config, read_config_file

C = load_config()   # all settings come from input/settings/config.toml
SETTINGS = config_section("conversion")   # recorded in every output
# fingerprint of the code that makes the text: any change re-converts the papers, even if
# converter_version was not bumped
CODE_FINGERPRINT = hashlib.sha256(Path(__file__).read_bytes() + Path(settings_loader.__file__).read_bytes()).hexdigest()[:16]
_CONFIG_FILE_AT_IMPORT = read_config_file()


def assert_settings_unchanged():
    """Stop with a clear message if config.toml was edited after these scripts were loaded."""
    if read_config_file() != _CONFIG_FILE_AT_IMPORT:
        raise RuntimeError("input/settings/config.toml was changed after the pipeline scripts were loaded. "
                           "Restart the notebook kernel and run the cells again, so the new settings are used.")


def _alternatives(words):
    """Regex alternatives for a word list, longest first (so "figure" is tried before "fig").
    An empty list gives a pattern that never matches."""
    words = [w for w in words if w]
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) if words else "(?!)"


# --- patterns built from the settings --------------------------------------------------------------
_SP = r"[^\S\n]*+"                             # spaces/tabs, never a line break (so every pattern stays on one line); possessive, so long runs of spaces cannot make matching slow
_LABEL = r"(?:\d++|[a-z]{1,2}+\.?\d++|[ivxlc]++\b)(?!\d)"   # 3 | S1, A1, B.2, EV1 | IV (possessive: "Table 10" is never read as "Table 1")
_CAPTION_PREFIX = rf"(?:(?:{_alternatives(C.CAPTION_PREFIX_WORDS)}){_SP})?"   # "Supplementary Table 1"


def _caption(words):
    """A caption line: the word and a label, but NOT a sentence that goes on with a word of two or more
    small letters ("Table 3 displays…", "Figure 2C) shows…" are body text; "Fig. 3 a SEM image…" with a
    panel letter, and "Table 3 continued", are captions)."""
    return re.compile(rf"^{_SP}{_CAPTION_PREFIX}(?:{_alternatives(words)}){_SP}{_LABEL}"
                      rf"(?![A-Za-z]?\)?[^\S\n]+(?!continued|cont\b|contd)(?-i:[a-z]{{2,}}))", re.I | re.M)


FIGURE_CAPTION = _caption(C.FIGURE_CAPTION_WORDS)
TABLE_CAPTION = _caption(C.TABLE_CAPTION_WORDS)
ANY_CAPTION = _caption(tuple(C.FIGURE_CAPTION_WORDS) + tuple(C.TABLE_CAPTION_WORDS) + tuple(C.OTHER_CAPTION_WORDS))

# optional symbol ("■") and/or section number ("7.", "7.1", "VII.") before a heading
_HEADING_PREFIX = rf"(?:[^\w\s]{{1,3}}{_SP})?(?:(?:\d{{1,2}}(?:\.\d{{1,2}})*\.?|[ivxlc]{{1,6}}\.){_SP})?"
# matched on a line with any ^{ } superscript markers removed (some PDFs print headings in small capitals
# that look raised)
REFERENCE_HEADING = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.REFERENCE_HEADINGS)}){_SP}:?{_SP}$", re.I | re.M)
BACK_MATTER = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.BACK_MATTER_HEADINGS)})", re.I | re.M)
# words that also start lines inside reference lists: only on heading-like lines (see heading_like())
BACK_MATTER_STRICT = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.BACK_MATTER_HEADINGS_STRICT)})", re.I | re.M)
# what (almost) every reference entry contains: a year, "et al", a DOI, a web address or a "[n]" number
REFERENCE_MARKER = re.compile(r"\b(?:1[89]|20)\d{2}[a-z]?\b|\bet al\b|\bdoi\b|https?://|www\.|\[\d+\]", re.I)
# how a reference entry starts: a number with text after it ("[1] Smith", "(1) Murray", "1. World Health"),
# or an author ("Smith, J.", "Smith JA,", "M. Anderson"); a number alone on its line counts only if an author line follows
_ENTRY_NUMBER = r"(?:\(\d{1,3}\)|\[\d{1,3}\]|\d{1,3}\.)"
NUMBERED_ENTRY = re.compile(rf"^\s*{_ENTRY_NUMBER}\s+\S")
LONE_ENTRY_NUMBER = re.compile(r"^\s*(?:\(\d{1,3}\)|\[\d{1,3}\]|\d{1,3}\.?)\s*$")
AUTHOR_START = re.compile(r"^\s*(?:[A-Z][\w'’\-]+(?:,\s*[A-Z]|\s+[A-Z]{1,3}[.,])"     # "Smith, J." / "Smith JA,"
                          r"|[A-Z]\.(?:\s?[A-Z]\.)*\s?[A-Z][\w'’\-]+)")                 # "M. Anderson" / "J. A. Smith"


def entry_starts(lines):
    """Does the first of these lines start a reference entry? (lines: the next non-empty lines)"""
    if not lines:
        return False
    if NUMBERED_ENTRY.match(lines[0]) or AUTHOR_START.match(lines[0]):
        return True
    return bool(LONE_ENTRY_NUMBER.match(lines[0])) and len(lines) > 1 and bool(AUTHOR_START.match(lines[1]))
WORD = re.compile(r"[^\W\d_]+")
PROSE_WORDS = frozenset(w.lower() for w in C.PROSE_WORDS)
BOILERPLATE = re.compile(_alternatives([w.lower() for w in C.BOILERPLATE_PHRASES]))
SYMBOL_FONT = re.compile(_alternatives([w.lower() for w in C.SYMBOL_FONT_NAME_PARTS]))
HARMLESS_WARNING = re.compile(_alternatives([w.lower() for w in C.HARMLESS_WARNING_WORDS]))
TEXT_LOSS_WARNING = re.compile(_alternatives([w.lower() for w in C.TEXT_LOSS_WARNING_WORDS]))
PLACEHOLDER = re.compile(_alternatives([re.sub(r"\s", "", w.lower()) for w in C.PLACEHOLDER_MARKERS]))
SUPERSCRIPT_MARK = re.compile(r"\^\{|\}")   # to look at a line without the markers (headings only)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

# --- text clean-up ----------------------------------------------------------------------------------
UNKNOWN_CHAR = "\ufffd"   # the standard "unknown character" mark
_CONTROL = re.compile("[\\x00-\\x08\\x0b-\\x1f\\x7f-\\x9f]")          # control codes, except tab and line break
_SOFT_HYPHEN_AT_LINE_END = re.compile("\\u00ad[^\\S\\n]*\\n[^\\S\\n]*(?=.)")
_INVISIBLE = re.compile("[\\u00ad\\u200b\\u2060\\ufeff\\ufffe\\uffff]")  # soft hyphen, zero-width space, word joiner, byte-order mark, non-characters
_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"}
_LIGATURE_TABLE = str.maketrans(_LIGATURES)

# --- text-quality patterns (shared with pdf_quality_check.py) ---------------------------------------
# unknown symbol: the unknown mark, an unmapped glyph code "(cid:12)", or a private-use character
UNKNOWN_SYMBOL = re.compile("[\\ufffd\\ue000-\\uf8ff]|\\(cid:\\d+\\)")
# a symbol inside a word ("Arti¯cial", "e±cient"): a sign of a broken font encoding.
# Latin-1 signs (U+00A1-U+00BF), except those that occur inside real words: ª µ · º
_SIGN = "\\ufffd\\u00a1-\\u00a9\\u00ab-\\u00b4\\u00b6\\u00b8\\u00b9\\u00bb-\\u00bf"
SYMBOL_IN_WORD = re.compile(rf"\b[^\W\d_]+[{_SIGN}][^\W\d_]+\b")
# the same, or one digit inside a word ("Characteriza7on"); some real names match too ("YOLOv5s"), so
# this is only used as a share of all words
GARBLED_WORD = re.compile(rf"\b[^\W\d_]+(?:\d|[{_SIGN}])[^\W\d_]+\b")


def clean_text(text):
    """Apply the clean-ups switched on in config.toml. Returns (text, counts of each change)."""
    counts = {"control_replaced": 0, "control_codes": {}, "invisible_removed": 0, "ligatures_split": 0}
    if C.REPLACE_CONTROL_CHARACTERS:
        codes = Counter(f"U+{ord(ch):04X}" for ch in _CONTROL.findall(text))
        counts["control_codes"] = dict(sorted(codes.items()))
        text, counts["control_replaced"] = _CONTROL.subn(UNKNOWN_CHAR, text)
    if C.REMOVE_INVISIBLE_FORMATTING:
        n_joined = 0

        def join(m):
            """Join the two halves of a hyphenated word if the next line continues it (a small letter, or
            the word is an identifier such as "silva_nr99_v138.1_w-Species"); otherwise keep the hyphen
            visible, as printed, and keep the line break."""
            nonlocal n_joined
            n_joined += 1
            word = re.search(r"\S*$", text[: m.start()]).group()
            nxt = text[m.end()]
            if nxt.islower() or (nxt.isalnum() and re.search(r"[_\d.]", word)):
                return ""
            return m.group().replace("\u00ad", "-")
        text = _SOFT_HYPHEN_AT_LINE_END.sub(join, text)
        text, n_removed = _INVISIBLE.subn("", text)
        counts["invisible_removed"] = n_joined + n_removed
    if C.SPLIT_LIGATURES:
        counts["ligatures_split"] = sum(text.count(ch) for ch in _LIGATURES)
        text = text.translate(_LIGATURE_TABLE)
    return text, counts


# --- span information from PyMuPDF (superscripts, fonts) --------------------------------------------
def _font_name(font):
    """Font name without the subset tag ("ABCDEF+") and without a "+suffix"."""
    return re.sub(r"\+.*$", "", re.sub(r"^[A-Z]{6}\+", "", font))


_IGNORE_ACTUALTEXT = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_IGNORE_ACTUALTEXT


def _page_text(page):
    """(text, flags, how) for a page. PyMuPDF normally uses the PDF's "ActualText" (replacement text,
    e.g. for hyphenated words). In some PDFs this drops whole paragraphs, so with actualtext = "auto" the
    page is also read without it, and that reading is used if it holds clearly more words (more than
    5% and 5 words); "use" / "ignore" force one mode."""
    default = page.get_text("text")
    if C.ACTUALTEXT == "use":
        return default, None, "used"
    ignored = page.get_text("text", flags=_IGNORE_ACTUALTEXT)
    if C.ACTUALTEXT == "ignore":
        return ignored, _IGNORE_ACTUALTEXT, "ignored"
    n_default, n_ignored = len(default.split()), len(ignored.split())
    if n_ignored > n_default * 1.05 + 5:
        return ignored, _IGNORE_ACTUALTEXT, "ignored (more text)"
    return default, None, "used"


def letters_only_in(first, second, min_run=12):
    """Letters/digits of `first` missing from `second` in runs of at least min_run characters (spaces,
    hyphens and punctuation ignored; equation placeholders not counted). Used to check that reading a
    page without ActualText did not drop words that only the normal reading had."""
    import difflib
    sq = lambda t: re.sub(r"[^0-9a-z]", "", t.lower())
    a, b = sq(first), sq(second)
    runs = [a[i1:i2] for op, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if op in ("delete", "replace") and i2 - i1 >= min_run]
    placeholders = [re.sub(r"[^0-9a-z]", "", w.lower()) for w in C.PLACEHOLDER_MARKERS]
    return sum(len(r) for r in runs if not any(ph and ph in r for ph in placeholders))


def _page_lines(page, flags=None):
    """[[span, ...] per line] in the same order as page.get_text('text', flags); each span is a dict with
    text, flags, font, size, baseline (y of its origin) and whether the line is horizontal."""
    lines = []
    for block in (page.get_text("dict", flags=flags) if flags is not None else page.get_text("dict"))["blocks"]:
        for line in block.get("lines", []):
            horizontal = abs(line["dir"][1]) < 0.01 and line["dir"][0] > 0
            lines.append([{"text": s["text"], "flags": s["flags"], "font": s["font"], "size": s["size"],
                           "baseline": s["origin"][1], "horizontal": horizontal} for s in line["spans"]])
    return lines


_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def _is_superscript(spans, i):
    """Is span i raised, smaller text? It is compared with the line's main text (the largest span with
    letters or digits that is not itself flagged as superscript; so a symbol such as "■" next to a
    heading does not count). Its font must be at most superscript_max_size times that size, and its
    baseline must be higher by superscript_min_raise times that size (half of that if PyMuPDF flags it
    as superscript). Subscripts (lower baseline) and text on rotated lines are never marked."""
    s = spans[i]
    if not s["text"].strip() or not s.get("horizontal", True):   # rotated text (e.g. a turned table): never marked
        return False
    plain = [x for j, x in enumerate(spans) if j != i and _LETTER_OR_DIGIT.search(x["text"]) and not x["flags"] & 1]
    if not plain:
        return False
    n = max(plain, key=lambda x: x["size"])   # the line's main text: its largest plain span
    raise_needed = (C.SUPERSCRIPT_MIN_RAISE / 2 if s["flags"] & 1 else C.SUPERSCRIPT_MIN_RAISE) * n["size"]
    return s["size"] <= C.SUPERSCRIPT_MAX_SIZE * n["size"] and n["baseline"] - s["baseline"] >= raise_needed


def mark_superscripts(text, lines, slack=3, open_mark="^{", close_mark="}"):
    """Write superscript spans as ^{...} inside the page text. Returns (text, number marked).

    Each span is looked up in order in the page text, where the previous one ended (within `slack`
    characters, e.g. a line break). If it is not found there, a longer span (6+ characters) may be
    found further on, and the search continues from it; a span that is not found is left unmarked.
    The text itself is never changed: removing the markers gives back exactly the input. Superscript
    pieces that touch are merged ("^{1,}^{2}" -> "^{1,2}")."""
    segments = []   # [is_superscript, text]

    def add(is_sup, s):
        if not s:
            return
        if segments and segments[-1][0] == is_sup:
            segments[-1][1] += s
        else:
            segments.append([is_sup, s])

    cur = 0
    for spans in lines:
        for k, span in enumerate(spans):
            t = span["text"]
            if not t:
                continue
            i = text.find(t, cur)
            if i < 0 or (i - cur > slack and len(t.strip()) < 6):
                continue
            add(False, text[cur:i])
            if _is_superscript(spans, k):
                add(False, t[: len(t) - len(t.lstrip())])
                add(True, t.strip())
                add(False, t[len(t.rstrip()):])
            else:
                add(False, t)
            cur = i + len(t)
    add(False, text[cur:])
    marked = "".join(open_mark + s + close_mark if sup else s for sup, s in segments)
    return marked, sum(1 for sup, _ in segments if sup)


def page_font_signals(lines):
    """Per-page font information:
    fonts               {font name: visible characters}
    symbol_font_chars   visible characters from symbol/maths fonts (symbol_font_name_parts)
    symbol_fonts        those font names
    font_switch_letters 1-2 plain letters in another font inside a word ("50 [m]L", where the PDF shows
                        "µL"): a symbol that the PDF reports as a normal letter
    fonts_with_unknown  fonts whose text here contains control codes or private-use characters"""
    fonts, unknown, sym_fonts = Counter(), set(), set()
    n_sym = switches = 0
    for spans in lines:
        visible = [s for s in spans if s["text"]]
        for k, s in enumerate(visible):
            name = _font_name(s["font"])
            n = len(re.sub(r"\s", "", s["text"]))
            if not n:
                continue
            fonts[name] += n
            if SYMBOL_FONT.search(name.lower()):
                n_sym += n
                sym_fonts.add(name)
            if _CONTROL.search(s["text"]) or re.search("[\\ue000-\\uf8ff]", s["text"]):
                unknown.add(name)
            if 0 < k < len(visible) - 1 and re.fullmatch(r"[A-Za-z]{1,2}", s["text"].strip()) and not s["flags"] & 1:
                prev, nxt = visible[k - 1], visible[k + 1]
                if name not in (_font_name(prev["font"]), _font_name(nxt["font"])) and (
                        (not s["text"].endswith(" ") and re.match(r"[^\W\d_]", nxt["text"]))
                        or (not s["text"].startswith(" ") and re.search(r"[^\W\d_]$", prev["text"]))):
                    switches += 1
    return {"fonts": dict(fonts.most_common()), "symbol_font_chars": n_sym, "symbol_fonts": sorted(sym_fonts),
            "font_switch_letters": switches, "fonts_with_unknown": sorted(unknown)}


def tables_without_numbers(text, repeated=frozenset()):
    """Number of table captions on a page that are not followed by a table in the text: fewer than 6
    short, cell-like lines (at most 30 characters, not running headers/footers) and fewer than 3 numbers
    in them, before the next caption, within 800 characters. The table itself is then probably a
    picture, so its values are not in the text."""
    caps = list(TABLE_CAPTION.finditer(text))
    starts = [m.start() for m in ANY_CAPTION.finditer(text)]
    n = 0
    for m in caps:
        line_end = text.find("\n", m.end())
        a = len(text) if line_end < 0 else line_end
        nxt = min([s for s in starts if s > m.start()] + [len(text)])
        cells = [l for l in text[a: min(nxt, a + 800)].split("\n")
                 if l.strip() and len(l.strip()) <= 30 and _line_key(l) not in repeated]
        if len(cells) < 6 and sum(len(NUMBER.findall(l)) for l in cells) < 3:
            n += 1
    return n


# --- reference list ---------------------------------------------------------------------------------
def _first_non_space(text, n):
    """The start of text that holds n non-space characters."""
    count = 0
    for i, ch in enumerate(text):
        if not ch.isspace():
            count += 1
            if count > n:
                return text[:i]
    return text


def _lines_with_offsets(text):
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


def find_reference_start(pages, rejected=None):
    """Return (page, char_offset_in_page, heading_text) of the reference-list heading, or (None, None, None).

    Takes the LAST matching heading that lies after REFERENCE_MIN_POSITION of all characters, so a word
    "References" early in the paper is not mistaken for the reference list. A candidate is not used if
    it looks like a table's column header (a table caption comes before it with no reference entry in
    between, and the next line does not start like a reference entry), or if nothing reference-like follows (an entry
    start such as "[1]" or "Surname, A.", or within reference_max_gap_chars characters a year, "et al",
    DOI, web address or [n]).
    Rejected candidates are appended to `rejected` (a list), if given.
    """
    total = sum(len(p["text"]) for p in pages) or 1
    found, seen = (None, None, None), 0
    for idx, p in enumerate(pages):
        text = p["text"]
        for off, line in _lines_with_offsets(text):
            plain = SUPERSCRIPT_MARK.sub("", line)
            if not REFERENCE_HEADING.match(plain) or (seen + off) / total < C.REFERENCE_MIN_POSITION:
                continue
            before = (pages[idx - 1]["text"][-400:] if idx else "") + "\n" + text[:off]
            after = text[off + len(line):] + "\n" + (pages[idx + 1]["text"] if idx + 1 < len(pages) else "")
            next_lines = [SUPERSCRIPT_MARK.sub("", l) for l in after.split("\n") if l.strip()][:2]
            entry_follows = entry_starts(next_lines)
            if _after_table_caption(pages, idx, off) and not entry_follows:
                why = "a table's column header (after a table caption, and no reference entry follows)"
            elif not (entry_follows or REFERENCE_MARKER.search(_first_non_space(after, C.REFERENCE_MAX_GAP_CHARS))):
                why = "nothing reference-like follows"
            else:
                found = (p["page"], off, line.strip())
                continue
            if rejected is not None:
                rejected.append({"page": p["page"], "offset": off, "line": line.strip(), "why": why})
        seen += len(text) + 1
    return found


def _line_key(line):
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def _edge_lines(text):
    """(index, line) of the first and last HEADER_FOOTER_LINES non-empty lines of a page."""
    lines = [(i, l) for i, l in enumerate(text.split("\n")) if l.strip()]
    n = C.HEADER_FOOTER_LINES
    return lines[:n] + lines[n:][-n:]


def repeated_lines(pages):
    """Running headers/footers: lines (numbers ignored) that sit among the first or last lines of a page
    on at least half of the pages, and on 3 or more."""
    if len(pages) < 3:
        return set()
    seen = Counter()
    for p in pages:
        seen.update({_line_key(l) for _, l in _edge_lines(p["text"])})
    need = max(3, len(pages) / 2)
    return {k for k, n in seen.items() if n >= need}


def heading_like(line):
    """True for a line that looks like a section heading rather than part of a reference entry: it
    starts with a capital letter, has no reference marker and no digits after its number, is short and
    does not end with , or ;."""
    line = line.strip()
    letters = re.sub(r"^[^\w]*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)?[^\w]*", "", line)
    return (bool(letters) and letters[0].isupper() and len(line) <= C.HEADING_MAX_CHARS
            and not REFERENCE_MARKER.search(line) and not re.search(r"\d", letters) and not line.endswith((",", ";")))


def _protected(line):
    """Captions and headings are never treated as running headers ("Table 3" and "Table 4" share a key)."""
    plain = SUPERSCRIPT_MARK.sub("", line)
    return bool(ANY_CAPTION.match(plain) or BACK_MATTER.match(plain) or REFERENCE_HEADING.match(plain)
                or (BACK_MATTER_STRICT.match(plain) and heading_like(plain)))


def _text_after_heading(pages, ref_page, ref_offset):
    """[(page, text)] for everything after the reference heading line, without running headers/footers."""
    repeated = repeated_lines(pages)
    parts = []
    for p in pages:
        if p["page"] < ref_page:
            continue
        lines = p["text"].split("\n")
        edge = {i for i, l in _edge_lines(p["text"]) if _line_key(l) in repeated and not _protected(l)}
        first = p["text"][:ref_offset].count("\n") + 1 if p["page"] == ref_page else 0   # skip up to the heading line
        parts.append((p["page"], "\n".join(l for i, l in enumerate(lines) if i >= first and i not in edge)))
    return parts


def _after_table_caption(pages, idx, off):
    """True if a table caption comes before position `off` of page `idx` (on that page, or within
    table_header_window_chars at the end of the previous page) with no line between them that starts
    like a reference entry: a "References" line there is probably a table's column header."""
    text = pages[idx]["text"][:off]
    caps = list(TABLE_CAPTION.finditer(text))
    if not caps and idx:
        text = pages[idx - 1]["text"][-C.TABLE_HEADER_WINDOW_CHARS:] + "\n" + text
        caps = list(TABLE_CAPTION.finditer(text))
    if not caps:
        return False
    between = [SUPERSCRIPT_MARK.sub("", l) for l in text[caps[-1].end():].split("\n")[1:] if l.strip()]   # after the caption line
    return not any(entry_starts(between[k:k + 2]) for k in range(len(between)))


def _neighbour(text, pos, direction):
    """The nearest non-empty line before (direction -1, pos = start of a line) or after (+1, pos = end of
    a line) a position, found without splitting the whole text."""
    if direction < 0:
        end = pos - 1
        while end > 0:
            start = text.rfind("\n", 0, end) + 1
            if text[start:end].strip():
                return text[start:end]
            end = start - 1
        return ""
    start = pos + 1
    while start < len(text):
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        if text[start:end].strip():
            return text[start:end]
        start = end + 1
    return ""


def _lone_word(line):
    """A line holding one word without final punctuation (part of a line printed word by word)."""
    line = line.strip()
    return bool(line) and " " not in line and not line.endswith((".", ",", ";", ":")) and not REFERENCE_MARKER.search(line)


class _HeadingLike:
    """BACK_MATTER_STRICT, but only matches on heading-like lines that are not one word of a line printed
    word by word (same finditer interface)."""
    def finditer(self, text):
        for m in BACK_MATTER_STRICT.finditer(text):
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.start())
            line_end = len(text) if line_end < 0 else line_end
            if heading_like(text[line_start:line_end]) and not (_lone_word(_neighbour(text, line_start, -1))
                                                                 or _lone_word(_neighbour(text, line_end, +1))):
                yield m


def reasons_to_keep_references(pages, ref_page, ref_offset):
    """Why the text after the reference heading may hold more than references (empty list = only references)."""
    parts = _text_after_heading(pages, ref_page, ref_offset)
    by_page = dict(parts)
    reasons = []
    for label, patterns in (("table/figure caption", [ANY_CAPTION]), ("back-matter heading", [BACK_MATTER, _HeadingLike()])):
        hits = sorted(((page, m) for page, text in parts for pattern in patterns for m in pattern.finditer(text)),
                      key=lambda h: (h[0], h[1].start()))
        if hits:
            first_page, first = hits[0]
            line = by_page[first_page][first.start():].split("\n", 1)[0].strip()
            reasons.append(f"{label} on {_pages(sorted({p for p, _ in hits}))} ({len(hits)}×, first: '{_short(line)}')")
    joined = "\n".join(t for _, t in parts)
    # 1. a long stretch without a reference marker (counted in non-space characters; it may cross pages)
    longest, at = 0, 0
    cuts = [0] + [m.start() for m in REFERENCE_MARKER.finditer(joined)] + [len(joined)]
    for a, b in zip(cuts, cuts[1:]):
        n = len(re.sub(r"\s", "", joined[a:b]))
        if n > longest:
            longest, at = n, a
    if longest > C.REFERENCE_MAX_GAP_CHARS:
        reasons.append(f"{longest} characters without a reference marker from page {_page_of(parts, at)} ('{_short(joined[at:])}')")
    # 2. running text: many words like "we", "is", "which" in a stretch of words (reference lists have few).
    #    Stretches with publisher boilerplate (licence, publisher's note) are skipped.
    words = [(m.group().lower(), m.start(), m.end()) for m in WORD.finditer(joined)]
    size = C.PROSE_WINDOW_WORDS
    starts = list(range(0, max(1, len(words) - size + 1), max(1, size // 4)))
    if len(words) > size:
        starts.append(len(words) - size)   # the last stretch, ending at the last word
    best, best_at = 0, 0
    for i in starts:
        window = words[i:i + size]
        if not window or BOILERPLATE.search(" ".join(joined[window[0][1]:window[-1][2]].lower().split())):
            continue
        n = sum(w in PROSE_WORDS for w, _, _ in window)
        if n > best:
            best, best_at = n, i
    if best > C.REFERENCE_MAX_PROSE_WORDS:
        pos = words[best_at][1]
        reasons.append(f"running text ({best} of {min(size, len(words))} words are words like 'we', 'is', 'which') "
                       f"from page {_page_of(parts, pos)} ('{_short(joined[pos:])}')")
    return reasons


def _pages(pages):
    return ("page " if len(pages) == 1 else "pages ") + ", ".join(map(str, pages))


def _page_of(parts, offset):
    """Page number of a character offset in the joined text of parts."""
    pos = 0
    for page, text in parts:
        pos += len(text) + 1
        if offset < pos:
            return page
    return parts[-1][0] if parts else None


def _rel(path):
    """Path relative to the pipeline folder (absolute if that is not possible, e.g. another drive)."""
    try:
        return os.path.relpath(Path(path).resolve(), PIPELINE_DIR)
    except ValueError:
        return str(Path(path).resolve())


def _short(s, n=40):
    s = " ".join(s.split()).replace(";", ",").replace("'", "’")
    return s if len(s) <= n else s[:n] + "…"


# --- input files ------------------------------------------------------------------------------------
def _pdf_files(folder, must_exist=False, setting=""):
    """{record ID: [paths]} for the PDF files in a folder (the extension in any letter case: .pdf, .PDF).
    More than one path means two files for one record (e.g. "A.pdf" and "A.PDF")."""
    if not folder:
        return {}
    folder = Path(folder)
    if not folder.is_dir():
        if must_exist:
            raise FileNotFoundError(f"PDF folder not found: {folder} (setting {setting} in config.toml)")
        return {}
    files = {}
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix.lower() == ".pdf":
            files.setdefault(f.stem, []).append(f)
    return files


def source_pdf(record_id, pdf_dir=None):
    """The PDF to convert for a record, in the PDF folder. The path may not exist (then the conversion reports
    "PDF file not found")."""
    found = _pdf_files(pdf_dir or C.PDF_DIR).get(record_id)
    return found[0] if found else Path(pdf_dir or C.PDF_DIR) / f"{record_id}.pdf"


def _two_files(record_id, pdf_dir=None):
    """Names of the files if the PDF folder holds two files for this record (e.g. "A.pdf" and "A.PDF"), else None."""
    paths = _pdf_files(pdf_dir or C.PDF_DIR).get(record_id, [])
    return ", ".join(p.name for p in paths) if len(paths) > 1 else None


def list_pdf_ids(pdf_dir=None):
    """Record IDs of all PDFs in the PDF folder, sorted. Raises an error if the folder does not exist (e.g. a typo
    in the setting)."""
    return sorted(_pdf_files(pdf_dir or C.PDF_DIR, must_exist=True, setting="pdf_dir"))


# --- conversion ---------------------------------------------------------------------------------------
def _pymupdf_version():
    return getattr(pymupdf, "__version__", str(pymupdf.version))


def convert_pdf(pdf_path, record_id=None):
    """Convert one PDF into a dict (see module docstring). Writes nothing. Raises ValueError for PDFs
    that cannot be read (not a PDF, damaged beyond repair, password-protected, no pages)."""
    pdf_path = Path(pdf_path)
    record_id = record_id or pdf_path.stem
    data = pdf_path.read_bytes()
    if b"%PDF" not in data[:1024]:
        raise ValueError("not a PDF file (it does not start like a PDF; it may be a web page or an image saved with a .pdf name)")
    pymupdf.TOOLS.reset_mupdf_warnings()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ValueError(f"cannot open as PDF ({type(e).__name__}: {e})") from None
    with doc:
        if not doc.is_pdf:
            raise ValueError("not a PDF file (PyMuPDF reads it as another format)")
        if doc.needs_pass:
            raise ValueError("the PDF is password-protected")
        if doc.page_count == 0:
            raise ValueError("the PDF has no pages")
        open_warnings = pymupdf.TOOLS.mupdf_warnings()
        pages, uris = [], set()
        for i in range(1, doc.page_count + 1):
            pymupdf.TOOLS.reset_mupdf_warnings()   # before loading the page, so load warnings are kept too
            page = doc[i - 1]
            raw, flags, actualtext = _page_text(page)
            lost_letters = letters_only_in(page.get_text("text"), raw) if flags is not None else 0
            lines = _page_lines(page, flags)
            n_images = len(page.get_images(full=True))
            page_uris = [link["uri"] for link in page.get_links() if link.get("uri")]
            warnings = pymupdf.TOOLS.mupdf_warnings()
            n_sup = 0
            if C.MARK_SUPERSCRIPTS:
                raw, n_sup = mark_superscripts(raw, lines)
            text, counts = clean_text(raw)
            pages.append({
                "page": i,
                "text": text,
                "n_chars": len(text.strip()),
                "n_images": n_images,
                "figure_captions": len(FIGURE_CAPTION.findall(text)),
                "table_captions": len(TABLE_CAPTION.findall(text)),

                "superscripts_marked": n_sup,
                "actualtext": actualtext,
                "actualtext_lost_letters": lost_letters,
                **page_font_signals(lines),
                **counts,
                "pdf_warnings": warnings[:20000],
            })
            uris.update(page_uris)
        metadata = {k: v for k, v in (doc.metadata or {}).items() if v}
        repaired = bool(doc.is_repaired)
    unknown_fonts = sorted({f for p in pages for f in p["fonts_with_unknown"]})
    repeated = repeated_lines(pages)
    for p in pages:
        p["tables_without_numbers"] = tables_without_numbers(p["text"], repeated)
    rejected = []
    ref_page, ref_offset, heading = find_reference_start(pages, rejected)
    keep_reasons = []
    if ref_page is not None:
        keep_reasons = reasons_to_keep_references(pages, ref_page, ref_offset)
        later = [r for r in rejected if (r["page"], r["offset"]) > (ref_page, ref_offset)]
        if later:
            keep_reasons.append(f"a rejected 'References' line comes after the heading (page {later[0]['page']})")
    cut = bool(C.CUT_REFERENCES and ref_page is not None and not keep_reasons)
    if ref_page is None:
        keep_reasons = (["no usable reference heading (" + "; ".join(f"'{r['line']}' on page {r['page']}: {r['why']}" for r in rejected) + ")"]
                        if rejected else ["no reference heading found"])
    elif not C.CUT_REFERENCES:
        keep_reasons = ["cut_references is switched off"] + keep_reasons
    return {
        "record_id": record_id,
        "source_file": _rel(pdf_path),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "n_pages": len(pages),
        "references_start": {"page": ref_page, "offset": ref_offset, "heading": heading},
        "references_cut": cut,
        "references_kept_because": [] if cut else keep_reasons,
        "reference_headings_rejected": [f"'{r['line']}' on page {r['page']}: {r['why']}" for r in rejected],
        "fonts_with_unknown_symbols": unknown_fonts,
        "pdf_repaired": repaired,
        "pdf_warnings": open_warnings[:20000],
        "pdf_metadata": metadata,
        "link_uris": sorted(uris)[:500],
        "pages": pages,
        "converter_version": C.CONVERTER_VERSION,
        "converter_code": CODE_FINGERPRINT,
        "conversion_settings": SETTINGS,
        "pymupdf_version": _pymupdf_version(),
        "converted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _serious(warnings):
    """Warning lines that are neither on the harmless list nor about possibly lost text."""
    return [l for l in warnings.lower().splitlines()
            if l.strip() and not HARMLESS_WARNING.search(l) and not TEXT_LOSS_WARNING.search(l)]


def damaged_pages(paper):
    """Pages with a PyMuPDF warning that is not known to be harmless (harmless_warning_words): the page
    may be damaged. Unknown warnings count as damage, so a new kind of problem is never silent."""
    return [p["page"] for p in paper["pages"] if _serious(p.get("pdf_warnings", ""))]


def file_damaged(paper):
    """True if PyMuPDF repaired the file, or warned about it (not about a page) with a serious warning."""
    return bool(paper.get("pdf_repaired")) or bool(_serious(paper.get("pdf_warnings", "")))


def text_loss_pages(paper):
    """Pages where PyMuPDF warned that some text may be lost or misplaced (text_loss_warning_words)."""
    return [p["page"] for p in paper["pages"] if TEXT_LOSS_WARNING.search(p.get("pdf_warnings", "").lower())]


MODEL_TEXT_ENDS = ">>> The text sent to the models ends here; the reference list below is not sent. <<<"


def paper_text(paper, include_references=False, mark_cut=False):
    """Build the page-tagged text. Each page starts with '=== PAGE n ==='.

    include_references=False (default): the text sent to the AI models. When the paper's reference list
        is cut (paper["references_cut"]), the text stops at the reference heading, marked
        '[REFERENCE LIST REMOVED ...]'.
    include_references=True: the whole text; with mark_cut=True a marker line shows where the models'
        text stops (used for the .md file).
    """
    rs = paper["references_start"]
    cut = paper.get("references_cut", False) and rs["page"] is not None
    last_page = paper["pages"][-1]["page"] if paper["pages"] else None
    parts = []
    for p in paper["pages"]:
        text = p["text"]
        if cut and p["page"] == rs["page"]:
            if not include_references:
                removed = f"pages {rs['page']}–{last_page}" if last_page != rs["page"] else f"page {rs['page']}"
                text = text[:rs["offset"]] + f"\n[REFERENCE LIST REMOVED: from here to the end of the paper, {removed}]"
            elif mark_cut:
                text = text[:rs["offset"]] + f"\n{MODEL_TEXT_ENDS}\n" + text[rs["offset"]:]
        parts.append(f"=== PAGE {p['page']} ===\n{text.strip()}")
        if cut and not include_references and p["page"] == rs["page"]:
            break
    return "\n\n".join(parts)


def model_pages(paper):
    """[(page dict, text)] for the pages as the models receive them: pages after a cut reference list
    are left out, and the reference page is cut at the heading."""
    rs = paper.get("references_start") or {"page": None}
    cut = paper.get("references_cut") and rs.get("page") is not None
    out = []
    for p in paper["pages"]:
        if cut and p["page"] > rs["page"]:
            break
        out.append((p, p["text"][: rs["offset"]] if cut and p["page"] == rs["page"] else p["text"]))
    return out


_SHORT_CELL = re.compile(r"\d")
_ALGORITHM_LINE = re.compile(r"^\d{1,3}:(?:\s|$)")   # a numbered line of an algorithm ("12: end for", "4:"), not a table cell
TABLE_CONTINUES_MIN_CELLS = 8      # short lines with a number, among the first lines of a page, that make it look like a table


def table_continues(text, repeated=frozenset()):
    """True if the page STARTS like the body of a table (at least TABLE_CONTINUES_MIN_CELLS short lines with a number among
    its first 30 lines, running headers left out), so a table from the previous page probably continues here. The line
    numbers of a manuscript (consecutive whole numbers) do not count."""
    # running headers (repeated lines WITH words) are left out; number-only lines are kept: a table's cells ("0.95") look
    # the same on every table page once digits are ignored, so they would otherwise count as running headers
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and not (_line_key(l) in repeated and re.search(r"[^\W\d_]", _line_key(l)))][:30]
    cells = [l for l in lines if len(l) <= 30 and _SHORT_CELL.search(l) and not _ALGORITHM_LINE.match(l)]
    if len(cells) < TABLE_CONTINUES_MIN_CELLS:
        return False
    ints = [int(c) for c in cells if c.isdigit()]
    if len(ints) >= TABLE_CONTINUES_MIN_CELLS:
        steps = [b - a for a, b in zip(ints, ints[1:])]
        if sum(1 for d in steps if d == 1) >= 0.8 * len(steps):
            return False
    return True


def image_page_reasons(paper):
    """{page: [reasons]} for the pages whose content the text cannot carry reliably. These pages are
    sent to the models as page images at the extraction step. Pages that hold only the cut reference
    list are not listed."""
    unknown_fonts = set(paper.get("fonts_with_unknown_symbols", []))
    repeated = repeated_lines(paper["pages"])
    ref_page = (paper.get("references_start") or {}).get("page")   # a kept reference list is never a table
    out = {}
    previous_had_table = False
    for p, text in model_pages(paper):
        if not text.strip() and text != p["text"]:   # the reference page, with nothing before the cut
            continue
        reasons = []
        if p["table_captions"]:
            reasons.append("table caption")
        elif previous_had_table and not p["figure_captions"] and not (ref_page and p["page"] >= ref_page) \
                and table_continues(text, repeated):
            reasons.append("table continues from the previous page")
        previous_had_table = bool(p["table_captions"]) or "table continues from the previous page" in reasons
        if p.get("tables_without_numbers"):
            reasons.append("table text missing")
        if p["figure_captions"]:
            reasons.append("figure caption")
        if p["n_chars"] < C.IMAGE_ONLY_CHARS:
            reasons.append("almost no text")
        elif p["n_images"] and p["n_chars"] < C.LOW_TEXT_CHARS:
            reasons.append("little text, has images")
        if TEXT_LOSS_WARNING.search(p.get("pdf_warnings", "").lower()):
            reasons.append("text may be lost")
        if PLACEHOLDER.search(re.sub(r"\s", "", text.lower())):
            reasons.append("equation placeholders")
        if UNKNOWN_SYMBOL.search(text):
            reasons.append("unknown symbols")
        if unknown_fonts & set(p.get("fonts", {})):
            reasons.append("text in a font with unknown symbols")
        if p.get("symbol_font_chars"):
            reasons.append("symbol-font text")
        if p.get("font_switch_letters"):
            reasons.append("font change inside a word")
        if SYMBOL_IN_WORD.search(text):
            reasons.append("symbols inside words")
        if reasons:
            out[p["page"]] = reasons
    return out


def pages_to_send_as_images(paper):
    """Sorted page numbers from image_page_reasons()."""
    return sorted(image_page_reasons(paper))


def _write_atomic(path, text):
    """Write a file so that an interrupted run never leaves a half-written file behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_paper(paper, out_dir=None):
    """Write <RecordID>.md and then <RecordID>.json (the .json last: it is what marks the conversion as
    done), and remove an old .error.json. Returns the two paths."""
    out_dir = Path(out_dir or C.TEXT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = paper["record_id"]
    jpath, mpath = out_dir / f"{rid}.json", out_dir / f"{rid}.md"
    rs = paper["references_start"]
    if paper["references_cut"]:
        refs = f"Reference list: starts on page {rs['page']} ('{rs['heading']}'); cut from the models' text (marked below)."
    else:
        refs = "Reference list: kept in the models' text, because: " + "; ".join(paper["references_kept_because"]) + "."
    header = (f"# {rid}  ({paper['source_file']}, {paper['n_pages']} pages)\n"
              f"Converted {paper['converted_at']} with converter v{paper['converter_version']}.\n{refs}\n\n")
    jpath.unlink(missing_ok=True)   # until the new .json is written, the paper counts as not converted
    _write_atomic(mpath, header + paper_text(paper, include_references=True, mark_cut=True) + "\n")
    _write_atomic(jpath, json.dumps(paper, ensure_ascii=False, indent=1))
    (out_dir / f"{rid}.error.json").unlink(missing_ok=True)
    return jpath, mpath


def save_error(record_id, source_path, message, out_dir=None):
    """Record a failed conversion: write <RecordID>.error.json and remove stale .json/.md for that record,
    so that text from an older PDF can never be used by mistake."""
    out_dir = Path(out_dir or C.TEXT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".json", ".md"):
        (out_dir / f"{record_id}{ext}").unlink(missing_ok=True)
    epath = out_dir / f"{record_id}.error.json"
    _write_atomic(epath, json.dumps({"record_id": record_id, "source_file": str(source_path), "error": message,
                                     "converter_version": C.CONVERTER_VERSION,
                                     "at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                    ensure_ascii=False, indent=1))
    return epath


def load_paper(record_id, text_dir=None):
    """Read a converted paper back from TEXT_DIR/<RecordID>.json."""
    return json.loads((Path(text_dir or C.TEXT_DIR) / f"{record_id}.json").read_text(encoding="utf-8"))


def load_error(record_id, text_dir=None):
    """The error record of a failed conversion, or None."""
    p = Path(text_dir or C.TEXT_DIR) / f"{record_id}.error.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def why_out_of_date(record_id, pdf_dir=None, out_dir=None):
    """None if the record's conversion is up to date with its PDF, the converter, PyMuPDF and the
    conversion settings; otherwise the reason (a short sentence). Also used by the quality check."""
    out_dir = Path(out_dir or C.TEXT_DIR)
    path = source_pdf(record_id, pdf_dir)
    jpath, mpath = out_dir / f"{record_id}.json", out_dir / f"{record_id}.md"
    if not path.is_file():
        return "PDF file not found"
    if not jpath.exists():
        return "new"
    try:
        existing = load_paper(record_id, out_dir)
    except (OSError, ValueError):
        return "previous conversion is unreadable"
    if existing.get("converter_version") != C.CONVERTER_VERSION:
        return f"converter updated ({existing.get('converter_version')} -> {C.CONVERTER_VERSION})"
    if existing.get("converter_code") != CODE_FINGERPRINT:
        return "converter code changed"
    if existing.get("pymupdf_version") != _pymupdf_version():
        return f"PyMuPDF updated ({existing.get('pymupdf_version')} -> {_pymupdf_version()})"
    if existing.get("source_file") != _rel(path):
        return "PDF moved or renamed"
    try:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        return f"PDF cannot be read ({e.strerror or e})"
    if existing.get("source_sha256") != sha:
        return "PDF changed"
    if existing.get("conversion_settings") != SETTINGS:
        return "conversion settings changed"
    if not mpath.exists():
        return "readable copy (.md) missing"
    return None


def convert_folder(record_ids=None, overwrite=False, pdf_dir=None, out_dir=None):
    """Convert many PDFs (all input PDFs if record_ids is None).

    A paper is (re)converted when it is new, or when its PDF, the converter (version or code), PyMuPDF
    or the conversion settings changed since the last conversion (or always, with overwrite=True);
    otherwise the existing conversion is reused. A PDF that cannot be read does not stop the run: it is
    reported with status "error". Returns a list of short summaries (one dict per paper)."""
    assert_settings_unchanged()
    out_dir = Path(out_dir or C.TEXT_DIR)
    _pdf_files(pdf_dir or C.PDF_DIR, must_exist=True, setting="pdf_dir")   # stop before changing anything
    if record_ids is None:
        record_ids = list_pdf_ids(pdf_dir)
    summary = []
    for rid in record_ids:
        path = source_pdf(rid, pdf_dir)
        row = {"record_id": rid, "status": None, "reason": ""}
        problem = None
        if not path.is_file():
            problem = "PDF file not found"
        elif _two_files(rid, pdf_dir):
            problem = f"two files for one record ({_two_files(rid, pdf_dir)}): keep only one"
        if problem:
            save_error(rid, _rel(path), problem, out_dir)
            summary.append({**row, "status": "error", "reason": problem})
            continue
        why = "forced (overwrite=True)" if overwrite else why_out_of_date(rid, pdf_dir, out_dir)
        if why is None:
            paper, row["status"] = load_paper(rid, out_dir), "already converted"
        else:
            try:
                paper = convert_pdf(path, rid)
                save_paper(paper, out_dir)
            except Exception as e:   # one unreadable PDF must not stop the whole run
                msg = f"cannot read or write the file ({e.strerror or e})" if isinstance(e, OSError) else str(e)
                save_error(rid, _rel(path), msg, out_dir)
                summary.append({**row, "status": "error", "reason": msg})
                continue
            row["status"], row["reason"] = "converted", why
        summary.append({**row, "n_pages": paper["n_pages"],
                        "table_captions": sum(p["table_captions"] for p in paper["pages"]),
                        "figure_captions": sum(p["figure_captions"] for p in paper["pages"]),
                        "references_page": paper["references_start"]["page"],
                        "references_cut": paper["references_cut"]})
    return summary
