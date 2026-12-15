"""Stage 4 (extraction), step 0: from each PDF, the page texts and the pages the AIs read.

The plan (5 Dec 2026): every page is read from its image by the AIs, except the reference list. This module gives:
  - each page's text, from the PDF's text layer (no OCR): superscripts marked ^{...} so they do not merge with the text
    before them; control codes written as the unknown mark (U+FFFD); invisible formatting removed, soft hyphens joined;
    ligatures split. The code uses this text to check what the AIs read (their numbers and words against the text layer);
  - the reference list: where its heading is, and which stretches of it are cut. Only reference entries are cut: content
    after the list (affiliations, acknowledgements, author biographies, a table printed in the middle of the list) is
    kept. The rules err towards keeping (find_reference_start, reasons_to_keep_references, find_reference_cuts);
  - pages_to_read(): the pages with any text left once the list is cut. These pages are read by the AIs.

Cut from screening's converter 1.8 (helpers/screening/pdf_to_text.py) and its 1.9 fixes: only what
the plan uses. Verified page by page on the 20 test papers (5 Dec 2026). Settings: input/settings/config.toml, [conversion]
(the same as screening's converter) with the differences in [page_text].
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
from settings_loader import config_section, load_config

C = load_config()   # all settings come from input/settings/config.toml: [conversion], with the differences in [page_text]
_OWN = config_section("page_text")
C.CONVERTER_VERSION = _OWN["page_text_version"]
C.BACK_MATTER_HEADINGS = tuple(C.BACK_MATTER_HEADINGS) + tuple(_OWN["extra_back_matter_headings"])

SETTINGS = {**config_section("conversion"), "converter_version": C.CONVERTER_VERSION,
            "back_matter_headings": list(C.BACK_MATTER_HEADINGS)}   # recorded in every output

CODE_FINGERPRINT = hashlib.sha256(Path(__file__).read_bytes() + Path(settings_loader.__file__).read_bytes()).hexdigest()[:16]

def _alternatives(words):
    """Regex alternatives for a word list, longest first (so "figure" is tried before "fig").
    An empty list gives a pattern that never matches."""
    words = [w for w in words if w]
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) if words else "(?!)"

_SP = r"[^\S\n]*+"                             # spaces/tabs, never a line break (so every pattern stays on one line); possessive, so long runs of spaces cannot make matching slow

_LABEL = r"(?:\d++|[a-z]{1,2}+\.?\d++|[ivxlc]++\b)(?!\d)"   # 3 | S1, A1, B.2, EV1 | IV (possessive: "Table 10" is never read as "Table 1")

_CAPTION_PREFIX = rf"(?:(?:{_alternatives(C.CAPTION_PREFIX_WORDS)}){_SP})?"   # "Supplementary Table 1"

_REFERENCE_AFTER_LABEL = r"(?![A-Za-z]?(?:[–-][A-Za-z])?(?:\([A-Za-z]\))?[^\S\n]*[,;)])"   # also a panel range, "S11a–c),"

_LEAD_IN_WORDS = frozenset({"in", "see"})

def _caption_regex(words):
    """A caption line: the word and a label, but NOT a sentence that goes on with a word of two or more
    small letters ("Table 3 displays…", "Figure 2C) shows…" are body text; "Fig. 3 a SEM image…" with a
    panel letter, and "Table 3 continued", are captions). 1.9-exp: also "Table. 2" (a stop after the word), a word alone
    on its line with the label on the next line ("Fig." / "8." in justified text), and not a label followed by , ; )"""
    return re.compile(rf"^{_SP}{_CAPTION_PREFIX}(?:{_alternatives(words)})\.?{_SP}(?:\n{_SP})?{_LABEL}"
                      rf"{_REFERENCE_AFTER_LABEL}"
                      rf"(?![A-Za-z]?\)?[^\S\n]+(?!continued|cont\b|contd)(?-i:[a-z]{{2,}}))", re.I | re.M)

def _continues_sentence(text, pos):
    """True if the non-empty line before position `pos` ends with a lead-in word ("…presented in"), so a caption-like line
    at `pos` is the end of that sentence. A line glued together without spaces (tightly justified text,
    "…arepresentedin") counts if it ends with in / see."""
    before = text[:pos].rstrip()
    line = before[before.rfind("\n") + 1:].strip()
    words = re.findall(r"[A-Za-z]+$", line)
    if not line or not words or line[-1] in ".:;!?)]}\"'":
        return False
    last = words[0].lower()
    if last in _LEAD_IN_WORDS or line.count("(") > line.count(")"):   # "…(Supplementary" / "Fig. S11a–c)": inside brackets
        return True
    return " " not in line and len(line) > 25 and last.endswith(("in", "see"))

class _CaptionPattern:
    """The caption pattern of a list of words, with the same interface as a compiled regex (finditer, findall, search,
    match). finditer/findall leave out captions that continue a sentence (_continues_sentence), and also find the PLOS
    form of supplementary items, "S1 Fig." / "S2 Table" (the label before the word)."""
    def __init__(self, words):
        self.rx = _caption_regex(words)
        self.plos = re.compile(rf"^{_SP}S\d+{_SP}(?:{_alternatives(words)})\.?(?=[^\S\n]|$)", re.I | re.M)

    def finditer(self, text):
        hits = [m for rx in (self.rx, self.plos) for m in rx.finditer(text) if not _continues_sentence(text, m.start())]
        return iter(sorted(hits, key=lambda m: m.start()))

    def findall(self, text):
        return [m.group() for m in self.finditer(text)]

    def search(self, text):
        return next(self.finditer(text), None)

    def match(self, text):
        return self.rx.match(text) or self.plos.match(text)

TABLE_CAPTION = _CaptionPattern(C.TABLE_CAPTION_WORDS)

ANY_CAPTION = _CaptionPattern(tuple(C.FIGURE_CAPTION_WORDS) + tuple(C.TABLE_CAPTION_WORDS) + tuple(C.OTHER_CAPTION_WORDS))

_HEADING_PREFIX = rf"(?:[^\w\s]{{1,3}}{_SP})?(?:(?:\d{{1,2}}(?:\.\d{{1,2}})*\.?|[ivxlc]{{1,6}}\.){_SP})?"

REFERENCE_HEADING = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.REFERENCE_HEADINGS)}){_SP}:?{_SP}$", re.I | re.M)

BACK_MATTER = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.BACK_MATTER_HEADINGS)})", re.I | re.M)

BACK_MATTER_STRICT = re.compile(rf"^{_SP}{_HEADING_PREFIX}(?:{_alternatives(C.BACK_MATTER_HEADINGS_STRICT)})", re.I | re.M)

REFERENCE_MARKER = re.compile(r"\b(?:1[89]|20)\d{2}[a-z]?\b|\bet al\b|\bdoi\b|https?://|www\.|\[\d+\]", re.I)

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

SUPERSCRIPT_MARK = re.compile(r"\^\{|\}")   # to look at a line without the markers (headings only)

UNKNOWN_CHAR = "\ufffd"   # the standard "unknown character" mark

_CONTROL = re.compile("[\\x00-\\x08\\x0b-\\x1f\\x7f-\\x9f]")          # control codes, except tab and line break

_SOFT_HYPHEN_AT_LINE_END = re.compile("\\u00ad[^\\S\\n]*\\n[^\\S\\n]*(?=.)")

_INVISIBLE = re.compile("[\\u00ad\\u200b\\u2060\\ufeff\\ufffe\\uffff]")  # soft hyphen, zero-width space, word joiner, byte-order mark, non-characters

_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"}

_LIGATURE_TABLE = str.maketrans(_LIGATURES)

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

def find_references_end(pages, ref_page, ref_offset, skip_heading_line=True):
    """1.9-exp: where the reference list ends, when something other than references follows it on the same or later
    pages: (page, offset of the start of its line, why), or None. The earliest of: a table or figure caption, a
    back-matter heading (as in reasons_to_keep_references), or the start of a stretch of more than reference_max_gap_chars
    characters without a reference marker (author biographies), which begins after the line of the last marker.
    None unless the stretch from the heading to that point holds at least 5 reference markers (a real list)."""
    found = []
    seen = []   # (page, offset, text) of everything after the heading line, for the marker scan
    repeated = repeated_lines(pages)
    for p in pages:
        if p["page"] < ref_page:
            continue
        text = p["text"]
        # running headers and footers ("VOLUME 13, 2025") are blanked for the marker scan, keeping every offset
        masked = list(text)
        pos = 0
        edge = {i for i, l in _edge_lines(text) if _line_key(l) in repeated and not _protected(l)}
        for i, line in enumerate(text.split("\n")):
            if i in edge:
                masked[pos:pos + len(line)] = " " * len(line)
            pos += len(line) + 1
        if p["page"] == ref_page:
            start = (text.find("\n", ref_offset) + 1 or len(text)) if skip_heading_line else ref_offset
        else:
            start = 0
        seen.append((p["page"], start, "".join(masked)))
        for pattern, why in ((ANY_CAPTION, "a table or figure caption"), (BACK_MATTER, "a back-matter heading"),
                             (_HeadingLike(), "a back-matter heading")):
            for m in pattern.finditer(text):
                if m.start() >= start:
                    line_start = text.rfind("\n", 0, m.start()) + 1
                    if pattern is ANY_CAPTION:   # a caption printed BELOW its table: keep the table's cells above it
                        line_start = _start_of_cells_above(text, line_start, start)
                    found.append((p["page"], line_start, why))
    # the first long stretch without a reference marker
    markers = [(pg, m.end()) for pg, start, text in seen for m in REFERENCE_MARKER.finditer(text) if m.start() >= start]
    points = [(seen[0][0], seen[0][1])] + markers if seen else []
    texts = {pg: text for pg, _, text in seen}
    for (pa, oa), (pb, ob) in zip(points, points[1:] + [(seen[-1][0], len(seen[-1][2]))] if seen else []):
        if pa == pb:
            gap = texts[pa][oa:ob]
        else:
            gap = texts[pa][oa:] + "".join(texts[q] for q in texts if pa < q < pb) + texts[pb][:ob]
        if len(re.sub(r"\s", "", gap)) > C.REFERENCE_MAX_GAP_CHARS:
            line_end = texts[pa].find("\n", oa)
            at = len(texts[pa]) if line_end < 0 else line_end + 1
            found.append((pa, _start_of_biography(pages, pa, at), "text without reference markers"))
            break
    if not found:
        return None
    end = min(found)
    n_markers = sum(1 for pg, off in markers if (pg, off) <= end[:2])
    return {"page": end[0], "offset": end[1], "why": end[2]} if n_markers >= 5 else None

_BIOGRAPHY_START = re.compile(r"^\s*[A-Z][A-Z.\-’']+(?:\s+[A-Z][A-Z.\-’']+)+\s+(?:\(|received|is |was |has |obtained|graduated)")

def find_reference_cuts(pages, ref_page, ref_offset):
    """1.9-exp: the stretches of a reference list to remove from the models' text, as [((page, offset), (page, offset) or
    None)], where None means "to the end of the paper"; [] if the list must be kept whole. The first stretch starts at
    the heading and ends where other content starts (find_references_end). If that content is a table or figure caption
    (a table printed in the middle of the list, R01892 Table 8), the list may resume after it: the next line that starts
    a numbered entry ("25. …"), with no back-matter heading before it, starts a second stretch, and so on."""
    cuts, pos, first = [], (ref_page, ref_offset), True
    while True:
        end = find_references_end(pages, pos[0], pos[1], skip_heading_line=first)
        cuts.append((pos, (end["page"], end["offset"]) if end else None))
        if end is None or end["why"] != "a table or figure caption":
            break
        resume = _resumed_entries(pages, end["page"], end["offset"])
        if resume is None:
            break
        pos, first = resume, False
    return cuts

def _resumed_entries(pages, page_no, offset, min_entries=3, max_island_chars=6000):
    """(page, offset) of the first of at least min_entries numbered reference entries that follow a table or figure
    printed inside a reference list, within max_island_chars and with no back-matter heading before them; else None."""
    seen = 0
    for p in pages:
        if p["page"] < page_no:
            continue
        text = p["text"]
        start = offset if p["page"] == page_no else 0
        lines = list(_lines_with_offsets(text))
        for k, (off, line) in enumerate(lines):
            if off < start:
                continue
            if BACK_MATTER.match(line) or (BACK_MATTER_STRICT.match(line) and heading_like(line)):
                return None
            following = [l for _, l in lines[k:k + 40] if NUMBERED_ENTRY.match(l)]
            if NUMBERED_ENTRY.match(line) and len(following) >= min_entries and seen > 0:
                return (p["page"], off)
            seen += len(line) + 1
            if seen > max_island_chars:
                return None
    return None

def removed_intervals(paper):
    """1.9-exp: {page: [(start, end), ...]} of the text removed from the models' text: from paper["references_cuts"]
    (each stretch over its pages), or, for a paper converted by 1.8, from the reference heading to the end of the paper
    when the list is cut."""
    pages = {p["page"]: len(p["text"]) for p in paper["pages"]}
    out = {}
    if "references_cuts" in paper:
        stretches = [((c["from"]["page"], c["from"]["offset"]),
                      (c["to"]["page"], c["to"]["offset"]) if c["to"] else None) for c in paper["references_cuts"]]
    elif paper.get("references_cut") and paper["references_start"]["page"] is not None:
        rs = paper["references_start"]
        stretches = [((rs["page"], rs["offset"]), None)]
    else:
        stretches = []
    last = max(pages) if pages else 0
    for (pa, oa), to in stretches:
        pb, ob = to if to else (last, pages.get(last, 0))
        for n in range(pa, pb + 1):
            if n not in pages:
                continue
            a = oa if n == pa else 0
            b = ob if n == pb else pages[n]
            if b > a:
                out.setdefault(n, []).append((a, b))
    return out

def _start_of_biography(pages, page_no, at, max_lines=15):
    """1.9-exp: an author biography that holds years (counted as reference markers) is found only after its last year.
    Walk back up to max_lines lines from `at` to a line that opens a biography with the author's name in capitals
    ("MOHAMMED KUTBI received…"), never past the start of a numbered reference entry; that line's start, else `at`."""
    text = next(p["text"] for p in pages if p["page"] == page_no)
    pos = at
    for _ in range(max_lines):
        if pos <= 0:
            break
        start = text.rfind("\n", 0, pos - 1) + 1
        line = text[start:pos]
        if NUMBERED_ENTRY.match(line):
            break
        if _BIOGRAPHY_START.match(line):
            return start
        pos = start
    return at

def _start_of_cells_above(text, line_start, floor):
    """1.9-exp: the start of the run of short, cell-like lines (at most 30 characters, no reference marker) that ends just
    before `line_start`, not before `floor`: the body of a table whose caption is printed below it."""
    pos = line_start
    while pos > floor:
        prev_start = text.rfind("\n", floor, pos - 1) + 1
        line = text[prev_start:pos - 1] if pos - 1 >= prev_start else ""
        if line.strip() and (len(line.strip()) > 30 or REFERENCE_MARKER.search(line)):
            break
        pos = prev_start if prev_start < pos else floor
    return max(pos, floor)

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

def _short(s, n=40):
    s = " ".join(s.split()).replace(";", ",").replace("'", "’")
    return s if len(s) <= n else s[:n] + "…"

def convert_pdf(pdf_path, record_id=None):
    """Convert one PDF into a dict: each page's text (the PDF's text layer: superscripts marked ^{...}, clean-ups as set
    in config.toml), and the reference list: where it starts, and which stretches of it are cut from what the AIs read
    (the content after it is kept). Writes nothing. Raises ValueError for a PDF that cannot be read."""
    pdf_path = Path(pdf_path)
    record_id = record_id or pdf_path.stem
    data = pdf_path.read_bytes()
    if b"%PDF" not in data[:1024]:
        raise ValueError("not a PDF file (it does not start like a PDF; it may be a web page or an image saved with a .pdf name)")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ValueError(f"cannot open as PDF ({type(e).__name__}: {e})") from None
    with doc:
        if doc.needs_pass:
            raise ValueError("the PDF is password-protected")
        if doc.page_count == 0:
            raise ValueError("the PDF has no pages")
        pages = []
        for i in range(1, doc.page_count + 1):
            page = doc[i - 1]
            raw, flags, _ = _page_text(page)
            if C.MARK_SUPERSCRIPTS:
                raw, _ = mark_superscripts(raw, _page_lines(page, flags))
            text, _ = clean_text(raw)
            pages.append({"page": i, "text": text, "n_chars": len(text.strip())})
    rejected = []
    ref_page, ref_offset, heading = find_reference_start(pages, rejected)
    keep_reasons, later = [], []
    if ref_page is not None:
        keep_reasons = reasons_to_keep_references(pages, ref_page, ref_offset)
        later = [r for r in rejected if (r["page"], r["offset"]) > (ref_page, ref_offset)]
        if later:
            keep_reasons.append(f"a rejected 'References' line comes after the heading (page {later[0]['page']})")
    cut = bool(C.CUT_REFERENCES and ref_page is not None and not keep_reasons)
    ref_end, cuts = None, []
    if C.CUT_REFERENCES and ref_page is not None and keep_reasons and not later:   # cut the entries, keep the rest
        cuts = find_reference_cuts(pages, ref_page, ref_offset)
        if cuts and cuts[0][1] is not None:
            ref_end = find_references_end(pages, ref_page, ref_offset)
            cut = True
        else:
            cuts = []
    elif cut:
        cuts = [((ref_page, ref_offset), None)]
    if ref_page is None:
        keep_reasons = (["no usable reference heading (" + "; ".join(f"'{r['line']}' on page {r['page']}: {r['why']}" for r in rejected) + ")"]
                        if rejected else ["no reference heading found"])
    paper = {
        "record_id": record_id,
        "source_file": pdf_path.name,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "n_pages": len(pages),
        "references_start": {"page": ref_page, "offset": ref_offset, "heading": heading},
        "references_cut": cut,
        "references_end": ref_end,
        "references_cuts": [{"from": {"page": a[0], "offset": a[1]}, "to": {"page": b[0], "offset": b[1]} if b else None}
                            for a, b in cuts],
        "references_kept_because": [] if cut else keep_reasons,
        "kept_after_references_because": keep_reasons if ref_end else [],
        "reference_headings_rejected": [f"'{r['line']}' on page {r['page']}: {r['why']}" for r in rejected],
        "pages": pages,
        "converter_version": C.CONVERTER_VERSION,
        "converter_code": CODE_FINGERPRINT,
        "conversion_settings": SETTINGS,
        "converted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    paper["pages_to_read"] = pages_to_read(paper)
    return paper

def pages_to_read(paper):
    """The pages the AIs read: every page except those that hold nothing but reference entries. A page without any text
    layer (a page that is only a picture) is read too, unless it lies inside a cut stretch of the reference list."""
    removed = removed_intervals(paper)
    return [p["page"] for p, text in model_pages(paper) if text.strip() or p["page"] not in removed]

MODEL_TEXT_ENDS = ">>> The text sent to the models ends here; the reference list below is not sent. <<<"

MODEL_TEXT_PAUSES = ">>> The reference list below is not sent to the models. <<<"            # 1.9-exp

MODEL_TEXT_RESUMES = ">>> The text sent to the models continues here. <<<"                   # 1.9-exp

def paper_text(paper, include_references=False, mark_cut=False):
    """Build the page-tagged text. Each page starts with '=== PAGE n ==='.

    include_references=False (default): the text sent to the AI models. Each removed stretch of the reference list
        (removed_intervals) is replaced by '[REFERENCE LIST REMOVED: …]'; a page that lies wholly inside a removed
        stretch is left out.
    include_references=True: the whole text; with mark_cut=True marker lines show where the models' text pauses,
        continues or ends (used for the .md file).
    """
    removed = removed_intervals(paper)
    flat = [(n, a, b) for n in sorted(removed) for a, b in removed[n]]
    last_page = paper["pages"][-1]["page"] if paper["pages"] else None
    # a removed run = consecutive intervals that join across page breaks; to the end of the paper if it reaches it
    runs, cur = [], None
    for n, a, b in flat:
        length = next(len(p["text"]) for p in paper["pages"] if p["page"] == n)
        if cur and cur["end_page"] == n - 1 and cur["to_page_end"] and a == 0:
            cur.update(end_page=n, end=b, to_page_end=b >= length)
        else:
            cur = {"start_page": n, "start": a, "end_page": n, "end": b, "to_page_end": b >= length}
            runs.append(cur)
    for r in runs:
        r["to_end"] = r["end_page"] == last_page and r["to_page_end"]
    parts = []
    for p in paper["pages"]:
        n, text = p["page"], p["text"]
        cuts_here = removed.get(n, [])
        if not cuts_here:
            parts.append(f"=== PAGE {n} ===\n{text.strip()}")
            continue
        if include_references and not mark_cut:
            parts.append(f"=== PAGE {n} ===\n{text.strip()}")
            continue
        out, pos = [], 0
        for a, b in cuts_here:
            run = next((r for r in runs if (r["start_page"], r["start"]) == (n, a)), None)
            ends_here = next((r for r in runs if (r["end_page"], r["end"]) == (n, b)), None)
            out.append(text[pos:a])
            if include_references:   # .md: marks, the reference text kept
                if run:
                    out.append(f"\n{MODEL_TEXT_ENDS if run['to_end'] else MODEL_TEXT_PAUSES}\n")
                out.append(text[a:b])
                if ends_here and not ends_here["to_end"]:
                    out.append(f"{MODEL_TEXT_RESUMES}\n")
            elif run:
                pages_txt = (f"page {run['start_page']}" if run["start_page"] == run["end_page"]
                             else f"pages {run['start_page']}–{run['end_page']}")
                out.append(f"\n[REFERENCE LIST REMOVED: from here to the end of the paper, {pages_txt}]" if run["to_end"]
                           else f"\n[REFERENCE LIST REMOVED: {pages_txt}]\n")
            pos = b
        out.append(text[pos:])
        page_text = "".join(out)
        if not include_references and not page_text.strip() and not any(r["start_page"] == n for r in runs):
            continue   # wholly inside a removed stretch
        parts.append(f"=== PAGE {n} ===\n{page_text.strip()}")
    return "\n\n".join(parts)

def model_pages(paper):
    """[(page dict, text)] for the pages as the models receive them: the removed stretches of the reference list are left
    out (removed_intervals); a page wholly inside a removed stretch is left out, the page where the cut starts is kept
    with what comes before the cut."""
    removed = removed_intervals(paper)
    run_starts = {n for n in removed if n - 1 not in removed or removed[n][0][0] > 0}   # pages where a removed stretch starts
    out = []
    for p in paper["pages"]:
        n, text = p["page"], p["text"]
        cuts_here = removed.get(n)
        if not cuts_here:
            out.append((p, text))
            continue
        kept, pos = [], 0
        for a, b in cuts_here:
            kept.append(text[pos:a])
            pos = b
        kept.append(text[pos:])
        joined = "\n".join(k for k in kept if k)
        if joined.strip() or n in run_starts:   # the page where a cut starts stays, even if empty (image_page_reasons skips it)
            out.append((p, joined))
    return out

def _write_atomic(path, text):
    """Write a file so that an interrupted run never leaves a half-written file behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def save_paper(paper, out_dir):
    """Write <RecordID>.md and then <RecordID>.json into out_dir (the .json last: it is what marks the conversion as
    done), and remove an old .error.json. Returns the two paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = paper["record_id"]
    jpath, mpath = out_dir / f"{rid}.json", out_dir / f"{rid}.md"
    rs = paper["references_start"]
    end = paper.get("references_end")
    if paper["references_cut"] and end:   # 1.9-exp
        n = len(paper.get("references_cuts") or [])
        refs = (f"Reference list: from page {rs['page']} ('{rs['heading']}'); cut from the models' text in {n} "
                f"stretch{'es' if n > 1 else ''}. The text after it ({end['why']}) is sent (marked below).")
    elif paper["references_cut"]:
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
