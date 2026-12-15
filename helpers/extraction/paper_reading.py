"""The input of step 2: one AI's reading of a paper (step 1), as one text in which every table and figure has an address.

The text starts with the paper's running headers and footers (journal, volume, issue, dates), taken from the PDF's text
layer by code, because the page readings leave them out.
Readings: each page comes from the first step-1 run folder in RUNS that holds a usable answer for it (newest
first): a re-read of some pages in a run folder of its own (main.py step1 --run 200dpi_run4 PaperID:pages) overrides
the main run (200dpi). Each AI is given only its own reading.

Addresses, per reading (so A's T5 and B's T5 need not be the same table):
  T<n>          the n-th table block of the paper (a table printed in several blocks, or continued on another page, is
                several blocks with the same label); its rows r1, r2, ... and columns c1, c2, ...: "T5 r3 c2";
  F<n>          the n-th figure; its printed values v1, v2, ...: "F3 v2";
  p<n>          a page, for values stated in the running text: "p7".
Sources: the tables and figures grouped by their label ("Table 3": all blocks of Table 3 on every page; "Fig. 2": the
figure and its panels, also the heat maps written as tables "Fig. 2a", "Fig. 2b"); an unlabelled block is a source of
its own. Step 2 asks for the values one source at a time."""
import json
import re
from pathlib import Path

import page_text as p2t   # the extraction's step 0 (helpers/extraction/page_text.py), not screening's converter

import paths
STEP1 = paths.OUT / "1_page_reading"
STEP0 = paths.OUT / "0_conversion"
RUNS = ("200dpi_run4", "200dpi")
FIRST_PAGE_TOP_LINES = 4


def running_lines(pid):
    """The running headers and footers of the paper, from the PDF's text layer (step 0): the lines repeated at the top
    or bottom of the pages, and the first lines of page 1 (journal, volume, issue, dates). The page readings leave the
    running headers and footers out, so a publication year or journal printed only there would be lost."""
    paper = json.loads((STEP0 / f"{pid}.json").read_text(encoding="utf-8"))
    rep = p2t.repeated_lines(paper["pages"])
    out, keys = [], set()
    for p, text in p2t.model_pages(paper):
        lines = [(i, l) for i, l in p2t._edge_lines(text)]
        top = [l for l in text.split("\n") if l.strip()][:FIRST_PAGE_TOP_LINES] if p["page"] == 1 else []
        for l in [l for _i, l in lines if p2t._line_key(l) in rep] + top:
            l = l.strip()
            key = re.sub(r"\s+\d{1,4}$", "", l)        # the same line with another page number is the same line
            if (l and not re.fullmatch(r"[\d\W]+", l) and not re.fullmatch(r"(?:page\s*)?\d+\s*(?:of|/)\s*\d+", l, re.I)
                    and not l.lower().startswith("downloaded from") and key not in keys):
                keys.add(key)
                out.append(l)
    return out


def load_reading(pid, reader, runs=RUNS):
    """[(page, answer, run)] of one AI's reading of a paper, in page order; each page from the first run in `runs` that
    holds a usable answer for it."""
    pages, failed = {}, set()
    for run in reversed(runs):          # older first, newer overwrite
        for f in (STEP1 / run / pid).glob(f"{reader}_p*.json"):
            if not re.fullmatch(rf"{reader}_p\d+\.json", f.name):
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("answer") is not None:
                pages[d["page"]] = (d["page"], d["answer"], run)
            else:
                failed.add(d["page"])
    # a page the AI was sent but gave no usable answer for (e.g. the provider's content filter blocked it, also on the
    # retry): its text from the PDF's text layer, marked, so the AI's extraction still has the page's words and numbers
    missing = failed - set(pages)
    if missing:
        import check_step1
        layer = check_step1.page_texts(pid)
        for p in missing:
            pages[p] = (p, {"text": layer.get(p, ""), "tables": [], "figures": [], "unreadable": [
                "this page's image could not be read by this AI (no usable answer); the text above is the PDF's text "
                "layer: its tables and figures are not laid out"]}, "text layer")
    return [pages[p] for p in sorted(pages)]


def source_key(label, fallback):
    """The source a table or figure belongs to: its label without the panel ("Fig. 2e" -> "fig2", "Table 3" ->
    "table3", "S1 Fig." -> "figs1"); `fallback` for a block without a label."""
    t = (label or "").lower().replace("supplementary", "s")
    m = re.search(r"\b(tab(?:le)?|fig(?:ure)?)\.?\s*(s?\d+)", t) or re.search(r"\b(s\d+)\s*(tab(?:le)?|fig(?:ure)?)", t)
    if not m:
        return fallback
    a, b = m.groups()
    kind, num = (a, b) if a.startswith(("tab", "fig")) else (b, a)
    return ("table" if kind.startswith("tab") else "fig") + num


def build(pid, reader, runs=RUNS):
    """{"pages": [(page, answer, run)], "blocks": {address: {...}}, "sources": {key: {...}}, "text": str}.

    blocks: "T5" -> {kind "table", page, label, caption, columns, rows, notes, in_figure, continued};
            "F3" -> {kind "figure", page, label, caption, values: [printed values], notes}.
    sources: key -> {label, kind ("table" / "figure"), blocks: [addresses], pages: [...], caption, n_numbers}."""
    pages = load_reading(pid, reader, runs)
    blocks, sources, out = {}, {}, []
    heads = running_lines(pid)
    if heads:
        out += ["=== RUNNING HEADERS AND FOOTERS (from the PDF's text layer; the pages below leave them out) ===",
                *heads, ""]
    nt = nf = 0
    for page, a, _run in pages:
        out.append(f"=== PAGE {page} ===")
        text = (a.get("text") or "").strip()
        out.append(text or "(no running text on this page)")
        for t in a.get("tables") or []:
            nt += 1
            addr = f"T{nt}"
            blocks[addr] = {"kind": "table", "page": page, "label": t.get("label") or "", "caption": t.get("caption") or "",
                            "columns": list(t.get("columns") or []), "rows": [list(r) for r in t.get("rows") or []],
                            "notes": t.get("notes") or "", "in_figure": bool(t.get("in_figure")),
                            "continued": bool(t.get("continued"))}
            _add(sources, source_key(t.get("label"), addr), addr, blocks[addr])
            out.append(table_text(addr, blocks[addr]))
        for f in a.get("figures") or []:
            nf += 1
            addr = f"F{nf}"
            blocks[addr] = {"kind": "figure", "page": page, "label": f.get("label") or "", "caption": f.get("caption") or "",
                            "values": list(f.get("printed_values") or []), "notes": f.get("notes") or ""}
            _add(sources, source_key(f.get("label"), addr), addr, blocks[addr])
            out.append(figure_text(addr, blocks[addr]))
        if a.get("equations"):
            out.append("Equations: " + " | ".join(map(str, a["equations"])))
        if a.get("unreadable"):
            out.append("Could not be read on this page: " + "; ".join(map(str, a["unreadable"])))
        out.append("")
    return {"pages": pages, "blocks": blocks, "sources": sources, "text": "\n".join(out)}


def _add(sources, key, addr, block):
    s = sources.setdefault(key, {"label": block["label"], "kind": block["kind"], "blocks": [], "pages": [],
                                 "caption": block["caption"], "n_numbers": 0})
    if block["kind"] == "figure" and s["kind"] == "table":
        s["kind"] = "figure"        # a figure with heat maps written as tables
        s["label"], s["caption"] = block["label"] or s["label"], block["caption"] or s["caption"]
    s["blocks"].append(addr)
    if block["page"] not in s["pages"]:
        s["pages"].append(block["page"])
    if not s["caption"]:
        s["caption"] = block["caption"]
    cells = [c for r in block.get("rows") or [] for c in r] + [v.get("value", "") for v in block.get("values") or []]
    s["n_numbers"] += sum(bool(re.search(r"\d", str(c))) for c in cells)


def _cell(x):
    return str(x).replace("|", "/").replace("\n", " ")


def table_text(addr, b):
    head = (f"[{addr}] {'Table in a figure' if b['in_figure'] else 'Table'} {b['label'] or '(no label)'}, page {b['page']}"
            f"{' (continued from an earlier page)' if b['continued'] else ''}: {b['caption']}")
    lines = [head]
    if b["notes"]:
        lines.append(f"  notes: {b['notes']}")
    lines.append("  | row | " + " | ".join(f"c{i}: {_cell(c)}" for i, c in enumerate(b["columns"], 1)) + " |")
    for i, r in enumerate(b["rows"], 1):
        lines.append(f"  | r{i} | " + " | ".join(_cell(c) for c in r) + " |")
    return "\n".join(lines)


def figure_text(addr, b):
    lines = [f"[{addr}] Figure {b['label'] or '(no label)'}, page {b['page']}: {b['caption']}"]
    if b["values"]:
        lines.append("  printed values: " + "; ".join(
            f"v{i} [{v.get('panel') or '-'}] {_cell(v.get('belongs_to', ''))} = {_cell(v.get('value', ''))}"
            for i, v in enumerate(b["values"], 1)))
    else:
        lines.append("  printed values: none")
    if b["notes"]:
        lines.append(f"  notes: {b['notes']}")
    return "\n".join(lines)


def sources_text(sources):
    """The list of sources for the structure call."""
    lines = []
    for key, s in sources.items():
        lines.append(f"- {source_name(key, s)}: {s['kind']}, page{'s' if len(s['pages']) > 1 else ''} "
                     f"{', '.join(map(str, s['pages']))}, blocks {', '.join(s['blocks'])}; {s['n_numbers']} cells or "
                     f"values with numbers; caption: {s['caption'][:160]}")
    return "\n".join(lines)


def source_name(key, s):
    """How a source is named to the AI and in the answers: its label, or its block's address if it has none."""
    return s["label"] if not re.fullmatch(r"[TF]\d+", key) else f"{key} (no label)"


def cell(reading, at):
    """The text a reading holds at an address: "T5 r3 c2" -> the cell, "F3 v2" -> the printed value, else None."""
    m = re.fullmatch(r"\s*([TF]\d+)\s+(?:r(\d+)\s+c(\d+)|v(\d+))\s*", str(at or ""))
    if not m:
        return None
    b = reading["blocks"].get(m.group(1))
    if not b:
        return None
    if m.group(4):
        vals = b.get("values") or []
        i = int(m.group(4)) - 1
        return str(vals[i].get("value", "")) if 0 <= i < len(vals) else None
    rows = b.get("rows") or []
    r, c = int(m.group(2)) - 1, int(m.group(3)) - 1
    if not (0 <= r < len(rows)) or not (0 <= c < len(rows[r])):
        return None
    return str(rows[r][c])
