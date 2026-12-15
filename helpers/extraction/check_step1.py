"""Check of step 1 (page reading): what the two AIs' readings keep of the PDF, and how far they agree.

Usage (from the pipeline folder): [PAPER_SET=<set>] .venv/bin/python helpers/extraction/check_step1.py [run ...]
Also a library: numbers(), page_texts() and load() are used by the merge (helpers/extraction/merge.py, compare_readings.py) and by
step 2 (helpers/extraction/extraction.py, paper_reading.py).

For each run in <output>/1_page_reading/ (default: all), per paper and AI (A Claude, B GPT):
  pages            pages with a usable answer / pages read;
  numbers kept     the share of the numbers in the PDF's text layer (step 0's text, without running headers and footers)
                   that the reading holds, as a multiset, compared as printed;
  misread          text-layer numbers missing from the reading where the reading has the same number with one digit
                   different (0.857 -> 0.851): a misreading, not an omission;
  words kept       the same for the words (letters only, 4 or more, lower case);
  tables A=B       the tables both AIs read on the same page (paired by label): same shape, identical cells, and cells where
                   both hold a number but a different one;
  figures A=B      the numbers both list as printed inside figures, of all either lists (number by number);
  cost, s/page     from each call's tokens at list prices (A $4 / $20, B $10 / $50 per million in / out; no cache, so an
                   upper bound), and the seconds per page.
A run is a resolution ("200": <output>/1_page_reading/200dpi) or a run folder's name ("200dpi_run1").
Prints markdown and writes <run folder>/check.md."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]   # helpers/extraction/, helpers/
import page_text as p2t  # noqa: E402   (the extraction's step 0, not screening's converter)

import paths  # noqa: E402
STEP = paths.OUT / "1_page_reading"
PRICES = {"A": (4.0, 20.0), "B": (10.0, 50.0)}
NUM = re.compile(r"\d+(?:[.,]\d+)*")
WORD = re.compile(r"[^\W\d_]{4,}")


def numbers(text):
    out = []
    for m in NUM.finditer(text or ""):
        t = m.group()
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", t):     # 1,000 -> 1000
            t = t.replace(",", "")
        out.append(t.replace(",", "."))
    return Counter(out)


def words(text):
    return Counter(w.lower() for w in WORD.findall(text or ""))


def reading_text(a):
    """Every string of one page reading, joined: text, tables (label, caption, columns, cells, notes), figures (label,
    caption, notes, printed values and what they belong to), equations."""
    a = a or {}
    parts = [a.get("text", "")]
    for t in a.get("tables") or []:
        parts += [t.get("label", ""), t.get("caption", ""), " ".join(map(str, t.get("columns") or [])), t.get("notes", "")]
        parts += [" ".join(map(str, row)) for row in t.get("rows") or []]
    for f in a.get("figures") or []:
        parts += [f.get("label", ""), f.get("caption", ""), f.get("notes", "")]
        parts += [f"{v.get('belongs_to', '')} {v.get('value', '')}" for v in f.get("printed_values") or []]
    parts += [str(e) for e in a.get("equations") or []]
    return "\n".join(map(str, parts))


def figure_numbers(a):
    """The numbers an AI lists as printed inside figures, number by number (one AI may write a group of bar labels as one
    string, "85.3, 83.3, 84.2")."""
    return sum((numbers(str(v.get("value", ""))) for f in (a or {}).get("figures") or []
                for v in f.get("printed_values") or []), Counter())


def one_digit_off(a, b):
    """Two numbers that differ in one digit, counted only for numbers that carry information: with a decimal point or at
    least 3 digits, and not a year (a lone "1" and "2", or two years, pair by chance)."""
    def meaningful(x):
        return ("." in x or len(re.sub(r"\D", "", x)) >= 3) and not re.fullmatch(r"(?:19|20)\d\d", x)
    return (len(a) == len(b) and a != b and sum(x != y for x, y in zip(a, b)) == 1
            and meaningful(a) and meaningful(b))


def page_texts(pid):
    """{page: the text step 0 sends, without running headers and footers}."""
    paper = json.loads((paths.OUT / "0_conversion" / f"{pid}.json").read_text(encoding="utf-8"))
    repeated = p2t.repeated_lines(paper["pages"])
    out = {}
    for p, text in p2t.model_pages(paper):
        edge = {i for i, l in p2t._edge_lines(text) if p2t._line_key(l) in repeated}
        out[p["page"]] = "\n".join(l for i, l in enumerate(text.split("\n")) if i not in edge)
    return out


def table_agreement(a, b):
    """For one page: tables paired, same shape, cells, identical cells (the same structure), cells where both hold a number
    but a different one (a different number, OR the same numbers in another layout: e.g. one AI repeats a merged cell in
    every row, the other writes a group row), and the numbers of each paired table, layout aside (numbers both readings
    hold / numbers either holds)."""
    norm = lambda c: re.sub(r"\s+", "", str(c)).replace("−", "-").lower()   # noqa: E731
    lab = lambda t: re.sub(r"[^a-z0-9]", "", (t.get("label") or "").lower())   # noqa: E731
    out = Counter()
    # numbers per label, over all tables of that label (a table may be written as several blocks with one label)
    by_label = {}
    for side, ans in (("A", a), ("B", b)):
        for t in (ans or {}).get("tables") or []:
            by_label.setdefault(lab(t), {"A": Counter(), "B": Counter()})[side] += numbers(
                " ".join(str(x) for row in t.get("rows") or [] for x in row))
    for nums in by_label.values():
        if sum(nums["A"].values()) and sum(nums["B"].values()):
            out["numbers_both"] += sum((nums["A"] & nums["B"]).values())
            out["numbers_either"] += sum((nums["A"] | nums["B"]).values())
    # cells: tables with the same label pair in order (block by block)
    bt = {}
    for t in (b or {}).get("tables") or []:
        bt.setdefault(lab(t), []).append(t)
    for t in (a or {}).get("tables") or []:
        u = bt.get(lab(t), []).pop(0) if bt.get(lab(t)) else None
        if not u:
            out["unpaired"] += 1
            continue
        out["paired"] += 1
        ra, rb = t.get("rows") or [], u.get("rows") or []
        out["same_shape"] += len(ra) == len(rb) and all(len(x) == len(y) for x, y in zip(ra, rb))
        for x, y in zip(ra, rb):
            for i in range(max(len(x), len(y))):
                cx, cy = (x[i] if i < len(x) else None), (y[i] if i < len(y) else None)
                same = cx is not None and cy is not None and norm(cx) == norm(cy)
                out["cells"] += 1
                out["same"] += same
                if not same and all(re.fullmatch(r"[-+±]?\d+(?:[.,]\d+)?%?", norm(c or "")) for c in (cx, cy)):
                    out["numbers_differ"] += 1
    return out


def run_dir(run):
    """The folder of a run: "200" -> output/1_page_reading/200dpi; a folder name ("200dpi_run1") is taken as it is."""
    return STEP / (f"{run}dpi" if str(run).isdigit() else str(run))


def load(dpi, pid):
    """{reader: {page: saved page reading}}."""
    out = {"A": {}, "B": {}}
    for f in run_dir(dpi).joinpath(pid).glob("?_p*.json"):
        if not re.fullmatch(r"[AB]_p\d+\.json", f.name):   # not <A|B>_paper.json
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["reviewer"]][d["page"]] = d
    return out


def cost(d, name):
    pin, pout = PRICES[name]
    return sum(((c.get("input_tokens") or 0) * pin + (c.get("output_tokens") or 0) * pout) / 1e6 for c in d["calls"])


def check(dpi):
    lines = [f"# Step 1 (page reading), run {run_dir(dpi).name}: what the readings keep of the PDF", "",
             "| Paper | AI | Pages | Numbers kept | Misread (1 digit) | Words kept | "
             "Tables A=B (numbers, layout aside; cells) | Figure values A=B | Cost | s/page |", "|---|---|---|---|---|---|---|---|---|---|"]
    tot = {n: Counter() for n in "AB"}
    tcount = Counter()
    for pdir in sorted(run_dir(dpi).glob("R*")):
        pid = pdir.name
        texts, readings = page_texts(pid), load(dpi, pid)
        pages = sorted(set(readings["A"]) | set(readings["B"]))
        tab, figa, figu = Counter(), 0, 0
        for pg in pages:
            a = (readings["A"].get(pg) or {}).get("answer")
            b = (readings["B"].get(pg) or {}).get("answer")
            tab.update(table_agreement(a, b))
            fa, fb = figure_numbers(a), figure_numbers(b)
            figa += sum((fa & fb).values())
            figu += sum((fa | fb).values())
        tcount.update(tab)
        for n in "AB":
            t = Counter()
            for pg in pages:
                d = readings[n].get(pg)
                if not d:
                    continue
                t["pages"] += 1
                t["ok"] += d["answer"] is not None
                want, got = numbers(texts.get(pg, "")), numbers(reading_text(d["answer"]))
                t["want"] += sum(want.values())
                t["kept"] += sum((want & got).values())
                extra = list((got - want).elements())
                for m in (want - got).elements():
                    hit = next((e for e in extra if one_digit_off(m, e)), None)
                    if hit:
                        t["misread"] += 1
                        extra.remove(hit)
                ww = words(texts.get(pg, ""))
                t["words"] += sum(ww.values())
                t["words_kept"] += sum((ww & words(reading_text(d["answer"]))).values())
                t["cost"] += cost(d, n)
                t["seconds"] += d["seconds"]
            tot[n].update(t)
            lines.append(f"| {pid} | {n} | {t['ok']}/{t['pages']} | {100 * t['kept'] / max(t['want'], 1):.1f}% of "
                         f"{t['want']} | {t['misread']} | {100 * t['words_kept'] / max(t['words'], 1):.1f}% | "
                         + (f"{tab['paired']} tables: numbers {100 * tab['numbers_both'] / max(tab['numbers_either'], 1):.1f}% "
                            f"the same; cells {100 * tab['same'] / max(tab['cells'], 1):.1f}% identical"
                            if n == "A" and tab["paired"] else "")
                         + f" | {(f'{100 * figa / figu:.0f}% of {figu}' if n == 'A' and figu else '')} | "
                         f"${t['cost']:.2f} | {t['seconds'] / max(t['pages'], 1):.0f} |")
    lines += ["", "**All papers**", "", "| AI | Pages | Numbers kept | Misread | Words kept | Cost |",
              "|---|---|---|---|---|---|"]
    for n in "AB":
        t = tot[n]
        lines.append(f"| {n} | {t['ok']}/{t['pages']} | {100 * t['kept'] / max(t['want'], 1):.1f}% of {t['want']} | "
                     f"{t['misread']} | {100 * t['words_kept'] / max(t['words'], 1):.1f}% | "
                     f"${t['cost']:.2f} |")
    lines.append(f"\nTables read by both: {tcount['paired']} paired ({tcount['unpaired']} unpaired), {tcount['same_shape']} "
                 f"with the same shape. Numbers, layout aside: {100 * tcount['numbers_both'] / max(tcount['numbers_either'], 1):.1f}% "
                 f"of {tcount['numbers_either']} held by both. Cells: {100 * tcount['same'] / max(tcount['cells'], 1):.1f}% of "
                 f"{tcount['cells']} identical; {tcount['numbers_differ']} cells hold two different numbers (a misreading, or "
                 f"the same numbers in another layout).")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help='a resolution ("200") or a run folder\'s name (default: every run)')
    a = ap.parse_args()
    for dpi in a.runs or sorted(p.name[:-3] for p in STEP.glob("*dpi") if p.is_dir()):
        text = check(dpi)
        print(text + "\n")
        (run_dir(dpi) / "check.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
