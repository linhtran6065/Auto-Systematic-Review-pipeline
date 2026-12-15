"""The comparison after step 1 (code, no AI): where the two AIs' readings of a page differ, and which one the page's text
layer supports.

The AI checkers' check of step 1 found every value error as a
disagreement between the two readings: a value held by one reading only, or the same values in different cells. This
module lists those disagreements, page by page, so that step 2 knows which values are not settled.

Per page, for the tables both readings hold (paired by label; all blocks of a label taken together, since one AI may
write a table as one block and the other as two, or list side-by-side blocks in another order):
  - the rows are aligned by the values they hold (so a row one reading adds or leaves out does not shift the rest, and
    a row that moved is paired with its copy);
  - value     a cell where the two readings hold different numbers, or only one holds a number (not when one AI
              writes a value merged over rows once and the other repeats it: both hold the same value);
  - label     rows with the same numbers but different labels (a value filed under the wrong row: R02317 p16);
  - row       a row only one reading has;
  - header    column headers only one reading has (lowest level, so a block heading joined into the headers aside);
For the tables only one reading has, and for the values printed inside figures:
  - figure    a number one reading lists and the other holds nowhere in its tables and figures.
Settled by the text layer: when the page's text layer (step 0) holds one reading's number and not the other's, the flag
says which ("layer": "A" or "B"); only for numbers that carry information (a decimal point, or 3 digits or more: a small
whole number is on almost every page). Otherwise it is left unsettled ("layer": ""), with both readings' values."""
import difflib
import re
from collections import Counter

import check_step1 as c

NUM = re.compile(r"\d+(?:[.,]\d+)*")


def norm(cell):
    return re.sub(r"\s+", "", str(cell)).replace("−", "-").replace("–", "-").lower()


def nums_in_order(text):
    """The numbers of a string in order, written as check_step1.numbers writes them (1,000 -> 1000; 0,85 -> 0.85)."""
    return tuple(c.numbers(m.group()).most_common(1)[0][0] for m in NUM.finditer(str(text or "")))


def label_key(t):
    return re.sub(r"[^a-z0-9]", "", (t.get("label") or "").lower())


def is_value(cell):
    """A cell that holds a value: a number, with no word in it (a reference mark such as "[7]" is not a value:
    "Carvajal et al. [7]" is a label). "0.85 ± 0.02", "94.5%", "p<0.001" and "1e-3" are values."""
    t = re.sub(r"\[\d+(?:[,–-]\s*\d+)*\]", "", str(cell))
    return bool(NUM.search(t)) and not re.search(r"[^\W\d_]{2,}", t)


def norm_label(cell):
    """A label compared without spaces and hyphens: one AI keeps line-end hyphens, the other joins them."""
    return re.sub(r"[-‐‑–]", "", norm(cell))


def row_labels(row):
    """The cells of a row that are not values: the row's labels (empty cells included, so that a label one reading
    leaves empty shows)."""
    return [str(x) for x in row if not is_value(x)]


def row_values(row):
    """The numbers of a row's value cells, in order: what aligns the rows of two readings."""
    return tuple(n for x in row if is_value(x) for n in nums_in_order(x))


def meaningful(n):
    """A number that carries information: with a decimal point, or at least 3 digits, and not a year. A small whole
    number (1, 2, 3x3, a layer size) is on almost every page, so the text layer says nothing about it."""
    return ("." in n or len(re.sub(r"\D", "", n)) >= 3) and not re.fullmatch(r"(?:19|20)\d\d", n)


def in_layer(nums, layer):
    """The page's text layer holds every one of these numbers, and at least one carries information."""
    return bool(nums) and any(meaningful(x) for x in nums) and all(layer[x] > 0 for x in nums)


def informative(n):
    """A number that may be a result: with a decimal point, or at least 2 digits, and not a year."""
    return ("." in n or len(re.sub(r"\D", "", n)) >= 2) and not re.fullmatch(r"(?:19|20)\d\d", n)


def settle(va, vb, layer):
    """'A' or 'B' when both readings hold a number here and the page's text layer holds that reading's number and not
    the other's; else ''. (When one reading leaves the cell empty, the layer cannot say: the value is on the page either
    way, perhaps in the next row.)"""
    na, nb = nums_in_order(va), nums_in_order(vb)
    if not na or not nb:
        return ""
    ina, inb = in_layer(na, layer), in_layer(nb, layer)
    return "A" if ina and not inb else "B" if inb and not ina else ""


def last_header(h):
    """The lowest level of a header ("ResNet / Accuracy" -> "accuracy"): one AI may join a block's heading into the
    headers, the other may not."""
    return norm(str(h).split(" / ")[-1])


def merged_copy(ra, rb, i, j, k, vx, vy):
    """True when one reading leaves cell k of a row empty and the other repeats there the value of the same column a row
    above, which the first reading holds: a value merged over several rows, written once by one AI and in every row by
    the other (the prompt asks for once). Both readings hold the same value; it is a layout difference, not a
    disagreement."""
    if bool(vx.strip()) == bool(vy.strip()):
        return False
    full, rows_full, rows_empty, i_full, i_empty = (vx, ra, rb, i, j) if vx.strip() else (vy, rb, ra, j, i)

    def above(rows, r):     # the nearest non-empty cell k above row r
        for q in range(r - 1, -1, -1):
            cell = str(rows[q][0][k]) if k < len(rows[q][0]) else ""
            if cell.strip():
                return cell
        return None
    return above(rows_empty, i_empty) is not None and norm(above(rows_empty, i_empty)) == norm(full)


def compare_label(blocks_a, blocks_b, layer):
    """The flags for all the tables of one label on a page. The blocks of each reading are taken together, in order (one
    AI may write a table as one block, the other as two, or list side-by-side blocks in another order), each row with
    its block's column headers. Rows are aligned by their values; rows that moved (the same values elsewhere) are
    paired too."""
    flags = []
    label = (blocks_a or blocks_b)[0].get("label") or "(no label)"
    ha = Counter(last_header(h) for t in blocks_a for h in t.get("columns") or [])
    hb = Counter(last_header(h) for t in blocks_b for h in t.get("columns") or [])
    if ha != hb:
        flags.append({"kind": "header", "table": label, "A": sorted((ha - hb).elements()),
                      "B": sorted((hb - ha).elements()), "layer": ""})
    ra = [(r, t.get("columns") or []) for t in blocks_a for r in t.get("rows") or [] if any(str(x).strip() for x in r)]
    rb = [(r, t.get("columns") or []) for t in blocks_b for r in t.get("rows") or [] if any(str(x).strip() for x in r)]
    sa, sb = [row_values(r) for r, _ in ra], [row_values(r) for r, _ in rb]

    def labels_differ(i, j):
        la, lb = row_labels(ra[i][0]), row_labels(rb[j][0])
        if [norm_label(x) for x in la] != [norm_label(x) for x in lb]:
            flags.append({"kind": "label", "table": label, "row_A": i + 1, "row_B": j + 1,
                          "A": la, "B": lb, "values": list(sa[i]), "informative": any(informative(n) for n in sa[i]),
                          "layer": ""})

    left_a, left_b = [], []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            for i, j in zip(range(a0, a1), range(b0, b1)):
                labels_differ(i, j)
        elif op == "replace" and a1 - a0 == b1 - b0:
            for i, j in zip(range(a0, a1), range(b0, b1)):
                (x, ca), (y, cb) = ra[i], rb[j]
                for k in range(max(len(x), len(y))):
                    vx, vy = (str(x[k]) if k < len(x) else ""), (str(y[k]) if k < len(y) else "")
                    if norm(vx) == norm(vy):
                        continue
                    numeric = is_value(vx) or is_value(vy)
                    if not numeric and norm_label(vx) == norm_label(vy):
                        continue
                    if numeric and merged_copy(ra, rb, i, j, k, vx, vy):
                        continue
                    col = (ca[k] if k < len(ca) else "") or (cb[k] if k < len(cb) else "")
                    flags.append({"kind": "value" if numeric else "label", "table": label, "row_A": i + 1,
                                  "row_B": j + 1, "row": " | ".join(row_labels(x)) or " | ".join(row_labels(y)),
                                  "column": col, "A": vx, "B": vy, "layer": settle(vx, vy, layer) if numeric else "",
                                  **({"informative": any(informative(n) for n in nums_in_order(vx) + nums_in_order(vy))}
                                     if numeric else {})})
        else:
            left_a += range(a0, a1)
            left_b += range(b0, b1)
    # rows that moved: the same values, elsewhere in the other reading
    for i in list(left_a):
        j = next((j for j in left_b if sa[i] and sb[j] == sa[i]), None)
        if j is not None:
            left_a.remove(i)
            left_b.remove(j)
            labels_differ(i, j)
    for side, left, rows, sig in (("A", left_a, ra, sa), ("B", left_b, rb, sb)):
        for i in left:
            flags.append({"kind": "row", "table": label, "only_in": side, f"row_{side}": i + 1,
                          side: list(map(str, rows[i][0])), "informative": any(informative(n) for n in sig[i]),
                          "layer": side if in_layer(sig[i], layer) else ""})
    return flags


def data_numbers(answer, skip_tables=()):
    """{number: [where it is]} for the numbers a reading holds in its tables and among its figures' printed values."""
    out = {}
    for t in (answer or {}).get("tables") or []:
        if id(t) in skip_tables:
            continue
        cols = t.get("columns") or []
        for r in t.get("rows") or []:
            for k, x in enumerate(r):
                for n in nums_in_order(x):
                    out.setdefault(n, []).append(f"{t.get('label') or 'table'}: {' | '.join(row_labels(r))} / "
                                                 f"{cols[k] if k < len(cols) else ''}")
    for f in (answer or {}).get("figures") or []:
        for v in f.get("printed_values") or []:
            for n in nums_in_order(v.get("value", "")):
                out.setdefault(n, []).append(f"{f.get('label') or 'figure'} {v.get('panel', '')}: "
                                             f"{v.get('belongs_to', '')}")
    return out


def compare_page(a, b, layer):
    """The disagreements of one page's two readings (a, b: the answers), with what the text layer (a Counter of its
    numbers) settles."""
    a, b = a or {}, b or {}
    flags = []
    by_label = {}
    for side, ans in (("A", a), ("B", b)):
        for t in ans.get("tables") or []:
            by_label.setdefault(label_key(t), {"A": [], "B": []})[side].append(t)
    paired_a, paired_b = set(), set()
    for blocks in by_label.values():
        if blocks["A"] and blocks["B"]:
            paired_a |= {id(t) for t in blocks["A"]}
            paired_b |= {id(t) for t in blocks["B"]}
            flags += compare_label(blocks["A"], blocks["B"], layer)
    # the numbers of figures and of the tables only one reading has: compared as a whole
    da = data_numbers({"tables": [t for t in a.get("tables") or [] if id(t) not in paired_a],
                       "figures": a.get("figures")})
    db = data_numbers({"tables": [t for t in b.get("tables") or [] if id(t) not in paired_b],
                       "figures": b.get("figures")})
    alla, allb = Counter({k: len(v) for k, v in data_numbers(a).items()}), Counter({k: len(v) for k, v in data_numbers(b).items()})
    for side, mine, other_all, mine_all in (("A", da, allb, alla), ("B", db, alla, allb)):
        for n, where in mine.items():
            extra = mine_all[n] - other_all[n]
            if extra > 0:
                flags.append({"kind": "figure", "only_in": side, side: n, "count": min(extra, len(where)),
                              "where": where[:3], "informative": informative(n),
                              "layer": side if in_layer((n,), layer) else ""})
    return flags


def compare_paper(pid, run):
    """{page: flags} for one paper of a run of step 1."""
    texts, readings = c.page_texts(pid), c.load(run, pid)
    out = {}
    for pg in sorted(set(readings["A"]) & set(readings["B"])):
        a, b = readings["A"][pg].get("answer"), readings["B"][pg].get("answer")
        out[pg] = compare_page(a, b, c.numbers(texts.get(pg, "")))
    return out


KINDS = ("value", "row", "label", "figure", "header")


def summary_md(run_name, result):
    """A person's view of a comparison: per paper, the flags by kind and what the text layer settles; then each flag on a
    value that carries information, which the layer leaves unsettled (what step 2 must treat with care)."""
    lines = [f"# Comparison of the two readings, run {run_name}", "",
             "Flags: value (a cell with different numbers), row (a row only one reading has), label (the same values "
             "under different labels), figure (a number only one reading lists in figures or in tables the other lacks), "
             "header (column headers only one reading has). Settled: the page's text layer holds one reading's number "
             "and not the other's (only for informative numbers: a decimal point, or 3 digits or more).", "",
             "| Paper | Pages compared | Pages with flags | " + " | ".join(KINDS) +
             " | Settled A / B | Informative, unsettled |", "|---" * (len(KINDS) + 5) + "|"]
    tot = Counter()
    open_items = []
    for pid, pages in result.items():
        k = Counter(f["kind"] for fl in pages.values() for f in fl)
        st = Counter(f["layer"] for fl in pages.values() for f in fl if f["layer"])
        unsettled = [(pg, f) for pg, fl in pages.items() for f in fl if f.get("informative") and not f["layer"]]
        open_items += [(pid, pg, f) for pg, f in unsettled]
        flagged = sum(1 for fl in pages.values() if fl)
        tot.update(k)
        tot.update({"pages": len(pages), "flagged": flagged, "A": st["A"], "B": st["B"], "open": len(unsettled)})
        lines.append(f"| {pid} | {len(pages)} | {flagged} | " + " | ".join(str(k[x]) for x in KINDS) +
                     f" | {st['A']} / {st['B']} | {len(unsettled)} |")
    lines.append(f"| **All** | {tot['pages']} | {tot['flagged']} | " + " | ".join(str(tot[x]) for x in KINDS) +
                 f" | {tot['A']} / {tot['B']} | {tot['open']} |")
    lines += ["", "## Informative values the text layer does not settle", ""]
    for pid, pg, f in open_items:
        if f["kind"] == "value":
            what = f"{f['table']}, row {f.get('row') or f['row_A']}, column {f['column']}: A {f['A']!r}, B {f['B']!r}"
        elif f["kind"] == "label":
            what = (f"{f['table']}, values {', '.join(f['values'])}: labels A {' | '.join(f['A'])!r}, "
                    f"B {' | '.join(f['B'])!r}")
        elif f["kind"] == "row":
            what = f"{f['table']}, a row only {f['only_in']} has: {' | '.join(f[f['only_in']])}"
        else:
            what = f"{f[f['only_in']]} only in {f['only_in']} ({f['count']}x): {'; '.join(f['where'])}"
        lines.append(f"- {pid} p{pg}, {f['kind']}: {what}")
    return "\n".join(lines) + "\n"
