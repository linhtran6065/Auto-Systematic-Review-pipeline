"""Step 3a (code, no AI): merge the two AIs' extracted papers (step 2) into one merged.json per paper, with no ids.

Inputs per paper: A's and B's output/2_extraction/<paper>/<A|B>_extracted.json; both step-1 readings (rebuilt with the
addresses step 2 used, helpers/extraction/paper_reading.py); the PDF's text layer (step 0); the field list.

1. Cell map: which cell of A's reading is which cell of B's. Tables are aligned per page and label, rows by the values
   they hold (as in helpers/extraction/compare_readings.py), cells by column; figure values by figure, panel and number.
2. Number records (results and the numbers that are not results) are paired by the cell they come from; values stated
   in the running text by page and number. A pair can disagree in value, kind, scope, class, metric code, ...
3. Evaluations, models and metrics are paired through the results they share: each record's partner is the record of
   the other AI that most of its paired results point to. One record of one AI that is the partner of several records
   of the other is a difference in granularity: the merged records follow the finer split, linked to the coarser record.
   A result whose records do not match this mapping is flagged (e.g. a value filed under the wrong model).
4. Comparisons are paired by their research question and their two sides (the paired models, evaluations, subgroups).
5. The study record is compared field by field.
Every field of every pair is compared (exact, or loose for the descriptive text fields the field list marks "loose");
code checks add flags; a value disagreement is settled from the text layer when the layer holds one value only."""
import difflib
import re
from collections import Counter, defaultdict

import check_step1 as c
import compare_readings as cr
import extraction as ex
import fields as fl
import paper_reading as pr

LOOSE_MIN_WORD_OVERLAP = 0.6       # the pipeline's [extraction] loose_text_min_word_overlap
RECORD_TABLES = ("evaluations", "models", "metrics")
LINK = {"evaluations": "evaluation", "models": "model", "metrics": "metric"}
LOOSE_NAMES = {"dataset", "datasets", "organisms", "sub_category"}   # names compared loosely: wording differs between AIs
RESULT_FIELDS = ("value", "value_scale", "scope", "subgroup", "ci_lower", "ci_upper", "best_of_many", "value_kind")


# --- comparing values ---------------------------------------------------------------------------------------------------
def norm_name(x):
    return re.sub(r"[^a-z0-9]", "", str(x or "").lower())


def words(x):
    return set(re.findall(r"[a-z0-9]+", str(x or "").lower()))


GENERIC = {"own", "data", "dataset", "datasets", "images", "image", "set", "sets", "test", "the", "of", "and", "a"}


def stems(ws):
    """Words cut to a common stem: plural s (head / heads), and long words to their first 6 letters (classifier /
    classification, detector / detection)."""
    return {w[:6] if len(w) > 6 else (w[:-1] if len(w) > 3 and w.endswith("s") else w) for w in ws}


LIST_NAMES = {"datasets", "organisms", "component_tags"}     # "; "-separated lists: compared item by item
LOOSE_TEXT = {"proposed_model_architecture"}                   # free texts the analysis shows: compared loosely


def items_same(name, a, b):
    """Two "; "-separated lists: the same number of items, each item of one matching an item of the other (tags
    exactly; names loosely)."""
    xa = [x.strip() for x in str(a).split(";") if x.strip()]
    xb = [x.strip() for x in str(b).split(";") if x.strip()]
    if len(xa) != len(xb):
        return False
    if name == "component_tags":
        return sorted(map(norm_name, xa)) == sorted(map(norm_name, xb))
    left = list(xb)
    for x in xa:
        j = next((j for j, y in enumerate(left) if norm_name(x) == norm_name(y) or loose_same(x, y, generic=True)
                  or (name == "organisms" and same_class(x, y))), None)
        if j is None:
            return False
        left.pop(j)
    return True


NONE_PROPOSED = re.compile(r"\bno (?:single |new )?(?:proposed|model is proposed)|\bnot? (?:a )?single\b", re.I)


def same_description(a, b):
    """Two short descriptions of one thing (the proposed model): most words shared, measured against the LONGER text
    ("YOLOv8 and SegFormer; no single proposed" is not "YOLOv8"), detail numbers (layers, sizes) aside; and "no
    proposed model" never equals a named model."""
    if bool(NONE_PROPOSED.search(str(a))) != bool(NONE_PROPOSED.search(str(b))):
        return False
    wa, wb = stems(words(a)), stems(words(b))
    return not (wa | wb) or len(wa & wb) / max(len(wa), len(wb)) >= 0.5


def loose_same(a, b, generic=False, numbers=True):
    """The pipeline's loose rule for descriptive texts: the same numbers, and mostly the same words. generic=True
    leaves out generic words first (for names: "own data (OpenUrine)" and "own data (clinical validation)" differ)."""
    if numbers and c.numbers(str(a)) != c.numbers(str(b)):
        return False
    wa, wb = words(a), words(b)
    if generic:
        wa, wb = wa - GENERIC, wb - GENERIC
    wa, wb = stems(wa), stems(wb)
    return not (wa | wb) or len(wa & wb) / max(1, min(len(wa), len(wb))) >= LOOSE_MIN_WORD_OVERLAP


ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6", "seventh": "7",
            "eighth": "8", "ninth": "9", "tenth": "10"}


def ordinal_tokens(x):
    """The words of a name with ordinals as numbers ("1st", "first" -> "1"), to compare names whose words only differ
    in that way and in order ("fold 1" / "1st fold")."""
    out = []
    for t in re.findall(r"[a-z0-9]+", str(x or "").lower()):
        t = re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", t)
        out.append(ORDINALS.get(t, t))
    return out


def same_class(a, b):
    """Two names of a class or subgroup: equal after normalising, one inside the other ("Poly" / "Polymicrobial"), an
    abbreviated genus ("E. coli" / "Escherichia coli"), or mostly the same words."""
    na, nb = norm_name(a), norm_name(b)
    if na == nb:
        return True
    if not na or not nb:
        return False
    if sorted(ordinal_tokens(a)) == sorted(ordinal_tokens(b)):      # "fold 1" / "1st fold"
        return True
    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    if long_.startswith(short) and len(short) >= 3 and not re.search(r"\d", long_[len(short):]):
        return True      # an abbreviation or a clarifying addition ("Poly" / "Polymicrobial"); not "... (row 3)"
    ta, tb = re.findall(r"[a-z0-9]+", str(a).lower()), re.findall(r"[a-z0-9]+", str(b).lower())

    def genus(t):          # ["e", "coli"] -> ("e", "coli")
        return (t[0][0], tuple(t[1:])) if t else None
    if len(ta) >= 2 and len(tb) >= 2 and genus(ta) == genus(tb) and (len(ta[0]) == 1 or len(tb[0]) == 1):
        return True
    wa, wb = set(ta), set(tb)
    return len(wa & wb) / max(1, len(wa | wb)) >= 0.5


def same_value(f, a, b):
    if a in (None, "", []) and b in (None, "", []):
        return True
    if a in (None, "", []) or b in (None, "", []):
        return False
    t = f["type"] if f else "text"
    if t in ("number", "integer"):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    if t == "categories":
        return sorted(map(str, a)) == sorted(map(str, b)) if isinstance(a, list) and isinstance(b, list) else a == b
    if t in ("category", "yes_no"):
        return a == b
    if f and f.get("name") in LIST_NAMES:
        return norm_name(a) == norm_name(b) or items_same(f["name"], a, b)
    if f and f.get("name") in LOOSE_NAMES:
        return norm_name(a) == norm_name(b) or loose_same(a, b, generic=True)
    if f and f.get("name") in LOOSE_TEXT:
        return norm_name(a) == norm_name(b) or same_description(a, b)
    if f and f.get("compare") == "loose":
        return loose_same(a, b) or norm_name(a) == norm_name(b)
    return norm_name(a) == norm_name(b)


def compare_fields(table_fields, a, b, skip=()):
    """{field: {"A", "B", "agree"}} for two records (dicts of json-named fields)."""
    out = {}
    for f in table_fields:
        k = fl.json_name(f)
        if k in skip or f["type"] in ("ref", "refs"):
            continue
        va, vb = (a or {}).get(k), (b or {}).get(k)
        out[k] = {"A": va, "B": vb, "agree": same_value(f, va, vb)}
    return out


def split_qualifier(x):
    """'Escherichia coli (row 3)' -> ('Escherichia coli', 'row 3'); no qualifier -> (x, '')."""
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", str(x or ""))
    return (m.group(1), m.group(2)) if m and m.group(1).strip() else (str(x or ""), "")


def telling_qualifiers(records):
    """The subgroup names an AI uses with two or more different qualifiers in a paper: there the qualifier tells
    subgroups apart ('E. coli (row 3)' / 'E. coli (row 8)'); elsewhere it only describes ('(20 sheets)', 'None (no
    bacteria)')."""
    seen = defaultdict(set)
    for r in records:
        if r.get("subgroup"):
            base, q = split_qualifier(r["subgroup"])
            if norm_name(q):
                seen[norm_name(base)].add(norm_name(q))
    return {b for b, qs in seen.items() if len(qs) > 1}


def same_subgroup(a, b, tell_a, tell_b):
    ba, qa = split_qualifier(a)
    bb, qb = split_qualifier(b)
    qa = qa if norm_name(ba) in tell_a else ""
    qb = qb if norm_name(bb) in tell_b else ""
    if not (qa or qb):
        return same_class(ba, bb) or same_class(a, b)
    return same_class(ba, bb) and norm_name(qa) == norm_name(qb)


# --- 1. the cell map between the two readings ---------------------------------------------------------------------
def _value_cells(row):
    return [j for j, x in enumerate(row, 1) if cr.is_value(x)]


def cell_map(ra, rb):
    """{A address: B address} for the table cells and figure values that are the same printed value."""
    m = {}

    def table_blocks(rd):
        """{(page, label): [(address, [(row number, row)])]}: the tables of a reading under one label on a page."""
        groups = defaultdict(list)
        for addr, b in rd["blocks"].items():
            if b["kind"] != "table":
                continue
            rows = [(i, row) for i, row in enumerate(b["rows"], 1) if any(str(x).strip() for x in row)]
            groups[(b["page"], cr.label_key(b))].append((addr, rows))
        return groups

    def flat(blocks):
        """Each row as its cells [(address, row number, column, text)], the blocks one after the other."""
        return [[(addr, i, k, x) for k, x in enumerate(row, 1)] for addr, rows in blocks for i, row in rows]

    def joined(blocks):
        """Blocks with the same number of rows side by side (one reading split a table by columns into two blocks
        with the same label, e.g. 'Fig. 4C' as 4 + 3 columns where the other has one block of 7): row n of each."""
        if len(blocks) < 2 or len({len(rows) for _a, rows in blocks}) != 1:
            return None
        return [[(addr, rows[n][0], k, x) for addr, rows in blocks for k, x in enumerate(rows[n][1], 1)]
                for n in range(len(blocks[0][1]))]

    def values(cells):
        return tuple(n for *_x, t in cells if cr.is_value(t) for n in cr.nums_in_order(t))

    def align(rows_a, rows_b):
        sa, sb = [values(r) for r in rows_a], [values(r) for r in rows_b]
        pairs, left_a, left_b = [], [], []
        for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
            if op == "equal" or (op == "replace" and a1 - a0 == b1 - b0):
                pairs += list(zip(range(a0, a1), range(b0, b1)))
            else:
                left_a += range(a0, a1)
                left_b += range(b0, b1)
        for i in list(left_a):           # rows that moved: the same values elsewhere
            j = next((j for j in left_b if sa[i] and sb[j] == sa[i]), None)
            if j is not None:
                left_a.remove(i)
                left_b.remove(j)
                pairs.append((i, j))
        return pairs, sum(1 for i, j in pairs if sa[i] and sa[i] == sb[j])
    ga, gb = table_blocks(ra), table_blocks(rb)
    for key in set(ga) & set(gb):
        # the blocks as they are; and, when one reading split a table by columns, its blocks side by side: the
        # alignment with the most rows of equal values is used
        opts = [(x, y) for x in (flat(ga[key]), joined(ga[key])) for y in (flat(gb[key]), joined(gb[key]))
                if x is not None and y is not None]
        best = None
        for rows_a, rows_b in opts:
            pairs, score = align(rows_a, rows_b)
            if best is None or score > best[0]:
                best = (score, rows_a, rows_b, pairs)
        _, rows_a, rows_b, pairs = best
        for i, j in pairs:
            ca, cb = rows_a[i], rows_b[j]
            va, vb = [x for x in ca if cr.is_value(x[3])], [x for x in cb if cr.is_value(x[3])]
            if len(va) == len(vb):
                cols = list(zip(va, vb))
            elif len(ca) == len(cb):
                cols = list(zip(ca, cb))
            else:
                cols = list(zip(va, vb))
            for (aa, ia, ka, _ta), (ab, ib, kb, _tb) in cols:
                m[f"{aa} r{ia} c{ka}"] = f"{ab} r{ib} c{kb}"

    def fig_values(rd):
        groups = defaultdict(list)
        for addr, b in rd["blocks"].items():
            if b["kind"] != "figure":
                continue
            key = (b["page"], pr.source_key(b["label"], addr))
            for i, v in enumerate(b["values"], 1):
                # a value with "[?]" was not fully readable: its number is not used to pair it
                nums = () if "[?]" in str(v.get("value", "")) else cr.nums_in_order(v.get("value", ""))
                groups[key].append((f"{addr} v{i}", cr.norm_label(v.get("panel") or ""), nums,
                                    words(v.get("belongs_to"))))
        return groups
    fa, fb = fig_values(ra), fig_values(rb)
    def overlap(x, y):
        return len(x & y) / max(1, len(x | y))
    def by_position(xa, xb):
        """Two lists of a panel's values in the same order: the same count, and most readable numbers equal position
        by position (a value one AI could not read, "[?]", has no number and does not count against it)."""
        both = [(p, q) for p, q in zip(xa, xb) if p[2] and q[2]]
        return (len(xa) == len(xb) and len(xa) >= 3 and len(both) >= 3
                and sum(p[2] == q[2] for p, q in both) / len(both) >= 0.8)
    for key in set(fa) & set(fb):
        # first by position, panel by panel, then for the whole figure: equal numbers in a panel (five bars at 66.9)
        # with some values unreadable in one reading would otherwise pair one bar off
        done_a, done_b = set(), set()
        pa, pb = defaultdict(list), defaultdict(list)
        for x in fa[key]:
            pa[x[1]].append(x)
        for x in fb[key]:
            pb[x[1]].append(x)
        for panel in set(pa) & set(pb):
            if by_position(pa[panel], pb[panel]):
                for x, y in zip(pa[panel], pb[panel]):
                    m[x[0]] = y[0]
                    done_a.add(x[0])
                    done_b.add(y[0])
        rest_a = [x for x in fa[key] if x[0] not in done_a]
        rest_b = [x for x in fb[key] if x[0] not in done_b]
        if by_position(rest_a, rest_b):
            for x, y in zip(rest_a, rest_b):
                m[x[0]] = y[0]
                done_a.add(x[0])
                done_b.add(y[0])
        left_b = [x for x in fb[key] if x[0] not in done_b]
        left_a = []
        for addr, panel, nums, bw in [x for x in fa[key] if x[0] not in done_a]:
            # the same number twice in a panel (e.g. two models at 88.3): the one that belongs to the same thing
            cand = [k for k, (_, p, n, _w) in enumerate(left_b) if p == panel and n == nums and nums]
            if not cand:
                cand = [k for k, (_, _p, n, _w) in enumerate(left_b) if n == nums and nums]
            if cand:
                j = max(cand, key=lambda k: (overlap(bw, left_b[k][3]), -k))
                m[addr] = left_b.pop(j)[0]
            else:
                left_a.append((addr, panel, nums, bw))
        # a value one AI could not read ("[?]3.35%" with no number): the other AI's value in the same panel that
        # belongs to the same thing
        for addr, panel, nums, bw in left_a:
            cand = [k for k, (_, p, n, w) in enumerate(left_b) if p == panel and (not nums or not n) and overlap(bw, w) >= 0.3]
            if cand:
                j = max(cand, key=lambda k: overlap(bw, left_b[k][3]))
                m[addr] = left_b.pop(j)[0]
    return m


# --- 2. pairing the number records ------------------------------------------------------------------------------------
def _single(r):
    cells = ex.expand(r.get("from"))
    return cells[0] if len(cells) == 1 else None


def pair_numbers(da, db, cmap, metric_code):
    """[(A record or None, B record or None)] for every number record of either AI that is a result, or that is paired
    with the other AI's result (a disagreement of kind). Records holding a range of cells (numbers that are not results)
    are paired through each cell they cover."""
    ra, rb = da["results"], db["results"]
    at_b = defaultdict(list)                      # B address -> [B record index]
    for j, r in enumerate(rb):
        for a in ex.expand(r.get("from")):
            at_b[a].append(j)
    used_a, used_b, pairs = set(), set(), []
    for i, r in enumerate(ra):
        cells = ex.expand(r.get("from"))
        if len(cells) != 1:
            continue
        cand = [j for j in at_b.get(cmap.get(cells[0]), []) if j not in used_b or len(ex.expand(rb[j].get("from"))) > 1]
        if not cand:
            continue
        # two records in one cell (two metrics): the same metric code first, then the same value
        cand.sort(key=lambda j: (metric_code("B", rb[j]) != metric_code("A", r),
                                 rb[j].get("value") != r.get("value"), j))
        j = cand[0]
        used_a.add(i)
        if len(ex.expand(rb[j].get("from"))) == 1:
            used_b.add(j)
        pairs.append((i, j))
    # values stated in the running text: same page (or the next), same value, same metric code if possible
    text_b = [j for j, r in enumerate(rb) if j not in used_b and re.fullmatch(r"\s*p\d+\s*", str(r.get("from") or ""))]
    for i, r in enumerate(ra):
        if i in used_a or not re.fullmatch(r"\s*p\d+\s*", str(r.get("from") or "")):
            continue
        pa = int(re.sub(r"\D", "", r["from"]))
        cand = [j for j in text_b if j not in used_b and rb[j].get("value") is not None and r.get("value") is not None
                and abs(float(rb[j]["value"]) - float(r["value"])) < 1e-9
                and abs(int(re.sub(r"\D", "", rb[j]["from"])) - pa) <= 1]
        cand.sort(key=lambda j: (metric_code("B", rb[j]) != metric_code("A", r), j))
        if cand:
            used_a.add(i)
            used_b.add(cand[0])
            pairs.append((i, cand[0]))
    # results still unpaired: the same printed value in the same table or figure on the same page (a row one reading
    # shifted), paired when the match is unique
    for i, r in enumerate(ra):
        if i in used_a or not r.get("is_result") or r.get("value") is None or len(ex.expand(r.get("from"))) != 1:
            continue
        cand = [j for j, y in enumerate(rb) if j not in used_b and y.get("is_result") and y.get("value") is not None
                and abs(float(y["value"]) - float(r["value"])) < 1e-9 and y.get("page") == r.get("page")
                and norm_name(y.get("source")) == norm_name(r.get("source")) and len(ex.expand(y.get("from"))) == 1]
        if len(cand) == 1:
            used_a.add(i)
            used_b.add(cand[0])
            pairs.append((i, cand[0]))
    out = []
    for i, j in pairs:
        if ra[i].get("is_result") or rb[j].get("is_result"):
            out.append((ra[i], rb[j]))
    out += [(r, None) for i, r in enumerate(ra) if i not in used_a and r.get("is_result")]
    paired_b = {j for _, j in pairs}
    out += [(None, r) for j, r in enumerate(rb) if j not in paired_b and r.get("is_result")]
    return out


# --- 3. pairing evaluations, models and metrics through the results --------------------------------------------------
def pair_records(table, pairs, da, db):
    """The merged records of one table: [{"A": name or None, "B": name or None, "granularity": ...}] and the links
    {("A", name) or ("B", name): merged index}. Each record's partner is the other AI's record most of its paired
    results point to; a record that is the partner of several records of the other AI is coarser: the merged records
    follow the finer split."""
    link = LINK[table]
    n = Counter()
    for a, b in pairs:
        if a and b and a.get("is_result") and b.get("is_result") and a.get(link) and b.get(link):
            n[(a[link], b[link])] += 1
    dom_b = {}                                    # A name -> its B partner
    dom_a = {}
    for (x, y), k in n.items():
        if k > n.get((x, dom_b.get(x)), 0):
            dom_b[x] = y
        if k > n.get((dom_a.get(y), y), 0):
            dom_a[y] = x
    names_a = [r.get("name") for r in da.get(table) or []]
    names_b = [r.get("name") for r in db.get(table) or []]
    merged, where = [], {}
    done_a, done_b = set(), set()
    for x in names_a:                              # A finer: several A records share one B partner
        y = dom_b.get(x)
        if y is None or x in done_a:
            continue
        group_a = [x2 for x2 in names_a if dom_b.get(x2) == y and dom_a.get(y) is not None]
        group_b = [y2 for y2 in names_b if dom_a.get(y2) == x]
        if len(group_a) > 1 and all(dom_b.get(x2) == y for x2 in group_a):
            for x2 in group_a:
                where[("A", x2)] = len(merged)
                merged.append({"A": x2, "B": y, "granularity": "A finer"})
                done_a.add(x2)
            where[("B", y)] = where[("A", group_a[0])]
            done_b.add(y)
        elif len(group_b) > 1:
            for y2 in group_b:
                where[("B", y2)] = len(merged)
                merged.append({"A": x, "B": y2, "granularity": "B finer"})
                done_b.add(y2)
            where[("A", x)] = where[("B", group_b[0])]
            done_a.add(x)
        else:
            where[("A", x)] = where[("B", y)] = len(merged)
            merged.append({"A": x, "B": y, "granularity": "same" if dom_a.get(y) == x else "partial"})
            done_a.add(x)
            done_b.add(y)
    # records no paired result links: paired by their names; then by their content when the two are each other's only
    # match (e.g. "Liang et al. 23 (DPFN)" / "Liang et al. (23)"; metrics also need the same code); else one AI only
    left_b = [y for y in names_b if y not in done_b]
    left_a = []
    for x in names_a:
        if x in done_a:
            continue
        y = next((y for y in left_b if norm_name(y) == norm_name(x)), None)
        if y:
            left_b.remove(y)
            where[("A", x)] = where[("B", y)] = len(merged)
            merged.append({"A": x, "B": y, "granularity": "same", "paired_by": "name"})
        else:
            left_a.append(x)
    recs_a = {r.get("name"): r for r in da.get(table) or []}
    recs_b = {r.get("name"): r for r in db.get(table) or []}

    def content_same(x, y):
        a, b = recs_a.get(x) or {}, recs_b.get(y) or {}
        if table == "metrics" and a.get("metric") != b.get("metric"):
            return False
        return loose_same(x, y) or descriptions_match(table, x, a, y, b)
    cand_a = {x: [y for y in left_b if content_same(x, y)] for x in left_a}
    cand_b = {y: [x for x in left_a if y in cand_a[x]] for y in left_b}
    for x in left_a:
        if len(cand_a[x]) == 1 and cand_b[cand_a[x][0]] == [x]:
            y = cand_a[x][0]
            left_b.remove(y)
            where[("A", x)] = where[("B", y)] = len(merged)
            merged.append({"A": x, "B": y, "granularity": "same", "paired_by": "content"})
        else:
            where[("A", x)] = len(merged)
            merged.append({"A": x, "B": None, "granularity": "only A"})
    for y in left_b:
        where[("B", y)] = len(merged)
        merged.append({"A": None, "B": y, "granularity": "only B"})
    return merged, where


STOP = {"et", "al", "method", "methods", "model", "models", "on", "the", "of", "a", "an", "and", "with", "test", "set",
        "sets", "dataset", "data", "images", "image", "proposed", "trained", "training", "own", "for", "in", "by"}
DESCRIBE = {"models": ("model",), "evaluations": ("dataset", "evaluation_set"),
            "metrics": ("metric_as_reported",)}


def describing_words(table, name, rec_):
    """The words that say what a record is, without reference marks and common words: for a model its architecture
    name (the "model" field; setting words such as "s0 fp32" would match different models), else its name and main
    fields."""
    if table == "models" and (rec_ or {}).get("model"):
        text = str(rec_["model"])
    else:
        text = " ".join([str(name or "")] + [str((rec_ or {}).get(k) or "") for k in DESCRIBE[table]])
    text = re.sub(r"\[\d+(?:[,–-]\s*\d+)*\]", " ", text)
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def descriptions_match(table, a_name, a_rec, b_name, b_rec):
    """Two records paired through their results must also look like the same thing: for metrics the same metric code;
    for models and evaluations at least one describing word in common (a value filed under the wrong model, e.g. a
    block of rows shifted in one reading, links records that share no word)."""
    # metrics: their codes are compared as a field of their own (a row of its own if they differ); here the names
    return bool(describing_words(table, a_name, a_rec) & describing_words(table, b_name, b_rec))


# --- the merge of one paper ------------------------------------------------------------------------------------------
def merge_paper(pid, da, db, fields):
    ra, rb = pr.build(pid, "A"), pr.build(pid, "B")
    cmap = cell_map(ra, rb)
    # the text layer per page: a hint settles a value only from its own page (a number elsewhere in the paper, e.g.
    # "0-1.2 FPS" in the text, says nothing about a bar label "[?]1.2" in a raster figure)
    layers = {p: c.numbers(t) for p, t in c.page_texts(pid).items()}
    lists = {s: {t: {r.get("name"): r for r in d.get(t) or []} for t in RECORD_TABLES} for s, d in (("A", da), ("B", db))}

    def metric_code(side, r):
        return lists[side]["metrics"].get(r.get("metric"), {}).get("metric")
    pairs = pair_numbers(da, db, cmap, metric_code)
    tell = {s: telling_qualifiers(d.get("results") or []) for s, d in (("A", da), ("B", db))}
    rec, where = {}, {}
    for t in RECORD_TABLES:
        rec[t], where[t] = pair_records(t, pairs, da, db)
        tf = fl.table(fields, t)["fields"]
        for m in rec[t]:
            a = lists["A"][t].get(m["A"]) if m["A"] else None
            b = lists["B"][t].get(m["B"]) if m["B"] else None
            m["fields"] = compare_fields(tf, a, b)
            m["descriptions_match"] = bool(a and b) and descriptions_match(t, m["A"], a, m["B"], b)
            m["agree"] = bool(a and b) and m["descriptions_match"] and all(v["agree"] for v in m["fields"].values())
            m["flags"] = ([] if m["granularity"] in ("same",) else [f"granularity: {m['granularity']}"])
            if a and b and not m["descriptions_match"]:
                m["flags"].append("paired through their results, but the two records describe different things")
            m["quote"] = {"A": (a or {}).get("quote"), "B": (b or {}).get("quote")}
            m["notes"] = {"A": (a or {}).get("notes"), "B": (b or {}).get("notes")}
            m["unclear"] = {"A": (a or {}).get("unclear") or [], "B": (b or {}).get("unclear") or []}
            if t == "models":
                m["factors"] = {"A": (a or {}).get("factors"), "B": (b or {}).get("factors")}
    rf = {f["name"]: f for f in fl.table(fields, "results")["fields"]}
    results = []
    for a, b in pairs:
        item = {"A": a, "B": b, "flags": []}
        results.append(item)
        if a and b:
            item["agreement"] = "paired"
            cmp = {}
            for k in RESULT_FIELDS:
                f = rf.get(k)
                va, vb = a.get(k), b.get(k)
                ok = same_subgroup(va, vb, tell["A"], tell["B"]) if k == "subgroup" else same_value(f, va, vb)
                cmp[k] = {"A": va, "B": vb, "agree": ok}
            cmp["is_result"] = {"A": a.get("is_result"), "B": b.get("is_result"),
                                "agree": a.get("is_result") == b.get("is_result")}
            for t in RECORD_TABLES:
                k = LINK[t]
                ia, ib = where[t].get(("A", a.get(k))), where[t].get(("B", b.get(k)))
                idx = ia          # the finer record when the two AIs split it differently
                if ib is not None and rec[t][ib]["granularity"] == "B finer" and rec[t][ib]["A"] == a.get(k):
                    idx = ib
                linked = idx is not None and rec[t][idx]["A"] == a.get(k) and rec[t][idx]["B"] == b.get(k)
                ok = ((ia is not None and ia == ib) or linked) and rec[t][idx]["descriptions_match"]
                cmp[k] = {"A": a.get(k), "B": b.get(k), "agree": ok}
                item[k] = idx if idx is not None else ib
            item["fields"] = cmp
            item["agree"] = all(v["agree"] for v in cmp.values())
            if not cmp["value"]["agree"]:
                page = a.get("page") or b.get("page")
                # a value with an unreadable digit ("[?]1.2") holds no number to look for; but the other AI's value
                # fits it when its printed text has the same readable digits ("97.[?]" / "97.8")
                no_q = lambda x: re.sub(r"\S*\[\?\]\S*", "", str(x or ""))   # noqa: E731
                side = cr.settle(no_q(a.get("printed")), no_q(b.get("printed")), layers.get(page) or Counter())
                how = f"; the text layer has {side}'s" if side else "; the text layer does not settle it"
                pa_, pb_ = str(a.get("printed") or ""), str(b.get("printed") or "")
                if ("[?]" in pa_) != ("[?]" in pb_):
                    q_, full, other = (pa_, pb_, "B") if "[?]" in pa_ else (pb_, pa_, "A")
                    pattern = re.escape(q_.strip()).replace(re.escape("[?]"), r"\d+")
                    if re.fullmatch(pattern, full.strip()):
                        side = other
                        how = (f"; {'A' if other == 'B' else 'B'}'s value has an unreadable digit, and {other}'s fits its "
                               f"readable digits (check on the page)")
                item["suggested_value"] = {"A": a.get("value"), "B": b.get("value")}.get(side)
                item["flags"].append(f"values differ (A {a.get('printed')!r}, B {b.get('printed')!r})" + how)
        else:
            r, side = (a, "A") if a else (b, "B")
            item["agreement"] = f"only {side}"
            item["agree"] = False
            for t in RECORD_TABLES:
                name = r.get(LINK[t])
                cands = [k for k, x in enumerate(rec[t]) if x.get(side) == name]
                if len(cands) <= 1:
                    item[LINK[t]] = cands[0] if cands else where[t].get((side, name))
                    continue
                # the record was split by the other AI: the finer record that paired results of the same source and
                # metric use; if that does not settle it, flagged
                # (for a model or metric, also of the same evaluation: context from another test set does not settle
                # it, e.g. a method split by the other AI per training set)
                use = Counter()
                for a2, b2 in pairs:
                    if a2 and b2 and (a2 if side == "A" else b2).get(LINK[t]) == name:
                        o = (a2 if side == "A" else b2)
                        if o.get("source") == r.get("source") and o.get("metric") == r.get("metric") and (
                                t == "evaluations" or o.get("evaluation") == r.get("evaluation")):
                            other_side = "B" if side == "A" else "A"
                            k = where[t].get((other_side, (b2 if side == "A" else a2).get(LINK[t])))
                            if k in cands:
                                use[k] += 1
                if len(use) == 1:
                    item[LINK[t]] = next(iter(use))
                else:
                    item[LINK[t]] = cands[0]
                    item.setdefault("flags", []).append(
                        f"{side}: link to {LINK[t]} ambiguous ({', '.join(str(rec[t][k][('B' if side == 'A' else 'A')]) for k in cands)})")
        r = a or b
        item["page"], item["source"] = r.get("page"), r.get("source")
        item["cell"] = {"A": (a or {}).get("from"), "B": (b or {}).get("from")}
        item["printed"] = {"A": (a or {}).get("printed"), "B": (b or {}).get("printed")}
        for s, x in (("A", a), ("B", b)):
            if not x:
                continue
            if x.get("is_result") and x.get("value_found_in_cell") is False and not (
                    a and b and not item["fields"]["value"]["agree"]):      # a value row covers it
                item["flags"].append(f"{s}: value not found in its cell")
            if x.get("repeats") and not x.get("repeat_agrees"):
                item["flags"].append(f"{s}: repeats {x['repeats']} but the numbers differ")
            if x.get("unclear"):
                item["flags"].append(f"{s}: unclear {', '.join(map(str, x['unclear']))}")
    # where else each kept value is printed: a repeat (the same number in another table or figure, kept once by step 2)
    # names the cell it repeats; the kept result is then also in the repeat's source (comparisons pair within a source)
    also = {"A": defaultdict(set), "B": defaultdict(set)}
    for s_, d in (("A", da), ("B", db)):
        for x in d.get("results") or []:
            if x.get("repeats") and not x.get("is_result") and x.get("source"):
                also[s_][str(x["repeats"]).strip()].add(x["source"])
    for item in results:
        srcs = set()
        for s_ in ("A", "B"):
            cell_ = (item.get("cell") or {}).get(s_)
            if cell_:
                srcs |= also[s_].get(str(cell_).strip(), set())
        item["also_printed_in"] = sorted(x for x in srcs if norm_name(x) != norm_name(item.get("source")))
    # one name per table or figure: the two AIs may write its label with other punctuation or case ("FIGURE 4" /
    # "FIGURE 4."), which would make one figure two sources in the final data
    canon = {}
    for item in results:
        src = item.get("source")
        if src:
            item["source"] = canon.setdefault(norm_name(src), re.sub(r"[\s.:;,]+$", "", str(src)))
    # two values under one key of the MERGED data (evaluation, model, metric, scope, subgroup): after the finer
    # records of one AI have split what the other put together
    seen = defaultdict(list)
    for k, item in enumerate(results):
        x = item["A"] or item["B"]
        if x and x.get("is_result"):
            seen[(item.get("evaluation"), item.get("model"), item.get("metric"), x.get("scope"),
                  norm_name(x.get("subgroup")))].append(k)
    for key, ks in seen.items():
        vals = {(results[k]["A"] or results[k]["B"]).get("value") for k in ks}
        if len(vals) > 1:
            srcs = {results[k].get("source") for k in ks}
            for k in ks:
                results[k]["flags"].append(f"two values under one key ({', '.join(map(str, sorted(vals, key=str)))}; "
                                           f"from {', '.join(map(str, sorted(srcs, key=str)))})")
    # the same value under two metric records of the same code (e.g. a "recall" column recoded as accuracy that repeats
    # the accuracy column): a possible repeat, for the person (keep one)
    def codes(k):
        x = rec["metrics"][k] if k is not None else None
        return {v for v in ((x or {}).get("fields", {}).get("metric", {}).get(s_) for s_ in ("A", "B")) if v}
    same = defaultdict(list)
    for k, item in enumerate(results):
        x = item["A"] or item["B"]
        if x and x.get("is_result") and item.get("metric") is not None:
            for code in codes(item.get("metric")):
                same[(item.get("evaluation"), item.get("model"), code, x.get("scope"), norm_name(x.get("subgroup")),
                      x.get("value"))].append(k)
    for key, ks in same.items():
        if len({results[k].get("metric") for k in ks}) > 1:
            for k in ks:
                flag = (f"same value under two metric records ({key[2]} {key[5]}; "
                        f"{', '.join(sorted({str(results[j].get('source')) for j in ks}))})")
                if flag not in results[k]["flags"]:
                    results[k]["flags"].append(flag)
    comps = merge_comparisons(da, db, where, fields, rec)
    study = merge_study(da, db, fields)
    return {"paper_id": pid, "fields_version": fields["version"], "study": study, **rec, "results": results,
            "comparisons": comps, "cell_map_size": len(cmap),
            "checks": {"A": da.get("checks"), "B": db.get("checks")}}


def group_of(rec_, where):
    """{(side, name): group} for one table: a record and the records the other AI splits it into share one group, named
    by the coarser record (the same for both sides); records paired one to one are their own group."""
    out = {}
    for (side, name), idx in where.items():
        m = rec_[idx]
        if m["granularity"] == "A finer":
            out[(side, name)] = ("B", m["B"])      # B's record is the coarse one
        elif m["granularity"] == "B finer":
            out[(side, name)] = ("A", m["A"])
        else:
            out[(side, name)] = ("pair", idx)
    return out


def merge_comparisons(da, db, where, fields, rec=None):
    """Comparisons paired by research question and their two sides: the models and evaluations of both sides at the level
    of the paired records (a record and the finer records it is split into count as one), and the subgroups loosely; of
    several candidates, the one agreeing in most fields."""
    cf = fl.table(fields, "comparisons")["fields"]
    groups = {t: group_of(rec[t], where[t]) for t in ("models", "evaluations")} if rec else None

    def sides(side, c_):
        g = lambda t, k: (groups[t].get((side, c_.get(k))) if groups else where[t].get((side, c_.get(k))))   # noqa: E731
        return (g("models", "baseline_model"), g("evaluations", "baseline_evaluation"),
                g("models", "comparison_model"), g("evaluations", "comparison_evaluation"))
    ca, cb = da.get("comparisons") or [], db.get("comparisons") or []
    sb = [sides("B", y) for y in cb]
    out, used = [], set()
    for x in ca:
        sa = sides("A", x)
        cand = [j for j, y in enumerate(cb) if j not in used and y.get("rq") == x.get("rq") and sb[j] == sa and None not in sa
                and same_class(x.get("baseline_subgroup"), y.get("baseline_subgroup"))
                and same_class(x.get("comparison_subgroup"), y.get("comparison_subgroup"))]
        best, score = None, -1
        for j in cand:
            sc = sum(v["agree"] for v in compare_fields(cf, x, cb[j]).values())
            if sc > score:
                best, score = j, sc
        y = cb[best] if best is not None else None
        if best is not None:
            used.add(best)
        fieldsc = compare_fields(cf, x, y)
        if y is not None:
            fieldsc["one_factor"] = {"A": x.get("one_factor"), "B": y.get("one_factor"),
                                     "agree": x.get("one_factor") == y.get("one_factor")}
        out.append({"A": x, "B": y, "agreement": "paired" if y else "only A", "fields": fieldsc,
                    "agree": bool(y) and all(v["agree"] for v in fieldsc.values()),
                    "made_by_code": {"A": x.get("made_by_code"), "B": (y or {}).get("made_by_code")}})
    for j, y in enumerate(cb):
        if j not in used:
            out.append({"A": None, "B": y, "agreement": "only B", "fields": compare_fields(cf, None, y),
                        "agree": False, "made_by_code": {"A": None, "B": y.get("made_by_code")}})
    return out


def merge_study(da, db, fields):
    out = {}
    for f in fl.table(fields, "study")["fields"]:
        ea, eb = (da.get("study") or {}).get(f["name"]) or {}, (db.get("study") or {}).get(f["name"]) or {}
        va, vb = ea.get("value"), eb.get("value")
        out[f["name"]] = {"A": va, "B": vb, "status": {"A": ea.get("status"), "B": eb.get("status")},
                          "quote": {"A": ea.get("quote"), "B": eb.get("quote")},
                          "agree": same_value(f, va, vb),     # the value is what goes into the data; a status
                          "status_differs": ea.get("status") != eb.get("status")}   # difference is shown, not decided
    return out
