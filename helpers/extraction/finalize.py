"""Step 3d (code): apply the person's decisions to the merged data and write the final workbook.

Reads: every paper's <output>/3_merge/<paper>/merged_ids.json; <output>/3_merge/checking_groups.json (each 'To decide' row
with all its ids and what it applies to); the decisions: the 'To decide' and 'Random check' sheets of
<output>/3_merge/checking.xlsx, and any <output>/3_merge/decisions/*.csv (columns group, decision, final_value, note,
decided_by) and <output>/3_merge/decisions/random_*.csv (columns paper_id, id, correct, correct_value, note); a CSV
decision overrides the workbook's.
Writes: <output>/4_final/extraction_final.xlsx and extraction_<table>.csv, with every derived column made by the
pipeline's final-table code (helpers/extraction/final_tables.py), plus the new columns (results: source, page, cell, printed, agreement;
comparisons: one_factor, made_by_code; models: factors); and <output>/4_final/finalize_report.md.

Defaults where no decision is given yet ("pending"): A's version (a result or record only one AI has: kept). Free text
fields that are not sent to the person: the non-empty text, else A's."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import fields as fl
import final_tables
import paths
import review_settings as rs

STEP3 = paths.OUT / "3_merge"
FINAL = paths.OUT / "4_final"
NR = "not reported"
TABLES = ("evaluations", "models", "metrics")
PREFIX = {"evaluations": "E", "models": "M", "metrics": "K"}
LINK = {"evaluations": "evaluation", "models": "model", "metrics": "metric"}


CARRIED = ("carried.csv", "random_carried.csv", "random_fields_carried.csv")   # written by carry.py


def csv_rows(f):
    """The rows of a person's CSV file (decisions or corrections). A row with more cells than the header (a value with a
    comma not in quotes) stops the run: read as it is, the value would be cut at the comma without a word."""
    with open(f, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    bad = [i + 2 for i, r in enumerate(rows) if None in r]
    if bad:
        raise ValueError(f"{f}: line(s) {bad} have more cells than the header (a comma in a value not in quotes?)")
    return rows


def read_decisions(step3=None):
    """The person's decisions of a step-3 folder (default: this run's 3_merge/): {group: {"decision", "final_value",
    "note", "decided_by"}}, {(paper, result id): {"correct", ...}} (the random check) and {(paper, table, id, field):
    {"correct", ...}} (the random check of fields). Read in this order, a later entry overriding an earlier one: what
    carry.py carried over from an earlier run (decisions/*carried.csv), what is typed in checking.xlsx, then every
    other decisions/*.csv (decisions_<name>.csv, random_<name>.csv, random_fields_<name>.csv)."""
    step3 = Path(step3) if step3 else STEP3
    wb, folder = step3 / "checking.xlsx", step3 / "decisions"
    dec, rnd, rnd_fields = {}, {}, {}
    pick = lambda r, keys: {k: _null(str(r.get(k, "") or "").strip()) if k == "final_value" else  # noqa: E731
                            str(r.get(k, "") or "").strip() for k in keys}
    DEC, RND = ("decision", "final_value", "note", "decided_by"), ("correct", "correct_value", "note")

    def from_csv(f):
        for r in csv_rows(f):
            if f.name.startswith("random_fields_"):
                if (r.get("correct") or "").strip():
                    rnd_fields[(r["paper_id"], r["table"], r.get("id") or "", r["field"])] = pick(r, RND)
            elif f.name.startswith("random_"):
                if (r.get("correct") or "").strip():
                    rnd[(r["paper_id"], r["id"])] = pick(r, RND)
            elif (r.get("decision") or "").strip():
                dec[r["group"]] = pick(r, DEC)

    csvs = sorted(f for f in folder.glob("*.csv") if not f.name.startswith("corrections")) if folder.is_dir() else []
    for f in csvs:
        if f.name in CARRIED:
            from_csv(f)
    if wb.exists():
        for r in pd.read_excel(wb, sheet_name="To decide", dtype=str).fillna("").to_dict("records"):
            if str(r.get("decision", "")).strip():
                dec[r["group"]] = pick(r, DEC)
        for r in pd.read_excel(wb, sheet_name="Random check", dtype=str).fillna("").to_dict("records"):
            if str(r.get("correct", "")).strip():
                rnd[(r["paper_id"], r["id"])] = pick(r, RND)
        try:
            for r in pd.read_excel(wb, sheet_name="Random check (fields)", dtype=str).fillna("").to_dict("records"):
                if str(r.get("correct", "")).strip():
                    rnd_fields[(r["paper_id"], r["table"], r["id"], r["field"])] = pick(r, RND)
        except ValueError:
            pass
    for f in csvs:
        if f.name not in CARRIED:
            from_csv(f)
    return dec, rnd, rnd_fields


def read_corrections(step3=None):
    """decisions/corrections*.csv: the person's corrections of errors no row asked about (e.g. a field both AIs left
    empty although the paper gives it). Columns: paper_id, table (study / evaluations / models / metrics / results /
    comparisons), id (the merged id, e.g. E2 or R3; empty for the study), field, value, unclear (yes: the field is
    marked unclear), note. field "keep" with value "no" leaves a result, record or comparison out; field "note" only
    adds the note."""
    out = []
    for f in sorted(((Path(step3) if step3 else STEP3) / "decisions").glob("corrections*.csv")):
        out += [{k: _null((v or "").strip()) if k == "value" else (v or "").strip() for k, v in r.items()}
                for r in csv_rows(f)]
    return out


def _null(v):
    """A value a person typed as "null" (any case) means empty: not reported."""
    return "" if str(v).strip().lower() == "null" else v


def _num(x):
    """A number from a decision or correction: a whole number as written ("4678") stays whole, not "4678.0"."""
    try:
        return int(str(x).strip()) if re.fullmatch(r"\s*-?\d+\s*", str(x)) else float(x)
    except (TypeError, ValueError):
        return x


def _cell(v):
    """A value as the pipeline's final tables hold it: categories joined with "; ", empty = not reported."""
    if v is None or v == "" or v == []:
        return NR
    if isinstance(v, list):
        return "; ".join(map(str, v))
    return v


def _split_q(x):
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", str(x or ""))
    return (m.group(1), m.group(2)) if m and m.group(1).strip() else (str(x or ""), "")


def _norm(x):
    """A class name compared without case, spaces and punctuation, and without the type-strain mark after a strain
    number ("NBRC 109757T" / "NBRC 109757")."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"(?<=\d)[Tᵀ](?=\W|$)", "", str(x or "")).lower())


class _AssignSep:
    """Splits a decision's field assignments: at a ";" or (outside brackets) a comma that is followed by another
    "field=". A ";" that is not is part of the value, so a list field can be set ("datasets=own data; DIBaS",
    "differences=backbone; input size; one_factor=no"); "model_id=NEW: ViT (comparator, setting=x)" stays one."""
    NEXT = re.compile(r"\s*[a-z_]+\s*=")

    def split(self, text):
        out, cur, depth = [], "", 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            if (ch == ";" and self.NEXT.match(text, i + 1)) or (ch == "," and depth == 0 and self.NEXT.match(text, i + 1)):
                out.append(cur); cur = ""
                continue
            cur += ch
        return out + [cur]


ASSIGN_SEP = _AssignSep()   # between two field assignments of a decision
UNCLEAR_NAME = {"evaluation_id": "evaluation", "model_id": "model", "metric_id": "metric"}   # as the AIs name them
HARMONISED = []      # (paper, the spelling used, a variant joined to it): listed in the report for the person
REVIVED = []         # (paper, record id, fields): records an added result uses, with fields the AIs disagree on
RANDOM_NOT_VALUE = []  # (paper, result id, text): random-check answers "wrong" whose correct value is not a number


def harmonise_subgroups(res, comps, counts, pid=""):
    """In place: the subgroup (class) names of a paper's kept results and comparisons, variants of one name joined to
    its most used spelling. Two names are one class when they are equal after normalising, or one is the other with a
    qualifier in brackets, or one's qualifier is the other ("Multi (polymicrobial)" / "Polymicrobial"); not when the
    paper uses two or more qualifiers for the base name (they tell classes apart), and not when the qualifier holds a
    number or a comparison ("Gram-negative rods (crops with confidence ≥ 0.99)" is a subset, not a spelling)."""
    names = Counter(str(x["v"].get("subgroup") or "") for x in res.values() if x["keep"])
    for x in comps.values():
        for k in ("baseline_subgroup", "comparison_subgroup"):
            names[str(x["v"].get(k) or "")] += 0
    names = {n: c for n, c in names.items() if n.strip() and n != NR}
    quals = defaultdict(set)
    for n in names:
        b, q = _split_q(n)
        if q:
            quals[_norm(b)].add(_norm(q))
    telling = {b for b, qs in quals.items() if len(qs) > 1}
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            n = parent[n]
        return n

    def same(a, b):
        if _norm(a) == _norm(b):
            return True
        for x, y in ((a, b), (b, a)):
            bx, qx = _split_q(x)
            if not qx or _norm(bx) in telling:
                continue
            if re.search(r"[\d<>≤≥=%]", qx):   # a condition ("crops with confidence ≥ 0.99", "K-12"), not a spelling:
                continue                         # it tells a subset or another class apart

            if _norm(bx) == _norm(y):                    # "None (no bacteria)" / "None"
                return True
            # "Multi (polymicrobial)" / "Polymicrobial": only when the part before the bracket is a plain name (no
            # band, list or number: "confidence >0.54, <=0.74; class U-15 (GNC)" is not the class "GNC" itself)
            if _norm(qx) == _norm(y) and not re.search(r"[;,<>≤≥=\d]", bx):
                return True
        return False
    ns = sorted(names)
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            if same(a, b):
                parent[find(b)] = find(a)
    groups = defaultdict(list)
    for n in ns:
        groups[find(n)].append(n)
    canon = {}
    for members in groups.values():
        if len(members) > 1:
            c = max(members, key=lambda n: (names[n], -len(n)))
            canon.update({n: c for n in members if n != c})
            HARMONISED.extend((pid, c, n) for n in members if n != c)
    for x in res.values():
        s_ = str(x["v"].get("subgroup") or "")
        if s_ in canon:
            x["v"]["subgroup"] = canon[s_]
            counts["subgroups_harmonised"] += 1
    for x in comps.values():
        for k in ("baseline_subgroup", "comparison_subgroup"):
            s_ = str(x["v"].get(k) or "")
            if s_ in canon:
                x["v"][k] = canon[s_]


def _s_key(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def pick(side, a, b):
    return (a if side == "A" else b) if (a if side == "A" else b) not in (None, "", []) else None


def text_default(a, b):
    return a if a not in (None, "", []) else b


def finalize_paper(m, groups, dec, rnd, fields, counts, rnd_fields=None, corrections=()):
    pid = m["paper_id"]
    rnd_fields = rnd_fields or {}
    tfields = {t["name"]: t for t in fields["tables"]}
    # --- defaults ---
    rec_values = {t: {} for t in TABLES}
    rec_keep = {t: {} for t in TABLES}
    for t in TABLES:
        for rec in m[t]:
            vals = {}
            # a record one AI splits more finely takes that AI's own description (else the finer records would all
            # carry the coarse record's text and look like duplicates); otherwise A's, then B's
            first, second = ("B", "A") if rec.get("granularity") == "B finer" else ("A", "B")
            for f in tfields[t]["fields"]:
                k = fl.json_name(f)
                if f["type"] in ("ref", "refs"):
                    continue
                v = rec["fields"].get(k, {})
                vals[f["name"]] = text_default(v.get(first), v.get(second)) if f["type"] == "text" else \
                    (v.get(first) if v.get(first) not in (None, "", []) or rec[first] else v.get(second))
            rec_values[t][rec["id"]] = vals
            rec_keep[t][rec["id"]] = True
    side_id = {t: defaultdict(list) for t in TABLES}       # (side, AI's name) -> merged record ids
    for t in TABLES:
        for rec in m[t]:
            for s in ("A", "B"):
                if rec.get(s):
                    side_id[t][(s, rec[s])].append(rec["id"])
    res = {}
    for r in m["results"]:
        base = r["A"] if r["A"] else r["B"]
        out = {k: base.get(k) for k in ("scope", "subgroup", "value", "value_scale", "ci_lower", "ci_upper",
                                        "best_of_many", "value_kind")}
        out.update({f"{LINK[t]}_id": r.get(f"{LINK[t]}_id") for t in TABLES})
        keep = bool(base.get("is_result"))
        res[r["id"]] = {"r": r, "v": out, "keep": keep, "agreement": "both agreed" if r.get("agree") else
                        ("only " + r["agreement"][-1] if r["agreement"] != "paired" else "pending (A's version)")}
    comps = {}
    for cmp_ in m["comparisons"]:
        x = cmp_["A"] if cmp_["A"] else cmp_["B"]
        comps[cmp_["id"]] = {"c": cmp_, "v": dict(x), "keep": True}
    study = {k: (v["A"] if v["A"] not in (None, "", []) else v["B"]) for k, v in m["study"].items()}

    def link_from(side, r, k):
        name = (r[side] or {}).get(LINK[k] if k in LINK else k)
        ids = side_id[k].get((side, name), [])
        other = "B" if side == "A" else "A"
        for i in ids:      # prefer the record paired with the other AI's record of this result
            rec = next((x for x in m[k] if x["id"] == i), None)
            if rec and rec.get(other) == (r[other] or {}).get(LINK[k]):
                return i
        return ids[0] if ids else None
    # --- decisions, group by group ---
    NAME_FIELD = {"models": "model", "evaluations": "evaluation_set", "metrics": "metric_as_reported"}

    created = {}   # (table, name) -> the id of a record a decision created in this paper

    def new_record(t, result_ids, name, sets=None):
        """'model_id=NEW: <name>' on results: a record no AI made (e.g. one AI's shifted reading left a method's rows
        with no record of their own): a copy of the record the first result links to now, under the new name; the
        results are linked to it."""
        k = f"{LINK[t]}_id"
        if (t, name) in created:           # the same new record named again (another row or a correction): reused
            for i in result_ids:
                if i in res:
                    res[i]["v"][k] = created[(t, name)]
                    res[i]["agreement"] = "decided: other (new record)"
            return
        base = next((res[i]["v"].get(k) for i in result_ids if i in res and res[i]["v"].get(k)), None)
        n = max([int(re.sub(r"\D", "", x["id"]) or 0) for x in m[t]] + [0]) + 1
        new_id = f"{PREFIX[t]}{n}"
        rec = {"id": new_id, "A": name, "B": None, "fields": {}, "granularity": "same", "unclear": {},
               "factors": dict((next((x for x in m[t] if x["id"] == base), {}) or {}).get("factors") or {})}
        m[t].append(rec)
        created[(t, name)] = new_id
        # every field present (empty when there is no record to copy, e.g. for a result the AIs missed)
        rec_values[t][new_id] = {**{f["name"]: None for f in tfields[t]["fields"] if f["type"] not in ("ref", "refs")},
                                 **(rec_values[t].get(base) or {}), NAME_FIELD[t]: name, **(sets or {})}
        rec_keep[t][new_id] = True
        for i in result_ids:
            if i in res:
                res[i]["v"][k] = new_id
                res[i]["agreement"] = "decided: other (new record)"
        counts["records_created"] += 1

    def new_name(v):
        """'NEW: <name> (comparator, setting=...)': the new record's name, and the fields its trailing bracket sets."""
        text_ = str(v)[3:].lstrip(" :").strip()
        mb = re.search(r"\s*\(((?:[^()]*=|comparator|variant|proposed)[^()]*)\)\s*$", text_)
        sets = {}
        for item in (mb.group(1).split(",") if mb else []):
            item = item.strip()
            if "=" in item:
                k_, v_ = (y.strip() for y in item.split("=", 1))
                sets[k_] = v_
            elif item in ("comparator", "variant", "proposed"):
                sets["model_role"] = item
        return (text_[:mb.start()].strip() if mb else text_) or text_, sets

    def assign(kind, ids, text):
        """'field=value; field=value' on the items of a row (results, records, comparisons or the study). Inside a split
        part, where ";" separates the parts, the assignments are separated by commas: 'other factor_type=data,
        sub_category=synthetic data: C12 C13' (a comma followed by another 'field=' starts a new assignment)."""
        for part in [x for x in ASSIGN_SEP.split(str(text)) if "=" in x]:
            f, v = (y.strip() for y in part.split("=", 1))
            v = _null(v)
            t_new = next((t for t in TABLES if f == f"{LINK[t]}_id"), None)
            if t_new and str(v).upper().startswith("NEW"):
                new_record(t_new, ids, *new_name(v))
                return
            v = _num(v) if f in ("value", "ci_lower", "ci_upper") else v
            for i in ids:
                if i in res:
                    res[i]["v"][f] = v
                    res[i]["agreement"] = "decided: other"
                elif i in comps:
                    comps[i]["v"][f] = v
                elif kind.startswith("study"):
                    study[f] = v
                else:
                    for t in TABLES:
                        if i in rec_values[t]:
                            rec_values[t][i][f] = v

    alias = {t: {} for t in TABLES}      # a merged record -> the record it was merged into

    def merge_into(t, ids, target):
        """Records ids merged into target: their results and comparisons now use target; they are left out."""
        for i in ids:
            if i == target:
                continue
            rec_keep[t][i] = False
            alias[t][i] = target
            for x in res.values():
                if x["v"].get(f"{LINK[t]}_id") == i:
                    x["v"][f"{LINK[t]}_id"] = target

    def apply(kind, choice, val, ids):
        side = "A" if choice == "a" else "B" if choice == "b" else None
        if choice == "drop" and (kind.startswith(("record_field:", "record_describe:", "record_granularity:"))
                                 or kind == "metric_granularity"):
            # a record row decided "drop": the records are left out, with every result linked to them (e.g. a column
            # that prints the same numbers as another one under another name)
            t = "metrics" if kind == "metric_granularity" else kind.split(":")[1]
            for i in ids:
                if i in rec_keep[t]:
                    rec_keep[t][i] = False
                    for x in res.values():
                        if x["v"].get(f"{LINK[t]}_id") == i:
                            x["keep"] = False
                            x["agreement"] = "left out with its record by decision"
            return
        if choice == "other" and "=" in val and kind != "result_value":
            assign(kind, ids, val)
            return
        if choice.startswith("merge into") or (choice == "other" and val.lower().startswith("merge into")):
            target = (choice if choice.startswith("merge into") else val.lower()).replace("merge into", "").strip().upper()
            for t in TABLES:
                if any(i in rec_values[t] for i in ids):
                    merge_into(t, ids, target)
            return
        if kind == "result_value":
            for i in ids:
                x = res[i]
                x["v"]["value"] = _num(val) if choice == "other" else (x["r"][side] or {}).get("value") if side else x["v"]["value"]
                x["agreement"] = f"decided: {choice}"
        elif kind.startswith("result_field:"):
            f = kind.split(":", 1)[1]
            for i in ids:
                x = res[i]
                if choice == "other":
                    x["v"][f] = _num(val) if f in ("ci_lower", "ci_upper") else val
                elif side:
                    x["v"][f] = (x["r"][side] or {}).get(f)
                x["agreement"] = f"decided: {choice}"
        elif kind.startswith("result_link:"):
            k = kind.split(":", 1)[1] + "s"
            for i in ids:
                x = res[i]
                if side:
                    x["v"][f"{LINK[k]}_id"] = link_from(side, x["r"], k) or x["v"][f"{LINK[k]}_id"]
                x["agreement"] = f"decided: {choice}"
        elif kind == "result_kind":
            for i in ids:
                x = res[i]
                if side:
                    x["keep"] = bool((x["r"][side] or {}).get("is_result"))
                    x["v"]["value_kind"] = (x["r"][side] or {}).get("value_kind")
                x["agreement"] = f"decided: {choice}"
        elif kind.startswith("result_only:"):
            owner = kind.split(":", 1)[1]
            for i in ids:
                res[i]["keep"] = choice == "keep" or side == owner
                res[i]["agreement"] = f"only {owner}, {'kept' if res[i]['keep'] else 'dropped'} by decision"
        elif kind.startswith("flag:"):
            for i in ids:
                if choice == "drop":
                    res[i]["keep"] = False
                res[i]["agreement"] = f"decided: {choice}"
        elif kind.startswith("record_field:"):
            _, t, f = kind.split(":")
            recs_ = {x["id"]: x for x in m[t] if x["id"] in ids}
            # a record only one AI has, added to the row (its value is the other side's of the row): the value the
            # chosen side gives the row's paired records
            side_vals = Counter(_s_key(x["fields"].get(f, {}).get(side)) for x in recs_.values() if side and x.get(side))
            for i in ids:
                if choice == "other":
                    rec_values[t][i][f] = val
                elif side:
                    rec = recs_[i]
                    if rec.get(side):
                        rec_values[t][i][f] = rec["fields"].get(f, {}).get(side)
                    elif side_vals:
                        rec_values[t][i][f] = json.loads(side_vals.most_common(1)[0][0])
        elif kind in ("metric_granularity",) or kind.startswith("record_granularity:"):
            t = "metrics" if kind == "metric_granularity" else kind.split(":", 1)[1]
            recs = [x for x in m[t] if x["id"] in ids]
            if recs and side:
                finer = "A" if recs[0]["granularity"] == "A finer" else "B"
                if side != finer:       # the coarser split is right: the finer records that share one coarse record
                    by_coarse = defaultdict(list)       # of the other AI are merged into the first of them
                    for x in recs:
                        by_coarse[x[side]].append(x)
                    for grp in by_coarse.values():
                        target = grp[0]["id"]
                        for k, v in grp[0]["fields"].items():
                            rec_values[t][target][k] = v.get(side)
                        merge_into(t, [x["id"] for x in grp], target)
        elif kind.startswith("record_only:"):
            _, t, owner = kind.split(":")
            for i in ids:
                rec_keep[t][i] = choice == "keep" or side == owner
        elif kind.startswith("comparison_only:"):
            owner = kind.split(":", 1)[1]
            for i in ids:
                comps[i]["keep"] = choice == "keep" or side == owner
        elif kind.startswith("comparison_field:"):
            f = kind.split(":", 1)[1]
            for i in ids:
                c_ = comps[i]["c"]
                if choice == "other":
                    comps[i]["v"][f] = val
                elif side and c_[side]:
                    comps[i]["v"][f] = c_[side].get(f)
        elif kind.startswith("study_field:"):
            f = kind.split(":", 1)[1]
            if choice == "other":
                study[f] = val
            elif side:
                study[f] = m["study"][f][side]

    for g in groups:
        d = dec.get(g["group"])
        if not d:
            counts["pending"] += 1
            continue
        counts["decided"] += 1
        choice, val = d["decision"].strip().lower(), d["final_value"]
        if choice == "split":
            # 'A: M19 M22; B: rest' or 'other one_factor=no: C18 C23; ok: rest'
            parts, done_ids = [], set()
            for part in [x for x in val.split(";") if ":" in x]:
                head, ids_txt = part.rsplit(":", 1)
                ids_ = [x for x in re.split(r"[\s,]+", ids_txt.strip()) if x]
                parts.append((head.strip(), ids_))
            for head, ids_ in parts:
                these = [i for i in g["ids"] if i not in done_ids] if ids_ == ["rest"] else [i for i in ids_ if i in g["ids"]]
                done_ids |= set(these)
                sub_choice, _, sub_val = head.partition(" ")
                apply(g["kind"], sub_choice.lower(), sub_val, these)
            continue
        apply(g["kind"], choice, val, g["ids"])
    random_notes = []   # (result id, note): random-check corrections that are not a value, added to the notes below
    for (p, i), r in rnd.items():
        if p != pid or i not in res:
            continue
        counts["random_checked"] += 1
        if r["correct"].lower() in ("no", "n", "false"):
            counts["random_wrong"] += 1
            cv = str(r["correct_value"] or "").strip()
            if cv and isinstance(_num(cv), (int, float)):
                res[i]["v"]["value"] = _num(cv)
            elif cv:   # not a value (e.g. "not a result", "metric should be ..."): kept as a note for the person
                random_notes.append((i, f"random check: wrong, {cv}"))
                RANDOM_NOT_VALUE.append((pid, i, cv))
            res[i]["agreement"] = "both agreed, corrected in the random check"
        elif res[i]["agreement"] == "both agreed":
            res[i]["agreement"] = "both agreed, confirmed in the random check"
    for (p, t, i, f), r in rnd_fields.items():
        if p != pid:
            continue
        counts["random_fields_checked"] += 1
        if r["correct"].lower() in ("no", "n", "false"):
            counts["random_fields_wrong"] += 1
            if t == "study":
                study[f] = r["correct_value"]
            elif i in rec_values.get(t, {}):
                rec_values[t][i][f] = r["correct_value"]
    # --- the person's corrections (decisions/corrections.csv) ---
    factors_override = {}
    final_factors = {}      # model id -> its factor levels, after the corrections
    extra_unclear = defaultdict(set)      # (table, id) -> fields marked unclear by a correction
    settled = defaultdict(set)            # (table, id) -> fields a correction set without an unclear mark
    extra_notes = defaultdict(list)
    for i_, n_ in random_notes:
        extra_notes[("results", i_)].append(n_)
    # a comparison both AIs missed: rows of table comparisons with id NEW<n>, one field each (rq, factor_type,
    # sub_category, description, differences, baseline_/comparison_model_id, _evaluation_id, _subgroup, same_model,
    # one_factor, ...): added as a comparison of its own
    new_c = defaultdict(dict)
    for c_ in [x for x in corrections if x.get("paper_id") == pid and x.get("table") == "comparisons"
               and str(x.get("id", "")).upper().startswith("NEW")]:
        new_c[c_["id"]][c_["field"]] = c_.get("value", "")
        if c_.get("note"):
            new_c[c_["id"]].setdefault("_notes", []).append(c_["note"])
    # a comparison across test sets for a factor of the models (id NEWF<n>): fields rq, factor_type, sub_category,
    # description, differences, factor, baseline_level, levels ("; "-separated): every two kept models that differ only
    # in that factor (the baseline level, the one that gives the model less, against each other level) are paired, each on its own test set (e.g. models
    # fine-tuned and tested on a large vs a small dataset); a model with several test sets is matched to the other's
    # by their descriptions (the level names left out). one_factor and same_model are "no": the test data change too.
    newf = {k: v for k, v in new_c.items() if k.upper().startswith("NEWF")}
    new_c = {k: v for k, v in new_c.items() if k not in newf}
    side_new = []      # (comparison, side field, 'NEW: <name>'): a side on a record a decision or correction creates
    for key_, vals in new_c.items():
        n = max([int(re.sub(r"\D", "", i) or 0) for i in comps] + [0]) + 1
        cid = f"C{n}"
        sides = {k: vals.get(k, "") for k in ("baseline_model_id", "baseline_evaluation_id", "comparison_model_id",
                                              "comparison_evaluation_id")}
        for k in sides:
            if str(sides[k]).upper().startswith("NEW"):
                side_new.append((cid, k, sides[k]))
                sides[k] = ""
        v = {k: x for k, x in vals.items() if k not in sides and not k.startswith("_")}
        v["made_by_code"] = ""
        comps[cid] = {"c": {"id": cid, **sides, "A": None, "B": None}, "v": v, "keep": True}
        extra_notes[("comparisons", cid)].append("added by the person (both AIs missed it): " + " ".join(vals.get("_notes", [])))
        counts["comparisons_added"] += 1
    # a result both AIs missed: rows of table results with id NEW<n>, one field each (evaluation_id, model_id,
    # metric_id, scope, subgroup, value, value_scale, best_of_many, value_kind; and page, source, printed: where it is)
    new_r = defaultdict(dict)
    for c_ in [x for x in corrections if x.get("paper_id") == pid and x.get("table") == "results"
               and str(x.get("id", "")).upper().startswith("NEW")]:
        new_r[c_["id"]][c_["field"]] = c_.get("value", "")
        if c_.get("note"):
            new_r[c_["id"]].setdefault("_notes", []).append(c_["note"])
        if c_.get("unclear", "").lower() in ("yes", "y", "true"):
            new_r[c_["id"]].setdefault("_unclear", []).append(c_["field"])
    for key_, vals in new_r.items():
        n = max([int(re.sub(r"\D", "", i) or 0) for i in res] + [0]) + 1
        rid = f"R{n}"
        where_ = {k: vals.get(k, "") for k in ("page", "source", "printed")}
        v = {k: (_num(x) if k in ("value", "ci_lower", "ci_upper") else x) for k, x in vals.items()
             if k not in where_ and not k.startswith("_")}
        v.setdefault("value_kind", "performance")
        res[rid] = {"r": {"id": rid, "A": None, "B": None, "source": where_["source"], "page": _num(where_["page"]),
                          "cell": {"A": f"p{where_['page']}" if where_["source"] == "text" else ""},
                          "printed": {"A": where_["printed"], "B": where_["printed"]}, "also_printed_in": []},
                    "v": v, "keep": True, "agreement": "added by the person (both AIs missed it)"}
        extra_notes[("results", rid)].append("added by the person (both AIs missed it): " + " ".join(vals.get("_notes", [])))
        extra_unclear[("results", rid)].update(UNCLEAR_NAME.get(f, f) for f in vals.get("_unclear", []))
        counts["results_added"] += 1
        for k_ in ("evaluation_id", "model_id", "metric_id"):       # on a record no AI made: 'NEW: <name>'
            if str(v.get(k_) or "").upper().startswith("NEW"):
                new_record(next(t for t in TABLES if k_ == f"{LINK[t]}_id"), [rid], *new_name(v[k_]))
                res[rid]["agreement"] = "added by the person (both AIs missed it)"
        # a record the added result uses may have had no row at the merge (nothing used it then): its fields the AIs
        # disagree on are listed in the report, for the person to settle in the corrections
        import checking_sheet as cs_
        for t_, k_ in (("evaluations", "evaluation_id"), ("models", "model_id"), ("metrics", "metric_id")):
            rec_ = next((x for x in m[t_] if x["id"] == v.get(k_)), None)
            if rec_ and rec_.get("A") and rec_.get("B"):
                open_ = [f for f, fv in rec_["fields"].items() if not fv["agree"] and cs_.decided(t_, f)
                         and not any(c2.get("paper_id") == pid and c2.get("id") == rec_["id"] and c2.get("field") == f
                                     for c2 in corrections)]
                if open_:
                    REVIVED.append((pid, rec_["id"], ", ".join(open_)))
    for c_ in [x for x in corrections if x.get("paper_id") == pid and not (x.get("table") in ("comparisons", "results") and
                                                                             str(x.get("id", "")).upper().startswith("NEW"))]:
        t, i, f, v = c_.get("table"), c_.get("id") or "", c_.get("field"), c_.get("value", "")
        key = (t, i)
        if c_.get("note"):
            extra_notes[key].append(f"correction ({f}): {c_['note']}")
        if c_.get("unclear", "").lower() in ("yes", "y", "true") and f not in ("note", "keep", "unclear"):
            extra_unclear[key].add(UNCLEAR_NAME.get(f, f))
        elif f not in ("note", "keep", "unclear"):
            settled[key].add(f)      # the person set the value and did not mark it unclear: the AIs' mark is cleared
        if f == "unclear":          # mark a field unclear, no change to its value
            extra_unclear[key].add(UNCLEAR_NAME.get(v, v))
            counts["corrections"] += 1
            continue
        if t == "results" and i.startswith("source=") and f == "source":
            old_src = i[len("source="):]
            hit = [x for x in res.values() if (x["r"].get("source") or "") == old_src]
            for x in hit:
                x["source_override"] = v
            if not hit:
                print(f"  correction not applied (no results from source {old_src!r}): {pid}")
                continue
        elif f == "note":
            pass
        elif t == "results" and i in res and f in ("model_id", "evaluation_id", "metric_id") and v.upper().startswith("NEW"):
            new_record(next(t_ for t_ in TABLES if f == f"{LINK[t_]}_id"), [i], *new_name(v))   # a record no AI made
        elif t == "results" and i in res:
            if f == "keep":
                res[i]["keep"] = v.lower() in ("yes", "y", "true")
            else:
                res[i]["v"][f] = _num(v) if f in ("value", "ci_lower", "ci_upper") else v
            res[i]["agreement"] = "corrected by the person"
        elif t == "models" and i in rec_values[t] and f == "factors":
            factors_override[i] = v            # a model's factor levels (JSON, e.g. {"pretraining": "transfer learning"})
        elif t in TABLES and i in rec_values[t]:
            if f == "keep":
                rec_keep[t][i] = v.lower() in ("yes", "y", "true")
            else:
                rec_values[t][i][f] = _num(v) if f.startswith("n_") else v
        elif t == "comparisons" and i in comps and f in SIDE_FIELDS and v.upper().startswith("NEW"):
            side_new.append((i, f, v))         # a side on a record a decision or correction creates: by its name
            continue
        elif t == "comparisons" and i in comps:
            if f == "keep":
                comps[i]["keep"] = v.lower() in ("yes", "y", "true")
            else:
                comps[i]["v"][f] = v
        elif t == "study":
            study[f] = _num(v) if f.startswith("n_") else v
        else:
            print(f"  correction not applied (no such item): {pid} {t} {i} {f}")
            continue
        counts["corrections"] += 1
    for i, f, v in side_new:      # after every result link, so the record exists whatever the order of the rows
        t_ = "models" if f.endswith("_model_id") else "evaluations"
        name_ = new_name(v)[0]
        if (t_, name_) in created:
            comps[i]["v"][f] = created[(t_, name_)]
            counts["corrections"] += 1
        else:
            print(f"  correction not applied (no record created under that name): {pid} {i} {f} {name_!r}")
    # only performance values are results (field list, results.value_kind): a value a decision or correction gave
    # another kind (e.g. non_bacterial_class) is left out, as the merge leaves out the values the AIs gave another kind
    for x in res.values():
        if x["keep"] and (x["v"].get("value_kind") or "performance") != "performance":
            x["keep"] = False
            x["agreement"] += f"; left out: its kind is {x['v']['value_kind']}"
            counts["results_not_performance"] += 1
    def add_across_test_sets():
        def factors_of(rec):
            if rec["id"] in factors_override:
                try:
                    return json.loads(factors_override[rec["id"]])
                except ValueError:
                    return {}
            f_ = rec.get("factors") or {}
            return (f_.get("B") or f_.get("A")) if rec.get("granularity") == "B finer" else (f_.get("A") or f_.get("B")) or {}
        evals_of = defaultdict(set)
        for x in res.values():
            if x["keep"] and x["v"].get("model_id"):
                evals_of[x["v"]["model_id"]].add(x["v"].get("evaluation_id"))
        ev_text = {e["id"]: str(rec_values["evaluations"].get(e["id"], {}).get("evaluation_set") or "") for e in m["evaluations"]}
        for key_, vals in newf.items():
            fac, base_lv = vals.get("factor", ""), vals.get("baseline_level", "")
            levels = [x.strip() for x in vals.get("levels", "").split(";") if x.strip()]
            mods = [(rec["id"], factors_of(rec) or {}) for rec in m["models"] if rec_keep["models"].get(rec["id"])]
            groups = defaultdict(dict)
            for mid, f_ in mods:
                if str(f_.get(fac)) in [base_lv] + levels:
                    rest = tuple(sorted((k, str(v)) for k, v in f_.items() if k != fac))
                    groups[rest].setdefault(str(f_.get(fac)), []).append(mid)
            lv_words = {w for lv in [base_lv] + levels for w in re.findall(r"[a-z0-9]+", lv.lower())}

            def words_(e):      # the describing words, without numbers (sizes, counts) and the level names
                return set(re.findall(r"[a-z]+", ev_text.get(e, "").lower())) - lv_words
            for rest, by_lv in groups.items():
                for bm in by_lv.get(base_lv, []):
                    for lv in levels:
                        for cm in by_lv.get(lv, []):
                            eb, ec = sorted(evals_of.get(bm, ())), sorted(evals_of.get(cm, ()))
                            pairs_ = []
                            if len(eb) == 1 and len(ec) == 1:
                                pairs_ = [(eb[0], ec[0])]
                            else:
                                # each test set to the other's that shares the most describing words, when that best
                                # match is unique and mutual (controlled to controlled, both to both)
                                sc = {(e1, e2): len(words_(e1) & words_(e2)) for e1 in eb for e2 in ec}

                                def best(e, side):
                                    cand = sorted(((v_, o) for (a_, b_), v_ in sc.items() for o in [b_ if side == 0 else a_]
                                                   if (a_ if side == 0 else b_) == e), reverse=True)
                                    return cand[0][1] if cand and cand[0][0] > 0 and (len(cand) == 1 or cand[1][0] < cand[0][0]) else None
                                for e1 in eb:
                                    e2 = best(e1, 0)
                                    if e2 and best(e2, 1) == e1:
                                        pairs_.append((e1, e2))
                            for e1, e2 in pairs_:
                                # a pair a kept comparison already makes (e.g. the AIs listed it), either way round,
                                # is not added again: it would count twice
                                sid = lambda x, k: x["v"].get(k) or x["c"].get(k)   # noqa: E731  (a decision may relink a side)
                                have = {(sid(x, "baseline_model_id"), sid(x, "baseline_evaluation_id"),
                                         sid(x, "comparison_model_id"), sid(x, "comparison_evaluation_id"))
                                        for x in comps.values() if x.get("keep")}
                                if (bm, e1, cm, e2) in have or (cm, e2, bm, e1) in have:
                                    counts["across_pairs_listed_already"] += 1
                                    continue
                                n = max([int(re.sub(r"\D", "", i) or 0) for i in comps] + [0]) + 1
                                cid = f"C{n}"
                                v = {k: x for k, x in vals.items() if k not in ("factor", "baseline_level", "levels") and not k.startswith("_")}
                                v["differences"] = "; ".join([d for d in [v.get("differences", "")] if d] + [f"{fac}: {base_lv} -> {lv}"])
                                v.update({"one_factor": "no", "same_model": "no", "made_by_code": f"across test sets: {fac}"})
                                comps[cid] = {"c": {"id": cid, "baseline_model_id": bm, "baseline_evaluation_id": e1,
                                                    "comparison_model_id": cm, "comparison_evaluation_id": e2, "A": None, "B": None},
                                              "v": v, "keep": True}
                                extra_notes[("comparisons", cid)].append("added by the person (both AIs missed it): "
                                                                         + " ".join(vals.get("_notes", [])))
                                counts["comparisons_added"] += 1
    add_across_test_sets()      # after the corrections: their factors, and the results they keep or drop
    # --- one spelling per class within the paper (e.g. "None (no bacteria)" in one table, "None" in another; "Multi
    # (polymicrobial)" / "Polymicrobial"): comparisons pair results by their class, so variants of one name would lose
    # pairs. A qualifier that tells classes apart ("E. coli (row 3)" / "E. coli (row 8)") is kept.
    harmonise_subgroups(res, comps, counts, pid)
    # --- the final tables, in the pipeline's field names ---
    out = {"study": [{"paper_id": pid, "file_name": f"{pid}.pdf",
                      **{f["name"]: _cell(study.get(f["name"])) for f in tfields["study"]["fields"]}}]}
    extra = {"results": {}, "comparisons": {}, "models": {}, "evaluations": {}, "metrics": {}, "study": {}}
    # what a person reading the final data should see: the fields either AI marked unclear, and the notes of the
    # decisions applied to the item (e.g. "the paper's Fig 4C and 4D conflict for this model")
    note_of = defaultdict(list)
    for g in groups:
        d = dec.get(g["group"])
        if d and d.get("note"):
            for i in g["ids"]:
                key = f"study:{i}" if g["kind"].startswith("study_field:") else i
                note_of[key].append(f"{g['group']} ({d['decision']}): {d['note']}")

    def unclear_of(a, b, key=None):
        return "; ".join(sorted({str(u) for u in list(a or []) + list(b or [])} - (settled.get(key, set()) - extra_unclear.get(key, set()))))
    # a comparison one of whose sides had results but keeps none (all left out by the rules or by a decision, e.g. the
    # values of a non-bacterial class) can never have a pair of values: it is left out too. A side with no result at
    # all stays (a value the AIs may have missed: finalize_report.md lists the comparisons with no pair of values).
    def resolved(t, i):
        while i in alias[t]:
            i = alias[t][i]
        return i
    pairs_all, pairs_kept = set(), set()
    for x in res.values():
        p_ = (resolved("models", x["v"].get("model_id")), resolved("evaluations", x["v"].get("evaluation_id")))
        pairs_all.add(p_)
        if x["keep"]:
            pairs_kept.add(p_)
    for x in comps.values():
        if not x["keep"]:
            continue
        s_ = with_set_sides(x)
        for k in ("baseline_", "comparison_"):
            ps = {(resolved("models", a), resolved("evaluations", b))
                  for a in str(s_.get(f"{k}model_id") or "").split("|") if a
                  for b in str(s_.get(f"{k}evaluation_id") or "").split("|") if b}
            if ps & pairs_all and not ps & pairs_kept:
                x["keep"] = False
                counts["comparisons_side_results_left_out"] += 1
                break
    # a record no kept result and no kept comparison uses (e.g. the models of a paper's non-bacterial results, left
    # out by the rules) is left out of the final data: it adds nothing the synthesis can use
    used = {t: {x["v"].get(f"{LINK[t]}_id") for x in res.values() if x["keep"]} for t in TABLES}
    for x in comps.values():
        if x["keep"]:
            for t, sides in (("models", ("baseline_model_id", "comparison_model_id")),
                             ("evaluations", ("baseline_evaluation_id", "comparison_evaluation_id"))):
                for col_ in sides:
                    for i in str(with_set_sides(x).get(col_) or "").split("|"):
                        while i in alias[t]:
                            i = alias[t][i]
                        used[t].add(i)
    for t in TABLES:
        col = f"{fl.table(fields, t)['name'][:-1]}_id"
        rows = []
        for rec in m[t]:
            if not rec_keep[t][rec["id"]]:
                continue
            if rec["id"] not in used[t]:
                counts[f"{t}_unused_left_out"] += 1
                continue
            rows.append({col: f"{pid}-{rec['id']}", "paper_id": pid,
                         **{k: _cell(v) for k, v in rec_values[t][rec["id"]].items()}})
            uc = rec.get("unclear") or {}
            extra[t].setdefault(f"{pid}-{rec['id']}", {}).update(
                {"unclear": unclear_of(list(uc.get("A") or []) + sorted(extra_unclear[(t, rec["id"])]), uc.get("B"), (t, rec["id"])),
                 "decision_notes": " | ".join(note_of.get(rec["id"], []) + extra_notes[(t, rec["id"])])})
            if t == "models":
                fac_ = rec.get("factors") or {}
                fac = (fac_.get("B") or fac_.get("A")) if rec.get("granularity") == "B finer" else (fac_.get("A") or fac_.get("B"))
                extra["models"][f"{pid}-{rec['id']}"]["factors"] = factors_override.get(rec["id"]) or (
                    json.dumps(fac, ensure_ascii=False) if fac else "")
                try:
                    final_factors[rec["id"]] = json.loads(extra["models"][f"{pid}-{rec['id']}"]["factors"] or "{}")
                except ValueError:
                    final_factors[rec["id"]] = {}
        out[t] = rows
    rf = [f["name"] for f in tfields["results"]["fields"]]
    rows = []
    for i, x in res.items():
        if not x["keep"]:
            continue
        r = x["r"]
        row = {"result_id": f"{pid}-{i}", "paper_id": pid}
        for f in rf:
            row[f] = _cell(x["v"].get(f))
        rows.append(row)
        extra["results"][f"{pid}-{i}"] = {"source": x.get("source_override") or r.get("source") or "", "page": r.get("page") or "",
                                          "cell": r["cell"].get("A") or r["cell"].get("B") or "",
                                          "printed": r["printed"].get("A") if r["A"] else r["printed"].get("B"),
                                          "agreement": x["agreement"],
                                          "also_printed_in": "; ".join(r.get("also_printed_in") or []),
                                          "unclear": unclear_of(list((r["A"] or {}).get("unclear") or []) +
                                                                sorted(extra_unclear[("results", i)]), (r["B"] or {}).get("unclear"),
                                                                ("results", i)),
                                          "decision_notes": " | ".join(note_of.get(i, []) + extra_notes[("results", i)])}
    out["results"] = rows
    cf = [f["name"] for f in tfields["comparisons"]["fields"]]
    used = {(x["v"].get("model_id"), x["v"].get("evaluation_id")) for x in res.values() if x["keep"]}

    def side_ids(t, joined):
        """A comparison side's record ids: merged records followed to their target, records left out removed."""
        out_ = []
        for i in [y for y in str(joined or "").split("|") if y]:
            while i in alias[t]:
                i = alias[t][i]
            if rec_keep[t].get(i) and i not in out_:
                out_.append(i)
        return out_

    def narrow(c_):
        """Each side's (model, evaluation): when a side holds several records (a coarse record of one AI split by the
        other), the pair that has results; else the first."""
        got = {}
        for k in ("baseline_", "comparison_"):
            ms, es = side_ids("models", c_.get(f"{k}model_id")), side_ids("evaluations", c_.get(f"{k}evaluation_id"))
            pairs = [(a, b) for a in ms for b in es if (a, b) in used]
            a, b = pairs[0] if len(pairs) == 1 else (ms[0] if ms else None, es[0] if es else None)
            if len(pairs) > 1:
                a, b = (pairs[0][0] if len({p[0] for p in pairs}) == 1 else a), (pairs[0][1] if len({p[1] for p in pairs}) == 1 else b)
            got[f"{k}model_id"], got[f"{k}evaluation_id"] = a, b
        return got
    rows = []
    for i, x in comps.items():
        if not x["keep"]:
            continue
        d_ = str(x["v"].get("differences") or "")
        if ";" in d_:      # each difference once ("training data source; training data source")
            items = []
            for it in (y.strip() for y in d_.split(";")):
                if it and re.sub(r"\W", "", it.lower()) not in {re.sub(r"\W", "", z.lower()) for z in items}:
                    items.append(it)
            x["v"]["differences"] = "; ".join(items)
        c_ = with_set_sides(x)
        sides = narrow(c_)
        mbc = str(x["v"].get("made_by_code") or "")
        if mbc.startswith("factorial:") and ({sides["baseline_model_id"], sides["comparison_model_id"]} & set(factors_override)):
            # made from the factor levels the AI gave; when a correction changed a model's factors, the two sides are
            # compared again: any other factor that now differs is a difference too (one_factor "no"). (Only then: the
            # AI's own factor names may say one change twice, e.g. patch size 8 -> 16 and ViT size B/8 -> B/16.)
            varied = mbc.split(":", 1)[1].strip()
            fb_, fc_ = final_factors.get(sides["baseline_model_id"], {}), final_factors.get(sides["comparison_model_id"], {})
            other = [k for k in sorted(set(fb_) | set(fc_)) if k != varied and str(fb_.get(k)) != str(fc_.get(k))]
            if other:
                extra_d = [f"{k}: {fb_.get(k)} -> {fc_.get(k)}" for k in other]
                x["v"]["differences"] = "; ".join([d for d in [str(x["v"].get("differences") or "")] if d] + extra_d)
                x["v"]["one_factor"] = "no"
                x["v"]["description"] = (str(x["v"].get("description") or "").rstrip()
                                         + f" The two sides also differ in {', '.join(other)} (after a correction of the "
                                           "models' factors; see differences).")
                if x["v"].get("rq") == "rq4_design_choice":    # for a design choice, not only the choice changes
                    x["v"]["same_model"] = "no"
                extra_notes[("comparisons", i)].append("the models' final factor levels also differ in "
                                                       + ", ".join(other) + " (after a correction): one_factor no"
                                                       + (", same_model no" if x["v"].get("rq") == "rq4_design_choice" else ""))
                counts["factorial_rechecked"] += 1
        row = {"comparison_id": f"{pid}-{i}", "paper_id": pid}
        for f in cf:
            if f in ("baseline_model_id", "baseline_evaluation_id", "comparison_model_id", "comparison_evaluation_id"):
                row[f] = sides[f] or NR       # bare ids, as the result rows; the pipeline adds the paper id
            else:
                row[f] = _cell(x["v"].get(fl.json_name(next(g for g in tfields["comparisons"]["fields"] if g["name"] == f))))
        rows.append(row)
        extra["comparisons"][f"{pid}-{i}"] = {"one_factor": x["v"].get("one_factor") or "",
                                              "made_by_code": x["v"].get("made_by_code") or "",
                                              "decision_notes": " | ".join(note_of.get(i, []) + extra_notes[("comparisons", i)])}
    out["comparisons"] = rows
    counts["results_kept"] += sum(1 for x in res.values() if x["keep"])
    counts["results_dropped"] += sum(1 for x in res.values() if not x["keep"])
    # the study: the fields marked unclear by the AI whose value was taken, and the notes of the decisions on its fields
    chosen = lambda k, v: "A" if v["A"] not in (None, "", []) else "B"   # noqa: E731  (as the defaults above)
    uf = [k for k, v in m["study"].items() if (v.get("status") or {}).get(chosen(k, v)) == "unclear"
          and k not in settled.get(("study", ""), set())]
    uf += [f for f in sorted(extra_unclear[("study", "")]) if f not in uf]
    extra["study"][pid] = {
        "unclear_fields": "; ".join(uf),
        "decision_notes": " | ".join([f"{k}: {n}" for k, v in m["study"].items() for n in note_of.get(f"study:{k}", [])]
                                     + extra_notes[("study", "")])}
    return out, extra


# words and numbers that suggest the comparison side gives the model less information than the baseline side (field
# list v4.4: for data, training and inference choices the baseline is the side with less); a heuristic for the
# person, never applied to the data
LESS_WORDS = re.compile(r"(?i)subsampl\w*|downsampl\w*|\bfewer\b|\breduced\b|\blower[- ]resolution\b|\blow[- ]resolution\b|"
                        r"\bsmaller (?:training|data|dataset|set)\b|\bno augmentation\b|\bfrom scratch\b")
MORE_WORDS = re.compile(r"(?i)\bfull[- ]resolution\b|\boriginal (?:size|resolution)\b|\bfull (?:training )?set\b|"
                        r"\ball (?:training )?images\b")
ORDERED = re.compile(r"(?i)resolution|size|images|samples|time|frames|epoch|iteration|data amount|number")
NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)")
NAME_WITH_DIGITS = re.compile(r"[A-Za-z][\w()+./-]*\d[\w()+./-]*")


def wrong_way(sub_category, baseline, comparison):
    """Why the comparison side of an rq4 comparison may give the model less than its baseline side, or "": a word only
    the comparison side has (fewer, smaller, subsampled, ...), a word only the baseline side has (full resolution,
    original size, ...), or, for an ordered factor (resolution, size, images, time, ...), the one number that differs
    is lower on the comparison side (an "AxB" size counts as its product)."""
    words = {w.lower() for w in LESS_WORDS.findall(comparison or "")} - {w.lower() for w in LESS_WORDS.findall(baseline or "")}
    if words:
        return "comparison side: " + ", ".join(sorted(words))
    more = {w.lower() for w in MORE_WORDS.findall(baseline or "")} - {w.lower() for w in MORE_WORDS.findall(comparison or "")}
    if more:
        return "baseline side: " + ", ".join(sorted(more))
    if ORDERED.search(sub_category or ""):
        def nums(s):   # the numbers of a condition, without those inside names (Kinetics-400, ResNet-50, R(2+1)D, YOLOv5)
            s = NAME_WITH_DIGITS.sub(" ", s or "")
            return Counter(float(a) * float(b) if a else float(c) for a, b, c in NUMBER.findall(s))
        nb, nc = nums(baseline), nums(comparison)
        only_b, only_c = list((nb - nc).elements()), list((nc - nb).elements())
        if len(only_b) == 1 and len(only_c) == 1 and only_c[0] < only_b[0]:
            return f"the level that differs is lower on the comparison side ({only_c[0]:g} < {only_b[0]:g})"
    return ""


SIDE_FIELDS = ("baseline_model_id", "baseline_evaluation_id", "comparison_model_id", "comparison_evaluation_id",
               "baseline_subgroup", "comparison_subgroup")


def with_set_sides(x):
    """A comparison's sides: the merged ones, with any side a decision or a correction set (in its values) instead."""
    return {**x["c"], **{k: x["v"][k] for k in SIDE_FIELDS if k.endswith("_id") and x["v"].get(k)}}


def screening_flag_conflicts(papers, screening, rdf, evaluations_csv):
    """Where stage 3's screening flags and the final data disagree, one line per paper and flag (for the report): an
    included paper with no kept result; results_not_usable, yet results are kept; validation_possibly_used_for_tuning
    against the evaluations' own field (flagged, but no evaluation coded yes; or not flagged, but some coded yes).
    Papers without a screening row (no screening_final.csv) are skipped."""
    edf = pd.read_csv(evaluations_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("")
    out = []
    for p in papers:
        if p not in screening:
            continue
        flags = {f.strip() for f in str(screening[p].get("screening_flags", "")).split(";") if f.strip()}
        res = rdf[rdf.paper_id == p]
        if res.empty:
            out.append(f"- {p}: included at screening, but no result is kept")
        elif "results_not_usable" in flags:
            n_fig = int(res.source.str.match(r"(?i)\s*fig").sum())
            out.append(f"- {p}: flagged results_not_usable, but {len(res)} results are kept ({n_fig} read from figures)")
        ev = edf[edf.paper_id == p]
        n_tuned = int((ev.validation_possibly_used_for_tuning == "yes").sum()) if "validation_possibly_used_for_tuning" in ev else 0
        if "validation_possibly_used_for_tuning" in flags and len(ev) and not n_tuned:
            out.append(f"- {p}: flagged validation_possibly_used_for_tuning, but none of its {len(ev)} evaluations is coded so")
        elif "validation_possibly_used_for_tuning" not in flags and n_tuned:
            out.append(f"- {p}: not flagged validation_possibly_used_for_tuning, but {n_tuned} of its {len(ev)} evaluations are coded so")
    return out


def finalize(papers=None):
    fields = fl.load_fields()
    groups = json.loads((STEP3 / "checking_groups.json").read_text(encoding="utf-8"))
    by_paper = defaultdict(list)
    for g in groups:
        by_paper[g["paper_id"]].append(g)
    dec, rnd, rnd_fields = read_decisions()
    corrections = read_corrections()
    papers = papers or sorted(p.name for p in STEP3.glob("R*") if (p / "merged_ids.json").exists())
    tables, extra, counts = defaultdict(list), defaultdict(dict), Counter()
    for pid in papers:
        m = json.loads((STEP3 / pid / "merged_ids.json").read_text(encoding="utf-8"))
        out, ex_ = finalize_paper(m, by_paper.get(pid, []), dec, rnd, fields, counts, rnd_fields, corrections)
        for t, rows in out.items():
            tables[t] += rows
        for t, e in ex_.items():
            extra[t].update(e)
    FINAL.mkdir(parents=True, exist_ok=True)
    # the screening stage's flags per paper (stage 3, screening_final.csv; not part of the extraction)
    screening = final_tables.screening_info(rs.run_paths())
    study_extra = {p: dict(screening[p]) for p in papers if p in screening}
    for p, v in extra.pop("study", {}).items():      # the study has no record id: its extra columns go this way
        study_extra.setdefault(p, {}).update(v)
    spec = {"study_extra": study_extra, "fields_path": str(fl.FIELDS_FILE), "out_xlsx": str(FINAL / "extraction_final.xlsx"), "out_dir": str(FINAL),
            "tables": tables, "extra": extra,
            "about": [f"Made by the extraction's step 3 (merge of the two AIs' extractions; finalize): {len(papers)} papers; "
                      f"{counts['decided']} decision groups applied, {counts['pending']} pending (A's version used)."]}
    # the records go through JSON first, as values the final tables read (numbers, texts and lists only)
    sizes = final_tables.build_workbook(json.loads(json.dumps(spec, ensure_ascii=False, default=str)))
    # kept comparisons that get no pair of values (no shared metric and class on the two sides, e.g. one side's
    # result made a subgroup): a person may fix their sides or subgroups
    cdf = pd.read_csv(FINAL / "extraction_comparisons.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("")
    cdf["base"] = cdf.comparison_id.str.extract(r"^(.+?-C\d+)", expand=False).fillna(cdf.comparison_id)
    has = (cdf.baseline_value != "") & (cdf.comparison_value != "")
    no_values = cdf[~cdf.base.isin(set(cdf[has].base))].drop_duplicates("base")
    # the same value under two metric records of the same code, left after the decisions (e.g. a decision recoded a
    # "recall" column as accuracy, and it repeats the accuracy column): a person keeps one (corrections.csv, keep=no)
    rdf = pd.read_csv(FINAL / "extraction_results.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("")
    dk = ["paper_id", "evaluation_id", "model_id", "scope", "subgroup", "value", "metric"]
    rdf_ = rdf[rdf.metric != "other"]   # as the final check: two "other" records are different metrics; marked groups pass
    dup = rdf_[rdf_.duplicated(dk, keep=False)].groupby(dk).filter(
        lambda g: g.metric_id.nunique() > 1 and not g.decision_notes.str.contains("not a repeat", case=False).all())
    # a whole-set "recall" equal to the accuracy of the same model and test set (to the recall's printed decimals): by
    # the metric rule a support-weighted recall, i.e. the accuracy again; a person drops it or keeps it as recall
    acc = rdf[(rdf.metric == "accuracy") & (rdf.scope == "full_set")]
    acc_of = {(r.paper_id, r.evaluation_id, r.model_id, r.subgroup): r.value for r in acc.itertuples()}
    rec_eq = []
    for r in rdf[(rdf.metric == "sensitivity_recall") & (rdf.scope == "full_set")].itertuples():
        a = acc_of.get((r.paper_id, r.evaluation_id, r.model_id, r.subgroup))
        try:
            dec = len(r.value.split(".")[1]) if "." in r.value else 0
            if a is not None and round(float(a), dec) == round(float(r.value), dec):
                rec_eq.append((r.result_id, r.value, a, "checked: " + r.decision_notes[:120] if r.decision_notes else "open"))
        except ValueError:
            pass
    flag_conflicts = screening_flag_conflicts(papers, screening, rdf, FINAL / "extraction_evaluations.csv")
    # rq4 comparisons whose sides may be the wrong way round (the baseline is the side that gives the model less)
    r4 = cdf[(cdf.rq == "rq4_design_choice") & cdf.factor_type.isin(["data", "training", "inference"])].drop_duplicates("base").copy()
    r4["why"] = [wrong_way(s, b, c) for s, b, c in zip(r4.sub_category, r4.baseline_condition, r4.comparison_condition)]
    sides = r4[r4.why != ""]
    report = ["# Finalize (step 3d)", "", f"- Papers: {len(papers)}",
              f"- Decision groups applied: {counts['decided']}; pending (A's version used): {counts['pending']}",
              f"- Results kept: {counts['results_kept']}; left out: {counts['results_dropped']} (of them given a kind "
              f"other than performance by a decision or correction: {counts['results_not_performance']})",
              f"- Comparisons left out because every result of one side was left out: {counts['comparisons_side_results_left_out']}",
              f"- Random check: {counts['random_checked']} results checked, {counts['random_wrong']} wrong; "
              f"{counts['random_fields_checked']} record and study fields checked, {counts['random_fields_wrong']} wrong",
              f"- Records no kept result or comparison uses, left out: " + ", ".join(
                  f"{t} {counts[t + '_unused_left_out']}" for t in TABLES),
              f"- Final tables: " + ", ".join(f"{k} {v}" for k, v in sizes.items()),
              f"- Corrections applied (decisions/corrections*.csv): {counts['corrections']}; comparisons added: "
              f"{counts['comparisons_added']} (pairs of an added factor comparison that a comparison makes already, not added again: {counts['across_pairs_listed_already']}); results added: {counts['results_added']}; result classes given the paper's one spelling: {counts['subgroups_harmonised']}; "
              f"code-made comparisons whose models now differ in another factor too: {counts['factorial_rechecked']}",
              "", f"## The same value under two metric records of one code ({len(dup)} results)",
              "Possible repeats left after the decisions; a person keeps one.", ""]
    report += [f"- {g.result_id.tolist()}: {k[6]} {k[5]} ({k[0]}, {k[1]}, {k[2]})" for k, g in dup.groupby(dk)]
    report += ["", f"## A whole-set recall equal to the accuracy of the same model and test set ({len(rec_eq)})",
               "By the metric rule a support-weighted recall is the accuracy: a person drops the copy, or keeps it as recall "
               "if the paper defines it otherwise.", ""]
    report += [f"- {i}: recall {v}, accuracy {a} ({st})" for i, v, a, st in rec_eq]
    report += ["", f"## Records an added result uses, with fields the AIs disagree on ({len(set(REVIVED))})",
               "They had no row at the merge (nothing used them then): settle the fields in the corrections.", ""]
    report += [f"- {p_} {i_}: {f_}" for p_, i_, f_ in sorted(set(REVIVED))]
    report += ["", f"## Class names joined to one spelling per paper ({len(HARMONISED)})", ""]
    report += [f"- {p_}: '{v_}' -> '{c_}'" for p_, c_, v_ in HARMONISED]
    report += ["", f"## Comparisons kept with no pair of values ({len(no_values)})",
              "No metric and class reported on both sides; a person may fix their sides or subgroups.", ""]
    report += [f"- {x.base}: {x.rq} / {x.factor_type} / {x.sub_category}: {x.description[:150]}" for x in no_values.itertuples()]
    one_only = []
    for pid in papers:
        mm = json.loads((STEP3 / pid / "merged_ids.json").read_text(encoding="utf-8"))
        if mm.get("one_extraction_only"):
            one_only.append(f"- {pid}: {mm['one_extraction_only']}")
    report += ["", f"## Random-check results marked wrong, with a correction that is not a value ({len(RANDOM_NOT_VALUE)})",
               "The checker's text is in the result's notes; a person applies it (a correction in decisions/corrections*.csv).", ""]
    report += [f"- {p_}-{i_}: {t_[:160]}" for p_, i_, t_ in RANDOM_NOT_VALUE]
    report += ["", f"## Papers only one AI extracted ({len(one_only)})",
               "No second extraction to compare with: the person's decisions are the only check.", ""] + one_only
    report += ["", f"## Screening flags the extraction contradicts ({len(flag_conflicts)})",
               "The flags are the screening log's (stage 3, read from the text layer only); the analysis uses the "
               "extraction's fields. A person corrects the log where the extraction is right: human_flags in the "
               "screening sheet, then main.py screening finalize again.", ""]
    report += flag_conflicts
    report += ["", f"## Design comparisons whose sides may be the wrong way round ({len(sides)})",
               "The baseline is the side that gives the model less (without the choice, or the lower level); these "
               "comparison sides are described with words such as fewer, smaller, subsampled or without. A person swaps "
               "the sides where they are wrong (corrections: the comparison's baseline_ and comparison_ fields).", ""]
    report += [f"- {x.base}: {x.sub_category}: {x.why}; baseline '{x.baseline_condition[:70]}' vs comparison "
               f"'{x.comparison_condition[:70]}'" for x in sides.itertuples()]
    (FINAL / "finalize_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return counts, sizes
