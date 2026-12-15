"""Carry the checked decisions of earlier runs over to a rerun of step 3 (the same papers, the merge or sheet code
changed), BY CONTENT: ids and row numbers move when the code changes (a result left out renumbers the results after
it), so every item is matched by what it is:
  a result by its source, both AIs' cells and its value; a record by both AIs' names; a comparison by both AIs' sides.
A decision is carried to the row of the new run that holds exactly the translated items, with the ids inside its
final_value (e.g. 'model_id=M23', a split's id lists) translated too; if any id cannot be translated, it is not carried.
It is not carried when its note asks for a fix the decision does not apply ("fix needed", "needs B", "could not be
applied"). The random-check answers and the person's corrections are carried the same way.

An old run's decisions are read exactly as finalize reads them (finalize.read_decisions): what it had carried itself
(decisions/*carried.csv), what is typed in its checking.xlsx, and its decisions/*.csv files; so a decision is carried
on from rerun to rerun.

main.py step3 does this by itself when the step-3 folder already holds decisions: it keeps the decided folder as
3_merge/previous/ first, then carries from it. By hand:
Usage: .venv/bin/python helpers/extraction/carry.py <new 3_merge folder> <old 3_merge folder> [<old folder> ...]   (later olds override)
Writes <new>/decisions/carried.csv, random_carried.csv, random_fields_carried.csv, corrections_carried.csv, and
shows the carried decisions and answers in <new>/checking.xlsx (a person's later entry there overrides them)."""
import csv
import json
import re
import sys
from pathlib import Path

for _d in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):   # helpers/extraction, helpers
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

NOTE_ASKS = re.compile(r"(?i:fix needed|could not be applied|cannot be applied|can't be applied|not yet applied|"
                       r"needs? a split|should be split)|\bneeds? [AB]\b")
OWN = ("carried.csv", "random_carried.csv", "random_fields_carried.csv", "corrections_carried.csv")
ID = re.compile(r"\b[RMEKC]\d+\b")


def merged(folder):
    out = {}
    for d in folder.glob("R*"):
        f = d / "merged_ids.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            out[m["paper_id"]] = m
    return out


RESULT_DETAIL = ("quote", "evaluation", "model", "metric", "scope", "subgroup")


def contents(m, detail=False):
    """{table: {id: content key}} of one paper's merged data. A result is its source, both AIs' cells and its value;
    detail=True adds what each AI wrote about it (quote, evaluation, model, metric, scope, subgroup), to tell apart
    results with the same value in the same place (e.g. one value printed twice in a page's text)."""
    out = {"results": {}, "comparisons": {}}
    for r in m["results"]:
        x = r["A"] or r["B"]
        key = (r.get("source"), (r.get("cell") or {}).get("A"), (r.get("cell") or {}).get("B"), (x or {}).get("value"))
        if detail:
            key += tuple(json.dumps({k: (r.get(s) or {}).get(k) for k in RESULT_DETAIL}, sort_keys=True, default=str)
                         for s in ("A", "B"))
        out["results"][r["id"]] = key
    for t in ("evaluations", "models", "metrics"):
        out[t] = {rec["id"]: (rec.get("A"), rec.get("B")) for rec in m[t]}

    def side(x):
        return json.dumps({k: (x or {}).get(k) for k in ("rq", "baseline_model", "baseline_evaluation", "comparison_model",
                                                         "comparison_evaluation", "baseline_subgroup", "comparison_subgroup")},
                          sort_keys=True, default=str)
    for c in m["comparisons"]:
        out["comparisons"][c["id"]] = (side(c.get("A")), side(c.get("B")))
    return out


def id_maps(old_m, new_m):
    """{paper: {old id: new id}} where the content is the same, and unique, in both runs; results the same in
    everything (a value one AI wrote twice) are paired in their order when both runs have as many."""
    maps = {}
    for pid, mo in old_m.items():
        mn = new_m.get(pid)
        if not mn:
            continue
        mp = {}
        for detail in (False, True):          # the plain key first; the detailed one only for the results it leaves open
            co, cn = contents(mo, detail), contents(mn, detail)
            for t in (co if not detail else ("results",)):
                inv, seen = {}, {}
                for i, k in cn[t].items():
                    inv.setdefault(k, []).append(i)
                for i, k in co[t].items():
                    seen.setdefault(k, []).append(i)
                for i, k in co[t].items():
                    if i not in mp and len(seen[k]) == 1 and len(inv.get(k, [])) == 1 and inv[k][0] not in mp.values():
                        mp[i] = inv[k][0]
            if detail:
                # results that are the same in everything (one AI wrote a value twice) cannot be told apart, and need
                # not be: as many in both runs are paired in the order of their ids
                num = lambda x: int(re.sub(r"\D", "", x) or 0)   # noqa: E731
                for k, olds in seen.items():
                    news = inv.get(k, [])
                    if len(olds) > 1 and len(olds) == len(news) and not any(i in mp for i in olds) \
                            and not set(news) & set(mp.values()):
                        mp.update(zip(sorted(olds, key=num), sorted(news, key=num)))
        maps[pid] = mp
    return maps


def translate_text(text, mp):
    """The ids inside a decision's value translated; None if one cannot be."""
    bad = []

    def sub(mt):
        if mt.group(0) in mp:
            return mp[mt.group(0)]
        bad.append(mt.group(0))
        return mt.group(0)
    out = ID.sub(sub, text or "")
    return None if bad else out


def clear_stale(new, olds):
    """Files in the new run's decisions folder that are identical copies of an old run's (left from a snapshot) would
    be read with the new row numbers: removed. A file of an old run's name that differs is an error."""
    for f in sorted((new / "decisions").glob("*.csv")):
        if f.name in OWN:
            continue
        copies = [o / "decisions" / f.name for o in olds if (o / "decisions" / f.name).exists()]
        if not copies:
            continue                     # this run's own file
        if any(c.read_bytes() == f.read_bytes() for c in copies):
            f.unlink()
        else:
            sys.exit(f"ERROR: {f} differs from the old run's file of that name: move it away first")


def carry(new, olds):
    import finalize as fin   # its reader of the decisions (imported here: it needs the run's folders)
    new, olds = Path(new), [Path(o) for o in olds]
    new_groups = json.loads((new / "checking_groups.json").read_text(encoding="utf-8"))
    new_m = merged(new)
    by_key = {(g["paper_id"], g["kind"], tuple(sorted(map(str, g["ids"])))): g for g in new_groups}
    clear_stale(new, olds)
    rows, skipped, random_rows, field_rows, corr_rows = {}, [], {}, {}, {}
    for old in olds:
        old_groups = {g["group"]: g for g in json.loads((old / "checking_groups.json").read_text(encoding="utf-8"))}
        old_m = merged(old)
        maps = id_maps(old_m, new_m)
        known = {}

        def made_by_decision(pid, i):       # an id no merged record of the old run nor of the new one has: a record a
            if pid not in known:            # decision created at finalize (e.g. model_id=NEW: <name>, or a split)
                known[pid] = {j for m in (old_m.get(pid), new_m.get(pid)) if m for tbl in contents(m).values() for j in tbl}
            return i not in known[pid]
        dec, rnd, rnd_f = fin.read_decisions(old)        # everything that run used: carried, typed and CSV
        for gid, d in dec.items():
            g = old_groups.get(gid)
            if not g:
                continue
            mp = maps.get(g["paper_id"], {})
            ids = [mp.get(str(i)) if ID.fullmatch(str(i)) else str(i) for i in g["ids"]]
            if None in ids:
                continue
            ng = by_key.get((g["paper_id"], g["kind"], tuple(sorted(ids))))
            if not ng:
                continue
            fv = translate_text(d.get("final_value", ""), mp)
            if fv is None:
                continue
            if d["decision"].lower() != "split" and NOTE_ASKS.search(d.get("note") or ""):
                skipped.append(ng["group"])
                continue
            note = re.sub(r"^carried over from [^:]*: ", "", d.get("note", ""))
            rows[ng["group"]] = {"group": ng["group"], "decision": d["decision"], "final_value": fv,
                                 "note": f"carried over from {old.name} ({gid}): {note}", "decided_by": d.get("decided_by", "")}
        for (pid, rid), r in rnd.items():
            mp = maps.get(pid, {})
            if rid in mp:
                random_rows[(pid, mp[rid])] = {**r, "paper_id": pid, "id": mp[rid]}
        for (pid, table, i, field), r in rnd_f.items():   # a field of a record or the study
            mp = maps.get(pid, {})
            ni = mp.get(i) if i else ""
            if ni is None:
                continue
            field_rows[(pid, table, ni, field)] = {**r, "paper_id": pid, "table": table, "id": ni, "field": field}
        for c_ in fin.read_corrections(old):
            mp = maps.get(c_.get("paper_id"), {})
            i = c_.get("id", "")
            # an item the person added (NEW<n>, NEWF<n>) or a selector by content (source=...) keeps its id
            if i and not (i.upper().startswith("NEW") or i.startswith("source=") or made_by_decision(c_.get("paper_id"), i)) \
                    and i not in mp:
                print(f"  correction not carried (item not found): {c_['paper_id']} {c_['table']} {i} {c_['field']}")
                continue
            ni = mp.get(i, i) if i else ""
            value = c_.get("value", "")
            if (c_.get("field") or "").endswith("_id") and value and not value.upper().startswith("NEW"):
                value = translate_text(value, mp)       # a link to a record: its id in the new run
                if value is None:
                    print(f"  correction not carried (the record it links to is not found): {c_['paper_id']} "
                          f"{c_['table']} {i} {c_['field']}={c_.get('value')}")
                    continue
            corr_rows[(c_["paper_id"], c_["table"], ni, c_["field"])] = {**c_, "id": ni, "value": value}
        # an item the person added is carried whole or not at all (a comparison without its sides would be broken)
        for c_ in fin.read_corrections(old):
            i = c_.get("id", "")
            if i.upper().startswith("NEW") and (c_["paper_id"], c_["table"], i, c_["field"]) not in corr_rows:
                part = [k for k in corr_rows if k[:3] == (c_["paper_id"], c_["table"], i)]
                if part:
                    print(f"  added item not carried (a field could not be carried): {c_['paper_id']} {c_['table']} {i}")
                for k in part:
                    del corr_rows[k]
    out = new / "decisions"
    out.mkdir(parents=True, exist_ok=True)
    for name, data, cols in (
            ("carried.csv", list(rows.values()), ["group", "decision", "final_value", "note", "decided_by"]),
            ("random_carried.csv", list(random_rows.values()), ["paper_id", "id", "correct", "correct_value", "note"]),
            ("random_fields_carried.csv", list(field_rows.values()),
             ["paper_id", "table", "id", "field", "correct", "correct_value", "note"]),
            ("corrections_carried.csv", list(corr_rows.values()),
             ["paper_id", "table", "id", "field", "value", "unclear", "note"])):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
    show_in_workbook(new / "checking.xlsx", rows, random_rows, field_rows)
    return len(new_groups), len(rows), skipped, len(random_rows), len(field_rows), len(corr_rows)


def show_in_workbook(path, rows, random_rows, field_rows):
    """Write the carried decisions and random-check answers into the new checking.xlsx, so the person sees what is
    decided already (finalize reads the workbook after carried.csv: what the person types there later wins)."""
    import openpyxl
    if not Path(path).exists():
        return
    wb = openpyxl.load_workbook(path)
    plan = (("To decide", ("group",), ("decision", "final_value", "note", "decided_by"),
             {(g,): r for g, r in rows.items()}),
            ("Random check", ("paper_id", "id"), ("correct", "correct_value", "note"), random_rows),
            ("Random check (fields)", ("paper_id", "table", "id", "field"), ("correct", "correct_value", "note"), field_rows))
    for sheet, key, cols, data in plan:
        if sheet not in wb.sheetnames or not data:
            continue
        ws = wb[sheet]
        head = {c.value: c.column for c in ws[1]}
        if not all(k in head for k in key + cols):
            continue
        for row in range(2, ws.max_row + 1):
            k = tuple(str(ws.cell(row, head[x]).value or "") for x in key)
            if k in data:
                for c in cols:
                    ws.cell(row, head[c]).value = data[k].get(c, "")
    wb.save(path)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: .venv/bin/python helpers/extraction/carry.py <new 3_merge folder> <old 3_merge folder> [<old folder> ...]")
    new = Path(sys.argv[1])
    n, c_, sk, nr, nf, nc = carry(new, [Path(x) for x in sys.argv[2:]])
    print(f"{n} rows; {c_} carried; {n - c_} to decide (not carried because the note asks for more: {', '.join(sk) or 'none'}); "
          f"random check carried: {nr} results, {nf} fields; corrections carried: {nc}")
