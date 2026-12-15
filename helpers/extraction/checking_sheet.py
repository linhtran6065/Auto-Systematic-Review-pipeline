"""Step 3c (code): the checking workbook for the person who decides, from all papers' merged_ids.json.

Sheets:
  To decide      one row per disagreement group: the same paper, the same field and the same values of A and B (e.g.
                 "metric of 'AP', Tables 3-6: A precision, B average precision, 148 results"), a result only one AI has
                 (grouped by source), a code flag, a record or study field the AIs fill differently. The person decides
                 once per row (A, B, or another value); finalize applies it to every id of the row.
  Random check   a fixed random sample of the results both AIs agree on (5%, at least 2 per paper): both AIs can be wrong
                 the same way, and the sample measures it.
  Results, Evaluations, Models, Metrics, Comparisons, Study: the merged data with ids, A's and B's values side by side,
                 for context.
  About          how to use the workbook.
Columns the person fills: decision (A / B / other), final_value (for "other"), note, decided_by."""
import json
import random
from collections import OrderedDict, defaultdict

import pandas as pd

RANDOM_SHARE, RANDOM_MIN, SEED = 0.05, 2, 20261209
TABLES = ("evaluations", "models", "metrics")
# Free-text fields the analysis does not code by (descriptions, as-reported wording) are not sent to the person: the
# final sheets take the non-empty text, else A's, and both stay visible in the context sheets. These text fields are
# used by the analysis, so their disagreements are decided:
DECIDE_TEXT = {("evaluations", "dataset"), ("comparisons", "sub_category"), ("comparisons", "component_tags"),
               ("study", "organisms"), ("study", "datasets"), ("study", "first_author"),
               ("study", "proposed_model_architecture")}
SHOWN = 8           # a row's examples shown (granularity rows list their records)
_FIELD_TYPES = {}


def field_type(table, name):
    if not _FIELD_TYPES:
        import fields as fl
        F = fl.load_fields()
        for t in F["tables"]:
            for f in t["fields"]:
                _FIELD_TYPES[(t["name"], fl.json_name(f))] = f["type"]
    return _FIELD_TYPES.get((table, name), "text")


def one_empty(v):
    """One AI gives a value and the other none: a difference in content, also in a free-text field (e.g. one AI notes
    the images left out, the other says not reported)."""
    e = [x in (None, "", []) for x in (v.get("A"), v.get("B"))]
    return e[0] != e[1]


def decided(table, name):
    """Is a disagreement in this field sent to the person? Coded fields (categories, numbers, yes/no) and the text fields
    the analysis uses (DECIDE_TEXT); not free descriptions."""
    return field_type(table, name) != "text" or (table, name) in DECIDE_TEXT


def _s(x, n=600):
    if x is None:
        return ""
    s = json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else str(x)
    return s if len(s) <= n else s[:n - 1] + "…"


def _example(r):
    return (f"p{r.get('page')} · {r.get('source')} · A {r['cell'].get('A') or '-'} / B {r['cell'].get('B') or '-'} · "
            f"printed A {_s(r['printed'].get('A'), 40)!s} / B {_s(r['printed'].get('B'), 40)!s}")


def decision_groups(m):
    """The 'To decide' rows of one paper."""
    pid = m["paper_id"]
    g = OrderedDict()

    ids_of = {t: defaultdict(list) for t in TABLES}       # (side, AI's name) -> merged record ids
    for t in TABLES:
        for rec in m[t]:
            for s_ in ("A", "B"):
                if rec.get(s_):
                    ids_of[t][(s_, rec[s_])].append(rec["id"])
    only = defaultdict(list)          # (side, page, value) -> the ids of the results only that AI has
    for r in m["results"]:
        if r["agreement"] != "paired":
            s_ = r["agreement"][-1]
            only[(s_, r.get("page"), _s((r[s_] or {}).get("value")))].append(r["id"])

    def add(key, kind, extra_reason=None, **row):
        """kind says what a decision applies to (see finalize): result_value, result_field:<field>,
        result_link:<evaluation|model|metric>, result_kind, result_only:<A|B>, flag:<check>, record_field:<table>:<field>,
        record_describe:<table>, metric_granularity, record_granularity:<table>, record_only:<table>:<A|B>, comparison_only:<A|B>,
        comparison_field:<field>, study_field:<field>."""
        if key not in g:
            g[key] = {"paper_id": pid, "kind": kind, **row, "ids": [], "n": 0, "_ex": [], "_why": []}
        g[key]["ids"].append(row.get("_id"))
        g[key]["n"] += 1
        g[key]["_ex"].append(row.get("example"))
        for w in extra_reason or []:
            if w not in g[key]["_why"]:
                g[key]["_why"].append(w)
    for r in m["results"]:
        if r["agreement"] != "paired":
            side = r["agreement"][-1]
            x = r[side]
            other = "B" if side == "A" else "A"
            twins = only.get((other, r.get("page"), _s(x.get("value"))), [])
            # its link flag, and a clash with another result under the same key (a possible copy of the same result,
            # e.g. 89% in the results and 89.74% in the conclusion, each held by one AI), are shown here
            why = [f"{r['id']}: {f}" if f.startswith("two values") else f for f in r["flags"]
                   if "ambiguous" in f or f.startswith("two values under one key")]
            if twins:
                why.append(f"{r['id']}: {other} has an only-{other} result with the same value on this page "
                           f"({', '.join(twins)}): possibly the same result, not paired")
            add((pid, "only", side, r.get("source")), f"result_only:{side}", extra_reason=why, area="results",
                what=f"result only {side} has",
                A_says=_s(x.get("value")) if side == "A" else "", B_says=_s(x.get("value")) if side == "B" else "",
                example=_example(r) + f" · {side} links it to {x.get('evaluation')} / {x.get('model')} / {x.get('metric')}"
                        f" (merged {r.get('evaluation_id')} / {r.get('model_id')} / {r.get('metric_id')})",
                reason=f"{side} has results here that the other AI does not", suggested="", _id=r["id"])
        else:
            for k, v in r["fields"].items():
                if v["agree"]:
                    continue
                if k == "value":
                    add((pid, "value", r["id"]), "result_value", area="results", what="value", A_says=_s(v["A"]), B_says=_s(v["B"]),
                        example=_example(r), reason="; ".join(f for f in r["flags"] if f.startswith("values differ")),
                        suggested=_s(r.get("suggested_value")), _id=r["id"])
                elif k in ("evaluation", "model", "metric"):
                    t_ = k + "s"
                    add((pid, k, v["A"], v["B"]), f"result_link:{k}", area="results", what=f"{k} of the result",
                        A_says=f"{_s(v['A'])} (= {', '.join(ids_of[t_].get(('A', v['A']), [])) or '?'})",
                        B_says=f"{_s(v['B'])} (= {', '.join(ids_of[t_].get(('B', v['B']), [])) or '?'})",
                        example=_example(r) + f" · linked now to {r.get(k + '_id')}",
                        reason="the two AIs give these values different records", suggested="", _id=r["id"])
                elif k == "is_result":
                    def kind_says(x):
                        """The kind, and why it is or is not kept: e.g. "performance, a repeat of T3 r2 c4: not kept"
                        (the difference is then the repeat, not the kind)."""
                        rep = f", a repeat of {x['repeats']}" if x.get("repeats") else ""
                        return f"{x.get('value_kind')}{rep}: {'kept as a result' if x.get('is_result') else 'not kept'}"
                    def kind_key(x):
                        return (x.get("value_kind"), bool(x.get("repeats")), bool(x.get("is_result")))
                    add((pid, "kind", r.get("source"), kind_key(r["A"]), kind_key(r["B"])),
                        "result_kind", area="results", what="kind of value (result or not)", A_says=kind_says(r["A"]),
                        B_says=kind_says(r["B"]), example=_example(r), reason="", suggested="", _id=r["id"])
                elif k == "value_kind" and not r["fields"]["is_result"]["agree"]:
                    continue
                else:
                    add((pid, k, r.get("source"), _s(v["A"]), _s(v["B"])), f"result_field:{k}", area="results", what=k,
                        A_says=_s(v["A"]), B_says=_s(v["B"]), example=_example(r), reason="", suggested="",
                        _id=r["id"])
        for f in r["flags"]:
            if f.startswith(("values differ", "A: unclear", "B: unclear")) or r["agreement"] != "paired":
                continue      # an only-one result has its own row (with its flags)
            kind = f.split(" (")[0]
            # a clash of two values under one key is one row per set of sources (it spans them); else per source
            where_ = f.rsplit("from ", 1)[-1] if kind == "two values under one key" else r.get("source")
            add((pid, "flag", kind, where_), f"flag:{kind}", area="results", what=f"code check: {kind}",
                A_says=_s((r["A"] or {}).get("notes"), 300), B_says=_s((r["B"] or {}).get("notes"), 300),
                example=_example(r), reason=f, suggested="", _id=r["id"])
    # records no result and no comparison uses: finalize leaves them out, so no row asks about them
    used = {t: {r.get(f"{t[:-1]}_id") for r in m["results"]} for t in TABLES}
    for c_ in m["comparisons"]:
        for k in ("baseline_model_id", "comparison_model_id"):
            used["models"].update(str(c_.get(k) or "").split("|"))
        for k in ("baseline_evaluation_id", "comparison_evaluation_id"):
            used["evaluations"].update(str(c_.get(k) or "").split("|"))
    for t in TABLES:
        for rec in m[t]:
            if rec["id"] not in used[t]:
                continue
            if rec["A"] and rec["B"]:
                if not rec.get("descriptions_match"):
                    add((pid, t, "describe", rec["id"]), f"record_describe:{t}", area=t, what="paired through results, described differently",
                        A_says=rec["A"], B_says=rec["B"], example=rec["id"],
                        reason="the two AIs' records share no describing word: possibly results filed under another "
                               "record", suggested="", _id=rec["id"])
                for k, v in rec["fields"].items():
                    if not v["agree"] and (decided(t, k) or one_empty(v)):
                        # a free text only one AI fills: one row per field and side for the paper (finalize takes the
                        # filled text unless decided otherwise); else one row per pair of values
                        key = ((pid, t, k, _s(v["A"]), _s(v["B"])) if decided(t, k) else
                               (pid, t, k, "filled only by", "A" if v["A"] not in (None, "", []) else "B"))
                        add(key, f"record_field:{t}:{k}", area=t,
                            what=k if decided(t, k) else f"{k} (free text one AI leaves empty)",
                            A_says=_s(v["A"]), B_says=_s(v["B"]),
                            example=f"{rec['id']}: A {rec['A']} / B {rec['B']} · quote A: "
                                    f"{_s((rec.get('quote') or {}).get('A'), 200)} · quote B: "
                                    f"{_s((rec.get('quote') or {}).get('B'), 200)}",
                            reason=f"notes A: {_s((rec.get('notes') or {}).get('A'), 250)} · notes B: "
                                   f"{_s((rec.get('notes') or {}).get('B'), 250)}", suggested="", _id=rec["id"])
                if rec["granularity"] in ("A finer", "B finer"):
                    # one row per table and direction (usually one pattern, e.g. "B splits A's models per training
                    # set"); 'split' decides cases that differ
                    finer = rec["granularity"][0]
                    coarse = rec["B"] if finer == "A" else rec["A"]
                    kind_ = "metric_granularity" if t == "metrics" else f"record_granularity:{t}"
                    nt = rec.get("notes") or {}
                    add((pid, t, "granularity", finer), kind_, area=t,
                        what=f"{t} split more finely by {finer}",
                        A_says=f"{rec['A']}" if finer == "A" else f"one record ({coarse}) where B has several",
                        B_says=f"{rec['B']}" if finer == "B" else f"one record ({coarse}) where A has several",
                        example=f"{rec['id']}: A {rec['A']} / B {rec['B']} · notes A: {_s(nt.get('A'), 160)} · "
                                f"notes B: {_s(nt.get('B'), 160)}",
                        reason=f"decide whose split is right: {finer} (finer, used until decided) or the other AI's "
                               f"(coarser: the finer records are merged); 'split' for cases that differ",
                        suggested="", _id=rec["id"])
            else:
                side = "A" if rec["A"] else "B"
                add((pid, t, "only", side), f"record_only:{t}:{side}", area=t, what=f"record only {side} has", A_says=_s(rec["A"]),
                    B_says=_s(rec["B"]), example=rec["id"], reason="", suggested="", _id=rec["id"])
    # a metric record only one AI has, whose value for a decided field is the same as that AI's value in a row of the
    # paired metrics (e.g. K12, only A's, with A's unit "other" where B says "sample_specimen" for K5-K11): added to
    # that row, so the decision reaches it too (finalize gives it the chosen side's value of the row)
    for t in ("metrics",):        # metrics only: elsewhere a record only one AI has is mostly another thing
        for rec in m[t]:
            if rec["A"] and rec["B"]:
                continue
            side = "A" if rec["A"] else "B"
            for k, v in rec["fields"].items():
                own = v.get(side)
                if own in (None, "", []) or not decided(t, k):
                    continue
                keys = [key for key in g if key[:3] == (pid, t, k) and len(key) == 5 and
                        key[3 if side == "A" else 4] == _s(own) and g[key]["kind"] == f"record_field:{t}:{k}"]
                if len(keys) == 1:
                    row = g[keys[0]]
                    row["ids"].append(rec["id"])
                    row["n"] += 1
                    row["_ex"].append(f"{rec['id']} (only {side}): {rec[side]}")
                    why = f"also {rec['id']}, a record only {side} has, with the same value"
                    if why not in row["_why"]:
                        row["_why"].append(why)
    for cmp_ in m["comparisons"]:
        if cmp_["agreement"] != "paired":
            side = cmp_["agreement"][-1]
            x = cmp_[side]
            add((pid, "comparison only", side, x.get("rq"), x.get("factor_type")), f"comparison_only:{side}",
                area="comparisons",
                what=f"comparison only {side} has", A_says=_s(x.get("description"), 120) if side == "A" else "",
                B_says=_s(x.get("description"), 120) if side == "B" else "",
                example=f"{cmp_['id']}: {x.get('rq')} / {x.get('factor_type')} / {x.get('sub_category')} · "
                        f"{cmp_.get('baseline_model_id')} on {cmp_.get('baseline_evaluation_id')} vs "
                        f"{cmp_.get('comparison_model_id')} on {cmp_.get('comparison_evaluation_id')} · "
                        f"differences: {_s(x.get('differences'), 150)}",
                reason=f"notes: {_s(x.get('notes'), 300)}", suggested="", _id=cmp_["id"])
        else:
            for k, v in cmp_["fields"].items():
                if not v["agree"] and (k == "one_factor" or decided("comparisons", k)):
                    add((pid, "comparison", k, _s(v["A"]), _s(v["B"])), f"comparison_field:{k}", area="comparisons",
                        what=k, A_says=_s(v["A"]), B_says=_s(v["B"]),
                        example=f"{cmp_['id']}: {_s((cmp_['A'] or {}).get('description'), 150)} · "
                                f"{cmp_.get('baseline_model_id')} on {cmp_.get('baseline_evaluation_id')} vs "
                                f"{cmp_.get('comparison_model_id')} on {cmp_.get('comparison_evaluation_id')}",
                        reason="", suggested="", _id=cmp_["id"])
    for k, v in m["study"].items():
        if not v["agree"] and (decided("study", k) or one_empty(v)):
            add((pid, "study", k), f"study_field:{k}", area="study", what=k, A_says=f"{_s(v['A'])} ({v['status']['A']})",
                B_says=f"{_s(v['B'])} ({v['status']['B']})",
                example=f"quote A: {_s((v.get('quote') or {}).get('A'), 250)} · quote B: "
                        f"{_s((v.get('quote') or {}).get('B'), 250)}", reason="", suggested="", _id=k)
    out = []
    for row in g.values():
        if row["kind"] in ("metric_granularity",) or row["kind"].startswith(("record_granularity:", "record_only:",
                                                                               "record_field:")):
            ex_ = [e for e in row["_ex"] if e]     # every record of the row (up to SHOWN)
            row["example"] = " || ".join(ex_[:SHOWN]) + (f" || … (+{len(ex_) - SHOWN})" if len(ex_) > SHOWN else "")
        if row["_why"]:
            row["reason"] = "; ".join([row.get("reason") or ""] + row["_why"][:SHOWN]).strip("; ")
        out.append({k: v for k, v in row.items() if k not in ("_id", "_ex", "_why")})
    return out


def random_check(m, rng):
    agreed = [r for r in m["results"] if r["agreement"] == "paired" and r["agree"] and not
              [f for f in r["flags"] if not f.startswith(("A: unclear", "B: unclear"))]]
    k = min(len(agreed), max(RANDOM_MIN, round(RANDOM_SHARE * len(agreed))))
    out = []
    for r in sorted(rng.sample(agreed, k), key=lambda r: int(r["id"][1:])):
        a = r["A"]
        out.append({"paper_id": m["paper_id"], "id": r["id"], "page": r.get("page"), "source": r.get("source"),
                    "cell": r["cell"].get("A"), "printed": r["printed"].get("A"), "value": a.get("value"),
                    "evaluation": r.get("evaluation_id"), "model": r.get("model_id"), "metric": r.get("metric_id"),
                    "scope": a.get("scope"), "subgroup": a.get("subgroup"), "correct": "", "correct_value": "",
                    "note": "", "checked_by": ""})
    return out


RECORD_SHARE, RECORD_MIN = 0.05, 1


def random_fields(m, rng):
    """A fixed random sample of the record and study fields both AIs agree on (only fields the analysis uses): both
    AIs can share a wrong value there too."""
    pool = []
    for t in TABLES:
        for rec in m[t]:
            if rec["A"] and rec["B"]:
                for k, v in rec["fields"].items():
                    if v["agree"] and decided(t, k) and v["A"] not in (None, "", []):
                        pool.append((t, rec["id"], k, v["A"], (rec.get("quote") or {}).get("A")))
    for k, v in m["study"].items():
        if v["agree"] and decided("study", k) and v["A"] not in (None, "", []):
            pool.append(("study", "", k, v["A"], (v.get("quote") or {}).get("A")))
    n = min(len(pool), max(RECORD_MIN, round(RECORD_SHARE * len(pool))))
    return [{"paper_id": m["paper_id"], "table": t, "id": i, "field": k, "value": _s(val), "quote": _s(q, 300),
             "correct": "", "correct_value": "", "note": "", "checked_by": ""}
            for t, i, k, val, q in rng.sample(pool, n)]


def context_rows(m):
    pid = m["paper_id"]
    res = [{"paper_id": pid, "id": r["id"], "agreement": r["agreement"], "agree": r["agree"], "page": r.get("page"),
            "source": r.get("source"), "cell_A": r["cell"].get("A"), "cell_B": r["cell"].get("B"),
            "printed_A": r["printed"].get("A"), "printed_B": r["printed"].get("B"),
            "evaluation_id": r.get("evaluation_id"), "model_id": r.get("model_id"), "metric_id": r.get("metric_id"),
            "value_A": (r["A"] or {}).get("value"), "value_B": (r["B"] or {}).get("value"),
            "scope_A": (r["A"] or {}).get("scope"), "scope_B": (r["B"] or {}).get("scope"),
            "subgroup_A": (r["A"] or {}).get("subgroup"), "subgroup_B": (r["B"] or {}).get("subgroup"),
            "flags": "; ".join(r["flags"])} for r in m["results"]]
    recs = {}
    for t in TABLES:
        recs[t] = []
        for rec in m[t]:
            row = {"paper_id": pid, "id": rec["id"], "A": rec["A"], "B": rec["B"], "granularity": rec["granularity"],
                   "descriptions_match": rec.get("descriptions_match"), "agree": rec["agree"]}
            for k, v in rec["fields"].items():
                row[f"{k} (A)"], row[f"{k} (B)"] = _s(v["A"]), _s(v["B"])
            recs[t].append(row)
    comps = []
    for cmp_ in m["comparisons"]:
        x = cmp_["A"] or cmp_["B"]
        comps.append({"paper_id": pid, "id": cmp_["id"], "agreement": cmp_["agreement"], "agree": cmp_["agree"],
                      "rq": x.get("rq"), "factor_type": x.get("factor_type"), "sub_category": x.get("sub_category"),
                      "baseline": f"{cmp_.get('baseline_model_id')} on {cmp_.get('baseline_evaluation_id')}",
                      "comparison": f"{cmp_.get('comparison_model_id')} on {cmp_.get('comparison_evaluation_id')}",
                      "differences_A": (cmp_["A"] or {}).get("differences"),
                      "differences_B": (cmp_["B"] or {}).get("differences"),
                      "one_factor_A": (cmp_["A"] or {}).get("one_factor"), "one_factor_B": (cmp_["B"] or {}).get("one_factor"),
                      "made_by_code": _s(cmp_.get("made_by_code"))})
    study = [{"paper_id": pid, "field": k, "A": _s(v["A"]), "B": _s(v["B"]), "status_A": v["status"]["A"],
              "status_B": v["status"]["B"], "agree": v["agree"]} for k, v in m["study"].items()]
    return res, recs, comps, study


ABOUT = """How to use this workbook (step 3: the merge of the two AIs' extractions)
- 'To decide': one row per group of disagreements. Look at the PDF (page and cell in 'example'), then write in
  'decision' one of:
    A / B        take A's / B's version (for a result or record only one AI has: A or B says whether it is kept;
                 for a split: whose split is right). A result only one AI has shows its link flags and a possible
                 twin (the other AI's only-one result with the same value on the page) in 'reason';
    other        take the value in 'final_value'; or, for any row, field assignments 'field=value; field=value'
                 (e.g. 'one_factor=no; same_model=no', 'model_id=M23'), or 'merge into <id>' for records;
    keep / drop  keep or leave out the result, record or comparison of the row;
    ok           a code check that needs no change;
    split        different decisions for different ids, in 'final_value': 'A: M19 M22; B: rest' (each part one of
                 the decisions above, e.g. 'keep: C12 C13; drop: rest' or 'other one_factor=no: C18 C23; ok: rest').
  with a note if useful, and your name in 'decided_by'. The decision is applied to every id of the row.
- 'Random check': results both AIs agree on, drawn at random. Write 'yes' in 'correct' if the value and its meaning
  (evaluation, model, metric, scope, class) are right on the page; else 'no', with the correct value.
- 'Random check (fields)': record and study fields both AIs agree on, drawn at random; the same way.
- The other sheets show the merged data with ids, and A's and B's values side by side; they need no input."""


def build(merged_list, path):
    decide, sample, sample_fields = [], [], []
    res, recs, comps, study = [], defaultdict(list), [], []
    for m in merged_list:
        rows = decision_groups(m)
        decide += rows
        rng = random.Random(f"{SEED}-{m['paper_id']}")   # per paper: a paper's sample changes only with its own data
        sample += random_check(m, rng)
        sample_fields += random_fields(m, rng)
        r, rc, cp, st = context_rows(m)
        res += r
        for t in TABLES:
            recs[t] += rc[t]
        comps += cp
        study += st
    for n, row in enumerate(decide, 1):
        row["group"] = f"D{n}"
    # the full groups (every id, and what a decision applies to) for finalize
    from pathlib import Path
    Path(path).with_name("checking_groups.json").write_text(json.dumps(decide, ensure_ascii=False, indent=1,
                                                                       default=str), encoding="utf-8")
    cols = ["group", "paper_id", "area", "what", "A_says", "B_says", "n", "ids", "example", "reason", "suggested",
            "decision", "final_value", "note", "decided_by"]
    shown = [{**row, "ids": ", ".join(map(str, row["ids"][:60])) + (f" … (+{len(row['ids']) - 60})"
                                                                    if len(row["ids"]) > 60 else "")} for row in decide]
    df = pd.DataFrame(shown).reindex(columns=cols)
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="To decide", index=False)
        pd.DataFrame(sample).to_excel(w, sheet_name="Random check", index=False)
        pd.DataFrame(sample_fields).to_excel(w, sheet_name="Random check (fields)", index=False)
        pd.DataFrame(res).to_excel(w, sheet_name="Results", index=False)
        for t in TABLES:
            pd.DataFrame(recs[t]).to_excel(w, sheet_name=t.capitalize(), index=False)
        pd.DataFrame(comps).to_excel(w, sheet_name="Comparisons", index=False)
        pd.DataFrame(study).to_excel(w, sheet_name="Study", index=False)
        pd.DataFrame({"About": ABOUT.splitlines()}).to_excel(w, sheet_name="About", index=False)
    return df, sample
