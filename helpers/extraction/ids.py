"""Step 3b (code): ids for one paper's merged data. Reads merged.json (left unchanged) and writes merged_ids.json: the
same data, with an id on every merged record (E1.. evaluations, M1.. models, K1.. metrics), result (R1..) and
comparison (C1..), and the ids of each result's evaluation, model and metric and of each comparison's two sides.

The order is fixed, so a rerun gives the same ids: results in reading order (page, then the table or figure, then the
cell); records in the order the results first use them, then the records no result uses (A's list order, then B's);
comparisons as merged (A's order, then those only B has)."""
import copy
import re

PREFIX = {"evaluations": "E", "models": "M", "metrics": "K"}
LINK = {"evaluations": "evaluation", "models": "model", "metrics": "metric"}


def _cell_key(addr):
    m = re.match(r"\s*([TF])(\d+)\s+(?:r(\d+)\s+c(\d+)|v(\d+))", str(addr or ""))
    if not m:
        n = re.sub(r"\D", "", str(addr or "")) or "0"
        return (2, int(n), 0, 0)
    return (0 if m.group(1) == "T" else 1, int(m.group(2)), int(m.group(3) or m.group(5) or 0), int(m.group(4) or 0))


def assign_ids(merged):
    out = copy.deepcopy(merged)
    res = out["results"]
    order = sorted(range(len(res)), key=lambda i: (res[i].get("page") or 10 ** 6, str(res[i].get("source") or ""),
                                                  _cell_key(res[i]["cell"].get("A") or res[i]["cell"].get("B")), i))
    out["results"] = [res[i] for i in order]
    ids = {}
    for t, p in PREFIX.items():
        seq = []
        for r in out["results"]:
            k = r.get(LINK[t])
            if k is not None and k not in seq:
                seq.append(k)
        seq += [k for k in range(len(out[t])) if k not in seq]
        ids[t] = {k: f"{p}{n}" for n, k in enumerate(seq, 1)}
        for k, rec in enumerate(out[t]):
            rec["id"] = ids[t][k]
        out[t] = sorted(out[t], key=lambda rec: int(rec["id"][1:]))
    for n, r in enumerate(out["results"], 1):
        r["id"] = f"R{n}"
        for t in PREFIX:
            k = r.get(LINK[t])
            r[f"{LINK[t]}_id"] = ids[t].get(k) if k is not None else None
    # comparisons: each side's records by the AI's names -> the merged records' ids (a coarse record split by the other
    # AI gives several ids, joined with "|")
    by_name = {t: {} for t in PREFIX}
    for t in PREFIX:
        for rec in out[t]:
            for side in ("A", "B"):
                if rec.get(side):
                    by_name[t].setdefault((side, rec[side]), []).append(rec["id"])
    for n, cmp_ in enumerate(out["comparisons"], 1):
        cmp_["id"] = f"C{n}"
        for k, t in (("baseline_model", "models"), ("baseline_evaluation", "evaluations"),
                     ("comparison_model", "models"), ("comparison_evaluation", "evaluations")):
            got = [by_name[t].get((s, cmp_[s].get(k)), []) for s in ("A", "B") if cmp_.get(s)]
            got = [g for g in got if g]
            if len(got) == 2:      # paired: the records both AIs' names point to (a coarse name of one AI is narrowed
                both = [i for i in got[0] if i in got[1]]    # by the other's finer name); else the finer list
                ids_ = both or min(got, key=len)
            else:
                ids_ = got[0] if got else []
            cmp_[f"{k}_id"] = "|".join(ids_) or None
    return out
