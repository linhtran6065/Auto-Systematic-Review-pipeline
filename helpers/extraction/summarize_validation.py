"""The validation's numbers, from the checkers' filled files in <out>/4_final/validation/ (<kind>_<group>.csv): per
kind and paper, rows checked and rows wrong ("no" in correct); the sources' completeness as the checkers wrote it.

Usage (from the pipeline folder): [PAPER_SET=<set>] .venv/bin/python helpers/extraction/summarize_validation.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]   # helpers/extraction/, helpers/
import paths  # noqa: E402

KINDS = ("results", "summary_rows", "records", "study", "comparisons")


def load(v, kind):
    fs = sorted(f for f in v.glob(f"{kind}_*.csv") if f.stem.split("_")[-1].isdigit())
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("") for f in fs], ignore_index=True)


def main():
    v = paths.OUT / "4_final" / "validation"
    lines = []
    for kind in KINDS:
        d = load(v, kind)
        if d.empty:
            lines.append(f"{kind}: no filled files")
            continue
        d = d[d.correct.str.strip() != ""]
        wrong = d.correct.str.strip().str.lower().isin(["no", "n", "false"])
        lines.append(f"{kind}: {len(d)} checked, {int(wrong.sum())} wrong ({100 * wrong.mean():.1f}%)")
        per = d.assign(w=wrong).groupby("paper_id").w.agg(["size", "sum"])
        lines.append("  " + "; ".join(f"{p} {int(r['sum'])}/{int(r['size'])}" for p, r in per.iterrows()))
        if kind == "records" and "table" in d:
            per_t = d.assign(w=wrong).groupby("table").w.agg(["size", "sum"])
            lines.append("  by table: " + "; ".join(f"{t} {int(r['sum'])}/{int(r['size'])}" for t, r in per_t.iterrows()))
        if kind == "results" and "wrong_fields" in d:
            lines.append("  wrong fields: " + "; ".join(f"{x}" for x in d[wrong].wrong_fields if x))
    s = load(v, "sources")
    if not s.empty:
        lines.append("sources (completeness, as the checkers wrote it):")
        for _, r in s.iterrows():
            lines.append(f"  {r.paper_id} {r.source}: in data {r.n_results_in_data}, in PDF {r.n_in_pdf}; missing: "
                         f"{r.missing[:160] or '-'}; not results: {r.not_results[:120] or '-'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
