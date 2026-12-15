"""The validation sample of the final data (after finalize), for checkers who compare it with the PDFs. Code only.

Reads <out>/4_final/extraction_*.csv and writes <out>/4_final/validation/:
  results.csv      per paper, up to RESULTS_PER_PAPER results drawn at random (seeded per paper): is each right on the
                   page (value, and what it means: evaluation, model, metric, scope, class)?
  sources.csv      per paper, up to SOURCES_PER_PAPER tables or figures with results, drawn at random, plus the running
                   text if results come from it: every performance value the PDF prints there, against the results the
                   final data hold from it (completeness, and values that are not results)
  records.csv      every evaluation and metric record, and up to MODELS_PER_PAPER models: are the coded fields right?
  study.csv        every study field of every paper
  comparisons.csv  per paper, up to COMPARISONS_PER_PAPER comparisons (one row per comparison, not per expanded value)
  summary_rows.csv every result that represents its study in the synthesis (summary_row yes or tie)
Columns the checker fills: correct (yes / no), wrong_fields (for a "no": which), correct_value, note; sources.csv:
n_in_pdf, missing, not_results, note.

Usage (from the pipeline folder): [PAPER_SET=<set>] .venv/bin/python helpers/extraction/make_validation.py [--seed N] [--out NAME] [--exclude NAME ...]
  --out NAME      the folder in 4_final (default validation)
  --exclude NAME  leave out the items already checked in that earlier folder (its filled <kind>_<group>.csv files): a
                  later round covers new items; the study fields are then only those corrected since"""
import argparse
import glob
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]   # helpers/extraction/, helpers/
import paths  # noqa: E402

SEED = 20261209
RESULTS_PER_PAPER, SOURCES_PER_PAPER, MODELS_PER_PAPER, COMPARISONS_PER_PAPER = 20, 2, 10, 10
FILL = {"correct": "", "wrong_fields": "", "correct_value": "", "note": ""}


def base_id(x):
    m = re.match(r"(.+?-[A-Z]\d+)", str(x))
    return m.group(1) if m else str(x)


def checked(fin, names):
    """The ids (and study fields) filled in earlier rounds' files."""
    done = {"results": set(), "records": set(), "comparisons": set(), "study": set(), "sources": set()}
    for n in names:
        for kind, col in (("results", "result_id"), ("summary_rows", "result_id"), ("records", "id"),
                          ("comparisons", "comparison_id"), ("study", "field"), ("sources", "source")):
            for f in glob.glob(str(fin / n / f"{kind}_*.csv")):
                if not Path(f).stem.split("_")[-1].isdigit():
                    continue
                d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
                key = "results" if kind == "summary_rows" else kind
                if kind == "study":
                    done[key] |= set(zip(d.paper_id, d.field))
                elif kind == "sources":
                    done[key] |= set(zip(d.paper_id, d.source))
                else:
                    done[key] |= set(d[col])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="validation")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    fin = paths.OUT / "4_final"
    out = fin / a.out
    done = checked(fin, a.exclude)
    out.mkdir(parents=True, exist_ok=True)
    t = {n: pd.read_csv(fin / f"extraction_{n}.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("")
         for n in ("study", "evaluations", "models", "metrics", "results", "comparisons")}
    res, src, rec, cmp_ = [], [], [], []
    for pid in sorted(t["study"].paper_id):
        rng = random.Random(f"{a.seed}-{pid}")
        r = t["results"][(t["results"].paper_id == pid) & ~t["results"].result_id.isin(done["results"])]
        for _, x in r.loc[sorted(rng.sample(list(r.index), min(RESULTS_PER_PAPER, len(r))))].iterrows():
            res.append({"paper_id": pid, "result_id": x.result_id, "page": x.page, "source": x.source, "cell": x.cell,
                        "printed": x.printed, "value": x.value, "evaluation": f"{x.evaluation_id}: {x.dataset} / "
                        f"{x.evaluation_set}", "model": f"{x.model_id}: {x.model}", "metric": f"{x.metric_id}: {x.metric}"
                        f" ({x.metric_as_reported})", "scope": x.scope, "subgroup": x.subgroup, "value_kind": x.value_kind,
                        "best_of_many": x.best_of_many, "agreement": x.agreement, **FILL})
        r_all = t["results"][t["results"].paper_id == pid]      # a source's results: all of them, checked before or not
        sources = sorted({s for s in r_all.source if s and s != "text" and (pid, s) not in done["sources"]})
        text_ = ["text"] if (r_all.source == "text").any() and (pid, "text") not in done["sources"] else []
        for s in sorted(rng.sample(sources, min(SOURCES_PER_PAPER, len(sources)))) + text_:
            rs_ = r_all[r_all.source == s]
            src.append({"paper_id": pid, "source": s, "pages": ", ".join(sorted(set(rs_.page), key=lambda p: int(p) if p.isdigit() else 0)),
                        "n_results_in_data": len(rs_), "values_in_data": "; ".join(rs_.value.head(400)),
                        "n_in_pdf": "", "missing": "", "not_results": "", "note": ""})
        for name, cols in (("evaluations", ["dataset", "evaluation_set", "evaluation_design", "split_level",
                                            "n_evaluation_units", "evaluation_unit", "reference_standard_method",
                                            "reference_standard_establishes", "validation_possibly_used_for_tuning",
                                            "sample_realism", "prospective_workflow"]),
                           ("metrics", ["task", "target", "metric", "metric_as_reported", "unit_of_analysis"]),
                           ("models", ["model", "model_role", "setting", "factors"])):
            d = t[name][t[name].paper_id == pid]
            d = d[~d[d.columns[0]].isin(done["records"])]
            if name == "models" and len(d) > MODELS_PER_PAPER:
                d = d.loc[sorted(rng.sample(list(d.index), MODELS_PER_PAPER))]
            id_col = d.columns[0]
            for _, x in d.iterrows():
                rec.append({"paper_id": pid, "table": name, "id": x[id_col],
                            "fields": " | ".join(f"{c}={x[c]}" for c in cols if c in x), **FILL})
        c = t["comparisons"][t["comparisons"].paper_id == pid].copy()
        c["base"] = c.comparison_id.map(base_id)
        c = c.drop_duplicates("base")
        c = c[~c.base.isin(done["comparisons"])]
        for _, x in c.loc[sorted(rng.sample(list(c.index), min(COMPARISONS_PER_PAPER, len(c))))].iterrows():
            cmp_.append({"paper_id": pid, "comparison_id": x.base, "rq": x.rq, "factor_type": x.factor_type,
                         "sub_category": x.sub_category, "description": x.description, "differences": x.differences,
                         "baseline": f"{x.baseline_model_id} on {x.baseline_evaluation_id} ({x.baseline_subgroup})",
                         "comparison": f"{x.comparison_model_id} on {x.comparison_evaluation_id} ({x.comparison_subgroup})",
                         "same_model": x.same_model, "one_factor": x.one_factor, "novelty_flag": x.novelty_flag,
                         "n_values": int((t["comparisons"].comparison_id.map(base_id) == x.base).sum()), **FILL})
    st = t["study"].melt(id_vars=["paper_id"], var_name="field", value_name="value")
    st = st[~st.field.isin(["file_name", "screening_flags", "partly_eligible_note", "unclear_fields", "decision_notes"])]
    if done["study"]:     # every study field was checked before: only those a correction changed since
        corrected = set(zip(t["study"].paper_id, t["study"].decision_notes))
        st = st[[(p, f) not in done["study"] or f"correction ({f})" in dict(corrected).get(p, "") for p, f in zip(st.paper_id, st.field)]]
    st = st.assign(**FILL)
    # the rows that represent each study in the synthesis (summary_row yes / tie: the headline results), all of them
    sr = t["results"][(t["results"].summary_row.str.lower() == "yes") & ~t["results"].result_id.isin(done["results"])]
    for pid in sorted(t["study"].paper_id):
        ties = t["results"][(t["results"].paper_id == pid) & (t["results"].summary_row.str.lower() == "tie")
                            & ~t["results"].result_id.isin(done["results"])]
        sr = pd.concat([sr, ties.loc[sorted(random.Random(f"{SEED}-{pid}-ties").sample(list(ties.index), min(10, len(ties))))]])
    summ = [{"paper_id": x.paper_id, "result_id": x.result_id, "summary_row": x.summary_row, "page": x.page,
             "source": x.source, "cell": x.cell, "printed": x.printed, "value": x.value,
             "evaluation": f"{x.evaluation_id}: {x.dataset} / {x.evaluation_set} ({x.evaluation_design})",
             "model": f"{x.model_id}: {x.model} ({x.model_role})", "metric": f"{x.metric_id}: {x.metric} ({x.metric_as_reported})",
             "scope": x.scope, "subgroup": x.subgroup, **FILL} for _, x in sr.iterrows()]
    for name, rows in (("results", res), ("sources", src), ("records", rec), ("comparisons", cmp_), ("summary_rows", summ)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    st.to_csv(out / "study.csv", index=False, encoding="utf-8-sig")
    print(f"-> {out}: results {len(res)}, sources {len(src)}, records {len(rec)}, study {len(st)}, comparisons {len(cmp_)}, "
          f"summary rows {len(summ)}")


if __name__ == "__main__":
    main()
