"""Code checks of the final workbook (after finalize): what must hold in every run. Prints each check with its count of
problems and the first examples; exit code 1 if any check fails.

Usage (from the pipeline folder): .venv/bin/python main.py check [--set <set>]   (or helpers/extraction/test_final.py, with PAPER_SET=<set>)"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]   # helpers/extraction/, helpers/
import paths  # noqa: E402

FINAL = paths.OUT / "4_final"


def load(n):
    return pd.read_csv(FINAL / f"extraction_{n}.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""]).fillna("")


def main():
    S, E, M, K, R, C = (load(n) for n in ("study", "evaluations", "models", "metrics", "results", "comparisons"))
    problems = []

    def check(name, bad, show):
        n = len(bad)
        print(f"{'OK ' if n == 0 else 'FAIL'} {name}: {n}" + (f"  e.g. {show(bad)}" if n else ""))
        if n:
            problems.append(name)
    for t, df, col in (("study", S, "paper_id"), ("evaluations", E, "evaluation_id"), ("models", M, "model_id"),
                       ("metrics", K, "metric_id"), ("results", R, "result_id"), ("comparisons", C, "comparison_id")):
        check(f"{t}: ids unique", df[df.duplicated(col, keep=False)], lambda b, c=col: b[c].head(3).tolist())
    for col, ref in (("evaluation_id", E.evaluation_id), ("model_id", M.model_id), ("metric_id", K.metric_id)):
        check(f"results: {col} exists", R[~R[col].isin(set(ref))], lambda b, c=col: b[["result_id", c]].head(3).values.tolist())
    for col, ref in (("baseline_model_id", M.model_id), ("comparison_model_id", M.model_id),
                     ("baseline_evaluation_id", E.evaluation_id), ("comparison_evaluation_id", E.evaluation_id)):
        bad = C[(C[col] != "") & (C[col] != "not reported") & ~C[col].isin(set(ref))]
        check(f"comparisons: {col} exists", bad, lambda b, c=col: b[["comparison_id", c]].head(3).values.tolist())
    for col in ("baseline_result_id", "comparison_result_id"):
        bad = C[(C[col] != "") & ~C[col].isin(set(R.result_id))]
        check(f"comparisons: {col} exists", bad, lambda b, c=col: b[["comparison_id", c]].head(3).values.tolist())
    check("study: every result's paper is a study", R[~R.paper_id.isin(set(S.paper_id))], lambda b: b.paper_id.unique()[:3].tolist())
    key = ["paper_id", "evaluation_id", "model_id", "metric_id", "scope", "subgroup", "value"]
    check("results: no two with the same meaning and value", R[R.duplicated(key, keep=False)],
          lambda b: b.result_id.head(4).tolist())
    k2 = ["paper_id", "evaluation_id", "model_id", "scope", "subgroup", "value", "metric"]
    # two records coded "other" are different metrics by definition (e.g. two error rates that are both 0), and a group
    # a person marked "not a repeat" (a correction note) holds two metrics that print the same value
    R_ = R[R.metric != "other"]
    dup2 = R_[R_.duplicated(k2, keep=False)].groupby(k2).filter(
        lambda g: g.metric_id.nunique() > 1 and not g.decision_notes.str.contains("not a repeat", case=False).all())
    check("results: no value repeated under two metric records of one code", dup2, lambda b: b.result_id.head(4).tolist())
    for t, df in (("study", S), ("evaluations", E)):
        cols = [c for c in df.columns if c.startswith("n_")]
        bad = df[df[cols].apply(lambda col: col.str.fullmatch(r"\d+\.0")).any(axis=1)] if cols else df.iloc[0:0]
        check(f"{t}: counts are whole numbers (no '.0')", bad, lambda b: b.iloc[:3, 0].tolist())
    check("results: every result is a performance value (value_kind)", R[R.value_kind != "performance"],
          lambda b: b.result_id.head(4).tolist())
    check("results: every value is a number", R[pd.to_numeric(R.value, errors="coerce").isna()],
          lambda b: b[["result_id", "value"]].head(3).values.tolist())
    used = {"evaluations": set(R.evaluation_id) | set(C.baseline_evaluation_id) | set(C.comparison_evaluation_id),
            "models": set(R.model_id) | set(C.baseline_model_id) | set(C.comparison_model_id), "metrics": set(R.metric_id)}
    for t, df, col in (("evaluations", E, "evaluation_id"), ("models", M, "model_id"), ("metrics", K, "metric_id")):
        check(f"{t}: every record is used", df[~df[col].isin(used[t])], lambda b, c=col: b[c].head(3).tolist())
    # comparisons: the two sides differ (else it is no comparison), and both values exist when the row has values
    same = C[(C.baseline_model_id == C.comparison_model_id) & (C.baseline_evaluation_id == C.comparison_evaluation_id)
             & (C.baseline_subgroup == C.comparison_subgroup) & (C.baseline_result_id != "")
             & (C.baseline_result_id == C.comparison_result_id)]
    check("comparisons: the two sides are different results", same, lambda b: b.comparison_id.head(3).tolist())
    # a "not reported" or empty field that the field list's applies_when excludes is fine; a filled one is not
    if "component_tags" in C:
        bad = C[(C.component_tags != "") & (C.component_tags != "not reported") & (C.factor_type != "composite_unspecified")]
        check("comparisons: component_tags only for composite_unspecified", bad, lambda b: b.comparison_id.head(3).tolist())
    # a design-choice comparison where more than the choice changes is not "the same model apart from the choice"
    # (the field list's same_model); for rq3 the same trained model may meet a test set that differs in several ways
    if "one_factor" in C:
        bad = C[(C.rq == "rq4_design_choice") & (C.one_factor == "no") & (C.same_model == "yes")]
        check("comparisons: an rq4 comparison with one_factor no has same_model no", bad,
              lambda b: b.comparison_id.head(4).tolist())
    # the same comparison twice: two rows with the same two sides (model, evaluation, subgroup), metric, class and
    # values (e.g. one the AI listed and one a factorial record made), which would count twice in a vote. Two values
    # under one key (a paper printing two values for one configuration) are not this
    sides_ = [c for c in ("baseline_model_id", "baseline_evaluation_id", "baseline_subgroup", "comparison_model_id",
                          "comparison_evaluation_id", "comparison_subgroup", "metric_id", "subgroup", "baseline_value",
                          "comparison_value") if c in C]
    if len(sides_) == 10:
        dup = C[C.duplicated(["paper_id"] + sides_, keep=False)]
        check("comparisons: no comparison twice (the same sides, metric and class)", dup,
              lambda b: b.comparison_id.head(4).tolist())
    # novelty_flag applies to every design-choice comparison (the field list): it must be filled
    if "novelty_flag" in C:
        bad = C[(C.rq == "rq4_design_choice") & C.novelty_flag.isin(["", "not reported"])]
        check("comparisons: every rq4 comparison has a novelty_flag", bad, lambda b: b.comparison_id.head(4).tolist())
    # two different values under one key are allowed when the paper itself gives both (two runs, two tables): then a
    # note or an unclear mark says so; without either, it is a problem (e.g. one label for two table rows)
    k3 = ["paper_id", "evaluation_id", "model_id", "metric_id", "scope", "subgroup"]
    multi = R[R.duplicated(k3, keep=False)].groupby(k3).filter(lambda g: g.value.nunique() > 1)
    if "decision_notes" in R and "unclear" in R:
        open_ = multi.groupby(k3).filter(lambda g: ((g.decision_notes == "") & (g.unclear == "")).all())
        check("results: two values under one key only with a note or an unclear mark", open_,
              lambda b: b.result_id.head(4).tolist())
    rep = (FINAL / "finalize_report.md").read_text(encoding="utf-8")
    m = re.search(r"## Comparisons kept with no pair of values \((\d+)\)", rep)
    print(f"INFO comparisons kept with no pair of values (listed in finalize_report.md for the person): {m.group(1) if m else '?'}")
    print(f"\n{len(problems)} check(s) failed" + (": " + "; ".join(problems) if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
