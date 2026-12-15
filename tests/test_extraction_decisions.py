"""The person's decisions of the extraction (stage 4, checkpoint 2): which entry wins when one row is decided in more
than one place, and that a paper set gets its own output folder for every stage.

Everything is written in pytest's tmp_path; the real output/ folder is never read or written."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

import finalize as fin

PIPELINE_DIR = Path(__file__).resolve().parent.parent


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _workbook(path, decisions, random_rows=()):
    to_decide = pd.DataFrame([{"group": g, "paper_id": "R1", "decision": d, "final_value": "", "note": "",
                               "decided_by": "person"} for g, d in decisions])
    rnd = pd.DataFrame(list(random_rows) or [{"paper_id": "R1", "id": "R9", "correct": "", "correct_value": "", "note": ""}])
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        to_decide.to_excel(w, sheet_name="To decide", index=False)
        rnd.to_excel(w, sheet_name="Random check", index=False)


def _row(group, decision):
    return {"group": group, "decision": decision, "final_value": "", "note": "", "decided_by": "x"}


def test_carried_then_workbook_then_csv(tmp_path):
    """carried.csv < what is typed in checking.xlsx < decisions_<name>.csv: a person's later entry always wins."""
    step3 = tmp_path / "3_merge"
    _csv(step3 / "decisions" / "carried.csv", [_row("D1", "A"), _row("D2", "A"), _row("D3", "A")])
    _workbook(step3 / "checking.xlsx", [("D2", "B"), ("D3", "B")],
              [{"paper_id": "R1", "id": "R9", "correct": "yes", "correct_value": "", "note": ""}])
    _csv(step3 / "decisions" / "decisions_agent.csv", [_row("D3", "other")])
    _csv(step3 / "decisions" / "random_carried.csv",
         [{"paper_id": "R1", "id": "R9", "correct": "no", "correct_value": "1", "note": ""}])
    dec, rnd, rnd_fields = fin.read_decisions(step3)
    assert {g: d["decision"] for g, d in dec.items()} == {"D1": "A", "D2": "B", "D3": "other"}
    assert rnd[("R1", "R9")]["correct"] == "yes"
    assert rnd_fields == {}


def test_corrections_are_read_from_the_given_folder(tmp_path):
    step3 = tmp_path / "3_merge"
    _csv(step3 / "decisions" / "corrections_x.csv",
         [{"paper_id": "R1", "table": "results", "id": "NEW1", "field": "value", "value": "0.9", "unclear": "", "note": ""}])
    assert [c["id"] for c in fin.read_corrections(step3)] == ["NEW1"]


def test_a_paper_set_puts_every_stage_under_its_own_folder():
    code = ("import sys; sys.path[:0] = ['helpers', 'helpers/screening', 'helpers/extraction']\n"
            "import review_settings as rs, paths\n"
            "r = rs.run_paths()\n"
            "print(r.out_root.name, r.screening_dir.relative_to(r.out_root), r.extraction_dir.relative_to(r.out_root))\n"
            "print(paths.OUT == r.extraction_dir, paths.PDFS == r.included_pdf_dir, rs.set_papers()[:1])")
    env = {**os.environ, "PAPER_SET": "test"}
    out = subprocess.run([sys.executable, "-c", code], cwd=PIPELINE_DIR, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    first, second = out.stdout.splitlines()
    assert first == "test screening/stage3_fulltext_screening extraction"
    assert second.startswith("True True ['R")


def test_wrong_way_round_comparisons_are_listed():
    """The baseline of an rq4 comparison is the side that gives the model less (field list v4.4)."""
    assert fin.wrong_way("input resolution", "ViT (original size 52x382 pixels)", "ViT (trained and tested at 8x59 pixels)")
    assert fin.wrong_way("input resolution", "ViT at 224 pixels", "ViT at 112 pixels")
    assert fin.wrong_way("training-set size", "CNN on 1000 images", "CNN on fewer images (200)")
    assert fin.wrong_way("augmentation", "ResNet with augmentation", "ResNet, no augmentation")
    assert not fin.wrong_way("input resolution", "ViT at 112 pixels", "ViT at 224 pixels")
    assert not fin.wrong_way("growth medium", "trained on BHI images without S. aureus", "trained on MAC images without S. aureus")
    assert not fin.wrong_way("backbone", "ResNet-50", "ConvNeXt")


def test_numbers_inside_names_are_not_levels():
    assert not fin.wrong_way("number of frames", "R(2+1)D Video ResNet (Kinetics-400 pretrained; 1 frame input)",
                             "R(2+1)D Video ResNet (3 frames)")
    assert fin.wrong_way("number of frames", "R(2+1)D Video ResNet (16 frames)", "R(2+1)D Video ResNet (3 frames)")
    assert not fin.wrong_way("training-set size", "ResNet-50 on 200 images", "ResNet-50 on 1000 images")


def test_a_listed_comparison_that_a_factorial_record_makes_is_left_out():
    import extraction as ex
    ctx = {"models": [{"name": "M small", "factors": {"size": "small"}}, {"name": "M large", "factors": {"size": "large"}}],
           "comparisons": [
               {"rq": "rq4_design_choice", "factor_type": "model", "sub_category": "model size", "differences": "size",
                "vary": {"factor": "size", "baseline": "small", "levels": ["large"]}},
               # the same pair listed one by one, either way round: the same comparison twice
               {"rq": "rq4_design_choice", "factor_type": "model", "sub_category": "model size", "differences": "size",
                "baseline_model": "M large", "baseline_evaluation": "E", "comparison_model": "M small",
                "comparison_evaluation": "E"},
               # another comparison is kept
               {"rq": "rq4_design_choice", "factor_type": "data", "sub_category": "augmentation", "differences": "augmentation",
                "baseline_model": "M small", "baseline_evaluation": "E2", "comparison_model": "M large",
                "comparison_evaluation": "E2"}]}
    records = [{"is_result": True, "model": m, "evaluation": e} for m in ("M small", "M large") for e in ("E", "E2")]
    out = ex.comparisons_made(ctx, records)
    sides = [(c["baseline_model"], c["baseline_evaluation"], c["comparison_model"], c["comparison_evaluation"]) for c in out]
    assert ("M small", "E", "M large", "E") in sides and ("M large", "E", "M small", "E") not in sides
    assert ("M small", "E2", "M large", "E2") in sides           # the factorial pair on E2 and ...
    assert sum(1 for s in sides if s == ("M small", "E2", "M large", "E2")) == 1   # ... the listed one: kept once


def test_a_page_image_over_the_size_limit_is_rendered_smaller(tmp_path):
    """The providers accept images up to 5 MB: a page whose PNG would be larger (a full-page photograph) is rendered at
    a smaller scale until it fits; an ordinary page keeps its size."""
    import random
    import pymupdf
    import main as M
    rnd = random.Random(1)
    noise = pymupdf.Pixmap(pymupdf.csRGB, 1600, 2100, bytes(rnd.getrandbits(8) for _ in range(1600 * 2100 * 3)), False)
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_image(pymupdf.Rect(0, 0, 612, 792), pixmap=noise)
    doc.new_page(width=612, height=792).insert_text((72, 72), "an ordinary page of text")
    pdf = tmp_path / "x.pdf"; doc.save(pdf)
    big, w, h = M.render_page(pdf, 1, 200)
    small, w2, h2 = M.render_page(pdf, 2, 200)
    assert len(big) <= M.MAX_IMAGE_BYTES and w < 612 * 200 / 72
    assert (w2, h2) == (round(612 * 200 / 72), round(792 * 200 / 72))


def test_field_assignments_inside_a_split_part_are_separated_by_commas():
    split = lambda s: [x.strip() for x in fin.ASSIGN_SEP.split(s) if "=" in x]   # noqa: E731
    assert split("factor_type=data, sub_category=synthetic data") == ["factor_type=data", "sub_category=synthetic data"]
    assert split("one_factor=no; same_model=no") == ["one_factor=no", "same_model=no"]
    assert split("setting=input 960, batch 16") == ["setting=input 960, batch 16"]
    assert split("model_id=NEW: ViT (comparator, setting=x)") == ["model_id=NEW: ViT (comparator, setting=x)"]
    # a list value: a ";" not followed by another "field=" is part of the value
    assert split("datasets=own data; DIBaS") == ["datasets=own data; DIBaS"]
    assert split("differences=backbone; input size; one_factor=no") == ["differences=backbone; input size", "one_factor=no"]


def test_a_side_set_by_a_decision_or_correction_is_used():
    x = {"c": {"baseline_model_id": "M1", "baseline_evaluation_id": "E1", "comparison_model_id": "M2",
               "comparison_evaluation_id": "E1"}, "v": {"comparison_evaluation_id": "E4", "rq": "rq3_difference"}}
    s = fin.with_set_sides(x)
    assert (s["baseline_evaluation_id"], s["comparison_evaluation_id"], s["comparison_model_id"]) == ("E1", "E4", "M2")


def test_a_decision_row_with_an_unquoted_comma_stops_the_run(tmp_path):
    """A value with a comma not in quotes would be cut at the comma (the rest read as the note) without a word."""
    import pytest
    f = tmp_path / "3_merge" / "decisions" / "decisions_x.csv"
    f.parent.mkdir(parents=True)
    f.write_text("group,decision,final_value,note,decided_by\nD1,split,other evaluation_id=NEW: a, b: R1,note,x\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="more cells than the header"):
        fin.read_decisions(tmp_path / "3_merge")


def test_a_result_a_decision_gives_another_kind_is_left_out():
    """Only performance values are results (field list, results.value_kind): a value a decision sets to another kind
    (here non_bacterial_class) is left out, as the merge leaves out those the AIs gave another kind."""
    from collections import Counter
    import fields as fl
    rec = lambda i: {"id": i, "A": i, "B": None, "fields": {}}   # noqa: E731
    res = lambda i: {"id": i, "A": {"is_result": True, "value": 0.9, "value_kind": "performance", "scope": "full_set",   # noqa: E731
                                    "subgroup": "", "value_scale": "fraction"},
                     "B": None, "agree": False, "agreement": "only A", "evaluation_id": "E1", "model_id": "M1",
                     "metric_id": "K1", "source": "Table 1", "page": 3, "cell": {"A": "r1c1"}, "printed": {"A": "0.9"},
                     "also_printed_in": []}
    m = {"paper_id": "R1", "study": {}, "evaluations": [rec("E1")], "models": [rec("M1")], "metrics": [rec("K1")],
         "results": [res("R1"), res("R2")], "comparisons": []}
    groups = [{"group": "D1", "kind": "result_field:value_kind", "ids": ["R2"], "paper_id": "R1"}]
    dec = {"D1": {"decision": "other", "final_value": "non_bacterial_class", "note": "", "decided_by": "x"}}
    counts = Counter()
    out, _ = fin.finalize_paper(m, groups, dec, {}, fl.load_fields(), counts)
    assert [r["result_id"] for r in out["results"]] == ["R1-R1"]
    assert counts["results_not_performance"] == 1 and counts["results_kept"] == 1


def test_a_comparison_side_can_name_a_record_a_decision_creates():
    """'NEW: <name>' on a comparison side (a correction) is the record a decision or correction creates under that
    name: its id depends on the order the records are made, so the person names it instead."""
    from collections import Counter
    import fields as fl
    rec = lambda i: {"id": i, "A": i, "B": None, "fields": {}}   # noqa: E731
    res = lambda i, v: {"id": i, "A": {"is_result": True, "value": v, "value_kind": "performance", "scope": "full_set",   # noqa: E731
                                       "subgroup": "", "value_scale": "fraction"},
                        "B": None, "agree": False, "agreement": "only A", "evaluation_id": "E1", "model_id": "M1",
                        "metric_id": "K1", "source": "Table 1", "page": 3, "cell": {"A": "r1c1"}, "printed": {"A": str(v)},
                        "also_printed_in": []}
    cmp_ = {"id": "C1", "A": {"rq": "rq3_difference", "description": "internal vs second external", "differences": "test data"},
            "B": None, "baseline_model_id": "M1", "baseline_evaluation_id": "E1", "comparison_model_id": "M1",
            "comparison_evaluation_id": "E1"}
    m = {"paper_id": "R1", "study": {}, "evaluations": [rec("E1")], "models": [rec("M1")], "metrics": [rec("K1")],
         "results": [res("R1", 0.9), res("R2", 0.5)], "comparisons": [cmp_]}
    name = "NEW: second external set, about 600 images"
    groups = [{"group": "D1", "kind": "result_link:evaluation", "ids": ["R2"], "paper_id": "R1"}]
    dec = {"D1": {"decision": "other", "final_value": f"evaluation_id={name}", "note": "", "decided_by": "x"}}
    corr = [{"paper_id": "R1", "table": "comparisons", "id": "C1", "field": "comparison_evaluation_id", "value": name,
             "unclear": "", "note": ""}]
    out, _ = fin.finalize_paper(m, groups, dec, {}, fl.load_fields(), Counter(), corrections=corr)
    assert [(r["result_id"], r["evaluation_id"]) for r in out["results"]] == [("R1-R1", "E1"), ("R1-R2", "E2")]
    assert [(c["baseline_evaluation_id"], c["comparison_evaluation_id"]) for c in out["comparisons"]] == [("E1", "E2")]


def test_an_added_result_and_an_added_comparison_can_name_a_new_record():
    """A result both AIs missed (NEW<n>) on a record no AI made, and a comparison (NEW<n>) whose side is that record,
    both by 'NEW: <name>'; a name with ';' or ',' is kept whole."""
    from collections import Counter
    import fields as fl
    rec = lambda i: {"id": i, "A": i, "B": None, "fields": {}}   # noqa: E731
    r1 = {"id": "R1", "A": {"is_result": True, "value": 0.9, "value_kind": "performance", "scope": "full_set",
                            "subgroup": "", "value_scale": "fraction"},
          "B": None, "agree": False, "agreement": "only A", "evaluation_id": "E1", "model_id": "M1", "metric_id": "K1",
          "source": "Table 1", "page": 3, "cell": {"A": "r1c1"}, "printed": {"A": "0.9"}, "also_printed_in": []}
    m = {"paper_id": "R1", "study": {}, "evaluations": [rec("E1")], "models": [rec("M1")], "metrics": [rec("K1")],
         "results": [r1], "comparisons": []}
    name = "NEW: clinic B images; about 300, size not printed"
    row = lambda t, i, f, v: {"paper_id": "R1", "table": t, "id": i, "field": f, "value": v, "unclear": "", "note": ""}   # noqa: E731
    corr = [row("results", "NEW1", f, v) for f, v in (("evaluation_id", name), ("model_id", "M1"), ("metric_id", "K1"),
                                                      ("scope", "full_set"), ("value", "0.7"), ("value_scale", "fraction"),
                                                      ("page", "4"), ("source", "Table 2"), ("printed", "0.7"))]
    corr += [row("comparisons", "NEW1", f, v) for f, v in (("rq", "rq3_difference"), ("description", "internal vs clinic B"),
                                                           ("differences", "test data"), ("baseline_model_id", "M1"),
                                                           ("baseline_evaluation_id", "E1"), ("comparison_model_id", "M1"),
                                                           ("comparison_evaluation_id", name))]
    out, _ = fin.finalize_paper(m, [], {}, {}, fl.load_fields(), Counter(), corrections=corr)
    assert [(r["result_id"], r["evaluation_id"]) for r in out["results"]] == [("R1-R1", "E1"), ("R1-R2", "E2")]
    assert [e["evaluation_set"] for e in out["evaluations"] if e["evaluation_id"] == "R1-E2"] == [name[5:]]
    # the new record has every field (empty where there was no record to copy), as the others
    new_e, old_e = (next(e for e in out["evaluations"] if e["evaluation_id"] == f"R1-{i}") for i in ("E2", "E1"))
    assert set(new_e) == set(old_e)
    assert [(c["baseline_evaluation_id"], c["comparison_evaluation_id"]) for c in out["comparisons"]] == [("E1", "E2")]


def test_a_comparison_whose_side_keeps_no_result_is_left_out_with_its_model():
    """A comparison side whose results were all left out (here: a non-bacterial class) can have no pair of values: the
    comparison is left out, and so is the model only it used. A side that never had a result stays (a value the AIs
    may have missed, for the person)."""
    from collections import Counter
    import fields as fl
    rec = lambda i: {"id": i, "A": i, "B": None, "fields": {}}   # noqa: E731

    def res(i, model, kind="performance"):
        return {"id": i, "A": {"is_result": True, "value": 0.9, "value_kind": kind, "scope": "full_set", "subgroup": "",
                               "value_scale": "fraction"},
                "B": None, "agree": False, "agreement": "only A", "evaluation_id": "E1", "model_id": model,
                "metric_id": "K1", "source": "Table 1", "page": 3, "cell": {"A": i}, "printed": {"A": "0.9"},
                "also_printed_in": []}
    cmp_ = lambda i, other: {"id": i, "A": {"rq": "rq4_design_choice", "description": "x", "differences": "y"}, "B": None,   # noqa: E731
                             "baseline_model_id": "M1", "baseline_evaluation_id": "E1", "comparison_model_id": other,
                             "comparison_evaluation_id": "E1"}
    m = {"paper_id": "R1", "study": {}, "evaluations": [rec("E1")], "models": [rec("M1"), rec("M2"), rec("M3")],
         "metrics": [rec("K1")], "results": [res("R1", "M1"), res("R2", "M2")],
         "comparisons": [cmp_("C1", "M2"), cmp_("C2", "M3")]}
    groups = [{"group": "D1", "kind": "result_field:value_kind", "ids": ["R2"], "paper_id": "R1"}]
    dec = {"D1": {"decision": "other", "final_value": "non_bacterial_class", "note": "", "decided_by": "x"}}
    counts = Counter()
    out, _ = fin.finalize_paper(m, groups, dec, {}, fl.load_fields(), counts)
    assert [c["comparison_id"].split(".")[0] for c in out["comparisons"]] == ["R1-C2"]    # M3 never had a result
    assert [x["model_id"] for x in out["models"]] == ["R1-M1", "R1-M3"]
    assert counts["comparisons_side_results_left_out"] == 1


def test_a_value_typed_as_null_is_empty(tmp_path):
    """"null" in a decision, an assignment or a correction means empty (not reported), not the word "null"."""
    step3 = tmp_path / "3_merge"
    _csv(step3 / "decisions" / "decisions_x.csv", [_row("D1", "other") | {"final_value": "null"},
                                                     _row("D2", "other") | {"final_value": "split_level=null; tier=B"}])
    _csv(step3 / "decisions" / "corrections_x.csv",
         [{"paper_id": "R1", "table": "evaluations", "id": "E1", "field": "split_level", "value": "NULL", "unclear": "", "note": ""}])
    dec, _, _ = fin.read_decisions(step3)
    assert dec["D1"]["final_value"] == "" and dec["D2"]["final_value"] == "split_level=null; tier=B"
    assert fin.read_corrections(step3)[0]["value"] == ""
    assert fin._null("null") == "" and fin._null("None") == "None"     # a class may be called "None"


def test_a_value_one_ai_wrote_twice_is_carried_over():
    """Two results the same in everything (one AI wrote a value twice) cannot be told apart by content: when the new run
    has as many, they are paired in order, so a decision on them is carried; a different count stays open."""
    import carry

    def paper(ids, dup_ids):
        res = lambda i, v: {"id": i, "source": "Fig. 4", "cell": {"A": None, "B": "F4 v1"},   # noqa: E731
                            "A": None, "B": {"value": v, "quote": "75.9", "evaluation": "E", "model": "M", "metric": "acc"}}
        return {"paper_id": "R1", "results": [res(i, 75.9) for i in dup_ids] + [res(i, 0.5) for i in ids],
                "evaluations": [], "models": [], "metrics": [], "comparisons": []}
    old, new = paper(["R1"], ["R9", "R10"]), paper(["R3"], ["R11", "R12"])
    assert carry.id_maps({"R1": old}, {"R1": new})["R1"] == {"R1": "R3", "R9": "R11", "R10": "R12"}
    fewer = paper(["R3"], ["R11"])
    assert carry.id_maps({"R1": old}, {"R1": fewer})["R1"] == {"R1": "R3"}
