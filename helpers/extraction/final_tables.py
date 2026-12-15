"""The final tables of the extraction (step 3, finalize): from the decided records to extraction_final.xlsx and one CSV
per table, with every derived column made by plain code (no AI):
  _derive_study (tasks, comparators, external evaluation), _join_references (each result row holds its evaluation's,
  model's and metric's fields), _expand_comparisons (one row per shared metric and class, with the values),
  same_source_values (both values of a comparison row from one table or figure), _add_derived (tier, dataset key, value
  in percent, higher is better, summary rows, change and direction, counts for), fill_direction (the direction of
  metrics coded "other"), and the workbook itself (_write_workbook).
The derived-column functions are copied word for word from the pipeline's earlier extraction code
(scripts/data_extraction.py, replaced by the new extraction on 9 Dec 2026; in the git history), so that the final workbook keeps the
format the synthesis notebook reads. The entry point is build_workbook(), called by helpers/extraction/finalize.py."""
import hashlib
import json
import math
import os
import re
import tempfile
import tomllib
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

import review_settings as rs
import sheets

FIELD_TYPES = ("text", "number", "integer", "category", "categories", "yes_no", "ref", "refs")
REF_TYPES = ("ref", "refs")          # a reference to one record (ref) or to several records (refs) of another table
TABLE_KINDS = ("single", "repeated")   # single = exactly one record per paper; repeated = zero or more records


# extractor sheets: per paper these columns, then 5 columns per field of the single tables and n_<table> per repeated
# table; per record of a repeated table the RECORD_COLUMNS, then one column per field
EXTRACTOR_COLUMNS = ["paper_id", "file_name", "reviewer", "provider", "model", "status", "flags", "attempts",
                     "input_tokens", "output_tokens", "prompt_sha256", "prompt_version", "fields_version",
                     "extracted_at", "notes"]

RECORD_COLUMNS = ["paper_id", "file_name", "reviewer", "record", "quote", "location", "quote_found", "unclear", "notes"]
MERGED_COLUMNS = ["paper_id", "file_name", "table", "record", "match", "field", "label", "type", "agreement",
                  "human_check", "check_reason", "suggested_value", "final_value", "final_note", "decided_by",
                  "A_value", "B_value", "A_status", "B_status", "A_quote", "B_quote", "A_location", "B_location",
                  "A_quote_found", "B_quote_found", "A_record_quote", "B_record_quote", "A_record_location",
                  "B_record_location"]


# columns the final tables add after the fields (B5): the study table from stage 3, the results and comparisons
# tables derived by code
STUDY_EXTRA_COLUMNS = ("screening_flags", "partly_eligible_note")
RESULTS_DERIVED = ("tier", "dataset_key", "dataset_n_studies", "dataset_shared", "value_percent", "higher_is_better",
                   "summary_row")
COMPARISONS_DERIVED = ("change", "performance_change", "counts_for", "summary_comparison")


# --- settings -------------------------------------------------------------------------------------------------------
def _x():
    return rs.section("extraction")


def _sha16(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()[:16]


# --- the field list (format 2.0: [[table]] blocks and [[field]] blocks) ---------------------------------------------
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_TABLE_KEYS = {"name", "label", "kind", "description", "key", "prefix", "refs_identify"}
_FIELD_KEYS = {"table", "name", "label", "type", "allowed", "unit", "description", "applies_when", "compare",
               "ref_table", "ref_where"}
COMPARE_MODES = ("exact", "loose")   # how A's and B's values of a field are compared (loose: text fields only)
_APPLIES = re.compile(r"^\s*([a-z][a-z0-9_]*)\s*(!=|=|\bin\b)\s*(.+?)\s*$")


# The fields the derived columns and checks use, found by these names (the first one in the field list), or named in
# an optional [derived] table of the field list (e.g. dataset = "dataset_name"). A missing one switches its derived
# column off (it stays empty; the About sheet says so).
ROLE_FIELDS = {
    "evaluation_design": ("results", ("evaluation_design",)),
    "split_level": ("results", ("split_level",)),
    "dataset": ("results", ("dataset", "dataset_name")),
    "value": ("results", ("value",)),
    "value_scale": ("results", ("value_scale",)),
    "metric": ("results", ("metric",)),
    "metric_definition": ("results", ("metric_as_reported", "metric_definition")),
    "task": ("results", ("task",)),
    "reference_standard_method": ("results", ("reference_standard_method", "reference_standard")),
    "proposed": ("results", ("is_proposed_model", "proposed_model", "is_proposed", "model_role")),
    "evaluation_set": ("results", ("evaluation_set", "test_set")),
    "scope": ("results", ("scope",)),
    "subgroup": ("results", ("subgroup",)),
    "model": ("results", ("model",)),
    "setting": ("results", ("setting",)),
    "target": ("results", ("target",)),
    "unit_of_analysis": ("results", ("unit_of_analysis",)),
    "n_evaluation_units": ("results", ("n_evaluation_units",)),
    "evaluation_unit": ("results", ("evaluation_unit",)),
    "baseline_results": ("comparisons", ("baseline_results",)),
    "comparison_results": ("comparisons", ("comparison_results",)),
    "baseline_model": ("comparisons", ("baseline_model_id", "baseline_model")),
    "comparison_model": ("comparisons", ("comparison_model_id", "comparison_model")),
    "baseline_evaluation": ("comparisons", ("baseline_evaluation_id", "baseline_evaluation")),
    "comparison_evaluation": ("comparisons", ("comparison_evaluation_id", "comparison_evaluation")),
    "baseline_subgroup": ("comparisons", ("baseline_subgroup",)),
    "comparison_subgroup": ("comparisons", ("comparison_subgroup",)),
    "rq": ("comparisons", ("rq",)),
    "sub_category": ("comparisons", ("sub_category",)),
    "factor_type": ("comparisons", ("factor_type",)),
    "comparison_value": ("comparisons", ("comparison_value",)),
    "baseline_value": ("comparisons", ("baseline_value",)),
    "comparison_metric": ("comparisons", ("metric",)),
    "comparison_task": ("comparisons", ("task",)),
    "comparison_value_scale": ("comparisons", ("comparison_value_scale", "value_scale")),
    "baseline_value_scale": ("comparisons", ("baseline_value_scale", "value_scale")),
}
TABLE_ROLES = {"study_table": "study", "results_table": "results", "comparisons_table": "comparisons",
               "evaluations_table": "evaluations", "models_table": "models", "metrics_table": "metrics"}

# §10.3: the RQ3 types of difference and the RQ4 design-choice stages (matched to the allowed values of factor_type)
RQ3_TYPES = ("acquisition", "population", "manifestation", "prevalence", "annotation", "new_class", "composite")
RQ4_STAGES = ("data", "model", "training", "inference")


def _key(text):
    """Letters and digits only, lower case (NFKC): how names and values are matched loosely."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", str(text)).casefold() if ch.isalnum())


def parse_applies_when(text):
    """{"text", "field", "op" ("=", "!=" or "in"), "values"} from a condition such as "factor_type = new_class",
    "rq != rq4_design_choice" or "factor_type in [acquisition, population]"; None for ""."""
    text = (text or "").strip()
    if not text:
        return None
    m = _APPLIES.match(text)
    if not m:
        raise ValueError(f"applies_when {text!r} should look like 'field = value', 'field != value' or "
                         f"'field in [value, value]'")
    field, op, rest = m.group(1), m.group(2).strip(), m.group(3).strip()
    if op == "in":
        rest = rest[1:-1] if rest.startswith("[") and rest.endswith("]") else rest
        values = [v.strip().strip("'\"") for v in rest.split(",") if v.strip()]
    else:
        values = [rest.strip("'\"")]
    if not values:
        raise ValueError(f"applies_when {text!r} names no value")
    return {"text": text, "field": field, "op": op, "values": values}


def _values_of(value, field=None):
    """A value (from an answer or a sheet cell) as a list of texts, for conditions and keys."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        if not value.strip():
            return []
        return split_categories(value) if field is not None and field["type"] in ("categories", "refs") else [value.strip()]
    return [format_value(value)]


def condition_holds(cond, values, table_fields=None):
    """Does an applies_when condition hold for one record? values = {field: value}. A condition on a field that has
    no value does not hold (the dependent field must then be null)."""
    by_name = {f["name"]: f for f in table_fields or []}
    got = {_key(v) for v in _values_of(values.get(cond["field"]), by_name.get(cond["field"]))}
    if not got:
        return False
    wanted = {_key(v) for v in cond["values"]}
    return not (got & wanted) if cond["op"] == "!=" else bool(got & wanted)


def check_fields(raw, where="the field list"):
    """Check a parsed field list (the contents of extraction_fields.toml, format 2.0) and return it in the form the
    code uses: {"version", "title", "general_rules", "tables": [{name, label, kind, description, key, fields}],
    "fields": [every field, with its "table"], "derived": {...}}. Raises ValueError listing every problem found."""
    problems = []
    head = raw.get("extraction_fields")
    if not isinstance(head, dict):
        problems.append("the table [extraction_fields] (version, title, general_rules) is missing")
        head = {}
    for key in ("version", "title", "general_rules"):
        if not isinstance(head.get(key), str):
            problems.append(f"[extraction_fields] {key} is missing or is not a text")
    if isinstance(head.get("version"), str) and not head["version"].strip():
        problems.append("[extraction_fields] version is empty")
    raw_tables = raw.get("table")
    if not isinstance(raw_tables, list) or not raw_tables:
        problems.append("no [[table]] blocks: the field list needs the format of version 2.0 (one [[table]] block per "
                        "table, e.g. study, results, comparisons, and a table = \"...\" in every [[field]])")
        raw_tables = []
    tables, by_table = [], {}
    for i, t in enumerate(raw_tables, start=1):
        if not isinstance(t, dict):
            problems.append(f"[[table]] number {i} is not a table")
            continue
        name = t.get("name")
        at = f"[[table]] {name!r}" if isinstance(name, str) and name else f"[[table]] number {i}"
        unknown = sorted(set(t) - _TABLE_KEYS)
        if unknown:
            problems.append(f"{at}: unknown setting(s) {unknown} (allowed: {sorted(_TABLE_KEYS)})")
        if not isinstance(name, str) or not _NAME.match(name) or "__" in name:
            problems.append(f"{at}: name must be snake_case (small letters, digits and single '_'), e.g. results")
            continue
        if name in by_table:
            problems.append(f"{at}: the name is used twice")
            continue
        for key in ("label", "description"):
            if not isinstance(t.get(key), str) or not t[key].strip():
                problems.append(f"{at}: {key} is missing or empty")
        kind = t.get("kind")
        if kind not in TABLE_KINDS:
            problems.append(f"{at}: kind {kind!r} should be \"single\" (one record per paper) or \"repeated\" (zero or "
                            f"more records per paper)")
        key = t.get("key", [])
        if not isinstance(key, list) or not all(isinstance(k, str) for k in key):
            problems.append(f"{at}: key should be a list of field names")
            key = []
        if kind == "single" and key:
            problems.append(f"{at}: key is only used by repeated tables")
        if kind == "repeated" and not key:
            problems.append(f"{at}: a repeated table needs key = [field names] (used to pair A's and B's records)")
        prefix, refs_identify = t.get("prefix", ""), t.get("refs_identify", False)
        if prefix and (kind != "repeated" or not isinstance(prefix, str) or not re.fullmatch(r"[A-Z]", prefix)):
            problems.append(f"{at}: prefix is one capital letter (e.g. \"K\"), for a repeated table")
            prefix = ""
        if not isinstance(refs_identify, bool) or (refs_identify and kind != "repeated"):
            problems.append(f"{at}: refs_identify is true or false, for a repeated table")
            refs_identify = False
        table = {"name": name, "label": (t.get("label") or "").strip(), "kind": kind, "prefix": prefix,
                 "refs_identify": refs_identify,
                 "description": (t.get("description") or "").strip(), "key": list(key), "fields": []}
        tables.append(table)
        by_table[name] = table
    raw_fields = raw.get("field")
    if not isinstance(raw_fields, list) or not raw_fields:
        problems.append("no [[field]] blocks: at least one field is needed")
        raw_fields = []
    single_names = set()
    for i, f in enumerate(raw_fields, start=1):
        if not isinstance(f, dict):
            problems.append(f"[[field]] number {i} is not a table")
            continue
        name, tname = f.get("name"), f.get("table")
        at = f"[[field]] {tname}.{name}" if isinstance(name, str) and name else f"[[field]] number {i}"
        unknown = sorted(set(f) - _FIELD_KEYS)
        if unknown:
            problems.append(f"{at}: unknown setting(s) {unknown} (allowed: {sorted(_FIELD_KEYS)})")
        table = by_table.get(tname) if isinstance(tname, str) else None
        if table is None:
            problems.append(f"{at}: table {tname!r} is not one of the [[table]] blocks ({', '.join(by_table) or 'none'})")
            continue
        if not isinstance(name, str) or not _NAME.match(name) or "__" in name:
            problems.append(f"{at}: name must be snake_case (small letters, digits and single '_', starting with a "
                            f"letter), e.g. image_family")
            continue
        if any(g["name"] == name for g in table["fields"]):
            problems.append(f"{at}: the name is used twice in table {tname}")
            continue
        reserved = (set(EXTRACTOR_COLUMNS) | {f"n_{t['name']}" for t in tables} | set(STUDY_EXTRA_COLUMNS)) \
            if table["kind"] == "single" else \
            (set(RECORD_COLUMNS) | set(RESULTS_DERIVED) | set(COMPARISONS_DERIVED) | {f"{_singular(table['name'])}_id"})
        if name in reserved | set(MERGED_COLUMNS):
            problems.append(f"{at}: the name {name!r} is already a column of the sheets; choose another name")
        if table["kind"] == "single":
            if name in single_names:
                problems.append(f"{at}: the name is used in another single table (they share the extractor sheet)")
            single_names.add(name)
        for key in ("label", "type", "description"):
            if not isinstance(f.get(key), str) or not f[key].strip():
                problems.append(f"{at}: {key} is missing or empty")
        ftype = f.get("type")
        if isinstance(ftype, str) and ftype.strip() and ftype not in FIELD_TYPES:
            problems.append(f"{at}: type {ftype!r} should be one of {', '.join(FIELD_TYPES)}")
        unit = f.get("unit", "")
        if not isinstance(unit, str):
            problems.append(f"{at}: unit should be a text (\"\" for none)")
            unit = ""
        allowed = f.get("allowed", [])
        if not isinstance(allowed, list) or not all(isinstance(a, str) and a.strip() for a in allowed):
            problems.append(f"{at}: allowed should be a list of non-empty texts")
            allowed = []
        elif len({a.strip() for a in allowed}) != len(allowed):
            problems.append(f"{at}: allowed has the same value twice")
        if ftype in ("category", "categories") and not allowed:
            problems.append(f"{at}: type {ftype} needs a list of allowed values")
        if ftype not in ("category", "categories") and allowed:
            problems.append(f"{at}: allowed is only used by category / categories fields")
        if ftype == "categories" and any(";" in a for a in allowed):
            problems.append(f"{at}: allowed values of a categories field must not contain ';' "
                            f"(it separates the values in the sheets)")
        ref_table, ref_where = f.get("ref_table", ""), f.get("ref_where", "")
        if ftype in REF_TYPES:
            earlier = [t["name"] for t in tables[:tables.index(table)] if t["kind"] == "repeated"]
            if table["kind"] != "repeated":
                problems.append(f"{at}: type {ftype} is only used in repeated tables")
            if not isinstance(ref_table, str) or ref_table not in earlier:
                problems.append(f"{at}: ref_table should name a repeated table listed before {tname} "
                                f"({', '.join(earlier) or 'there is none'}), got {ref_table!r}")
                ref_table = ""
        elif ref_table or ref_where:
            problems.append(f"{at}: ref_table / ref_where are only used by ref and refs fields")
            ref_table, ref_where = "", ""
        ref_cond = None
        if ref_where:
            try:
                ref_cond = parse_applies_when(ref_where) if isinstance(ref_where, str) else None
            except ValueError as e:
                problems.append(f"{at}: ref_where: {str(e).replace('applies_when', 'ref_where')}")
            if not isinstance(ref_where, str):
                problems.append(f"{at}: ref_where should be a text such as \"scope = full_set\"")
        compare = f.get("compare", "exact")
        if compare not in COMPARE_MODES:
            problems.append(f"{at}: compare should be one of {', '.join(COMPARE_MODES)} (got {compare!r})")
            compare = "exact"
        elif compare == "loose" and ftype != "text":
            problems.append(f"{at}: compare = \"loose\" is only used by text fields")
        applies = f.get("applies_when", "")
        cond = None
        if not isinstance(applies, str):
            problems.append(f"{at}: applies_when should be a text such as \"factor_type = new_class\"")
        elif applies.strip():
            if table["kind"] != "repeated":
                problems.append(f"{at}: applies_when is only used in repeated tables")
            try:
                cond = parse_applies_when(applies)
            except ValueError as e:
                problems.append(f"{at}: {e}")
        table["fields"].append({"table": tname, "name": name, "label": (f.get("label") or "").strip(), "type": ftype,
                                "allowed": [a.strip() for a in allowed], "unit": unit.strip(),
                                "description": (f.get("description") or "").strip(), "applies_when": cond,
                                "compare": compare, "ref_table": ref_table or "", "ref_where": ref_cond})
    for table in tables:
        names = {g["name"]: g for g in table["fields"]}
        if not table["fields"]:
            problems.append(f"[[table]] {table['name']!r}: it has no [[field]]")
        missing_key = [k for k in table["key"] if k not in names]
        if missing_key:
            problems.append(f"[[table]] {table['name']!r}: key names field(s) that are not in the table: {missing_key}")
        for g in table["fields"]:
            cond = g["applies_when"]
            if not cond:
                continue
            target = names.get(cond["field"])
            at = f"[[field]] {table['name']}.{g['name']}: applies_when"
            if target is None or target is g:
                problems.append(f"{at} names {cond['field']!r}, which is not another field of table {table['name']}")
            elif target["type"] in ("category", "categories"):
                bad = [v for v in cond["values"] if v not in target["allowed"]]
                if bad:
                    problems.append(f"{at}: {bad} not among the allowed values of {cond['field']}: {target['allowed']}")
            elif target["type"] == "yes_no" and any(v not in ("yes", "no") for v in cond["values"]):
                problems.append(f"{at}: {cond['field']} is a yes_no field: use yes or no")
    _check_refs(tables, problems)
    unknown_top = sorted(set(raw) - {"extraction_fields", "table", "field", "derived", "appraisal"})
    if unknown_top:
        problems.append(f"unknown top-level table(s) {unknown_top} (allowed: [extraction_fields], [[table]], [[field]], "
                        f"[derived], [appraisal])")
    appraisal = _check_appraisal(raw.get("appraisal"), by_table, problems)
    derived = raw.get("derived", {})
    if not isinstance(derived, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in derived.items()):
        problems.append("[derived] should hold texts, e.g. dataset = \"dataset_name\"")
        derived = {}
    for k, v in derived.items():
        if k in TABLE_ROLES:
            if v not in by_table:
                problems.append(f"[derived] {k} = {v!r}: there is no table {v!r}")
        elif k in ROLE_FIELDS:
            tname = derived.get(f"{ROLE_FIELDS[k][0]}_table", ROLE_FIELDS[k][0])
            if v and not any(g["name"] == v for g in by_table.get(tname, {"fields": []})["fields"]):
                problems.append(f"[derived] {k} = {v!r}: table {tname} has no such field")
        else:
            problems.append(f"[derived] {k}: unknown (allowed: {sorted(TABLE_ROLES) + sorted(ROLE_FIELDS)})")
    if problems:
        raise ValueError(f"Problems in {where}:\n  - " + "\n  - ".join(problems))
    return {"version": head["version"].strip(), "title": head["title"].strip(),
            "general_rules": head["general_rules"].strip(), "tables": tables,
            "fields": [g for t in tables for g in t["fields"]], "derived": dict(derived), "appraisal": appraisal}


def _prefixes(tables):
    """{repeated table name: the letter of its record numbers}: the table's prefix if it has one, else the name's
    first letter, upper case (R when two repeated tables without a prefix start with the same letter)."""
    repeated = [t for t in tables if t["kind"] == "repeated"]
    first = lambda t: t["name"][0].upper()   # noqa: E731
    out = {}
    for t in repeated:
        if t.get("prefix"):
            out[t["name"]] = t["prefix"]
        else:
            same = sum(1 for u in repeated if not u.get("prefix") and first(u) == first(t))
            out[t["name"]] = first(t) if same == 1 else "R"
    return out


def _check_refs(tables, problems):
    """ref / refs fields: give each its ref_prefix; ref_where must be a condition on a field of the referenced table;
    the fields a single ref brings into its table's final rows (the referenced table's fields) must not clash with
    the table's own fields."""
    by_name, prefixes = {t["name"]: t for t in tables}, _prefixes(tables)
    letters = list(prefixes.values())
    if len(set(letters)) != len(letters):
        problems.append(f"repeated tables {list(prefixes)}: two of them get the same record letter; tables that are "
                        f"referenced (ref_table) need names with different first letters")
    for t in tables:
        for f in t["fields"]:
            if f["type"] not in REF_TYPES or not f["ref_table"]:
                continue
            f["ref_prefix"] = prefixes.get(f["ref_table"], "R")
            target = by_name[f["ref_table"]]
            cond, at = f["ref_where"], f"[[field]] {t['name']}.{f['name']}"
            if cond:
                other = next((g for g in target["fields"] if g["name"] == cond["field"]), None)
                if other is None:
                    problems.append(f"{at}: ref_where names {cond['field']!r}, which is not a field of {target['name']}")
                elif other["type"] in ("category", "categories"):
                    bad = [v for v in cond["values"] if v not in other["allowed"]]
                    if bad:
                        problems.append(f"{at}: ref_where: {bad} not among the allowed values of {cond['field']}")
        singles = [f for f in join_refs(t) if f["ref_table"] in by_name]
        if singles:
            seen = {g["name"]: t["name"] for g in t["fields"] if g not in singles}
            for f in singles:
                for g in by_name[f["ref_table"]]["fields"]:
                    if g["type"] in REF_TYPES:
                        continue
                    if g["name"] in seen:
                        problems.append(f"[[field]] {t['name']}.{f['name']}: the final {t['name']} rows also show the "
                                        f"fields of {f['ref_table']}, and {g['name']!r} would then appear twice (also in "
                                        f"{seen[g['name']]}): rename it in one of the tables")
                    seen[g["name"]] = f["ref_table"]


def ref_fields(table, kind=REF_TYPES):
    """The ref / refs fields of a table (kind: "ref", "refs" or both)."""
    kinds = (kind,) if isinstance(kind, str) else tuple(kind)
    return [f for f in table["fields"] if f["type"] in kinds and f.get("ref_table")]


def join_refs(table):
    """The single ref fields whose referenced record's fields join the table's final rows: one per referenced
    table (a table that refers to the same table twice, e.g. the two sides of a comparison, is not joined)."""
    singles = ref_fields(table, "ref")
    counts = {}
    for f in singles:
        counts[f["ref_table"]] = counts.get(f["ref_table"], 0) + 1
    return [f for f in singles if counts[f["ref_table"]] == 1]


def referenced_tables(fields, table_name):
    """The tables a table's single ref fields point to (their fields join the table's final rows)."""
    fields = load_fields(fields)
    t = table_named(fields, table_name)
    return [table_named(fields, f["ref_table"]) for f in join_refs(t)] if t else []


_APPRAISAL_KEYS = {"title", "about", "facts", "interpretation_header", "interpretation"}


def _check_appraisal(raw, by_table, problems):
    """The optional [appraisal] table of the field list: what the PROBAST+AI template (probast_ai_assessment.xlsx)
    shows. title / about: texts for its About tab; facts: the result fields copied into each row; interpretation_header
    + interpretation: the review's interpretation table (a list of rows, each a list of texts). Missing = the code's
    defaults (no interpretation table). Problems are added to the list; returns the checked dict."""
    if raw is None:
        return {"title": "", "about": "", "facts": None, "interpretation_header": [], "interpretation": []}
    if not isinstance(raw, dict):
        problems.append("[appraisal] should be a table (title, about, facts, interpretation_header, interpretation)")
        return _check_appraisal(None, by_table, [])
    out = _check_appraisal(None, by_table, [])
    unknown = sorted(set(raw) - _APPRAISAL_KEYS)
    if unknown:
        problems.append(f"[appraisal]: unknown setting(s) {unknown} (allowed: {sorted(_APPRAISAL_KEYS)})")
    for key in ("title", "about"):
        if key in raw:
            if not isinstance(raw[key], str):
                problems.append(f"[appraisal] {key} should be a text")
            else:
                out[key] = raw[key].strip()
    if "facts" in raw:
        facts = raw["facts"]
        names = {f["name"] for key in ("results_table", "study_table") for t in [by_table.get(TABLE_ROLES[key])] if t
                 for f in t["fields"]}
        results = by_table.get(TABLE_ROLES["results_table"]) or {"fields": []}
        names |= {g["name"] for f in results["fields"] if f["type"] == "ref" and f.get("ref_table") in by_table
                  for g in by_table[f["ref_table"]]["fields"]}   # the fields of the results' evaluation
        if not isinstance(facts, list) or not all(isinstance(v, str) for v in facts):
            problems.append("[appraisal] facts should be a list of field names of the results (or study) table")
        else:
            bad = [v for v in facts if v not in names and v != "tier"]
            if bad:
                problems.append(f"[appraisal] facts: {bad} are not fields of the results table (or of the table its "
                                f"ref field points to), of the study table, or \"tier\"")
            out["facts"] = list(facts)
    header, rows = raw.get("interpretation_header", []), raw.get("interpretation", [])
    if not isinstance(header, list) or not all(isinstance(v, str) for v in header):
        problems.append("[appraisal] interpretation_header should be a list of column names")
    elif not isinstance(rows, list) or not all(isinstance(r, list) and all(isinstance(v, str) for v in r) for r in rows):
        problems.append("[appraisal] interpretation should be a list of rows, each a list of texts")
    elif rows and any(len(r) != len(header) for r in rows):
        problems.append(f"[appraisal] interpretation: every row needs {len(header)} texts (one per column of "
                        f"interpretation_header)")
    else:
        out["interpretation_header"], out["interpretation"] = list(header), [list(r) for r in rows]
    return out


def load_fields(source=None):
    """The checked field list.

    source=None: the configured file ([extraction] extraction_fields_file in config.toml, in input/settings/).
    source=a path: another TOML file in the same format (e.g. a test file).
    source=a dict: already parsed TOML contents. A field list returned by this function is returned unchanged.
    The result also has "source" (where it came from) and "sha256" (a fingerprint of it)."""
    if isinstance(source, dict) and source.get("_checked"):
        return source
    if source is None:
        name = _x()["extraction_fields_file"]
        raw, where, sha = rs.load_toml(name), f"input/settings/{name}", rs.settings_sha256(name)
    elif isinstance(source, dict):
        raw, where, sha = source, "the field list", _sha16(json.dumps(source, sort_keys=True, default=str))
    else:
        path = Path(source)
        data = path.read_bytes()
        try:
            raw = tomllib.loads(data.decode("utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path.name} is not valid TOML: {e}") from None
        where, sha = path.name, _sha16(data)
    fields = check_fields(raw, where)
    return {**fields, "source": where, "sha256": sha, "_checked": True}


def table_named(fields, name):
    """The table of the field list with this name (None if there is none)."""
    return next((t for t in load_fields(fields)["tables"] if t["name"] == name), None)


def roles(fields):
    """Which tables and fields the derived columns and checks use: {"tables": {"study", "results", "comparisons"},
    <role>: field name or None} (see ROLE_FIELDS; the [derived] table of the field list can name them)."""
    fields = load_fields(fields)
    over = fields.get("derived") or {}
    tables = {role[:-len("_table")]: over.get(role, default) for role, default in TABLE_ROLES.items()}
    out = {"tables": tables}
    for role, (tbl, candidates) in ROLE_FIELDS.items():
        names = [f["name"] for t in _role_tables(fields, tables[tbl]) for f in t["fields"]]
        out[role] = (over[role] or None) if role in over else next((c for c in candidates if c in names), None)
    return out


def _role_tables(fields, table_name):
    """The table a role's field is looked for in, then the tables it refers to with single ref fields (e.g. the
    results' evaluation: its fields are part of every final results row)."""
    t = table_named(fields, table_name)
    return [t, *referenced_tables(fields, table_name)] if t else []


def role_field(fields, role):
    """The field dict that plays a role (see roles), or None."""
    r = roles(fields)
    name = r.get(role)
    if not name:
        return None
    return next((f for t in _role_tables(fields, r["tables"][ROLE_FIELDS[role][0]]) for f in t["fields"]
                 if f["name"] == name), None)


def result_refs(fields):
    """{"models", "evaluations", "metrics": the name of the results field that refers to that table, or None}."""
    r = roles(fields)
    t = table_named(fields, r["tables"]["results"])
    by_table = {f["ref_table"]: f["name"] for f in ref_fields(t, "ref")} if t else {}
    return {k: by_table.get(r["tables"][k]) for k in ("models", "evaluations", "metrics")}


def uses_conditions(fields):
    """Do the comparisons name two conditions (a model and an evaluation per side) rather than lists of results?"""
    r, refs = roles(fields), result_refs(fields)
    return bool(r["baseline_model"] and r["comparison_model"] and r["baseline_evaluation"] and r["comparison_evaluation"]
                and refs["models"] and refs["evaluations"] and refs["metrics"])


def _same_group(a, b):
    """Two class or subgroup names that name the same class (equal after normalize, or the same content)."""
    a, b = str(a or "").strip(), str(b or "").strip()
    return (a == b) if not (a and b) else (normalize(a) == normalize(b) or same_content(a, b))


def condition_pairs(results, base, comp, fields):
    """The results of the two sides of a comparison, paired: [(baseline result, comparison result)], in the order
    of the baseline side. results = [(id, {field: value})] with the results' references in the same numbering as
    base / comp = (model id, evaluation id, subgroup or ""). A side's results are those of its model on its
    evaluation; with a subgroup, only the values for that class or subgroup. Pairs: the same metric (metric id),
    and, when neither side names a subgroup, the same scope and class: the whole-set value with the whole-set value,
    class X with class X (so a comparison also covers the per-class values both sides report). When a side names
    its subgroup (e.g. known vs unseen classes), the pairs are by metric only. Each result is used once."""
    refs, r = result_refs(fields), roles(fields)
    val = lambda v, k: str(v.get(k) or "").strip() if k else ""   # noqa: E731

    def side(cond):
        model, ev, sub = (str(x or "").strip() for x in cond)
        out = []
        for rid, v in results:
            if val(v, refs["models"]) != model or val(v, refs["evaluations"]) != ev:
                continue
            if sub and not (not is_full_set(val(v, r["scope"])) and _same_group(val(v, r["subgroup"]), sub)):
                continue
            out.append((rid, v))
        return out
    b_side, c_side = side(base), side(comp)
    by_class = not str(base[2] or "").strip() and not str(comp[2] or "").strip()
    used, pairs = set(), []
    for rb, vb in b_side:
        for rc, vc in c_side:
            if rc in used or val(vb, refs["metrics"]) != val(vc, refs["metrics"]):
                continue
            if by_class:
                fb, fc = is_full_set(val(vb, r["scope"])), is_full_set(val(vc, r["scope"]))
                if fb != fc or (not fb and not _same_group(val(vb, r["subgroup"]), val(vc, r["subgroup"]))):
                    continue
            pairs.append(((rb, vb), (rc, vc)))
            used.add(rc)
            break
    return pairs


def same_definition(a, b):
    """Do two metric definitions (metric_as_reported) name the same metric? Equal after normalize(), or the same
    numbers and the words of one contained in the other's, or mostly the same words (same_content): "mAP@[0.5:0.95]"
    and "mAP@[0.5:0.95] (COCO)" do; "AP50" and "AP75", or "macro F1" and "micro F1", do not."""
    if normalize(a) == normalize(b):
        return True
    if _numbers_in(a) != _numbers_in(b):
        return False
    wa, wb = _content_words(a), _content_words(b)
    return bool(wa and wb and (wa <= wb or wb <= wa)) or same_content(a, b)


def metric_pairs(baseline, comparison, fields):
    """[(index in baseline, index in comparison)]: the results of the two sides of a comparison paired by metric (the
    same metric, and metric definitions that say the same, see same_content; empty definitions match each other),
    in the order of the baseline side; each result is used at most once. baseline / comparison: lists of result
    values ({field: value}, from an answer or the final rows)."""
    r = roles(fields)
    get = lambda row, role: format_value(row.get(r[role])) if r[role] else ""   # noqa: E731
    used, out = set(), []
    for i, b in enumerate(baseline):
        for j, c in enumerate(comparison):
            if j in used or _key(get(b, "metric")) != _key(get(c, "metric")):
                continue
            db, dc = get(b, "metric_definition").strip(), get(c, "metric_definition").strip()
            if (db == dc) if not (db and dc) else same_definition(db, dc):
                out.append((i, j))
                used.add(j)
                break
    return out


# --- values in the sheets -------------------------------------------------------------------------------------------
def format_number(x):
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if float(x).is_integer() and abs(x) < 1e15:
        return str(int(x))
    return repr(float(x))


def format_value(value):
    """How a value is written in a sheet cell: categories joined with "; ", null -> "", numbers without ".0"."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(v).strip() for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format_number(value)
    return str(value).strip()


def split_categories(text):
    """The values of a categories cell ("a; b") as a list."""
    return [p.strip() for p in str(text).split(";") if p.strip()]


_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")
_QUOTES = {**dict.fromkeys(map(ord, "‘’‚‛′`´"), "'"),
           **dict.fromkeys(map(ord, "“”„‟″«»"), '"')}


def normalize(text):
    """Text compared loosely: NFKC, case-insensitive, spaces collapsed, all dashes as "-", all quotes as ' or ",
    punctuation at the start and the end removed."""
    s = unicodedata.normalize("NFKC", str(text)).casefold().translate(_DASHES).translate(_QUOTES)
    s = " ".join(s.split())
    i, j = 0, len(s)
    while i < j and (unicodedata.category(s[i]).startswith("P") or s[i].isspace()):
        i += 1
    while j > i and (unicodedata.category(s[j - 1]).startswith("P") or s[j - 1].isspace()):
        j -= 1
    return s[i:j]


# words left out when two descriptive texts are compared loosely (compare = "loose")
_FILLER_WORDS = frozenset("""a an the of on in at to for from with without by as and or vs versus via using used into
onto per than then is are was were be been being this that these those its their it which""".split())


def _content_words(text):
    """The words of a text that carry its content, for the loose comparison: letters (digits allowed inside a word,
    e.g. ap50), case-insensitive, filler words left out, a plural "s" removed."""
    out = set()
    for w in re.findall(r"[^\W_]+", normalize(text)):
        if w.isdigit() or w in _FILLER_WORDS:
            continue
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _numbers_in(text):
    """The numbers in a text, as a set ("0.50" and "0.5" are the same; "1,200" is 1200)."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", unicodedata.normalize("NFKC", str(text)))
    return {Decimal(n).normalize() for n in re.findall(r"\d+(?:\.\d+)?", s)}


def same_content(a, b, min_overlap=None):
    """True if two descriptive texts say the same in other words (compare = "loose"): they contain the same numbers,
    and their content words overlap by at least min_overlap ([extraction] loose_text_min_word_overlap; the share of
    the words of both texts together that are in both). E.g. "test set (78 images)" and "internal test set (78
    images)" agree, "mAP@0.5" and "mAP@[0.5:0.95]" do not (other numbers)."""
    if min_overlap is None:
        min_overlap = _x().get("loose_text_min_word_overlap", 0.6)
    if _numbers_in(a) != _numbers_in(b):
        return False
    wa, wb = _content_words(a), _content_words(b)
    if not wa or not wb:
        return wa == wb
    return len(wa & wb) / len(wa | wb) >= min_overlap


def _singular(table_name):
    return table_name[:-1] if table_name.endswith("s") else table_name


# --- derived columns (B5; plain code, no AI) ------------------------------------------------------------------------
# Metric classes (B5), recognised by the words of the metric's code or name (letters and digits, lower case), so that
# "sensitivity_recall", "average_precision_map", "mAP@0.5" or "macro F1" are all found. Checked in this order.
ERROR_WORDS = {"mae", "rmse", "mape", "mse", "msle", "error", "errors", "loss"}
SHARE_WORDS = {"accuracy", "sensitivity", "recall", "tpr", "specificity", "tnr", "precision", "ppv", "npv", "f1",
               "fscore", "fmeasure", "dsc", "dice", "auc", "auroc", "roc", "ap", "map", "iou", "miou", "jaccard",
               "agreement"}
CORRELATION_WORDS = {"r", "r2", "rsquared", "correlation", "pearson", "spearman", "rho"}
EVALUATION_RANK = (("external", 0), ("heldout", 1), ("crossvalidation", 2), ("validation", 3))
H1_TYPES = ("acquisition", "population", "manifestation", "composite")   # and new_class for H1_NEW_CLASS_TASKS
H1_NEW_CLASS_TASKS = ("detection", "segmentation", "counting")
H3_STAGES = ("data", "training", "inference")
OWN_DATA = "own data"


def _empty(value, not_reported=None):
    s = "" if value is None else str(value).strip()
    nr = _x()["not_reported_value"] if not_reported is None else not_reported
    return not s or _key(s) in (_key(nr), "notreported")


def _words(text):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", str(text)).casefold().replace("²", "2"))


def metric_kind(metric):
    """"error" (MAE, RMSE, MAPE, MSE and any "... error"), "share" (accuracy, balanced accuracy, sensitivity / recall,
    specificity, precision / PPV, NPV, F1, AUC, AP / mAP, IoU / Jaccard, Dice, agreement rate: values from 0 to 1 or
    0 to 100%), "correlation" (r, R², correlation coefficients) or "" for any other metric (e.g. kappa, MCC, other)."""
    words = set(_words(metric))
    if not words:
        return ""
    if words & ERROR_WORDS:
        return "error"
    if words & SHARE_WORDS:
        return "share"
    if words & CORRELATION_WORDS:
        return "correlation"
    return ""


def higher_is_better(metric):
    """"yes" for share metrics and r / R²; "no" for error metrics; "" for any other metric."""
    kind = metric_kind(metric)
    return {"share": "yes", "correlation": "yes", "error": "no"}.get(kind, "")


def tier(evaluation_design, split_level):
    """§11.2: A if the evaluation design is external; else B if split at the level of the independent unit; else C."""
    if _key(evaluation_design) == "external":
        return "A"
    return "B" if _key(split_level) == "independentunit" else "C"


def dataset_key(name, paper_id, not_reported=None):
    """§10.4: the dataset's public name as given (spaces made single); "own data" (or no name) -> "own data: <paper_id>",
    followed by the authors' name for it if one is given ("own data (BacImg-1)" -> "own data: R001 (BacImg-1)"), so
    two own datasets of one study stay apart."""
    s = " ".join(str(name or "").split())
    if _empty(s, not_reported):
        return f"{OWN_DATA}: {paper_id}"
    m = re.match(r"(?i)own[\s_-]*data\b[\s:,;-]*(.*)$", s)
    if m:
        rest = m.group(1).strip()
        return f"{OWN_DATA}: {paper_id}" + (f" {rest}" if rest else "")
    return s


def _scale(text):
    k = _key(text)
    if k.startswith(("frac", "prop")) or k in ("01", "zerotoone"):
        return "fraction"
    if k.startswith("perc") or str(text).strip() == "%":
        return "percent"
    return ""


def _decimal(text):
    try:
        x = Decimal(str(text).strip().replace("−", "-").rstrip("%").strip())
    except (InvalidOperation, ValueError):
        return None
    return x if x.is_finite() else None


def _decimal_text(x):
    out = format(x.normalize(), "f")
    return out[:-2] if out.endswith(".0") else out


def value_percent(value, scale, metric, not_reported=None):
    """For a share metric: the value in percent (× 100 if value_scale is fraction, as it is if percent); else ""."""
    if metric_kind(metric) != "share" or _empty(value, not_reported):
        return ""
    x, s = _decimal(value), _scale(scale)
    if x is None or not s:
        return ""
    return _decimal_text(x * 100 if s == "fraction" else x)


def change_of(comparison_value, baseline_value, metric, comparison_scale="", baseline_scale="", not_reported=None):
    """comparison_value − baseline_value. For a share metric whose two values have known scales, in percent points
    (each value made a percentage first, so a mixed scale is handled); otherwise in the metric's own unit. "" if a value
    is missing, or a share metric's two values have different or unknown scales that cannot be made comparable."""
    if _empty(comparison_value, not_reported) or _empty(baseline_value, not_reported):
        return ""
    c, b = _decimal(comparison_value), _decimal(baseline_value)
    if c is None or b is None:
        return ""
    if metric_kind(metric) == "share":
        sc, sb = _scale(comparison_scale), _scale(baseline_scale)
        if sc and sb:
            c, b = (c * 100 if sc == "fraction" else c), (b * 100 if sb == "fraction" else b)
        elif sc != sb:
            return ""
    return _decimal_text(c - b)


def performance_change(change, higher_better):
    """better / worse / no change, by the metric's direction (higher_is_better yes / no); "" if either is unknown."""
    x = _decimal(change) if str(change).strip() else None
    if x is None or higher_better not in ("yes", "no"):
        return ""
    if x == 0:
        return "no change"
    return "better" if (x > 0) == (higher_better == "yes") else "worse"


def counts_for(rq, factor_type, task):
    """Which hypothesis a comparison counts for (§6): H1 for the RQ3 types acquisition,
    population, manifestation and composite, and for new_class only when the task is detection, segmentation or
    counting; H3 for the RQ4 data, training and inference stages; "descriptive" for everything else (prevalence,
    annotation, new_class for classification / tracking / AST, the model stage, unknown types)."""
    ft, rq_k = _key(factor_type), _key(rq)
    rq3 = rq_k.startswith("rq3") or (not rq_k and any(ft.startswith(_key(t)) for t in RQ3_TYPES))
    rq4 = rq_k.startswith("rq4") or (not rq_k and ft in {_key(s) for s in RQ4_STAGES})
    if rq3:
        if any(ft.startswith(_key(t)) for t in H1_TYPES):
            return "H1"
        if ft.startswith("newclass"):
            return "H1" if any(_key(task).startswith(_key(t)) for t in H1_NEW_CLASS_TASKS) else "descriptive"
        return "descriptive"
    if rq4 and ft in {_key(s) for s in H3_STAGES}:
        return "H3"
    return "descriptive"


def _evaluation_rank(design):
    k = _key(design)
    return next((rank for start, rank in EVALUATION_RANK if k.startswith(start)), len(EVALUATION_RANK))


def is_full_set(scope):
    """Is a result's scope the whole evaluation set (not one class or subgroup)? An empty scope counts as whole."""
    return _key(scope) in ("", "fullset", "full", "overall", "all", "whole", "wholeset")


def _is_proposed(value):
    k = _key(value)
    return k in ("yes", "true", "proposed") or k.startswith("proposed")


def summary_rows(results, fields, not_reported=None):
    """§10.4 / B5 summary_row for each row of the results table (a list of dicts with the result fields and
    dataset_key): "yes" for the row that represents the study in its group, "tie" on every row that ties for it,
    "no" for the others.
    - Group: paper x task x metric (with its definition, §12) x dataset_key x reference-standard method x unit of
      analysis (an image-level and a specimen-level accuracy are not one group: they measure different things). Two rows
      have the same definition when their metric_as_reported texts say the same (same_content: the same numbers and
      mostly the same words), so mAP@[0.5:0.95], AP50 and AP75, all coded average_precision_map, are three groups,
      while "mAP at IoU 0.50:0.05:0.95 (COCO)" and "mAP at IoU 0.50:0.05:0.95" are one.
    - Candidates: the rows with a value. If the paper marks a proposed model in any of its results, only the proposed
      model's rows are candidates (a group without one has no summary row); if it marks none, every row is.
    - Choice: the most independent evaluation design (external > held-out test > cross-validation > validation;
      anything else last). Rows that tie on it are all "tie": the analysis decides."""
    r = roles(fields)
    get = lambda row, role: str(row.get(r[role], "") if r[role] else "").strip()   # noqa: E731
    proposed = [bool(r["proposed"]) and _is_proposed(get(row, "proposed")) for row in results]
    has_proposed = {row.get("paper_id", "") for row, p in zip(results, proposed) if p}
    groups, definitions = {}, {}
    for i, row in enumerate(results):
        key = (row.get("paper_id", ""), _key(get(row, "task")), _key(get(row, "metric")), _key(row.get("dataset_key", "")),
               _key(get(row, "reference_standard_method")), _key(row.get("unit_of_analysis", "")))
        seen = definitions.setdefault(key, [])          # the definitions met so far in this group, in order
        text = get(row, "metric_definition")
        k = next((n for n, d in enumerate(seen) if (d == text if not (d and text) else same_content(d, text))), None)
        if k is None:
            seen.append(text)
            k = len(seen) - 1
        groups.setdefault((*key, k), []).append(i)
    out = ["no"] * len(results)
    for (pid, *_), members in groups.items():
        candidates = [i for i in members if not (r["value"] and _empty(get(results[i], "value"), not_reported))
                      and (not r["scope"] or is_full_set(get(results[i], "scope")))]
        if pid in has_proposed:
            candidates = [i for i in candidates if proposed[i]]
        if not candidates:
            continue
        best = min(_evaluation_rank(get(results[i], "evaluation_design")) for i in candidates)
        top = [i for i in candidates if _evaluation_rank(get(results[i], "evaluation_design")) == best]
        for i in top:
            out[i] = "yes" if len(top) == 1 else "tie"
    return out


def screening_info(paths):
    """{paper_id: {"screening_flags", "partly_eligible_note"}} from stage 3's screening_final.csv ({} if it is not there)."""
    path = paths.screening_dir / "screening_final.csv"
    if not path.is_file():
        return {}
    try:
        df = sheets.read_sheet(path)
    except Exception:
        return {}
    flags_col = "flags" if "flags" in df.columns else ("screening_flags" if "screening_flags" in df.columns else None)
    return {r["paper_id"]: {"screening_flags": r.get(flags_col, "") if flags_col else "",
                            "partly_eligible_note": r.get("partly_eligible_note", "")}
            for r in df.to_dict("records") if r.get("paper_id")}


def _write_workbook(path, tabs, note=None, about_table=(), validations=None):
    """An xlsx with several tabs (bold, frozen header row; filters; text cells stay text) and an About tab.
    tabs = [(tab name, DataFrame)]; note = the About text (one line per row); about_table = rows (lists of texts, the
    first is the header) written under it, one cell per column; validations = {tab name: {column: [allowed values]}}
    (an Excel drop-down list on that column). Written to a temporary file, then renamed."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    wb.remove(wb.active)
    bold = Font(bold=True)
    for name, df in tabs:
        ws = wb.create_sheet(re.sub(r"[\[\]:*?/\\]", "_", str(name))[:31])
        ws.append([str(c) for c in df.columns])
        for cell in ws[1]:
            cell.font = bold
        for values in df.itertuples(index=False, name=None):
            ws.append([None if v is None or (isinstance(v, float) and math.isnan(v)) else
                       (ILLEGAL_CHARACTERS_RE.sub("�", v)[:32000] if isinstance(v, str) else v) for v in values])
            for cell in ws[ws.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"   # a text starting with "=" stays a text
        ws.freeze_panes = "A2"
        if len(df.columns):
            ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{max(1, len(df) + 1)}"
        for i, col in enumerate(df.columns, start=1):
            longest = max([len(str(col))] + [len(str(v)) for v in df[col].head(300)])
            ws.column_dimensions[get_column_letter(i)].width = max(8, min(50, longest + 2))
        for col, allowed in ((validations or {}).get(name) or {}).items():
            if col in df.columns and allowed:
                letter = get_column_letter(list(df.columns).index(col) + 1)
                dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True,
                                    showErrorMessage=True, errorStyle="stop")
                dv.error, dv.errorTitle = f"Allowed: {', '.join(allowed)}", "Not an allowed value"
                ws.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{max(2, len(df) + 1)}")
    if note or about_table:
        about = wb.create_sheet("About")
        widths = [140] if not about_table else [32, 40, 60, 50][:max(len(r) for r in about_table)] + [30] * 10
        for i, width in enumerate(widths[:12], start=1):
            about.column_dimensions[get_column_letter(i)].width = width
        for line in str(note or "").splitlines() or [""]:
            about.append([ILLEGAL_CHARACTERS_RE.sub("�", line)])
            about.cell(row=about.max_row, column=1).data_type = "s"
            if not about_table:   # one wide column: wrap; with a table the lines run across its columns
                about.cell(row=about.max_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        if about_table:
            about.append([])
            for k, cells in enumerate(about_table):
                about.append([ILLEGAL_CHARACTERS_RE.sub("�", str(c)) for c in cells])
                for cell in about[about.max_row]:
                    cell.data_type = "s"
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    if k == 0:
                        cell.font = bold
        about["A1"].font = bold
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".xlsx.tmp", dir=path.parent)
    os.close(fd)
    try:
        wb.save(tmp)
        os.chmod(tmp, 0o666 & ~sheets.current_umask())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def final_about_lines(fields, nr, pending=False):
    """The About tab of extraction_final.xlsx: what the tabs hold and every derived column with its rule."""
    r = roles(fields)
    t = r["tables"]
    return [
        "The final extracted data (stage 4): one tab per table of the field list, and the same data in one CSV per "
        "table (extraction_<table>.csv). Who decided each value is in extraction_final_long.csv.",
        f"- \"{nr}\" = the paper does not report it; an empty cell = the field does not apply to the record (its "
        "\"applies when\" condition does not hold)" + ("; or, after finalize with allow_pending, a value still pending "
                                                    "(pending records are left out)" if pending else "") + ".",
        f"- {t['study']}: one row per paper (paper_id, file_name, the fields), then stage 3's screening_flags and "
        "partly_eligible_note (from screening_final.csv, empty if stage 3 has none).",
        f"- the list tables ({', '.join(x['name'] for x in load_fields(fields)['tables'] if x['kind'] == 'repeated')}): "
        "one row per record kept (records a person typed drop for are left out); <table>_id = <paper_id>-<record> "
        "(E1, M1, K1, R1, C1, ...). The first finalize uses the merged sheet's record numbers; later ones keep each "
        f"record's id while its key fields stay the same, and new records get the next free number ({FINAL_IDS_FILE}).",
        "- A table that refers to another table shows the referenced record's id and fields where the reference is "
        "(e.g. each result: its evaluation, its model and its metric). Comparisons that name two conditions (model and "
        "evaluation, and a subgroup when the sides differ in it) get one row per pair of results with the same metric: "
        "the whole-set values, and each class or subgroup that both sides report; comparison_id = <record>.<n>.",
        "- Evaluations with evaluation_design validation (e.g. results reported during training) are kept, and so are "
        "their results: filter on evaluation_design or tier in the analysis when only test sets should count.",
        "- Study columns made by the code when the study table does not extract them: tasks (the tasks of the paper's "
        "metrics), comparators (its models with role comparator) and external_evaluation_reported (yes if one of its "
        "evaluations is external).",
        "",
        "Derived columns (plain code, no AI):",
        f"- tier ({t['results']}): A if evaluation_design is external; else B if split_level is independent_unit; else C "
        "(§11.2).",
        "- dataset_key: the dataset's public name as given (spaces made single); \"own data\" or no name -> "
        "\"own data: <paper_id>\", plus the authors' name for it if one is given (§10.4). dataset_n_studies / "
        "dataset_shared: how many papers of this extraction use that dataset key, and yes when more than one does (§10.4: "
        "studies reusing a public dataset are flagged; the sensitivity analysis keeps one per shared dataset).",
        f"- {LINKED_REPORTS_FILE}: pairs of included papers that may report the same study (same first author and "
        "any titles; the same surname and somewhat similar titles; or nearly the same title), for a person to link (§7.3) "
        "or to mark as sharing data (§10.4). A hint, not a decision.",
        f"- {CONSISTENCY_FILE}: studies whose model_family does not fit the architecture named (in the field's order "
        "of checking) or the primary task, for a person to look at. A hint, not a decision.",
        "- value_percent: for share metrics (accuracy, balanced accuracy, sensitivity / recall, specificity, precision "
        "/ PPV, NPV, F1, AUC, AP / mAP, IoU / Jaccard, Dice, agreement rate): value x 100 if value_scale is fraction, "
        "value if percent; empty otherwise.",
        "- higher_is_better: yes for share metrics and r / R² / correlations; no for MAE, RMSE, MAPE and other error "
        "metrics; empty for other metrics (e.g. kappa).",
        "- summary_row: per paper x task x metric (with its definition: metric_as_reported texts that say the same "
        "count as one) x dataset_key x reference_standard_method x unit_of_analysis, the row that represents "
        "the study: among the rows with a value, the proposed model's rows (all rows if the paper marks no proposed "
        "model; none if it marks one but not in this group), the most independent evaluation design (external > "
        "held_out_test > cross_validation > validation). yes = that row; tie = several rows tie (the analysis "
        "decides); no = the others (§10.4).",
        f"- change ({t['comparisons']}): comparison_value - baseline_value; for share metrics in percent points (each "
        "value made a percentage by its value_scale first), else in the metric's own unit; empty if a value is missing.",
        "- performance_change: better / worse by higher_is_better (no change when change is exactly 0; empty when the "
        "direction of the metric is not known). Its direction relative to a hypothesis is left to the analysis.",
        "- counts_for: H1 for the RQ3 types acquisition, population, manifestation and composite_unspecified, and for "
        "new_class only when task is detection, segmentation or counting; H3 for the RQ4 stages data, training and "
        "inference; descriptive for everything else (prevalence, annotation, new_class for classification, tracking "
        "or AST, the model stage) (§6).",
        "- summary_comparison: per paper x rq x factor_type x sub_category x metric, among the main rows (whole-set "
        "values, or rows of a comparison whose sides name their subgroups): yes = the row about the proposed model, tie = "
        "several are, median = no row is about a proposed model (take their median); no = per-class detail rows (§10.4).",
    ]


def _derived_notes(fields):
    """Which derived columns cannot be made with this field list (a field they need is missing)."""
    r = roles(fields)
    need = {"tier": ("evaluation_design",), "dataset_key": ("dataset",), "value_percent": ("value", "value_scale", "metric"),
            "higher_is_better": ("metric",), "summary_row": ("evaluation_design",),
            "change": ("comparison_value", "baseline_value"), "performance_change": ("comparison_metric",),
            "counts_for": ("factor_type",)}
    if uses_conditions(fields) or (r["baseline_results"] and r["comparison_results"]):
        need = {k: v for k, v in need.items() if k not in ("change", "performance_change")}   # taken from the results
    return [f"{col}: empty, the field list has no {', '.join(m for m in roles_ if not r[m])} field"
            for col, roles_ in need.items() if any(not r[m] for m in roles_)]


def _pending(value):
    """A final value that is still pending: an empty cell (only after finalize with allow_pending)."""
    return value is None or not str(value).strip()


FINAL_IDS_FILE = "final_ids.json"


def _derive_study(tables_out, fields, nr):
    """In place: study columns that the other tables already hold are made by code when the study table does not
    extract them (STUDY_DERIVED): tasks (the tasks of the paper's metrics, in the order of the allowed values),
    comparators (the paper's models with role comparator, "; "-joined) and external_evaluation_reported (yes if one
    of its evaluations is external, else no). They go before stage 3's screening columns."""
    r = roles(fields)
    study = tables_out.get(r["tables"]["study"])
    if study is None:
        return
    names = {f["name"] for f in table_named(fields, r["tables"]["study"])["fields"]}
    rows = {k: tables_out[r["tables"][k]].to_dict("records") if r["tables"][k] in tables_out else []
            for k in ("models", "metrics", "evaluations")}
    made = {}
    task_field = role_field(fields, "task")
    if "tasks" not in names and r["task"] and rows["metrics"]:
        order = task_field["allowed"] if task_field and task_field["allowed"] else []
        def tasks_of(pid):
            got = {row.get(r["task"], "") for row in rows["metrics"] if row["paper_id"] == pid} - {"", nr}
            return "; ".join([t for t in order if t in got] + sorted(got - set(order)))
        made["tasks"] = tasks_of
    if "comparators" not in names and r["proposed"] and rows["models"]:
        made["comparators"] = lambda pid: "; ".join(dict.fromkeys(   # names once each; an empty name is left out
            str(row.get(r["model"], "")).strip() for row in rows["models"]
            if row["paper_id"] == pid and _key(row.get(r["proposed"], "")) == "comparator"
            and str(row.get(r["model"], "")).strip() and not _empty(row.get(r["model"], ""), nr))) or nr
    if "external_evaluation_reported" not in names and r["evaluation_design"] and rows["evaluations"]:
        made["external_evaluation_reported"] = lambda pid: "yes" if any(
            _key(row.get(r["evaluation_design"], "")) == "external" for row in rows["evaluations"]
            if row["paper_id"] == pid) else "no"
    if not made:
        return
    df = study.copy()
    at = next((i for i, c in enumerate(df.columns) if c in STUDY_EXTRA_COLUMNS), len(df.columns))
    for k, (col, how) in enumerate(made.items()):
        df.insert(at + k, col, [how(pid) for pid in df["paper_id"]])
    tables_out[r["tables"]["study"]] = df


def _join_references(tables_out, fields):
    """In place: each final table with a single ref field (e.g. results -> evaluation) shows the referenced record's
    id (<table>_id, e.g. evaluation_id = R04141-E1) and then its fields, where the ref field was, so that every final
    results row holds everything about its evaluation (dataset, design, split, reference standard, ...)."""
    for t in load_fields(fields)["tables"]:
        df = tables_out.get(t["name"])
        refs = join_refs(t)
        if df is None or not refs:
            continue
        columns, rows = [], df.to_dict("records")
        for col in df.columns:
            f = next((g for g in refs if g["name"] == col), None)
            if f is None:
                columns.append(col)
                continue
            target = table_named(fields, f["ref_table"])
            other = tables_out.get(target["name"])
            id_col = f"{_singular(target['name'])}_id"
            index = {row[id_col]: row for row in other.to_dict("records")} if other is not None else {}
            brought = [g["name"] for g in target["fields"] if g["type"] not in REF_TYPES]
            columns += [id_col, *brought]
            for row in rows:
                ref = str(row.get(col, "")).strip()
                full = f"{row['paper_id']}-{ref}" if ref else ""
                row[id_col] = full
                src = index.get(full, {})
                for name in brought:
                    row[name] = src.get(name, "")
        tables_out[t["name"]] = pd.DataFrame(rows, columns=columns)


COMPARISON_FROM_RESULTS = ("baseline_result_id", "comparison_result_id", "task", "model", "proposed_model", "metric",
                           "metric_as_reported", "baseline_condition", "baseline_value", "baseline_value_scale",
                           "comparison_condition", "comparison_value", "comparison_value_scale", "n_test_units",
                           "test_unit", "unmatched_results")


def _condition(side, other, r, nr=None, subgroup=""):
    """What one side of a comparison is, in words, from its result (side) and the other side's result: the
    evaluation set when only the evaluation differs (RQ3), the model and its setting when only they differ (RQ4),
    both otherwise; a subgroup the side names (e.g. unseen classes) is added. Values the paper does not report (nr)
    are left out."""
    text = _condition_text(side, other, r, nr)
    return f"{text}; {subgroup}" if subgroup and text else (subgroup or text)


def _condition_text(side, other, r, nr=None):
    def get(row, role):
        v = str(row.get(r[role], "") if r[role] else "").strip()
        return "" if _empty(v, nr) else v
    model = get(side, "model") + (f" ({get(side, 'setting')})" if get(side, "setting") else "")
    other_model = get(other, "model") + (f" ({get(other, 'setting')})" if get(other, "setting") else "")
    evaluation = get(side, "evaluation_set") or str(side.get("evaluation_id", ""))
    same_eval = side.get("evaluation_id", "") == other.get("evaluation_id", "")
    if same_eval and normalize(model) != normalize(other_model):
        return model
    if not same_eval and normalize(model) == normalize(other_model):
        return evaluation
    return f"{model} on {evaluation}" if model and evaluation else (model or evaluation)


COMPARISON_FROM_CONDITIONS = ("baseline_result_id", "comparison_result_id", "metric_id", "task", "model",
                              "proposed_model", "metric", "metric_as_reported", "scope", "subgroup",
                              "baseline_condition", "baseline_value", "baseline_value_scale", "comparison_condition",
                              "comparison_value", "comparison_value_scale", "n_test_units", "test_unit",
                              "unmatched_results")


def _expand_conditions(tables_out, fields, nr):
    """In place, for comparisons that name two conditions (model, evaluation and optional subgroup per side): one
    final row per pair of results (condition_pairs: the same metric, and the same class when no side names one),
    comparison_id = <record id>.<n>; the record's own fields (references as full ids, e.g. R04141-M3), then the
    values taken from the two results (COMPARISON_FROM_CONDITIONS). Results of a side without a partner are listed
    in unmatched_results; a comparison without any pair keeps one row with empty values."""
    r, refs = roles(fields), result_refs(fields)
    comp, res = tables_out.get(r["tables"]["comparisons"]), tables_out.get(r["tables"]["results"])
    table = table_named(fields, r["tables"]["comparisons"])
    ref_names = {f["name"] for f in ref_fields(table)}
    rows = res.to_dict("records") if res is not None else []
    # the final results rows carry full ids: <paper>-<record> in their id columns
    id_col = {k: f"{_singular(r['tables'][k])}_id" for k in ("models", "evaluations", "metrics")}
    by_paper = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], []).append(
            (row["result_id"], {refs["models"]: row.get(id_col["models"], ""),
                                refs["evaluations"]: row.get(id_col["evaluations"], ""),
                                refs["metrics"]: row.get(id_col["metrics"], ""),
                                **({r["scope"]: row.get(r["scope"], "")} if r["scope"] else {}),
                                **({r["subgroup"]: row.get(r["subgroup"], "")} if r["subgroup"] else {})}))
    index = {row["result_id"]: row for row in rows}
    get = lambda row, role: row.get(r[role], "") if r[role] else ""   # noqa: E731
    own = [c for c in comp.columns if c != "comparison_id"]
    out = []
    for row in comp.to_dict("records"):
        pid = row["paper_id"]
        full = lambda v: f"{pid}-{v}" if str(v or "").strip() and not _empty(v, nr) else ""   # noqa: E731
        sub = lambda v: "" if _empty(v, nr) else str(v or "").strip()   # noqa: E731
        base = (full(get(row, "baseline_model")), full(get(row, "baseline_evaluation")), sub(get(row, "baseline_subgroup")))
        compc = (full(get(row, "comparison_model")), full(get(row, "comparison_evaluation")),
                 sub(get(row, "comparison_subgroup")))
        # a result is never compared with itself (both sides the same condition, e.g. after a person's edit)
        pairs = [pr for pr in condition_pairs(by_paper.get(pid, []), base, compc, fields) if pr[0][0] != pr[1][0]]
        sides = {"b": [i for i, v in by_paper.get(pid, []) if v[refs["models"]] == base[0] and v[refs["evaluations"]] == base[1]],
                 "c": [i for i, v in by_paper.get(pid, []) if v[refs["models"]] == compc[0] and v[refs["evaluations"]] == compc[1]]}
        paired = {x for (rb, _), (rc, _) in pairs for x in (rb, rc)}
        unmatched = "; ".join(i for i in sides["b"] + sides["c"] if i not in paired) if (base[2] or compc[2]) else \
            "; ".join(i for i in sides["b"] + sides["c"] if i not in paired and is_full_set(get(index[i], "scope")))
        own_values = {c: (full(row[c]) if c in ref_names else row[c]) for c in own}
        for k, pair in enumerate(pairs or [None], start=1):
            b = index[pair[0][0]] if pair else {}
            c = index[pair[1][0]] if pair else {}
            sb, sc = get(b, "subgroup"), get(c, "subgroup")
            item = {"comparison_id": f"{row['comparison_id']}.{k}", **own_values}
            item.update({
                "baseline_result_id": b.get("result_id", ""), "comparison_result_id": c.get("result_id", ""),
                "metric_id": b.get(id_col["metrics"], ""), "task": get(b, "task") or get(c, "task"),
                "model": get(c, "model") or get(b, "model"),
                "proposed_model": ("yes" if any(_is_proposed(get(x, "proposed")) for x in (b, c)) else "no") if b else "",
                "metric": get(b, "metric"), "metric_as_reported": get(b, "metric_definition"),
                "scope": get(b, "scope") if get(b, "scope") == get(c, "scope") else
                f"{get(b, 'scope')} / {get(c, 'scope')}",
                "subgroup": sb if _same_group(sb, sc) else f"{sb} / {sc}",
                "baseline_condition": _condition(b, c, r, nr, base[2]) if b else "", "baseline_value": get(b, "value"),
                "baseline_value_scale": get(b, "value_scale"),
                "comparison_condition": _condition(c, b, r, nr, compc[2]) if c else "",
                "comparison_value": get(c, "value"), "comparison_value_scale": get(c, "value_scale"),
                "n_test_units": get(c, "n_evaluation_units"),
                "test_unit": get(c, "evaluation_unit") or get(c, "unit_of_analysis"), "unmatched_results": unmatched})
            out.append(item)
    tables_out[r["tables"]["comparisons"]] = pd.DataFrame(out, columns=["comparison_id", *own, *COMPARISON_FROM_CONDITIONS])
    return True


def _expand_comparisons(tables_out, fields, nr):
    """In place: a comparisons table whose records point to results (baseline_results, comparison_results) becomes
    one final row per pair of results with the same metric (metric_pairs): comparison_id = <record id>.<n>, the
    record's own fields, then the values taken from the two results (COMPARISON_FROM_RESULTS: their ids, task,
    model, metric, the two conditions and values, ...). Results of a side without a partner are listed in
    unmatched_results. Returns True if the table was expanded (False: the field list stores the values in the
    comparisons themselves)."""
    r = roles(fields)
    comp = tables_out.get(r["tables"]["comparisons"])
    res = tables_out.get(r["tables"]["results"])
    if comp is not None and uses_conditions(fields):
        return _expand_conditions(tables_out, fields, nr)
    if comp is None or not (r["baseline_results"] and r["comparison_results"]):
        return False
    index = {row["result_id"]: row for row in (res.to_dict("records") if res is not None else [])}
    get = lambda row, role: row.get(r[role], "") if r[role] else ""   # noqa: E731
    own = [c for c in comp.columns if c not in (r["baseline_results"], r["comparison_results"], "comparison_id")]
    out = []
    for row in comp.to_dict("records"):
        pid = row["paper_id"]
        ids = {side: [f"{pid}-{i}" for i in split_categories(str(row.get(r[side], "") or ""))]
               for side in ("baseline_results", "comparison_results")}
        base = [index[i] for i in ids["baseline_results"] if i in index]
        comps = [index[i] for i in ids["comparison_results"] if i in index]
        pairs = metric_pairs(base, comps, fields)
        paired = {base[i]["result_id"] for i, _ in pairs} | {comps[j]["result_id"] for _, j in pairs}
        unmatched = "; ".join(i for i in ids["baseline_results"] + ids["comparison_results"] if i not in paired)
        for k, (i, j) in enumerate(pairs or [(None, None)], start=1):
            b, c = (base[i], comps[j]) if i is not None else ({}, {})
            item = {"comparison_id": f"{row['comparison_id']}.{k}", **{name: row[name] for name in own}}
            item.update({
                "baseline_result_id": b.get("result_id", ""), "comparison_result_id": c.get("result_id", ""),
                "task": get(b, "task") or get(c, "task"), "model": get(c, "model") or get(b, "model"),
                "proposed_model": ("yes" if any(_is_proposed(get(x, "proposed")) for x in (b, c)) else "no") if b else "",
                "metric": get(b, "metric"), "metric_as_reported": get(b, "metric_definition"),
                "baseline_condition": _condition(b, c, r, nr) if b else "", "baseline_value": get(b, "value"),
                "baseline_value_scale": get(b, "value_scale"),
                "comparison_condition": _condition(c, b, r, nr) if c else "", "comparison_value": get(c, "value"),
                "comparison_value_scale": get(c, "value_scale"),
                "n_test_units": get(c, "n_evaluation_units"),
                "test_unit": get(c, "evaluation_unit") or get(c, "unit_of_analysis"),
                "unmatched_results": unmatched})
            out.append(item)
    tables_out[r["tables"]["comparisons"]] = pd.DataFrame(
        out, columns=["comparison_id", *own, *COMPARISON_FROM_RESULTS])
    return True


def _dataset_sharing(rows):
    """In place: dataset_n_studies = how many papers of this extraction use the row's dataset_key, and dataset_shared =
    yes when more than one does (§10.4: studies reusing the same public dataset are flagged, and a sensitivity analysis
    keeps one study per shared dataset). An own dataset's key names its paper, so it is never shared."""
    papers = {}
    for row in rows:
        key = str(row.get("dataset_key", "") or "").strip()
        if key:
            papers.setdefault(normalize(key), set()).add(row.get("paper_id", ""))
    for row in rows:
        key = str(row.get("dataset_key", "") or "").strip()
        n = len(papers.get(normalize(key), ())) if key else 0
        row["dataset_n_studies"] = n if key else ""
        row["dataset_shared"] = ("yes" if n > 1 else "no") if key else ""


LINKED_REPORTS_FILE = "extraction_possible_linked_reports.csv"
CONSISTENCY_FILE = "extraction_consistency_check.csv"


def _add_derived(tables_out, fields, nr, expanded=False):
    """Add the derived columns (B5) to the final evaluations, results and comparisons tables, in place. expanded:
    the comparisons were made from results (_expand_comparisons), so their values are in fixed columns."""
    r = roles(fields)
    get = lambda row, role: row.get(r[role], "") if r[role] else ""   # noqa: E731
    ev = tables_out.get(r["tables"]["evaluations"])
    if ev is not None and r["tables"]["evaluations"] != r["tables"]["results"]:
        rows = ev.to_dict("records")
        for row in rows:
            row["tier"] = tier(get(row, "evaluation_design"), get(row, "split_level")) \
                if r["evaluation_design"] and not _pending(get(row, "evaluation_design")) else ""
            row["dataset_key"] = dataset_key(get(row, "dataset"), row["paper_id"], nr) \
                if r["dataset"] and not _pending(get(row, "dataset")) else ""
        _dataset_sharing(rows)
        tables_out[r["tables"]["evaluations"]] = pd.DataFrame(
            rows, columns=[*ev.columns, "tier", "dataset_key", "dataset_n_studies", "dataset_shared"])
    res = tables_out.get(r["tables"]["results"])
    if res is not None:
        rows = res.to_dict("records")
        for row in rows:   # an input still pending (empty, only after allow_pending) leaves the derived value empty
            row["tier"] = tier(get(row, "evaluation_design"), get(row, "split_level")) \
                if r["evaluation_design"] and not _pending(get(row, "evaluation_design")) else ""
            row["dataset_key"] = dataset_key(get(row, "dataset"), row["paper_id"], nr) \
                if r["dataset"] and not _pending(get(row, "dataset")) else ""
            row["value_percent"] = value_percent(get(row, "value"), get(row, "value_scale"), get(row, "metric"), nr)
            row["higher_is_better"] = higher_is_better(get(row, "metric"))
        _dataset_sharing(rows)
        summary = summary_rows(rows, fields, nr) if r["evaluation_design"] else [""] * len(rows)
        for row, s in zip(rows, summary):
            row["summary_row"] = s
        columns = list(res.columns) + list(RESULTS_DERIVED)
        tables_out[r["tables"]["results"]] = pd.DataFrame(rows, columns=columns)
    comp = tables_out.get(r["tables"]["comparisons"])
    if comp is not None:
        rows = comp.to_dict("records")
        for row in rows:
            if expanded:
                metric, task = row.get("metric", ""), row.get("task", "")
                values = (row.get("comparison_value", ""), row.get("baseline_value", ""), metric,
                          row.get("comparison_value_scale", ""), row.get("baseline_value_scale", ""))
            else:
                metric, task = get(row, "comparison_metric"), get(row, "comparison_task")
                values = (get(row, "comparison_value"), get(row, "baseline_value"), metric,
                          get(row, "comparison_value_scale"), get(row, "baseline_value_scale"))
            row["change"] = change_of(*values, nr)
            row["performance_change"] = performance_change(row["change"], higher_is_better(metric))
            row["counts_for"] = counts_for(get(row, "rq"), get(row, "factor_type"), task) \
                if r["factor_type"] and not _pending(get(row, "factor_type")) else ""
        for row, flag in zip(rows, summary_comparisons(rows, fields, nr)):
            row["summary_comparison"] = flag
        columns = list(comp.columns) + list(COMPARISONS_DERIVED)
        tables_out[r["tables"]["comparisons"]] = pd.DataFrame(rows, columns=columns)


def summary_comparisons(rows, fields, nr=None):
    """The summary_comparison column (§10.4: one comparison per study per sub-category, "the proposed model, or the
    median across models if none is singled out"), per paper x rq x factor_type x sub_category x metric (its id, or
    its code and definition): among the main rows (whole-set values, or the rows of a comparison whose sides name
    their subgroups), "yes" for the one about the proposed model, "tie" if several are, "median" on every main row
    when none is (the analysis takes their median); "no" for the others (e.g. per-class detail rows)."""
    r = roles(fields)
    get = lambda row, role: str(row.get(r[role], "") if r[role] else "").strip()   # noqa: E731
    groups = {}
    for i, row in enumerate(rows):
        main = is_full_set(row.get("scope", "")) or "/" in str(row.get("scope", "")) or \
            any(not _empty(get(row, side), nr) for side in ("baseline_subgroup", "comparison_subgroup"))
        if not main or _empty(row.get("change", ""), nr) and not str(row.get("baseline_value", "")).strip():
            continue
        metric = row.get("metric_id") or (row.get("metric", ""), normalize(str(row.get("metric_as_reported", ""))))
        key = (row.get("paper_id", ""), get(row, "rq"), get(row, "factor_type"), normalize(get(row, "sub_category") or ""),
               json.dumps(metric, ensure_ascii=False, default=str))
        groups.setdefault(key, []).append(i)
    out = ["no"] * len(rows)
    for members in groups.values():
        proposed = [i for i in members if _key(rows[i].get("proposed_model", "")) == "yes"]
        if len(proposed) == 1:
            out[proposed[0]] = "yes"
        elif proposed:
            for i in proposed:
                out[i] = "tie"
        else:
            for i in members:
                out[i] = "median"
    return out


# --- comparison values from one source, directions, and the workbook (the entry point: build_workbook) --------------
def same_source_values(tables_out, res_extra):
    """In place, before the derived columns. A result's sources: its table or figure, and those where it is printed
    again (also_printed_in: a repeat kept once). (1) A comparison row whose two results share no source, while a
    result with the same key (evaluation, model, metric, scope, subgroup) exists in the other side's source, uses that
    one, so both values come from one table or figure (e.g. a figure that prints its own baselines). (2) A result of
    the same key left unmatched in a source where the other side's value is also printed gets a row of its own (e.g. a
    baseline printed in two figures, kept once: its pairs with the second figure's values)."""
    rdf, cdf = tables_out.get("results"), tables_out.get("comparisons")
    if rdf is None or cdf is None or "baseline_result_id" not in cdf.columns:
        return
    srcs = {k: {v.get("source")} | {x.strip() for x in str(v.get("also_printed_in") or "").split(";") if x.strip()}
            for k, v in res_extra.items()}
    keycols = [c for c in ("evaluation_id", "model_id", "metric_id", "scope", "subgroup") if c in rdf.columns]
    rows = rdf.to_dict("records")
    by_id = {r["result_id"]: r for r in rows}
    key = lambda r: tuple(str(r.get(c)) for c in keycols)   # noqa: E731
    by_key = {}
    for r in rows:
        by_key.setdefault(key(r), []).append(r)
    main_src = lambda i: (res_extra.get(i) or {}).get("source")   # noqa: E731
    recs = cdf.to_dict("records")
    for row in recs:
        b, c_ = by_id.get(row.get("baseline_result_id")), by_id.get(row.get("comparison_result_id"))
        if not b or not c_ or srcs.get(b["result_id"], set()) & srcs.get(c_["result_id"], set()):
            continue
        for side, mine, other in (("baseline", b, c_), ("comparison", c_, b)):
            alt = [r for r in by_key.get(key(mine), [])
                   if r["result_id"] != mine["result_id"] and main_src(r["result_id"]) in srcs.get(other["result_id"], set())]
            if len(alt) == 1:
                row[f"{side}_result_id"] = alt[0]["result_id"]
                # the result now used is no longer unmatched; the one it replaces is
                if "unmatched_results" in row and row.get("unmatched_results"):
                    items = [x.strip() for x in str(row["unmatched_results"]).split(";") if x.strip()]
                    items = [mine["result_id"] if x == alt[0]["result_id"] else x for x in items]
                    row["unmatched_results"] = "; ".join(dict.fromkeys(items))
                if f"{side}_value" in row:
                    row[f"{side}_value"] = alt[0].get("value")
                if f"{side}_value_scale" in row:
                    row[f"{side}_value_scale"] = alt[0].get("value_scale")
                break
    added = []
    n_of = {}
    for row in recs:
        base_id = str(row["comparison_id"]).rsplit(".", 1)[0]
        n_of[base_id] = max(n_of.get(base_id, 0), int(str(row["comparison_id"]).rsplit(".", 1)[1])
                            if "." in str(row["comparison_id"]) and str(row["comparison_id"]).rsplit(".", 1)[1].isdigit() else 0)
    for row in recs:
        b, c_ = by_id.get(row.get("baseline_result_id")), by_id.get(row.get("comparison_result_id"))
        if not b or not c_ or not row.get("unmatched_results"):
            continue
        used = {b["result_id"], c_["result_id"]}
        for u in [x.strip() for x in str(row["unmatched_results"]).split(";") if x.strip()]:
            ru = by_id.get(u)
            if not ru or u in used:
                continue
            for side, mine, other in (("comparison", c_, b), ("baseline", b, c_)):
                # u is another value of this side (same key, another source) where the other side is printed too
                if key(ru) == key(mine) and main_src(u) != main_src(mine["result_id"]) and \
                        main_src(u) in srcs.get(other["result_id"], set()):
                    new = dict(row)
                    base_id = str(row["comparison_id"]).rsplit(".", 1)[0]
                    n_of[base_id] = n_of.get(base_id, 0) + 1
                    new["comparison_id"] = f"{base_id}.{n_of[base_id]}"
                    new[f"{side}_result_id"] = u
                    if f"{side}_value" in new:
                        new[f"{side}_value"] = ru.get("value")
                    if f"{side}_value_scale" in new:
                        new[f"{side}_value_scale"] = ru.get("value_scale")
                    new["unmatched_results"] = "; ".join(x for x in str(row["unmatched_results"]).split("; ") if x.strip() and x.strip() != u)
                    added.append(new)
                    used.add(u)
                    row["unmatched_results"] = "; ".join(x.strip() for x in str(row["unmatched_results"]).split(";")
                                                         if x.strip() and x.strip() != u)
                    break
    tables_out["comparisons"] = pd.DataFrame(recs + added, columns=cdf.columns)


def fill_direction(tables_out):
    """In place, after the derived columns: the pipeline knows the direction of the coded metrics only; for a metric
    coded "other", the extraction's direction field gives higher_is_better on its results, and the better / worse of
    its comparisons (e.g. a false negative rate or an AST discrepancy rate: lower is better)."""
    met, res, cmp_ = tables_out.get("metrics"), tables_out.get("results"), tables_out.get("comparisons")
    if met is None or "direction" not in met.columns:
        return
    hib = {"higher_is_better": "yes", "lower_is_better": "no"}
    by_id = {r["metric_id"]: hib.get(str(r.get("direction") or "").strip(), "") for r in met.to_dict("records")}
    if res is not None and {"higher_is_better", "metric_id"} <= set(res.columns):
        empty = res["higher_is_better"].fillna("").astype(str).str.strip() == ""
        res.loc[empty, "higher_is_better"] = res.loc[empty, "metric_id"].map(by_id).fillna("")
    if cmp_ is not None and {"performance_change", "metric_id"} <= set(cmp_.columns):
        for i, row in cmp_.iterrows():
            h = by_id.get(row.get("metric_id"), "")
            pc = row.get("performance_change")
            if h and (pc is None or str(pc).strip() in ("", "nan")):
                cmp_.at[i, "performance_change"] = performance_change(row.get("change"), h)


def build_workbook(spec):
    """The final workbook from the decided records. spec: {"fields_path", "out_xlsx", "out_dir", "tables": {table:
    [row, ...]}, "extra": {table: {record id: {col: v}}}, "study_extra": {paper: {col: v}}, "about": [lines]}.
    Writes out_xlsx and out_dir/extraction_<table>.csv; returns {table: number of rows}."""
    fields = load_fields(spec["fields_path"])
    nr = _x()["not_reported_value"]
    tables_out = {}
    for t in fields["tables"]:
        rows = spec["tables"].get(t["name"], [])
        if t["kind"] == "single":
            cols = ["paper_id", "file_name"] + [f["name"] for f in t["fields"]]
        else:
            cols = [f"{_singular(t['name'])}_id", "paper_id"] + [f["name"] for f in t["fields"]]
            for row in rows:   # a field whose "applies when" condition does not hold does not apply: empty
                present = {k: ("" if _empty(v, nr) else v) for k, v in row.items()}
                for f in t["fields"]:
                    if f["applies_when"] and not condition_holds(f["applies_when"], present, t["fields"]):
                        row[f["name"]] = ""
        tables_out[t["name"]] = pd.DataFrame(rows, columns=cols)
    _derive_study(tables_out, fields, nr)
    _join_references(tables_out, fields)
    expanded = _expand_comparisons(tables_out, fields, nr)
    same_source_values(tables_out, spec.get("extra", {}).get("results", {}))
    _add_derived(tables_out, fields, nr, expanded)
    fill_direction(tables_out)
    # the screening stage's columns of the study table (stage 3 flags: not part of the extraction), at its end
    study_name = next(t["name"] for t in fields["tables"] if t["kind"] == "single")
    sdf = tables_out[study_name]
    sx = spec.get("study_extra") or {}
    more = sorted({c for v in sx.values() for c in v} - set(STUDY_EXTRA_COLUMNS))
    for col in list(STUDY_EXTRA_COLUMNS) + more:
        sdf[col] = [sx.get(p, {}).get(col, "") for p in sdf["paper_id"]]
    # the new columns, at the end of their table (by record id; an expanded comparison row by its comparison's id)
    for name, extra in (spec.get("extra") or {}).items():
        df = tables_out.get(name)
        if df is None or not extra:
            continue
        id_col = f"{_singular(name)}_id"
        cols = sorted({c for v in extra.values() for c in v})
        base = df[id_col].astype(str).map(lambda x: re.match(r"(.+?-[A-Z]\d+)", x).group(1) if re.match(r"(.+?-[A-Z]\d+)", x) else x)
        for col in cols:
            df[col] = [extra.get(b, {}).get(col, "") for b in base]
    labels = {t["name"]: t["label"] for t in fields["tables"]}
    about = final_about_lines(fields, nr, False) + _derived_notes(fields) + [""] + spec.get("about", [])
    out = Path(spec["out_xlsx"])
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_workbook(out, [(labels[n], df) for n, df in tables_out.items()], "\n".join(about))
    for n, df in tables_out.items():
        df.to_csv(Path(spec["out_dir"]) / f"extraction_{n}.csv", index=False, encoding="utf-8-sig")
    return {n: len(df) for n, df in tables_out.items()}
