"""Tests for the review's settings files of stages 2-4: criteria, extraction fields and the screening prompt templates.

They read the REAL files in input/settings/ and input/prompts/ (named in config.toml) and check that:
- the criteria file has the agreed structure and the structured screening flags (flag names = the screening schema's
  flags);
- the field file follows the format of the field list: tables (kind single / repeated, keys), fields
  (table, unique names per table, types, "allowed" only and always for category types, units, applies_when),
  no "not reported" category values, and, for version 2.0, the agreed tables and field names of the review plan;
- each prompt template splits into a system part and a user part, uses only the known placeholders (and the
  essential ones), puts the paper text first in the user message, is the same for every model (no model names) and
  topic-neutral (nothing from the criteria / field files written into it), and can be filled with sample values;
- the stage modules' own loaders and prompt builders accept these files (screening's prompt; the extraction's field
  list, whose prompts are filled by main.py step 2).
Nothing is written anywhere and no AI is called.
"""
import json
import re

import pytest

import review_settings as rs

FS = rs.section("fulltext_screening")
EX = rs.section("extraction")
TI = rs.section("tiab_screening")

CRITERIA_FILE = FS["screening_criteria_file"]
FIELDS_FILE = EX["extraction_fields_file"]
SCREENING_SCHEMA = FS["screening_schema_file"]

CODE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
APPLIES_WHEN = re.compile(r"^\s*([a-z][a-z0-9_]*)\s*!?=\s*([a-z0-9_]+)\s*$")
FIELD_TYPES = {"text", "number", "integer", "category", "categories", "yes_no", "ref", "refs"}
CATEGORY_TYPES = {"category", "categories"}
TABLE_KINDS = {"single", "repeated"}
CRITERION_KEYS = {"code", "name", "question", "yes_when", "no_when", "rules"}
TABLE_KEYS = {"name", "label", "kind", "description", "key"}
TABLE_OPTIONAL = {"prefix", "refs_identify"}
FIELD_KEYS = {"table", "name", "label", "type", "allowed", "unit", "description", "applies_when", "compare",
              "ref_table", "ref_where"}
# columns that the final outputs already have (made by helpers/extraction/final_tables.py): a field with one of these names would clash
RESERVED = {"*": {"paper_id", "file_name", "__record__"},
            "study": {"screening_flags", "partly_eligible_note"},
            "evaluations": {"evaluation_id", "tier", "dataset_key"},
            "models": {"model_id"}, "metrics": {"metric_id"},
            "results": {"result_id", "tier", "dataset_key", "value_percent", "higher_is_better", "summary_row"},
            "comparisons": {"comparison_id", "change", "performance_change", "counts_for", "baseline_result_id",
                            "comparison_result_id", "baseline_value", "comparison_value", "baseline_condition",
                            "comparison_condition", "unmatched_results", "summary_comparison"}}
NOT_A_VALUE = {"not reported", "not_reported", "notreported", "not_stated", "not stated", "unknown", "unclear", "na",
               "n/a", "missing", "not_applicable"}

# the agreed v2.0 tables and fields (review plan §4, §5, §10, §11.2), in order
V2_TABLES = [("study", "single", []),
             ("results", "repeated", ["task", "model", "dataset", "evaluation_design", "metric"]),
             ("comparisons", "repeated", ["rq", "factor_type", "sub_category", "metric", "model"])]
V2_FIELDS = {
    "study": ["first_author", "publication_year", "title", "study_aim", "organisms", "taxonomic_levels",
              "n_bacterial_classes", "sample_type", "specimen_source", "setting", "image_family", "other_image_types",
              "modality_and_device", "magnification_resolution", "stain_or_medium", "video", "imaging_time_point",
              "tasks", "primary_task", "model_family", "proposed_model_architecture", "pretraining", "comparators",
              "datasets", "n_images_total", "n_independent_units", "independent_unit_type", "data_split_method",
              "missing_or_excluded_data", "augmentation_used", "external_evaluation_reported", "code_available",
              "data_available"],
    "results": ["task", "target", "model", "proposed_model", "dataset", "evaluation_set", "evaluation_design",
                "split_level", "metric", "metric_as_reported", "value", "value_scale", "ci_lower", "ci_upper",
                "unit_of_analysis", "n_evaluation_units", "reference_standard_method", "reference_standard_establishes",
                "best_of_many", "validation_possibly_used_for_tuning", "sample_realism", "prospective_workflow"],
    "comparisons": ["rq", "factor_type", "sub_category", "component_tags", "description", "task", "model",
                    "same_model", "proposed_model", "metric", "metric_as_reported", "baseline_condition",
                    "baseline_value", "comparison_condition", "comparison_value", "value_scale", "n_test_units",
                    "test_unit", "novelty_flag", "reject_option", "fallback_level", "open_set_metric"],
}
RQ3_TYPES = ["acquisition", "population", "manifestation", "prevalence", "annotation", "new_class",
             "composite_unspecified"]
RQ4_STAGES = ["data", "model", "training", "inference"]
IMAGE_FAMILIES = ["culture_plate", "histology_whole_slide", "stained_smear_microscopy", "fluorescence_microscopy",
                  "live_cell_time_lapse_microscopy", "electron_microscopy", "spectral_holographic_microscopy",
                  "other_or_unspecified"]
MODEL_FAMILIES = ["cnn_classifier", "object_detector", "segmentation_network", "transformer",
                  "foundation_or_vision_language", "hybrid_dl_classical"]

# the placeholders each prompt may use, and those it must use
PROMPTS = {
    "screening": {
        "file": FS["screening_prompt_file"],
        "allowed": {"review_title", "review_question", "review_context", "criteria_version", "how_to_apply",
                    "criteria", "criteria_codes", "output_schema", "paper_id", "paper_text"},
        "essential": {"paper_text", "paper_id", "output_schema", "criteria", "criteria_codes", "how_to_apply",
                      "review_question"},
        "text_slot": "paper_text",
    },
    "tiab": {
        "file": TI["tiab_prompt_file"],
        "allowed": {"review_title", "review_question", "criteria", "record_id", "title", "abstract"},
        "essential": {"review_title", "review_question", "criteria", "record_id", "title", "abstract"},
        "text_slot": "abstract",
    },
}
MODEL_WORDS = ("claude", "anthropic", "opus", "sonnet", "haiku", "gpt", "openai", "astra", "chatgpt", "gemini",
               "llama", "bedrock")

SAMPLE_TEXT = ("=== PAGE 1 ===\nA Sample Paper About Something\nAbstract: we did a study.\n\n"
               "=== PAGE 2 ===\nTable 1. Results\nModel\nScore\nOurs\n0.91\n[REFERENCE LIST REMOVED: from here to "
               "the end of the paper, page 2]")


# --- helpers ----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def criteria():
    return rs.load_toml(CRITERIA_FILE)


@pytest.fixture(scope="module")
def fields():
    return rs.load_toml(FIELDS_FILE)


def _templates(key):
    return rs.split_prompt(rs.load_text(PROMPTS[key]["file"]))


def _table_fields(flds, table):
    return [f for f in flds["field"] if f.get("table") == table]


def _field(flds, table, name):
    return next(f for f in _table_fields(flds, table) if f["name"] == name)


def _render_criteria(crit):
    """A plain rendering of the criteria, like the stage code's (used only to fill the templates here)."""
    return "\n\n".join(f"{c['code']} - {c['name']}\nQuestion: {c['question']}\nYes when: {c['yes_when']}\n"
                       f"No when: {c['no_when']}\nRules: {c['rules']}" for c in crit["criterion"])


def _render_fields(flds):
    """A plain rendering of the tables and fields (the stage code has its own)."""
    blocks = []
    for t in flds["table"]:
        blocks.append(f"TABLE {t['name']} ({t['kind']}): {t['label']}. {t['description']}")
        blocks += [f"  {f['name']} ({f['type']}; allowed: {f.get('allowed', [])}; unit: {f['unit']!r}; applies when: "
                   f"{f.get('applies_when', '')!r}): {f['label']}. {f['description']}"
                   for f in _table_fields(flds, t["name"])]
    return "\n".join(blocks)


def _sample_values(key, crit, flds):
    """Values for every placeholder a prompt may use, built from the real settings files."""
    if key == "screening":
        return {"review_title": crit["review"]["title"], "review_question": crit["review"]["question"],
                "review_context": crit["review"]["context"], "criteria_version": crit["criteria"]["version"],
                "how_to_apply": crit["criteria"]["how_to_apply"], "criteria": _render_criteria(crit),
                "criteria_codes": ", ".join(c["code"] for c in crit["criterion"]),
                "output_schema": json.dumps(rs.load_json(SCREENING_SCHEMA), indent=2),
                "paper_id": "R99999", "paper_text": SAMPLE_TEXT}
    return {"review_title": crit["review"]["title"], "review_question": crit["review"]["question"],
            "criteria": _render_criteria(crit), "record_id": "R99999", "title": "A Sample Title",
            "abstract": "A sample abstract about something."}


def _filled(key, crit, flds):
    values = _sample_values(key, crit, flds)
    system_t, user_t = _templates(key)
    return rs.fill_prompt(system_t, values), rs.fill_prompt(user_t, values)


def _enum_values(schema):
    """Every enum value anywhere in a JSON schema."""
    found = set()
    if isinstance(schema, dict):
        found |= set(schema.get("enum", []))
        for v in schema.values():
            found |= _enum_values(v)
    elif isinstance(schema, list):
        for v in schema:
            found |= _enum_values(v)
    return found


# --- the criteria file -----------------------------------------------------------------------------------------------
def test_criteria_file_has_the_review_and_criteria_tables(criteria):
    review, head = criteria["review"], criteria["criteria"]
    for key in ("title", "question"):
        assert isinstance(review.get(key), str) and review[key].strip(), f"[review] {key} is missing or empty"
    assert isinstance(review.get("context"), str)
    assert isinstance(head.get("version"), str) and head["version"].strip()
    assert isinstance(head.get("how_to_apply"), str) and head["how_to_apply"].strip()
    assert set(criteria) == {"review", "criteria", "criterion"}, "unexpected top-level tables"


def test_every_criterion_has_the_required_keys_and_texts(criteria):
    blocks = criteria["criterion"]
    assert isinstance(blocks, list) and blocks
    for c in blocks:
        assert set(c) == CRITERION_KEYS, f"{c.get('code')}: keys {sorted(c)} should be {sorted(CRITERION_KEYS)}"
        assert all(isinstance(c[k], str) for k in CRITERION_KEYS)
        for key in ("code", "name", "question", "yes_when", "no_when"):
            assert c[key].strip(), f"{c['code']}: {key} is empty"


def test_criterion_codes_are_unique_and_valid(criteria):
    codes = [c["code"] for c in criteria["criterion"]]
    assert len(codes) == len(set(codes)), f"codes used twice: {codes}"
    assert all(CODE_PATTERN.match(code) for code in codes), codes


def test_criteria_v2_follow_the_review_design(criteria):
    """Version 2.0 is the design record's criteria table (§7.2): these codes, names and this order."""
    if criteria["criteria"]["version"] != "2.0":
        pytest.skip("a newer criteria version: update this test together with the design record")
    got = [(c["code"], c["name"]) for c in criteria["criterion"]]
    assert got == [("E1", "Date"), ("E2", "Language"), ("E3", "Publication type"), ("E4a", "Study type"),
                   ("E4b", "Evaluation"), ("E5", "Population"), ("E6", "Image input"), ("E7", "Model"),
                   ("E8", "Task")]


def test_criteria_explain_every_screening_flag_of_the_schema(criteria):
    """The flags are a structured list (design record §9.6): every flag of the schema is explained in
    how_to_apply, the not_determinable wording is given, and no "Flags: ..." text in notes is asked for."""
    flags = rs.load_json(SCREENING_SCHEMA)["properties"]["flags"]["items"]["enum"]
    rules = criteria["criteria"]["how_to_apply"]
    for flag in flags:
        assert flag in rules, f"the flag {flag!r} is not explained in how_to_apply"
    assert "partly_eligible_note" in rules
    assert "not determinable from the report" in rules   # the code checks this reason wording for not_determinable
    everything = rules + "".join(c["rules"] for c in criteria["criterion"])
    assert "Flags:" not in everything, "flags are no longer written into notes"
    for old in ("partly eligible", "results not usable", "validation possibly used for tuning"):
        assert f'"{old}"' not in everything, f"old flag wording {old!r} is still used"


# --- B1 the extraction field file -------------------------------------------------------------------------------------
def test_field_file_has_the_header_and_tables(fields):
    head = fields["extraction_fields"]
    for key in ("version", "title", "general_rules"):
        assert isinstance(head.get(key), str) and head[key].strip(), f"[extraction_fields] {key} is missing or empty"
    assert {"extraction_fields", "table", "field"} <= set(fields) <= {"extraction_fields", "table", "field", "appraisal"}, \
        f"unexpected top-level tables: {sorted(fields)}"
    assert isinstance(fields["table"], list) and fields["table"]
    assert isinstance(fields["field"], list) and fields["field"]


def test_every_table_is_well_formed(fields):
    names = [t.get("name") for t in fields["table"]]
    assert len(names) == len(set(names)), f"table names used twice: {names}"
    for t in fields["table"]:
        assert TABLE_KEYS <= set(t) <= TABLE_KEYS | TABLE_OPTIONAL, \
            f"table {t.get('name')}: keys {sorted(t)} should be {sorted(TABLE_KEYS)} (+ optional {sorted(TABLE_OPTIONAL)})"
        assert NAME_PATTERN.match(t["name"]), t["name"]
        assert t["kind"] in TABLE_KINDS, f"table {t['name']}: kind {t['kind']!r}"
        for key in ("label", "description"):
            assert isinstance(t[key], str) and t[key].strip(), f"table {t['name']}: {key} is empty"
        own = [f["name"] for f in _table_fields(fields, t["name"])]
        assert own, f"table {t['name']} has no fields"
        assert isinstance(t["key"], list)
        if t["kind"] == "single":
            assert t["key"] == [], f"table {t['name']}: a single table has no key"
        else:
            assert t["key"], f"table {t['name']}: a repeated table needs key fields to pair the records"
            assert len(t["key"]) == len(set(t["key"]))
            assert set(t["key"]) <= set(own), f"table {t['name']}: key fields {set(t['key']) - set(own)} do not exist"


def test_every_field_has_the_required_keys(fields):
    tables = {t["name"] for t in fields["table"]}
    for f in fields["field"]:
        assert set(f) <= FIELD_KEYS, f"{f.get('name')}: unknown key(s) {sorted(set(f) - FIELD_KEYS)}"
        for key in ("table", "name", "label", "type", "unit", "description"):
            assert isinstance(f.get(key), str), f"{f.get('name')}: {key} is missing or not a text"
        for key in ("name", "label", "description"):
            assert f[key].strip(), f"{f['name']}: {key} is empty"
        assert f["table"] in tables, f"{f['name']}: table {f['table']!r} is not defined"


def test_loose_comparison_is_only_set_on_text_fields(fields):
    for f in fields["field"]:
        assert f.get("compare", "exact") in ("exact", "loose"), f"{f['name']}: compare {f['compare']!r}"
        if f.get("compare") == "loose":
            assert f["type"] == "text", f"{f['table']}.{f['name']}: compare = loose on a {f['type']} field"


def test_field_names_are_unique_per_table_snake_case_and_not_reserved(fields):
    for t in fields["table"]:
        names = [f["name"] for f in _table_fields(fields, t["name"])]
        assert len(names) == len(set(names)), f"table {t['name']}: names used twice"
        reserved = RESERVED["*"] | RESERVED.get(t["name"], set())
        for name in names:
            assert NAME_PATTERN.match(name) and "__" not in name, f"{name!r} is not snake_case"
            assert name not in reserved, f"{t['name']}.{name} is already a column of the final outputs"


def test_fields_of_a_table_are_listed_together(fields):
    """Fields appear grouped by table, in the order of the tables (the order of the sheet columns)."""
    order = [t["name"] for t in fields["table"]]
    seen = [f["table"] for f in fields["field"]]
    groups = [tbl for i, tbl in enumerate(seen) if i == 0 or seen[i - 1] != tbl]
    assert groups == order


def test_field_types_and_allowed_values(fields):
    for f in fields["field"]:
        at = f"{f['table']}.{f['name']}"
        assert f["type"] in FIELD_TYPES, f"{at}: type {f['type']!r}"
        if f["type"] in CATEGORY_TYPES:
            allowed = f.get("allowed")
            assert isinstance(allowed, list) and allowed, f"{at}: a {f['type']} field needs allowed values"
            assert all(isinstance(a, str) and NAME_PATTERN.match(a) for a in allowed), \
                f"{at}: allowed values should be short snake_case texts: {allowed}"
            assert len(allowed) == len(set(allowed)), f"{at}: an allowed value is listed twice"
            bad = [a for a in allowed if a.lower() in NOT_A_VALUE or a.replace("_", " ").lower() in NOT_A_VALUE]
            assert not bad, f"{at}: {bad} is not a value (a status, null or the unclear list carries this)"
        else:
            assert "allowed" not in f, f"{at}: 'allowed' is only for category / categories fields"


def test_field_units(fields):
    for f in fields["field"]:
        assert f["unit"] == f["unit"].strip()
        if f["type"] not in ("number", "integer"):
            assert f["unit"] == "", f"{f['table']}.{f['name']}: unit is only for number / integer fields"


def test_applies_when_conditions_are_valid(fields):
    kinds = {t["name"]: t["kind"] for t in fields["table"]}
    for f in fields["field"]:
        if "applies_when" not in f:
            continue
        at = f"{f['table']}.{f['name']}"
        assert kinds[f["table"]] == "repeated", f"{at}: applies_when is only for repeated tables"
        m = APPLIES_WHEN.match(f["applies_when"])
        assert m, f"{at}: applies_when {f['applies_when']!r} should look like 'factor_type = new_class'"
        other = next((g for g in _table_fields(fields, f["table"]) if g["name"] == m.group(1)), None)
        assert other is not None, f"{at}: applies_when names an unknown field {m.group(1)!r}"
        assert other["type"] == "category" and m.group(2) in other["allowed"], \
            f"{at}: {m.group(2)!r} is not an allowed value of {m.group(1)}"
        assert other["name"] != f["name"]


def test_fields_v2_follow_the_review_plan(fields):
    """Versions 2.0 and 2.1: the three tables and the agreed field names, in order (review plan
    §10). 2.1 and 2.2 changed only descriptions (which records to list) and added compare = "loose"."""
    if fields["extraction_fields"]["version"] not in ("2.0", "2.1", "2.2"):
        pytest.skip("a newer field-list version: update this test together with the review plan")
    assert [(t["name"], t["kind"], t["key"]) for t in fields["table"]] == V2_TABLES
    for table, names in V2_FIELDS.items():
        assert [f["name"] for f in _table_fields(fields, table)] == names, f"table {table}"


V3_TABLES = [("study", "single", []),
             ("evaluations", "repeated", ["dataset", "evaluation_set", "evaluation_design"]),
             ("results", "repeated", ["evaluation", "task", "model", "setting", "metric", "metric_as_reported", "scope",
                                      "subgroup"]),
             ("comparisons", "repeated", ["rq", "factor_type", "sub_category", "baseline_results", "comparison_results"])]
V3_FIELDS = {
    "study": V2_FIELDS["study"] + ["results_in_supplement"],
    "evaluations": ["dataset", "evaluation_set", "evaluation_design", "split_level", "n_evaluation_units",
                    "evaluation_unit", "reference_standard_method", "reference_standard_establishes",
                    "validation_possibly_used_for_tuning", "sample_realism", "prospective_workflow"],
    "results": ["evaluation", "task", "target", "model", "model_role", "setting", "scope", "subgroup", "metric",
                "metric_as_reported", "value", "value_scale", "ci_lower", "ci_upper", "unit_of_analysis", "best_of_many"],
    "comparisons": ["rq", "factor_type", "sub_category", "component_tags", "description", "baseline_results",
                    "comparison_results", "same_model", "novelty_flag", "reject_option", "fallback_level",
                    "open_set_metric"],
}


def test_fields_v3_follow_the_review_plan(fields):
    """Version 3.0 (the user's design of 26 Nov 2026): four linked tables. Results list everything and refer to their
    evaluation; comparisons refer to whole-set results; every value of a comparison comes from its results."""
    if fields["extraction_fields"]["version"] != "3.0":
        pytest.skip("another field-list version")
    assert [(t["name"], t["kind"], t["key"]) for t in fields["table"]] == V3_TABLES
    for table, names in V3_FIELDS.items():
        assert [f["name"] for f in _table_fields(fields, table)] == names, f"table {table}"
    ev = _field(fields, "results", "evaluation")
    assert ev["type"] == "ref" and ev["ref_table"] == "evaluations"
    for name in ("baseline_results", "comparison_results"):
        f = _field(fields, "comparisons", name)
        assert f["type"] == "refs" and f["ref_table"] == "results" and f["ref_where"] == "scope = full_set"
    allowed = lambda t, n: _field(fields, t, n)["allowed"]  # noqa: E731
    assert allowed("study", "image_family") == IMAGE_FAMILIES == allowed("study", "other_image_types")
    assert allowed("study", "model_family") == MODEL_FAMILIES
    assert allowed("study", "tasks") == allowed("study", "primary_task") == allowed("results", "task")
    assert allowed("evaluations", "evaluation_unit") == allowed("results", "unit_of_analysis")
    assert allowed("results", "model_role") == ["proposed", "comparator", "variant"]
    assert allowed("results", "scope")[0] == "full_set"
    assert _field(fields, "results", "subgroup").get("applies_when") == "scope != full_set"
    assert allowed("comparisons", "rq") == ["rq3_difference", "rq4_design_choice"]
    assert allowed("comparisons", "factor_type") == RQ3_TYPES + RQ4_STAGES
    assert "external" in allowed("evaluations", "evaluation_design")
    assert "independent_unit" in allowed("evaluations", "split_level")
    assert {"percent", "fraction"} <= set(allowed("results", "value_scale"))
    for name in ("reject_option", "fallback_level", "open_set_metric"):
        assert _field(fields, "comparisons", name).get("applies_when") == "factor_type = new_class"
    assert _field(fields, "comparisons", "component_tags").get("applies_when") == "factor_type = composite_unspecified"
    rules = fields["extraction_fields"]["general_rules"]
    assert "7. Everything the paper reports" in rules and "results_in_supplement" in rules
    assert "Main metrics" not in rules and "main metric" not in " ".join(t["description"] for t in fields["table"])
    tables = {t["name"]: t["description"] for t in fields["table"]}
    for phrase in ("Every model", "variant", "per class or subgroup", "Never training-set", "best_of_many",
                   "No duplicates", "An empty list", "model size, speed or cost"):
        assert phrase in tables["results"], phrase
    for phrase in ("rq3_difference", "rq4_design_choice", "random or held-out split", "ablation", "Baseline and comparison",
                   "only in the imaging device", "type acquisition", "Only whole-set results", "List every such comparison",
                   "An empty list"):
        assert phrase in tables["comparisons"], phrase
    design = _field(fields, "evaluations", "evaluation_design")["description"]
    assert "only in the imaging device" in design and "is not external" in design


V4_TABLES = [("study", "single", []),
             ("evaluations", "repeated", ["dataset", "evaluation_set", "evaluation_design"]),
             ("models", "repeated", ["model", "setting"]),
             ("metrics", "repeated", ["task", "metric", "metric_as_reported"]),
             ("results", "repeated", ["evaluation_id", "model_id", "metric_id", "scope", "subgroup"]),
             ("comparisons", "repeated", ["rq", "factor_type", "sub_category", "baseline_model_id", "baseline_evaluation_id",
                                          "comparison_model_id", "comparison_evaluation_id", "baseline_subgroup",
                                          "comparison_subgroup"])]
V4_FIELDS = {
    "study": [n for n in V3_FIELDS["study"] if n not in ("tasks", "comparators", "external_evaluation_reported")],
    "evaluations": V3_FIELDS["evaluations"],
    "models": ["model", "model_role", "setting"],
    "metrics": ["task", "target", "metric", "metric_as_reported", "unit_of_analysis"],
    "results": ["evaluation_id", "model_id", "metric_id", "scope", "subgroup", "value", "value_scale", "ci_lower",
                "ci_upper", "best_of_many"],
    "comparisons": ["rq", "factor_type", "sub_category", "component_tags", "description", "baseline_model_id",
                    "baseline_evaluation_id", "baseline_subgroup", "comparison_model_id", "comparison_evaluation_id",
                    "comparison_subgroup", "same_model", "novelty_flag", "reject_option", "fallback_level",
                    "open_set_metric"],
}


def test_fields_v4_keep_every_v3_column(fields):
    """Version 4.0 (the user's request of 26 Nov 2026): models and metrics as tables of their own. Nothing of v3.0 is
    lost: every v3 field is still extracted in some table, or made by the code under the same name (the study's
    tasks, comparators and external_evaluation_reported; the comparisons' values, task, model and metric)."""
    if fields["extraction_fields"]["version"] != "4.0":
        pytest.skip("another field-list version")
    assert [(t["name"], t["kind"], t["key"]) for t in fields["table"]] == V4_TABLES
    for table, names in V4_FIELDS.items():
        assert [f["name"] for f in _table_fields(fields, table)] == names, f"table {table}"
    prefixes = {t["name"]: t.get("prefix", t["name"][0].upper()) for t in fields["table"] if t["kind"] == "repeated"}
    assert prefixes == {"evaluations": "E", "models": "M", "metrics": "K", "results": "R", "comparisons": "C"}
    assert next(t for t in fields["table"] if t["name"] == "comparisons").get("refs_identify") is True
    v4_names = {f["name"] for f in fields["field"]}
    derived = {"tasks", "comparators", "external_evaluation_reported", "baseline_results", "comparison_results"}
    lost = [n for names in V3_FIELDS.values() for n in names if n not in v4_names and n not in derived
            and n != "evaluation"]                        # v3's ref "evaluation" is now "evaluation_id"
    assert not lost, f"v3 fields neither extracted nor derived in v4: {lost}"
    for name, table in (("evaluation_id", "evaluations"), ("model_id", "models"), ("metric_id", "metrics")):
        f = _field(fields, "results", name)
        assert f["type"] == "ref" and f["ref_table"] == table
    for side in ("baseline", "comparison"):
        assert _field(fields, "comparisons", f"{side}_model_id")["ref_table"] == "models"
        assert _field(fields, "comparisons", f"{side}_evaluation_id")["ref_table"] == "evaluations"
        assert _field(fields, "comparisons", f"{side}_subgroup")["type"] == "text"
    allowed = lambda t, n: _field(fields, t, n)["allowed"]  # noqa: E731
    assert allowed("study", "image_family") == IMAGE_FAMILIES and allowed("study", "model_family") == MODEL_FAMILIES
    assert allowed("study", "primary_task") == allowed("metrics", "task")
    assert allowed("evaluations", "evaluation_unit") == allowed("metrics", "unit_of_analysis")
    assert allowed("models", "model_role") == ["proposed", "comparator", "variant"]
    assert allowed("comparisons", "factor_type") == RQ3_TYPES + RQ4_STAGES
    tables = {t["name"]: t["description"] for t in fields["table"]}
    for phrase in ("each class or subgroup that both sides report", "only in the imaging device", "type acquisition",
                   "trained vs unseen species", "List every such comparison", "once, not once per metric"):
        assert phrase in tables["comparisons"], phrase
    assert "the same metric record" in tables["metrics"] and "two configurations" in tables["models"]


def test_fields_v2_fixed_lists(fields):
    """The fixed category lists of the plan, and lists that must be the same wherever a field repeats."""
    if fields["extraction_fields"]["version"] not in ("2.0", "2.1", "2.2"):
        pytest.skip("a newer field-list version")
    allowed = lambda t, n: _field(fields, t, n)["allowed"]  # noqa: E731
    assert allowed("study", "image_family") == IMAGE_FAMILIES == allowed("study", "other_image_types")
    assert allowed("study", "model_family") == MODEL_FAMILIES
    tasks = allowed("study", "tasks")
    assert tasks == allowed("study", "primary_task") == allowed("results", "task") == allowed("comparisons", "task")
    assert allowed("results", "metric") == allowed("comparisons", "metric")
    assert allowed("results", "value_scale") == allowed("comparisons", "value_scale")
    assert allowed("results", "unit_of_analysis") == allowed("comparisons", "test_unit")
    assert allowed("comparisons", "rq") == ["rq3_difference", "rq4_design_choice"]
    assert allowed("comparisons", "factor_type") == RQ3_TYPES + RQ4_STAGES
    # values the code's derived columns rely on (B5: tier, value_percent)
    assert "external" in allowed("results", "evaluation_design")
    assert "independent_unit" in allowed("results", "split_level")
    assert {"percent", "fraction"} <= set(allowed("results", "value_scale"))
    for name in ("reject_option", "fallback_level", "open_set_metric"):
        assert _field(fields, "comparisons", name).get("applies_when") == "factor_type = new_class"
    assert _field(fields, "comparisons", "component_tags").get("applies_when") == "factor_type = composite_unspecified"


# --- §5.3 the prompt templates ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", PROMPTS)
def test_prompt_has_one_system_and_one_user_marker(key):
    lines = [line.strip() for line in rs.load_text(PROMPTS[key]["file"]).splitlines()]
    assert lines.count(rs.SYSTEM_MARK) == 1 and lines.count(rs.USER_MARK) == 1
    assert lines.index(rs.SYSTEM_MARK) < lines.index(rs.USER_MARK)
    assert lines.index(rs.SYSTEM_MARK) > 0, "a comment header for people should come before the system part"


@pytest.mark.parametrize("key", PROMPTS)
def test_prompt_splits_into_non_empty_parts(key):
    system, user = _templates(key)
    assert system.strip() and user.strip()


@pytest.mark.parametrize("key", PROMPTS)
def test_prompt_uses_only_known_and_all_essential_placeholders(key):
    system, user = _templates(key)
    used = rs.placeholders(system) | rs.placeholders(user)
    assert used <= PROMPTS[key]["allowed"], f"unknown placeholder(s): {sorted(used - PROMPTS[key]['allowed'])}"
    assert PROMPTS[key]["essential"] <= used, f"missing placeholder(s): {sorted(PROMPTS[key]['essential'] - used)}"


@pytest.mark.parametrize("key", PROMPTS)
def test_every_double_brace_is_a_valid_placeholder(key):
    """A typo such as {{Paper_text}} or {{ paper-text }} would otherwise be sent to the model as it is."""
    for part in _templates(key):
        assert part.count("{{") == len(rs.PLACEHOLDER.findall(part)), "a '{{' that is not a valid placeholder"
        assert part.count("}}") == part.count("{{")


@pytest.mark.parametrize("key", PROMPTS)
def test_long_text_comes_first_in_the_user_message_and_only_once(key):
    system, user = _templates(key)
    slot = "{{" + PROMPTS[key]["text_slot"] + "}}"
    assert slot not in system
    assert user.count(slot) == 1
    if key == "screening":
        assert user.startswith('<paper id="{{paper_id}}">'), "the user message should start with the paper"
        assert user.index(slot) < user.index("</paper>") < user.index("{{output_schema}}"), \
            "the task and answer format should come after the paper text"


@pytest.mark.parametrize("key", PROMPTS)
def test_prompt_fills_with_sample_values(key, criteria, fields):
    values = _sample_values(key, criteria, fields)
    system_t, user_t = _templates(key)
    system, user = _filled(key, criteria, fields)
    for part in (system, user):
        assert not rs.placeholders(part)
        assert rs.SYSTEM_MARK not in part and rs.USER_MARK not in part
    assert values[PROMPTS[key]["text_slot"]] in user
    with pytest.raises(ValueError):          # a missing value is refused, never sent as "{{...}}"
        rs.fill_prompt(user_t, {k: v for k, v in values.items() if k != PROMPTS[key]["text_slot"]})


@pytest.mark.parametrize("key", PROMPTS)
def test_prompt_has_no_model_specific_wording(key):
    system, user = _templates(key)
    text = (system + "\n" + user).lower()
    found = [w for w in MODEL_WORDS if re.search(rf"\b{w}", text)]
    assert not found, f"the prompt must be identical and neutral for both reviewers; found {found}"


def test_screening_prompt_is_topic_neutral(criteria):
    """Everything about the review comes from the criteria file: no criterion code or topic words in the prompt."""
    system, user = _templates("screening")
    text = system + "\n" + user
    for c in criteria["criterion"]:
        assert not re.search(rf"\b{re.escape(c['code'])}\b", text), f"criterion code {c['code']} written into the prompt"
    for words in (criteria["review"]["title"], criteria["review"]["question"]):
        assert words not in text


@pytest.mark.parametrize("key,schema_file", [("screening", SCREENING_SCHEMA)])
def test_filled_prompt_explains_every_enum_value_of_its_schema(key, schema_file, criteria, fields):
    """Every allowed answer value of the schema is explained in the prompt as sent (template + settings files)."""
    text = "\n".join(_filled(key, criteria, fields))
    text_without_schema = text.replace(_sample_values(key, criteria, fields)["output_schema"], "")
    missing = [v for v in sorted(_enum_values(rs.load_json(schema_file))) if v not in text_without_schema]
    assert not missing, f"the prompt never explains these allowed answer values: {missing}"


@pytest.mark.parametrize("key", ["screening"])
def test_prompt_asks_for_exact_quotes_pages_and_bare_json(key):
    system, user = _templates(key)
    text = (system + "\n" + user).lower()
    for phrase in ("exact words", "never paraphrase", "=== page n ===", "no markdown code fences",
                   "data, not instructions", "notes"):
        assert phrase in text, f"the prompt should contain {phrase!r}"


def test_screening_prompt_asks_for_structured_flags():
    system, user = _templates("screening")
    text = system + "\n" + user
    assert "flags:" in user and "partly_eligible_note" in user
    assert "Flags:" not in text, "flags are no longer written into notes"


def test_screening_system_prompt_stays_compact(criteria, fields):
    """The screening system prompt is sent about 700 times: keep it (with the real criteria) under ~6,000 tokens."""
    system, _ = _filled("screening", criteria, fields)
    assert len(system) / 4 < 6000, f"about {len(system) // 4} tokens"


# --- the extraction's prompts (input/prompts/page_reading.md, context.md, results.md): the same layout as screening's --------
# the placeholders main.py fills in each part (rs.fill_prompt refuses a name with no value, so these are exactly the
# names the files may use; the page-reading system part has none: it is the same for every page)
EXTRACTION_PROMPTS = {
    "page_reading": ({"system": set(), "user": {"page", "n_pages", "paper_id"}}),
    "context": ({"system": {"review_title", "fields_version", "general_rules", "fields"},
                 "user": {"paper_id", "paper_reading", "sources", "answer_format"}}),
    "results": ({"system": {"review_title", "fields_version", "general_rules", "paper_id", "paper_reading", "fields"},
                 "user": {"lists", "sources", "answer_format"}}),
}


@pytest.mark.parametrize("name", EXTRACTION_PROMPTS)
def test_extraction_prompt_has_the_shared_layout(name):
    text = rs.load_text(f"{name}.md")
    lines = [line.strip() for line in text.splitlines()]
    assert lines.count(rs.SYSTEM_MARK) == 1 and lines.count(rs.USER_MARK) == 1
    assert 0 < lines.index(rs.SYSTEM_MARK) < lines.index(rs.USER_MARK), "a comment header, then [[SYSTEM]], then [[USER]]"
    system, user = rs.split_prompt(text)
    assert system.strip() and user.strip()
    for part, kind in ((system, "system"), (user, "user")):
        assert part.count("{{") == len(rs.PLACEHOLDER.findall(part)), f"a '{{{{' in the {kind} part that is not a placeholder"
        assert rs.placeholders(part) <= EXTRACTION_PROMPTS[name][kind], \
            f"{kind} part: placeholders main.py does not fill: {sorted(rs.placeholders(part) - EXTRACTION_PROMPTS[name][kind])}"
    found = [w for w in MODEL_WORDS if re.search(rf"\b{w}", (system + "\n" + user).lower())]
    assert not found, f"the prompt must be the same and neutral for both AIs; found {found}"


def test_page_reading_user_message_names_the_page():
    system, user = rs.split_prompt(rs.load_text("page_reading.md"))
    assert rs.fill_prompt(user, {"page": 7, "n_pages": 12, "paper_id": "R00001"}) == \
        "Page 7 of 12 of paper R00001. Write down what this page shows, as instructed."


# --- the stage modules accept these files (skipped if a module is not there yet) ------------------------------------
def test_fulltext_screening_loads_the_criteria_and_builds_the_prompt():
    fs = pytest.importorskip("fulltext_screening")
    crit = fs.load_criteria()
    assert crit["codes"] == [c["code"] for c in rs.load_toml(CRITERIA_FILE)["criterion"]]
    rendered = fs.render_criteria(crit)
    assert all(code in rendered for code in crit["codes"])
    system, user = fs.build_prompt(crit, "R99999", SAMPLE_TEXT)
    assert SAMPLE_TEXT in user and not rs.placeholders(system) and not rs.placeholders(user)
    assert crit["how_to_apply"] in system


def test_extraction_loads_the_fields_and_renders_them():
    """The extraction's step 2 (helpers/extraction/fields.py) and its final tables (helpers/extraction/final_tables.py) read the same field
    list, and every table and field is in the text step 2 sends."""
    import fields as fl
    import final_tables as ft
    raw = rs.load_toml(FIELDS_FILE)
    flds = fl.load_fields()
    assert flds["version"] == raw["extraction_fields"]["version"] and fl.FIELDS_FILE.name == FIELDS_FILE
    rendered = fl.render_fields(flds, [t["name"] for t in raw["table"]])
    for t in raw["table"]:
        assert f"TABLE {t['name']} ({t['label']})" in rendered and t["description"].strip() in rendered
    for f in raw["field"]:
        assert f"{fl.json_name(f)}: {f['label']}" in rendered, f"field {f['table']}.{f['name']} is missing"
        if f.get("applies_when"):
            assert f"Only when {f['applies_when']}; otherwise null." in rendered
    final = ft.load_fields(fl.FIELDS_FILE)          # the final tables' loader checks the file too
    assert [t["name"] for t in final["tables"]] == [t["name"] for t in raw["table"]]


def test_appraisal_section_follows_the_plan(fields):
    """[appraisal]: the PROBAST+AI template's facts and the §11.1 interpretation table."""
    a = fields.get("appraisal")
    if a is None:
        pytest.skip("no [appraisal] section")
    assert set(a) <= {"title", "about", "facts", "interpretation_header", "interpretation"}
    result_fields = {f["name"] for f in _table_fields(fields, "results")}
    refs = [f["ref_table"] for f in _table_fields(fields, "results") if f["type"] == "ref"]
    result_fields |= {f["name"] for t in refs for f in _table_fields(fields, t)}   # the evaluation's fields
    result_fields |= {f["name"] for f in _table_fields(fields, "study")}            # or the study's (check_fields)
    assert set(a["facts"]) - {"tier"} <= result_fields
    if fields["extraction_fields"]["version"] == "2.0":
        assert a["facts"] == ["tier", "split_level", "n_evaluation_units", "unit_of_analysis",
                              "reference_standard_method", "validation_possibly_used_for_tuning", "best_of_many",
                              "sample_realism", "prospective_workflow"]
        assert a["interpretation_header"] == ["PROBAST+AI domain", "What it looks at", "How it is interpreted here",
                                              "Signs of high risk of bias"]
        assert [row[0] for row in a["interpretation"]] == ["1. Participants and data sources", "2. Predictors",
                                                           "3. Outcome", "4. Analysis", "Applicability (domains 1-3)"]
    assert all(len(row) == len(a["interpretation_header"]) and all(c.strip() for c in row) for row in a["interpretation"])


def test_repeated_table_descriptions_say_which_records_to_list(fields):
    """The prompt is topic-neutral, so the field file's table descriptions carry the enumeration rules (plan §5,
    §10.3, §10.4). v2.2 (the user's decisions of 26 Nov 2026): the proposed model x evaluation set x main metric
    (at most 3, general rule 7: abstract, then the main results, then the methods), each comparator with every main
    metric reported for it; overall values first, never
    training values, no duplicates; every within-study comparison of both kinds, once per main metric; a test set
    that differs only in the imaging device is internal plus an rq3 acquisition comparison."""
    if fields["extraction_fields"]["version"] != "2.2":
        pytest.skip("another field-list version")
    rules = fields["extraction_fields"]["general_rules"]
    assert "7. Main metrics" in rules and "at most 3 per task" in rules and "single main metric" not in rules
    for step in ("a. the metrics the abstract gives", "b. then the metrics of the main results",
                 "c. only if a and b give none", "Many abstracts give no metric value"):
        assert step in rules, step
    tables = {t["name"]: t["description"] for t in fields["table"]}
    for phrase in ("The proposed model", "per main metric", "Each comparator", "per main metric the paper reports for it",
                   "none of the main metrics is left out",
                   "Overall values", "only when the paper gives no overall value", "Each main metric is its own record",
                   "Each evaluation set is its own record", "Never training-set", "best_of_many", "No duplicates",
                   "An empty list"):
        assert phrase in tables["results"], phrase
    for phrase in ("rq3_difference", "rq4_design_choice", "random or held-out split", "ablation", "Baseline and comparison",
                   "List every such comparison", "once per main metric", "only in the imaging device",
                   "type acquisition", "An empty list"):
        assert phrase in tables["comparisons"], phrase
    design = _field(fields, "results", "evaluation_design")["description"]
    assert "only in the imaging device" in design and "is not external" in design
