"""The field list of the extraction (input/settings/extraction_fields.toml, named in config.toml [extraction]; v4.4: the
earlier v4.0 with the result rule of 28 Nov 2026): what step 2 extracts, and its text for the prompts.

What step 2 needs of the field list (load_fields, render_fields, value_rule); the final tables read the same file with
their own loader (helpers/extraction/final_tables.py, which also checks it)."""
import hashlib
import json
import tomllib
from pathlib import Path

import review_settings as rs

FIELDS_FILE = rs.settings_path(rs.section("extraction")["extraction_fields_file"])


def load_fields(path=FIELDS_FILE):
    """{"version", "title", "general_rules", "tables": [{name, label, kind, description, key, prefix, fields: [...]}],
    "sha256"}."""
    data = Path(path).read_bytes()
    raw = tomllib.loads(data.decode("utf-8"))
    head = raw["extraction_fields"]
    tables = []
    for t in raw["table"]:
        t = dict(t)
        t["fields"] = [dict(f) for f in raw["field"] if f["table"] == t["name"]]
        tables.append(t)
    prefixes = {t["name"]: t.get("prefix") or t["name"][0].upper() for t in tables if t["kind"] == "repeated"}
    for t in tables:
        for f in t["fields"]:
            if f.get("ref_table"):
                f["ref_prefix"] = prefixes[f["ref_table"]]
    return {"version": head["version"], "title": head["title"], "general_rules": head["general_rules"].strip(),
            "tables": tables, "prefixes": prefixes, "sha256": hashlib.sha256(data).hexdigest()[:16]}


def table(fields, name):
    return next(t for t in fields["tables"] if t["name"] == name)


def json_name(f):
    """A field's name in step 2's answer: a reference to another record is given by that record's name, so
    "evaluation_id" is written "evaluation", "baseline_model_id" "baseline_model"."""
    return f["name"][:-3] if f["type"] in ("ref", "refs") and f["name"].endswith("_id") else f["name"]


def value_rule(f):
    """How a field's value is written in the JSON answer (one line, for the prompt)."""
    allowed = ", ".join(json.dumps(a, ensure_ascii=False) for a in f.get("allowed") or [])
    unit = f" in {f['unit']}" if f.get("unit") else ""
    return {
        "text": "a short text (JSON string)",
        "number": f"a number{unit} (JSON number, e.g. 95.3; no unit, % sign or text in the value)",
        "integer": f"a whole number{unit} (JSON integer, e.g. 12)",
        "category": f"exactly one of these texts, copied exactly: {allowed}",
        "categories": f"a JSON array of one or more of these texts, each at most once, copied exactly: {allowed}",
        "yes_no": 'the text "yes" or "no"',
        "ref": f'the name of one record of your {f.get("ref_table")} list, written exactly as there',
        "refs": f'a JSON array of one or more names of records of your {f.get("ref_table")} list, written exactly as there',
    }[f["type"]]


def render_fields(fields, names, skip=()):
    """The {{fields}} text for the tables `names`: per table, what one record is, then every field with its name (as
    written in the answer: json_name), label, type, unit, condition and description. `skip`: (table, field) pairs not
    shown (filled by the code)."""
    parts = []
    for t in fields["tables"]:
        if t["name"] not in names:
            continue
        how = ("exactly one record for the paper (an object with one entry per field)" if t["kind"] == "single" else
               "a list of zero or more records")
        head = [f"TABLE {t['name']} ({t['label']}): {how}.", t["description"].strip()]
        if t["kind"] == "repeated" and t["name"] in ("evaluations", "models", "metrics"):
            head.append('Each record has a "name": a short name you choose, unique within the list (e.g. the dataset and '
                        'test set, or the model and what makes it this configuration); other records refer to it by it.')
        blocks = ["\n".join(head)]
        n = 0
        for f in t["fields"]:
            if (t["name"], f["name"]) in skip:
                continue
            n += 1
            kind = "name" if f["type"] in ("ref", "refs") else f["type"]
            lines = [f"{n}. {json_name(f)}: {f['label']}", f"   Type: {kind}. Value: {value_rule(f)}."]
            if f.get("unit"):
                lines.append(f"   Unit: {f['unit']} (give the value in this unit).")
            if f.get("applies_when"):
                lines.append(f"   Only when {f['applies_when']}; otherwise null.")
            if f.get("ref_where"):
                lines.append(f"   Only records of {f['ref_table']} with {f['ref_where']}.")
            desc = f["description"].strip().splitlines()
            lines.append("   What to extract: " + (desc[0] if desc else ""))
            lines += [f"   {line}" if line.strip() else "" for line in desc[1:]]
            blocks.append("\n".join(lines))
        parts.append("\n\n".join(blocks))
    return "\n\n\n".join(parts)
