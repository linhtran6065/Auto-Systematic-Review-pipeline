"""Settings for stages 1-4 (search, title/abstract screening, full-text screening, extraction).

Step 1's settings_loader.py is left as it is (its code is part of the converter's fingerprint, so changing it
would make every PDF be converted again). This module adds what the later stages need:

- the local .env file (API keys) is loaded into the environment; keys are only ever read from there,
  never printed, logged or written anywhere;
- reviewers()       the two AI reviewers ([reviewers.A] and [reviewers.B] in config.toml), checked;
- section()         one config.toml section as a dict, checked against what the code needs;
- run_paths()       every output folder of one run (another output root with --out re-roots all of them);
- settings files    the extraction's field list in helpers/extraction/, screening's criteria and schema in helpers/screening/,
                    prompts in input/prompts/ (load, show, hash);
- prompt templates  split_prompt() and fill_prompt(): a prompt file has a [[SYSTEM]] part and a [[USER]] part,
                    with {{placeholders}} that the stage code fills.
"""
import copy
import hashlib
import json
import os
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

from settings_loader import CONFIG_FILE, PIPELINE_DIR, PROMPTS_DIR, SETTINGS_DIR, read_config_file

CODE_DIR = Path(__file__).resolve().parent     # helpers/: the shared code
SCREENING_DIR = CODE_DIR / "screening"         # stages 1-3: their code
EXTRACTION_DIR = CODE_DIR / "extraction"       # stage 4: its code

ENV_FILE = PIPELINE_DIR / ".env"
# A paper set (main.py --set <name>, i.e. the environment variable PAPER_SET): every stage runs on the papers listed for it
# in input/settings/paper_sets.toml, with every output under output/<name>/ (laid out like output/ itself).
PAPER_SET = os.environ.get("PAPER_SET", "").strip()
SETS_FILE = "paper_sets.toml"
PROVIDERS = ("bedrock", "anthropic", "openai", "mock")
REVIEWER_NAMES = ("A", "B")


# --- .env -------------------------------------------------------------------------------------------------------
def load_env(path=ENV_FILE):
    """Load KEY=VALUE lines from the local .env file into os.environ (variables already set are kept).
    Returns True if the file exists. The values are never printed."""
    path = Path(path)
    if not path.is_file():
        return False
    from dotenv import load_dotenv
    load_dotenv(path, override=False)
    return True


load_env()


# --- config sections ------------------------------------------------------------------------------------------------
_KINDS = {
    "ai_calls": {"max_parallel_papers": "positive", "api_retries": "count", "retry_wait_seconds": "number",
                 "format_retries": "count", "request_timeout_seconds": "positive", "max_input_tokens": "positive",
                 "quote_min_chars": "count"},
    "fulltext_screening": {"screening_prompt_file": "text", "screening_criteria_file": "text",
                           "screening_schema_file": "text", "screening_prompt_version": "text",
                           "screening_send_references": "yes/no", "human_check_agreed_include": "count",
                           "human_check_agreed_exclude": "count", "human_check_seed": "count",
                           "included_pdf_folder": "text"},
    "extraction": {"extraction_fields_file": "text", "page_image_dpi": "positive", "max_image_long_edge": "positive",
                   "parallel_calls": "positive", "not_reported_value": "text", "loose_text_min_word_overlap": "number"},
    "page_text": {"page_text_version": "text", "extra_back_matter_headings": "words"},
    "screening_validation": {"reference_file": "text", "min_sensitivity": "number", "min_agreement": "number"},
    "mock": {"mock_failures": "text"},
    "tiab_screening": {"tiab_prompt_file": "text", "tiab_criteria_file": "text"},
    "search": {"search_strategy_file": "text"},
}
_REVIEWER_KINDS = {"label": "text", "provider": "provider", "model": "text", "api_key_env": "text", "max_tokens": "positive"}
_REVIEWER_OPTIONAL = {"region": "text", "temperature": "number", "extra_request_fields": "table",
                      "cache_system_prompt": "yes/no"}
_KIND_TEXT = {"text": "a text in quotes", "yes/no": "true or false", "count": "a whole number, 0 or more",
              "positive": "a whole number, 1 or more", "number": "a number, 0 or more",
              "provider": " or ".join(f'"{p}"' for p in PROVIDERS), "table": "a table, e.g. { key = \"value\" }",
              "words": "a list of texts in quotes"}


def _ok(kind, v):
    if kind in ("text", "provider"):
        return isinstance(v, str) and (kind == "text" or v in PROVIDERS)
    if kind == "yes/no":
        return isinstance(v, bool)
    if kind in ("count", "positive"):
        return isinstance(v, int) and not isinstance(v, bool) and v >= (1 if kind == "positive" else 0)
    if kind == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
    if kind == "table":
        return isinstance(v, dict)
    if kind == "words":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    return True


_CONFIG_CACHE = {}


def _raw(path=CONFIG_FILE):
    """config.toml as read the first time it was needed in this run (one consistent set of settings for the whole run,
    even if the file is edited or half-saved while the run goes on). After editing it, restart the notebook kernel (or
    call reload_settings())."""
    key = str(Path(path).resolve())
    if key not in _CONFIG_CACHE:
        _CONFIG_CACHE[key] = read_config_file(path)
    return copy.deepcopy(_CONFIG_CACHE[key])


def reload_settings():
    """Forget the settings read so far, so the next call reads config.toml again."""
    _CONFIG_CACHE.clear()


class SettingsChanged(RuntimeError):
    """config.toml was edited (or is being saved) while a run was going on. A run stops as a whole on this error: it
    is never recorded as a failure of one paper."""


def assert_settings_unchanged(path=CONFIG_FILE):
    """Stop with a clear message if config.toml was edited after this run read it (the same rule as step 1's
    pdf_to_text.assert_settings_unchanged: comments may change, settings may not). Called at the start of every step
    (through run_paths), so a whole run always uses one set of settings and an edit is never silently ignored."""
    key = str(Path(path).resolve())
    if key not in _CONFIG_CACHE:
        return
    try:
        current = read_config_file(path)
    except Exception as e:   # e.g. the file is being saved right now
        raise SettingsChanged(f"input/settings/{Path(path).name} cannot be read right now ({type(e).__name__}: {e}). "
                           f"Save it completely, then restart the notebook kernel and run the cells again.") from None
    if current != _CONFIG_CACHE[key]:
        raise SettingsChanged(f"input/settings/{Path(path).name} was changed after the pipeline loaded its settings. Restart "
                           f"the notebook kernel and run the cells again, so the new settings are used (from the "
                           f"command line, simply run the command again).")


_CODE_FINGERPRINT = None


def code_fingerprint():
    """Short fingerprint of the pipeline's code (every module in helpers/, helpers/screening/, helpers/extraction/), like step 1's converter fingerprint: it is
    recorded with the outputs so that every result can be traced to the code that made it. It is only recorded,
    never used to decide whether a saved AI answer can be reused (a code change must not make you pay again)."""
    global _CODE_FINGERPRINT
    if _CODE_FINGERPRINT is None:
        h = hashlib.sha256()
        for f in sorted(CODE_DIR.glob("*.py")) + sorted(SCREENING_DIR.glob("*.py")) + sorted(EXTRACTION_DIR.glob("*.py")):
            h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
        _CODE_FINGERPRINT = h.hexdigest()[:16]
    return _CODE_FINGERPRINT


def section(name, path=CONFIG_FILE):
    """One config.toml section as a dict, after checking that every key the code needs is there and valid."""
    raw = _raw(path)
    values = dict(raw.get(name, {}))
    problems = []
    for key, kind in _KINDS.get(name, {}).items():
        if key not in values:
            problems.append(f"[{name}] {key} is missing")
        elif not _ok(kind, values[key]):
            problems.append(f"[{name}] {key} = {values[key]!r} should be {_KIND_TEXT[kind]}")
    if problems:
        raise ValueError(f"Problems in {CONFIG_FILE.name}:\n  - " + "\n  - ".join(problems))
    return values


def reviewers(mock=False, path=CONFIG_FILE):
    """{"A": {...}, "B": {...}}: the two AI reviewers, checked. Each dict also gets "name" ("A"/"B").
    mock=True replaces the provider by "mock" (no AI, no key needed) and the model by "mock-<name>"."""
    raw = _raw(path).get("reviewers", {})
    problems, out = [], {}
    for name in REVIEWER_NAMES:
        r = raw.get(name)
        if not isinstance(r, dict):
            problems.append(f"[reviewers.{name}] is missing")
            continue
        for key, kind in _REVIEWER_KINDS.items():
            if key not in r:
                problems.append(f"[reviewers.{name}] {key} is missing")
            elif not _ok(kind, r[key]):
                problems.append(f"[reviewers.{name}] {key} = {r[key]!r} should be {_KIND_TEXT[kind]}")
        for key, kind in _REVIEWER_OPTIONAL.items():
            if key in r and not _ok(kind, r[key]):
                problems.append(f"[reviewers.{name}] {key} = {r[key]!r} should be {_KIND_TEXT[kind]}")
        if r.get("provider") == "bedrock" and not r.get("region"):
            problems.append(f"[reviewers.{name}] region is needed for provider \"bedrock\"")
        unknown = set(r) - set(_REVIEWER_KINDS) - set(_REVIEWER_OPTIONAL)
        if unknown:
            problems.append(f"[reviewers.{name}] unknown setting(s): {sorted(unknown)}")
        out[name] = {**r, "name": name, "extra_request_fields": dict(r.get("extra_request_fields", {}))}
    if problems:
        raise ValueError(f"Problems in {CONFIG_FILE.name}:\n  - " + "\n  - ".join(problems))
    if mock:
        for name, r in out.items():
            out[name] = {**r, "provider": "mock", "model": f"mock-{name}", "label": r["label"] + " (MOCK)"}
    return out


def api_key(reviewer):
    """The reviewer's API key from the environment (filled from .env), or None if not set. Never print it."""
    value = os.environ.get(reviewer["api_key_env"], "").strip()
    return value or None


def describe_reviewers(revs):
    """Lines that are safe to print: provider, model and whether the key variable is set (never the key)."""
    lines = []
    for name, r in revs.items():
        if r["provider"] == "mock":
            key_state = "no key needed (mock)"
        elif api_key(r):
            key_state = f"key: {r['api_key_env']} is set"
        elif r["provider"] == "bedrock":
            key_state = f"key: {r['api_key_env']} not set -> the machine's AWS credentials are used"
        else:
            key_state = f"key: {r['api_key_env']} NOT SET (add it to .env)"
        if r["provider"] == "mock":   # region, sampling and extra fields mean nothing without a real model
            lines.append(f"{name}: {r['label']} | provider mock | model {r['model']} | {key_state}")
            continue
        extra = f", extra fields {r['extra_request_fields']}" if r["extra_request_fields"] else ""
        temp = f", temperature {r['temperature']}" if "temperature" in r else ""
        lines.append(f"{name}: {r['label']} | provider {r['provider']} | model {r['model']}"
                     f"{' | region ' + r['region'] if r.get('region') else ''} | max_tokens {r['max_tokens']}{temp}{extra} | {key_state}")
    return lines


# --- output folders of one run --------------------------------------------------------------------------------------
def run_paths(out_root=None, path=CONFIG_FILE):
    """Every output folder of one run, as absolute Paths.

    out_root=None: the folders configured in [paths] (with a paper set active: under output/<set>/). Otherwise every output folder is moved under out_root,
    keeping its place relative to output_dir (e.g. output/screening/01_text -> <out_root>/screening/01_text). Folders are not created."""
    assert_settings_unchanged(path)
    p = _raw(path)["paths"]
    base = (PIPELINE_DIR / p["output_dir"]).resolve()
    if out_root is None and PAPER_SET:   # a paper set: everything under output/<set>/
        out_root = base / PAPER_SET
    root = Path(out_root).resolve() if out_root else base

    def where(key):
        configured = (PIPELINE_DIR / p[key]).resolve()
        try:
            return root / configured.relative_to(base)
        except ValueError:   # configured outside output_dir: only moved when out_root is given
            return configured if out_root is None else root / configured.name

    fs = section("fulltext_screening", path)
    paths = SimpleNamespace(out_root=root, text_dir=where("text_dir"), qa_dir=where("qa_dir"),
                            search_dir=where("search_dir"), tiab_dir=where("tiab_dir"),
                            screening_dir=where("screening_dir"), extraction_dir=where("extraction_dir"),
                            log_dir=where("log_dir"))
    paths.included_pdf_dir = paths.screening_dir / fs["included_pdf_folder"]
    paths.api_log = paths.log_dir / "api_calls.jsonl"
    paths.event_log = paths.log_dir / "run_events.jsonl"
    return paths


def set_papers(name=None):
    """The paper ids of a set in input/settings/paper_sets.toml (default: the active set, PAPER_SET), sorted; None when
    no set is active. A set that is not in the file is an error."""
    name = PAPER_SET if name is None else name
    if not name:
        return None
    sets = load_toml(SETS_FILE)
    if name not in sets:
        raise SystemExit(f"ERROR: no paper set '{name}' in input/settings/{SETS_FILE} (sets: {', '.join(sorted(sets))})")
    return sorted(sets[name]["papers"])


# --- settings files: input/settings/ (config, criteria, field list, schema, prices) and input/prompts/ -------------
def settings_path(name):
    """input/settings/<name>, or input/prompts/<name> for a prompt; a clear error if it is in neither."""
    for folder in (SETTINGS_DIR, PROMPTS_DIR):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"Settings file not found: {name} (looked in input/settings/ and input/prompts/)")


def shown_name(name):
    """A settings file as people see it: its path inside the pipeline folder (e.g. helpers/screening/<name>)."""
    try:
        return settings_path(name).relative_to(PIPELINE_DIR).as_posix()
    except (FileNotFoundError, ValueError):
        return name


def load_text(name):
    return settings_path(name).read_text(encoding="utf-8")


def load_toml(name):
    with open(settings_path(name), "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{shown_name(name)} is not valid TOML: {e}") from None


def load_json(name):
    try:
        return json.loads(load_text(name))
    except json.JSONDecodeError as e:
        raise ValueError(f"{shown_name(name)} is not valid JSON: {e}") from None


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings_sha256(name):
    """Short fingerprint of a settings file (recorded with every AI answer, so a change is visible)."""
    return file_sha256(settings_path(name))[:16]


def show_file(name):
    """Print a settings file exactly as it is used, with its name, size and fingerprint."""
    text = load_text(name)
    print(f"{shown_name(name)}  ({len(text):,} characters, about {len(text) // 4:,} tokens, sha256 {settings_sha256(name)})\n")
    print(text)


# --- prompt templates -----------------------------------------------------------------------------------------------
SYSTEM_MARK, USER_MARK = "[[SYSTEM]]", "[[USER]]"
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_][a-z0-9_]*)\s*\}\}")


def split_prompt(text):
    """(system_template, user_template) from a prompt file. The file has a line "[[SYSTEM]]" and, after it, a line
    "[[USER]]"; anything before "[[SYSTEM]]" is a comment for people and is not sent."""
    lines = text.splitlines()
    try:
        i = next(n for n, l in enumerate(lines) if l.strip() == SYSTEM_MARK)
        j = next(n for n, l in enumerate(lines) if l.strip() == USER_MARK)
    except StopIteration:
        raise ValueError(f"A prompt file needs a line {SYSTEM_MARK} and, after it, a line {USER_MARK}") from None
    if j < i:
        raise ValueError(f"In a prompt file the line {USER_MARK} must come after {SYSTEM_MARK}")
    return "\n".join(lines[i + 1:j]).strip(), "\n".join(lines[j + 1:]).strip()


def placeholders(template):
    return set(PLACEHOLDER.findall(template))


def fill_prompt(template, values):
    """Replace every {{name}} by values[name]. Raises if the template uses a name that has no value (so a typo
    in a prompt file is never sent to a model)."""
    missing = placeholders(template) - set(values)
    if missing:
        raise ValueError(f"The prompt uses placeholder(s) with no value: {sorted(missing)}. Available: {sorted(values)}")
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def prompt_sha256(system, user):
    """Fingerprint of the exact prompt sent (system + user text); identical for reviewers A and B."""
    return hashlib.sha256((system + "\n\x00\n" + user).encode("utf-8")).hexdigest()[:16]
