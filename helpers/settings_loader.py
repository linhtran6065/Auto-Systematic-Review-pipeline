"""Load the pipeline's settings and prompts, and print them for checking.

input/settings/config.toml  all settings (paths, thresholds, versions); see the comments in that file; the other
                            settings files (criteria, field list, schema, prices) sit next to it
input/prompts/<name>.md     one file per prompt (screening and extraction), all in the same layout

Scripts call load_config() and read values as attributes, e.g. C.PDF_DIR, C.LOW_TEXT_CHARS
(section keys are flattened and upper-cased; entries in [paths] are resolved against this pipeline
folder and become absolute Path objects, so the code works from any working directory).
The notebook calls show_config(...) / show_prompt(...) right before each step uses them.
"""
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

PIPELINE_DIR = Path(__file__).resolve().parent.parent   # this file is in <pipeline folder>/helpers/
SETTINGS_DIR = PIPELINE_DIR / "input" / "settings"     # config.toml and the other settings files
PROMPTS_DIR = PIPELINE_DIR / "input" / "prompts"       # the prompts, one .md file each
CONFIG_FILE = SETTINGS_DIR / "config.toml"
PROJECT_ROOT = PIPELINE_DIR.parent


def _read_toml(path=CONFIG_FILE):
    with open(path, "rb") as f:
        return tomllib.load(f)


# What each setting must look like (sections not listed here are not checked). "words" = a list of texts.
_SPEC = {
    "paths": dict.fromkeys(["pdf_dir", "records_csv", "output_dir", "text_dir", "qa_dir"], "text"),
    "records": dict.fromkeys(["id_column", "title_column", "doi_column", "journal_column"], "text"),
    "conversion": {
        "converter_version": "text", "actualtext": "actualtext", "mark_superscripts": "yes/no", "superscript_max_size": "share",
        "superscript_min_raise": "share", "boilerplate_phrases": "words", "header_footer_lines": "positive",
        "harmless_warning_words": "words", "text_loss_warning_words": "words", "placeholder_markers": "words",
        "table_header_window_chars": "positive", "replace_control_characters": "yes/no",
        "remove_invisible_formatting": "yes/no", "split_ligatures": "yes/no", "cut_references": "yes/no",
        "figure_caption_words": "words", "table_caption_words": "words", "caption_prefix_words": "words",
        "other_caption_words": "words", "symbol_font_name_parts": "words", "reference_headings": "words",
        "back_matter_headings": "words", "back_matter_headings_strict": "words", "heading_max_chars": "positive",
        "prose_words": "words", "reference_min_position": "share",
        "reference_max_gap_chars": "positive", "prose_window_words": "positive", "reference_max_prose_words": "count"},
    "quality_check": {
        "image_only_chars": "count", "low_text_chars": "positive", "max_garbled_share": "share",
        "max_garbled_words_share": "share", "title_match_chars": "positive", "title_search_pages": "positive",
        "preprint_markers": "words", "version_markers": "words", "cover_page_markers": "words",
        "cover_page_max_chars": "positive"},
}
_KIND_TEXT = {"text": "a text in quotes", "yes/no": "true or false", "words": 'a list of texts, e.g. ["a", "b"]',
              "share": "a number from 0 to 1", "count": "a whole number, 0 or more",
              "positive": "a whole number, 1 or more (0 would switch the check off)",
              "actualtext": '"auto", "use" or "ignore"'}
# paths that must be given (the others may be "" to switch them off, e.g. records_csv = "")
_REQUIRED_PATHS = ("pdf_dir", "records_csv", "output_dir", "text_dir", "qa_dir")


def _valid(kind, v):
    if kind == "text":
        return isinstance(v, str)
    if kind == "yes/no":
        return isinstance(v, bool)
    if kind == "words":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    if kind == "share":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
    if kind == "count":
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0
    if kind == "actualtext":
        return v in ("auto", "use", "ignore")
    if kind == "positive":
        return isinstance(v, int) and not isinstance(v, bool) and v >= 1
    return True


def check_settings(raw):
    """Raise a clear error if a setting is missing or has the wrong kind of value."""
    problems = []
    for section, keys in _SPEC.items():
        values = raw.get(section, {})
        for key, kind in keys.items():
            if key not in values:
                problems.append(f"[{section}] {key} is missing")
            elif not _valid(kind, values[key]):
                problems.append(f"[{section}] {key} = {values[key]!r} should be {_KIND_TEXT[kind]}")
            elif section == "paths" and key in _REQUIRED_PATHS and not values[key].strip():
                problems.append(f"[paths] {key} is empty; it must name a file or folder")
    if problems:
        raise ValueError("Problems in input/settings/config.toml:\n  - " + "\n  - ".join(problems))


def load_config(path=CONFIG_FILE):
    """Return all settings as one namespace. [paths] entries are resolved against the pipeline folder."""
    raw = _read_toml(path)
    check_settings(raw)
    flat = {"PROJECT_ROOT": PROJECT_ROOT, "PIPELINE_DIR": PIPELINE_DIR, "SETTINGS_DIR": SETTINGS_DIR}
    for section, values in raw.items():
        for key, value in values.items():
            if section == "paths":
                value = (PIPELINE_DIR / value).resolve() if value.strip() else None   # "" = switched off
            elif isinstance(value, list):
                value = tuple(value)
            flat[key.upper()] = value
    return SimpleNamespace(**flat)


def read_config_file(path=CONFIG_FILE):
    """The raw contents of config.toml (to notice when the file is edited while the scripts are loaded)."""
    return _read_toml(path)


def config_section(section, path=CONFIG_FILE):
    """The raw values of one config.toml section (e.g. to record which settings produced an output)."""
    return dict(_read_toml(path).get(section, {}))


def show_config(sections=None, path=CONFIG_FILE):
    """Print the named sections of config.toml (all if None), with resolved paths, exactly as used."""
    raw = _read_toml(path)
    cfg = load_config(path)
    print(f"Settings from {os.path.relpath(path, PIPELINE_DIR)}  (paths shown relative to the pipeline folder)")
    for section in (sections or raw.keys()):
        print(f"\n[{section}]")
        for key in raw[section]:
            value = getattr(cfg, key.upper())
            shown = os.path.relpath(value, PIPELINE_DIR) if isinstance(value, Path) else value
            print(f"  {key} = {shown}")


def prompt_path(name):
    """Path of a prompt file: input/prompts/<name>.md"""
    return PROMPTS_DIR / f"{name}.md"


def load_prompt(name):
    """Return the text of input/prompts/<name>.md (raises FileNotFoundError if it does not exist)."""
    return prompt_path(name).read_text(encoding="utf-8")


def show_prompt(name):
    """Print a prompt exactly as it will be sent, with its file name and length."""
    text = load_prompt(name)
    print(f"Prompt input/prompts/{name}.md  ({len(text):,} characters, about {len(text)//4:,} tokens)\n")
    print(text)


def list_prompts():
    """Names of all prompt files in input/prompts/ (the .md ones)."""
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.md"))
