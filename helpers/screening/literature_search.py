"""Stage 1 (STUB, not built yet): literature search -> one records file for title/abstract screening.

Planned flow
  1. Read the search strategy: input/settings/search_strategy.toml (databases, query blocks, date/language limits;
     the file name is [search] search_strategy_file in config.toml).
  2. For each database: turn the query blocks into that database's own syntax (terms inside a block joined
     by OR, blocks joined by AND, with that database's field tags and limits), run the search, and save the
     export unchanged, with the date, the exact query string and the number of hits (for the methods
     section and the flow diagram).
  3. Merge the exports into one table with the record columns below, and remove duplicates (same DOI;
     otherwise same normalised title and year), keeping a list of the removed duplicates and why.
  4. Give each unique record a stable ID (Record_ID). It is also the file name of its PDF later:
     <Record_ID>.pdf, which is how stages 3 and 4 find a paper.

Output (format final): <search_dir>/records.csv  (search_dir from [paths] in config.toml, or out_dir)
  One row per unique record. Columns, in this order:
    Record_ID, Title, DOI, Journal    the [records] columns of config.toml (the names are read from there), so the
                                      same file can be given to stage 3's quality check (config [paths] records_csv),
                                      which confirms that each PDF is the right paper and the published version
    Abstract, Year, Authors, Source   Source = the database(s) the record came from, joined with "; "
  More columns may follow (they are kept). UTF-8 with BOM (so Excel shows accents), every value is text,
  "" for unknown.
  Planned besides it: search_log.csv (database, date, exact query, hits), raw/<database>.<ext> (the exports,
  unchanged) and duplicates_removed.csv.

What works now (tested): the records-file format (record_columns, check_records, write_records,
read_records) and reading the strategy file (load_strategy, describe_strategy, generic_query).
run_search() raises NotImplementedError with the list of what is missing (SEARCH_TODO).
"""
import os
import re
import tomllib
from pathlib import Path

import pandas as pd

import review_settings

RECORDS_FILE = "records.csv"                          # the file run_search() writes in search_dir
EXTRA_COLUMNS = ("Abstract", "Year", "Authors", "Source")   # after the [records] columns of config.toml
RECORD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")  # a record ID becomes a file name: <Record_ID>.pdf

SEARCH_TODO = (
    "database connectors: one per [[database]] in input/settings/search_strategy.toml (e.g. PubMed through NCBI "
    "E-utilities; Scopus, Embase, IEEE Xplore and SpringerLink through their APIs, with keys in .env), or an "
    "importer for files exported by hand from each database (RIS, BibTeX, CSV)",
    "query translation: the query blocks in each database's own syntax (field tags, wildcards, phrases), with the "
    "date, language and document-type limits; the exact string run is saved",
    "search log: database, date run, exact query, number of hits (for the methods section and the flow diagram)",
    "merge and normalise the exports into the record columns (Title, DOI, Journal, Abstract, Year, Authors, Source)",
    "deduplication: same DOI, otherwise same normalised title and year; the removed duplicates are listed with the reason",
    "record IDs: a stable Record_ID for each unique record (it becomes the PDF file name <Record_ID>.pdf)",
    "export: write_records(records, <search_dir>/records.csv) (this part is built and tested)",
    "settings for the above in config.toml [search] (e.g. the names of the API-key variables), and tests on saved "
    "example exports (never live database calls in tests)",
)


def todo_message(stage, items):
    """The text of the NotImplementedError a stub raises: what is not built yet, as a TODO list."""
    return f"{stage} is not built yet (stub). TODO:\n" + "\n".join(f"  - {item}" for item in items)


# --- the records file ---------------------------------------------------------------------------------------------
def record_columns():
    """The columns of a records file, in order: the [records] columns of config.toml (ID, title, DOI, journal; a
    column set to "" there is left out), then Abstract, Year, Authors, Source."""
    rec = review_settings.section("records")
    for key in ("id_column", "title_column"):
        if not isinstance(rec.get(key), str) or not rec.get(key):
            raise ValueError(f"[records] {key} is missing or empty in config.toml")
    cols = [rec.get(k, "") for k in ("id_column", "title_column", "doi_column", "journal_column")]
    out = []
    for c in [*cols, *EXTRA_COLUMNS]:
        if c and c not in out:
            out.append(c)
    return out


def check_records(df):
    """Problems that make a records table unusable (a list of readable sentences; [] if it is fine):
    a missing column, an empty or repeated record ID, or an ID that cannot be a file name."""
    cols = record_columns()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return [f"missing column(s) {missing} (needed: {cols}; the first ones are set in [records] of config.toml)"]
    problems = []
    ids = df[cols[0]].astype(str).str.strip()
    empty = [i + 2 for i, v in enumerate(ids) if not v]      # +2: the header is line 1 of the file
    if empty:
        problems.append(f"{len(empty)} row(s) with an empty {cols[0]} (file lines {empty[:10]})")
    dups = sorted(set(ids[(ids != "") & ids.duplicated()]))
    if dups:
        problems.append(f"the same {cols[0]} more than once: {dups[:10]}")
    bad = sorted({v for v in ids if v and not RECORD_ID_PATTERN.match(v)})
    if bad:
        problems.append(f"{cols[0]} values that cannot be used as a file name (<ID>.pdf; only letters, digits, "
                        f"_ . - are allowed): {bad[:10]}")
    return problems


def write_records(df, path):
    """Check a records table and write it as CSV (UTF-8 with BOM, the record columns first, other columns kept
    after them). Raises ValueError, writing nothing, if check_records() finds a problem. Returns the path."""
    df = df.copy().fillna("").astype(str)
    problems = check_records(df)
    if problems:
        raise ValueError("The records cannot be written:\n  - " + "\n  - ".join(problems))
    cols = record_columns()
    df = df[cols + [c for c in df.columns if c not in cols]]
    df[cols[0]] = df[cols[0]].str.strip()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)   # atomic: a half-written file never replaces a good one
    return path


def read_records(path):
    """Read a records file (every value as text, "" for empty) and check it; a clear error if it cannot be used."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Records file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    problems = check_records(df)
    if problems:
        raise ValueError(f"The records file {path.name} cannot be used:\n  - " + "\n  - ".join(problems))
    return df


# --- the search strategy ------------------------------------------------------------------------------------------
def _strategy_path(strategy_file):
    p = Path(strategy_file)
    # a bare name is a file in helpers/screening/; anything with a folder part is a path
    return p if (p.is_absolute() or len(p.parts) > 1) else review_settings.settings_path(strategy_file)


def load_strategy(strategy_file="search_strategy.toml"):
    """The search strategy (a file in helpers/screening/, or a path to one), checked: [strategy], [limits], at least one
    [[database]] with a name and at least one [[block]] with a name and a list of terms."""
    path = _strategy_path(strategy_file)
    try:
        with open(path, "rb") as f:
            s = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path.name} is not valid TOML: {e}") from None
    problems = []
    if not isinstance(s.get("strategy"), dict):
        problems.append("[strategy] is missing")
    limits = s.get("limits")
    if not isinstance(limits, dict):
        problems.append("[limits] is missing")
    else:
        for key in ("date_from", "date_to"):
            if not isinstance(limits.get(key), str):
                problems.append(f"[limits] {key} should be a date in quotes (\"\" = no limit)")
        for key in ("languages", "document_types"):
            v = limits.get(key)
            if not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
                problems.append(f"[limits] {key} should be a list of texts ([] = no limit)")
    dbs = s.get("database")
    if not (isinstance(dbs, list) and dbs):
        problems.append("no [[database]] block")
    else:
        problems += [f"[[database]] number {i} has no name" for i, d in enumerate(dbs, 1)
                     if not (isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"].strip())]
    blocks = s.get("block")
    if not (isinstance(blocks, list) and blocks):
        problems.append("no [[block]] block (query blocks)")
    else:
        for i, b in enumerate(blocks, 1):
            if not (isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"].strip()):
                problems.append(f"[[block]] number {i} has no name")
            terms = b.get("terms") if isinstance(b, dict) else None
            if not (isinstance(terms, list) and terms and all(isinstance(t, str) and t.strip() for t in terms)):
                problems.append(f"[[block]] number {i} needs terms = a non-empty list of texts")
    if problems:
        raise ValueError(f"Problems in {path.name}:\n  - " + "\n  - ".join(problems))
    return s


def generic_query(strategy):
    """The query in a generic form: terms inside a block joined by OR, blocks joined by AND, terms with a space
    in quotes. Each database needs its own syntax (TODO); this form is for reading and checking."""
    def term(t):
        t = t.strip()
        return f'"{t}"' if " " in t and not t.startswith('"') else t
    return " AND ".join("(" + " OR ".join(term(t) for t in b["terms"]) + ")" for b in strategy["block"])


def describe_strategy(strategy):
    """Readable lines: status, databases, query blocks, the generic query and the limits."""
    st, lim = strategy["strategy"], strategy["limits"]
    lines = [f"status: {st.get('status', '?')} (version {st.get('version', '?')})",
             "databases: " + ", ".join(d["name"] for d in strategy["database"])]
    lines += [f"query block '{b['name']}': {len(b['terms'])} terms" for b in strategy["block"]]
    lines.append("generic query: " + generic_query(strategy))
    lines.append(f"limits: date from {lim['date_from'] or 'any'} to {lim['date_to'] or 'the search date'}; "
                 f"languages {', '.join(lim['languages']) or 'any'}; "
                 f"document types {', '.join(lim['document_types']) or 'any'}")
    return lines


# --- the stage ----------------------------------------------------------------------------------------------------
def run_search(strategy_file="search_strategy.toml", out_dir=None):
    """Run the search strategy in every database and write the records file; returns its path
    (<out_dir>/records.csv; out_dir None = search_dir from config.toml).

    NOT BUILT YET: raises NotImplementedError with the TODO list (SEARCH_TODO)."""
    raise NotImplementedError(todo_message("Stage 1 (literature search)", SEARCH_TODO))
