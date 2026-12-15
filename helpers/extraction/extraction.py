"""Step 2 (data extraction from each AI's own page reading): answer formats, checks, and the extracted paper as JSON.

Two calls per AI and paper (input/prompts/context.md, input/prompts/results.md), the second one per group of sources:
  context  the study record; the evaluations, models and metrics, each once under a NAME the AI chooses; the comparisons;
           for each table and figure, whether it reports results and for which records;
  results  every number of the sources as one record: a result (value_kind performance) with its evaluation, model and
           metric by name, scope, subgroup and value; or a number that is not a result, with its kind; each with where
           it is ("from": "T5 r3 c2", "F3 v2", or "p7" and a quote).
No ids and no sheets: step 3 gives the ids and builds the sheets.
Code checks: every name used is in its list; every value against the cell it names (value_found_in_cell); every number
of a source with results is in some record (coverage; one re-ask for the cells left out); quotes found in the reading;
a number that repeats a value printed elsewhere ("repeats") is kept once if the two numbers agree; if they differ, both
stay results and are flagged (repeats_that_disagree)."""
import json
import re

import ai_output
import check_step1 as c
import compare_readings as cr
import fields as fl
import paper_reading as pr

NAMED = ("evaluations", "models", "metrics")
LISTS = (*NAMED, "comparisons")
CONTEXT_TABLES = ("study", *LISTS)
STATUS = ("reported", "not_reported", "unclear")
NON_RESULT_RANGE = re.compile(r"\s*([TF]\d+)\s+(?:r(\d+)(?:\s*[-–]\s*r?(\d+))?\s+c(\d+)(?:\s*[-–]\s*c?(\d+))?"
                              r"|v(\d+)(?:\s*[-–]\s*v?(\d+))?)\s*")
MAX_NUMBERS_PER_CALL = 250        # numbers of the sources in one results call (a larger source goes alone)
MAX_SOURCES_PER_CALL = 6


# --- answer formats ------------------------------------------------------------------------------------------------------
def _names(t):
    return ", ".join(fl.json_name(f) for f in t["fields"])


def context_format(fields):
    lines = ['{"paper_id": "<the paper id, unchanged>",']
    for t in fields["tables"]:
        if t["name"] not in CONTEXT_TABLES:
            continue
        if t["kind"] == "single":
            lines.append(f' "{t["name"]}": {{"<field>": {{"value": <value or null>, "status": "reported" | "not_reported" '
                         f'| "unclear", "quote": "<exact words>", "location": "<page n, place>"}}, ...}}  (one entry for '
                         f'each of these fields, all present: {_names(t)}),')
        else:
            name = '"name": "<unique name>", ' if t["name"] in NAMED else ""
            extra = {"models": ' (in a factorial design also "factors": {"<factor>": "<level>", ...})',
                     "comparisons": ' (in a factorial design, one record per varied factor with "vary": {"factor": '
                                    '"<factor>", "baseline": "<level>", "levels": ["<level>", ...]} and the model, '
                                    'evaluation and subgroup fields null)'}.get(t["name"], "")
            lines.append(f' "{t["name"]}": [{{{name}<each of these fields, all present, null where empty: {_names(t)}>, '
                         f'"unclear": [<field names>], "quote": "<exact words>", "location": "<page n, place>", '
                         f'"notes": ""}}, ...]{extra},')
    lines.append(' "sources": [{"source": "<a source as named in the list, or text>", "reports_results": "yes" | "no", '
                 '"why_not": "<if no: why not, e.g. method diagram, dataset sizes, results of other papers>", '
                 '"evaluations": [<names>], "models": [<names>], "metrics": [<names>]}, ...]  (one entry per source of '
                 'the list, in its order, then "text" if results are stated only in the running text),')
    lines.append(' "notes": "<what a person checking your answer should know, or empty>"}')
    return "\n".join(lines)


def results_format(fields):
    rt = fl.table(fields, "results")
    return ('{"sources": [<the sources of this call, unchanged>],\n'
            ' "records": [{"from": "T<n> r<row> c<column>" | "F<n> v<number>" | "p<page>" (a range of cells or values only '
            'for numbers that are not results), "quote": "<for a result in the running text: the exact words that state '
            f'it; else empty>", "repeats": "<the from of the cell or value this number repeats, or empty>", '
            f'<each of these fields, all present, null where empty: {_names(rt)}>, "unclear": '
            '[<field names>], "notes": ""}, ...],\n'
            ' "missing": "<evaluations, models or metrics these sources need that are not in your lists, or empty>"}')


# --- checks of an answer (problems that make it unusable: asked again once) ----------------------------------------------
def _value_ok(f, v, names):
    if v is None:
        return ""
    t = f["type"]
    if t == "category":
        return "" if v in f["allowed"] else f"{v!r} is not one of {f['allowed']}"
    if t == "categories":
        return "" if isinstance(v, list) and v and all(x in f["allowed"] for x in v) else \
            f"{v!r} should be a list of values from {f['allowed']}"
    if t == "yes_no":
        return "" if v in ("yes", "no") else f'{v!r} should be "yes" or "no"'
    if t == "number":
        return "" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{v!r} should be a JSON number"
    if t == "integer":
        return "" if isinstance(v, int) and not isinstance(v, bool) else f"{v!r} should be a JSON integer"
    if t == "ref":
        return "" if v in names.get(f["ref_table"], ()) else f"{v!r} is not a name in your {f['ref_table']} list"
    if t == "refs":
        return "" if isinstance(v, list) and v and all(x in names.get(f["ref_table"], ()) for x in v) else \
            f"{v!r} should be a list of names in your {f['ref_table']} list"
    return "" if isinstance(v, str) else f"{v!r} should be a text"


def list_names(ctx):
    return {t: [r.get("name") for r in (ctx or {}).get(t) or [] if isinstance(r, dict)] for t in NAMED}


def check_context(ans, fields, source_names):
    p = []
    if not isinstance(ans, dict):
        return ["the answer is not a JSON object"]
    for k in (*CONTEXT_TABLES, "sources", "notes"):
        if k not in ans:
            p.append(f'"{k}" is missing')
    names = list_names(ans)
    for t, ns in names.items():
        if any(not isinstance(n, str) or not n.strip() for n in ns):
            p.append(f"{t}: every record needs a \"name\"")
        dup = sorted({n for n in ns if ns.count(n) > 1})
        if dup:
            p.append(f"{t}: names used twice: {dup}")
    for t in fields["tables"]:
        if t["name"] not in CONTEXT_TABLES or t["name"] not in ans:
            continue
        want = [fl.json_name(f) for f in t["fields"]]
        if t["kind"] == "single":
            st = ans[t["name"]] if isinstance(ans[t["name"]], dict) else {}
            miss, extra = set(want) - set(st), set(st) - set(want)
            if miss or extra:
                p.append(f"study: fields missing {sorted(miss)}, unknown {sorted(extra)}")
            for f in t["fields"]:
                e = st.get(f["name"])
                if isinstance(e, dict):
                    if e.get("status") not in STATUS:
                        p.append(f"study.{f['name']}: status {e.get('status')!r} is not one of {STATUS}")
                    bad = _value_ok(f, e.get("value"), names)
                    if bad:
                        p.append(f"study.{f['name']}: {bad}")
            continue
        extra_keys = ({"unclear", "quote", "location", "notes"} | ({"name"} if t["name"] in NAMED else set())
                      | {"models": {"factors"}, "comparisons": {"vary"}}.get(t["name"], set()))
        for i, r in enumerate(ans[t["name"]] or [], 1):
            if not isinstance(r, dict):
                p.append(f"{t['name']}[{i}] is not an object")
                continue
            miss = set(want) - set(r)
            extra = set(r) - set(want) - extra_keys
            if miss or extra:
                p.append(f"{t['name']} {r.get('name') or i}: fields missing {sorted(miss)}, unknown {sorted(extra)}")
            for f in t["fields"]:
                bad = _value_ok(f, r.get(fl.json_name(f)), names)
                if bad:
                    p.append(f"{t['name']} {r.get('name') or i}.{fl.json_name(f)}: {bad}")
    for s in ans.get("sources") or []:
        if not isinstance(s, dict) or (s.get("source") not in source_names and s.get("source") != "text"):
            p.append(f"sources: {s.get('source') if isinstance(s, dict) else s!r} is not a source of the list")
    p += factorial_problems(ans)
    return p[:40]


def factorial_problems(ans):
    """A factorial design's "factors" (per model) and "vary" (per comparison) must be well formed and match."""
    p, levels = [], {}
    for m in ans.get("models") or []:
        f = m.get("factors") if isinstance(m, dict) else None
        if f is None:
            continue
        if not isinstance(f, dict) or not all(isinstance(v, (str, int, float)) for v in f.values()):
            p.append(f'models {m.get("name")}: "factors" should be an object {{"<factor>": "<level>", ...}}')
            continue
        for k, v in f.items():
            levels.setdefault(k, set()).add(str(v))
    for c in ans.get("comparisons") or []:
        v = c.get("vary") if isinstance(c, dict) else None
        if v is None:
            continue
        if not isinstance(v, dict) or not v.get("factor") or v.get("baseline") is None or not isinstance(v.get("levels"), list):
            p.append('comparisons: "vary" needs "factor", "baseline" and "levels" (a list); "novel_levels" (optional) a list')
        elif v["factor"] not in levels:
            p.append(f'comparisons: the varied factor {v["factor"]!r} is in no model\'s "factors"')
        else:
            unknown = [x for x in [v["baseline"], *v["levels"]] if str(x) not in levels[v["factor"]]]
            if unknown:
                p.append(f'comparisons: levels {unknown} of {v["factor"]!r} are in no model\'s "factors"')
    return p


def expand(at):
    """The single addresses a "from" covers: "T6 r1-r2 c2-c3" -> T6 r1 c2, T6 r1 c3, T6 r2 c2, T6 r2 c3; "F3 v1-v3" ->
    F3 v1, F3 v2, F3 v3; a page or an unreadable address -> []."""
    m = NON_RESULT_RANGE.fullmatch(str(at or ""))
    if not m:
        return []
    b, r0, r1, c0, c1, v0, v1 = m.groups()
    if v0:
        return [f"{b} v{i}" for i in range(int(v0), int(v1 or v0) + 1)]
    return [f"{b} r{i} c{j}" for i in range(int(r0), int(r1 or r0) + 1) for j in range(int(c0), int(c1 or c0) + 1)]


def check_results(ans, fields, ctx, blocks):
    """Problems of a results answer: format, names not in the lists, a result without what it needs, a "from" outside
    the sources of the call (`blocks`), a range for a result."""
    p = []
    if not isinstance(ans, dict) or not isinstance(ans.get("records"), list):
        return ['the answer needs "records": a list']
    rt = fl.table(fields, "results")
    want = [fl.json_name(f) for f in rt["fields"]]
    names = list_names(ctx)
    for i, r in enumerate(ans["records"], 1):
        if not isinstance(r, dict):
            p.append(f"records[{i}] is not an object")
            continue
        miss = set(want) - set(r)
        if miss:
            p.append(f"records[{i}]: fields missing {sorted(miss)}")
        at = str(r.get("from") or "")
        if not re.fullmatch(r"\s*p\d+\s*", at):
            cells = expand(at)
            if not cells:
                p.append(f"records[{i}]: \"from\" {at!r} is not an address (T<n> r<row> c<column>, F<n> v<number>, p<page>)")
            elif cells[0].split()[0] not in blocks:
                p.append(f"records[{i}]: \"from\" {at!r} is not in the blocks of this call's sources")
        rep = str(r.get("repeats") or "").strip()
        if rep and len(expand(rep)) != 1:
            p.append(f"records[{i}]: \"repeats\" {rep!r} should be one cell or value (T<n> r<row> c<column> or F<n> v<number>)")
        kind = r.get("value_kind")
        for f in rt["fields"]:
            v = r.get(fl.json_name(f))
            if f["type"] == "ref" and v is None and kind != "performance":
                continue
            bad = _value_ok(f, v, names)
            if bad:
                p.append(f"records[{i}].{fl.json_name(f)}: {bad}")
        if kind == "performance":
            need = [k for k in ("evaluation", "model", "metric", "scope") if not r.get(k)]
            if need:
                p.append(f"records[{i}]: a result needs {need}")
            if len(expand(at)) > 1:
                p.append(f"records[{i}]: a result is one cell or one value, not the range {at!r}")
    return p[:40]


# --- the texts of the results call -----------------------------------------------------------------------------------------
def lists_text(ctx):
    lines = []
    for t in NAMED:
        lines.append(f"{t}:")
        for r in ctx.get(t) or []:
            desc = "; ".join(f"{k}={v}" for k, v in r.items()
                             if k not in ("name", "unclear", "quote", "location", "notes") and v not in (None, "", []))
            lines.append(f"- {r.get('name')}: {desc}")
    return "\n".join(lines)


def batches(ctx, reading):
    """The results calls of one paper: the sources the context says report results, in reading order, grouped up to
    MAX_NUMBERS_PER_CALL numbers and MAX_SOURCES_PER_CALL sources (a larger source alone); "text" with the last group.
    Each: [(name, key or "text", source or None, context entry)]."""
    by_name = {pr.source_name(k, s): (k, s) for k, s in reading["sources"].items()}
    items, text = [], None
    for e in ctx.get("sources") or []:
        if e.get("reports_results") != "yes":
            continue
        if e.get("source") == "text":
            text = ("text", "text", None, e)
        elif e.get("source") in by_name:
            k, s = by_name[e["source"]]
            items.append((e["source"], k, s, e))
    out, cur, n = [], [], 0
    for it in items:
        size = len(numeric_addresses(reading, it[1]))
        if cur and (n + size > MAX_NUMBERS_PER_CALL or len(cur) >= MAX_SOURCES_PER_CALL):
            out.append(cur)
            cur, n = [], 0
        cur.append(it)
        n += size
    if text:
        cur.append(text)
    if cur:
        out.append(cur)
    return out


def sources_text(batch):
    parts = []
    for name, key, s, e in batch:
        if key == "text":
            parts.append("- text: results stated in the running text, in NO table or figure. List ONLY such values (from "
                         "\"p<page>\" with the quote). A value the text repeats, rounds or summarises from a table or "
                         "figure is not listed. If the text gives a different number for a value of a table or figure, "
                         "do not list it; name the conflict in notes of the table's record if it is in this call, else in "
                         "missing.")
            continue
        covers = "; ".join(f"{k}: {', '.join(e.get(k) or []) or '-'}" for k in ("evaluations", "models", "metrics"))
        parts.append(f"- {name} ({s['kind']}, page{'s' if len(s['pages']) > 1 else ''} {', '.join(map(str, s['pages']))}; "
                     f"blocks {', '.join(s['blocks'])}): {s['caption']}\n  In your lists it covers {covers}.")
    return "\n".join(parts)


def batch_blocks(batch):
    return {b for _n, key, s, _e in batch if s for b in s["blocks"]}


# --- code: coverage, value checks, the extracted paper -----------------------------------------------------------------------
def numeric_addresses(reading, key):
    """The addresses of every number of a source: the table cells holding a value (cr.is_value: a number with no word),
    and the figures' printed values holding a digit."""
    if key == "text" or key not in reading["sources"]:
        return []
    out = []
    for addr in reading["sources"][key]["blocks"]:
        b = reading["blocks"][addr]
        if b["kind"] == "table":
            out += [f"{addr} r{i} c{j}" for i, row in enumerate(b["rows"], 1) for j, x in enumerate(row, 1)
                    if cr.is_value(x)]
        else:
            out += [f"{addr} v{i}" for i, v in enumerate(b["values"], 1) if re.search(r"\d", str(v.get("value", "")))]
    return out


def not_covered(records, reading, batch):
    """The numbers of the batch's sources that are in no record; and "text" when the batch has the source "text" (the
    context said the running text reports results) but no performance record comes from the text."""
    covered = {a for r in records for a in expand(r.get("from"))}
    out = [a for _n, key, _s, _e in batch for a in numeric_addresses(reading, key) if a not in covered]
    for _n, key, _s, e in batch:
        if key != "text":
            continue
        text_metrics = {r.get("metric") for r in records
                        if re.fullmatch(r"\s*p\d+\s*", str(r.get("from") or "")) and r.get("value_kind") == "performance"}
        if not text_metrics:
            out.append("text")           # planned text results, but no performance record from the text
        # a metric the context planned for the text, with no result from the text
        out += [f"text metric: {m}" for m in (e.get("metrics") or []) if m not in text_metrics]
    return out


def coverage_message(missing):
    cells = [a for a in missing if a != "text" and not a.startswith("text metric: ")]
    parts = []
    if cells:
        parts.append("These cells and printed values of the sources hold numbers but are in none of your records: "
                     + ", ".join(cells[:300]) + ". Give records for THESE numbers: results, or their kind if they are "
                     "not results.")
    if "text" in missing:
        parts.append("Your lists say the running text reports results, but no record comes from the text. Give the "
                     "results stated only in the running text (from \"p<page>\" with the quote), or say in missing why "
                     "there are none.")
    planned = [a.split(": ", 1)[1] for a in missing if a.startswith("text metric: ")]
    if planned:
        parts.append("Your lists say the running text reports results of these metrics, but no text record has them: "
                     + "; ".join(planned) + ". Give those results stated only in the running text (from \"p<page>\" "
                     "with the quote), or say in missing why there are none.")
    return "\n\n" + " ".join(parts) + " Reply with the same JSON format, with these records only."


def resolve_repeats(records):
    """is_result for every record: a performance value is a result, unless it repeats (same number) a value that is
    itself kept as a result, directly or through a chain of repeats (Table 8 repeats Table 7, which repeats Table 3:
    both copies go, Table 3 stays). Values that name each other in a cycle keep one: the table cell before a figure
    value, else the first. A repeat of a value that is no result of this extraction is kept as a result."""
    by_from = {}
    for i, r in enumerate(records):
        by_from.setdefault(str(r.get("from") or "").strip(), []).append(i)
    perf = [r.get("value_kind") == "performance" for r in records]
    drop = [perf[i] and bool(r.get("repeats")) and bool(r.get("repeat_agrees")) for i, r in enumerate(records)]

    def targets(i):
        return [j for j in by_from.get(str(records[i].get("repeats") or "").strip(), []) if perf[j] and j != i]

    def chain(i):
        """('kept', members) if following the repeats reaches a value that is no repeat; ('none', ...) if the chain
        ends in no result; ('cycle', members) if it comes back."""
        seen, cur = [i], i
        while True:
            ts = targets(cur)
            if not ts:
                return "none", seen
            if any(not drop[j] for j in ts):
                return "kept", seen
            nxt = ts[0]
            if nxt in seen:
                return "cycle", seen
            seen.append(nxt)
            cur = nxt
    for i in range(len(records)):
        if not drop[i]:
            continue
        kind, members = chain(i)
        if kind == "none":                  # it repeats nothing that is a result: keep it
            drop[i] = False
        elif kind == "cycle":               # a cycle: keep the preferred one of it
            keep = min(members, key=lambda k: (not str(records[k].get("from", "")).startswith("T"), k))
            drop[keep] = False
    for i, r in enumerate(records):
        r["is_result"] = perf[i] and not drop[i]


def grounded(value, text):
    if value is None or text is None:
        return False
    nums = [float(x) for x in c.numbers(text).elements() if re.fullmatch(r"\d+(?:\.\d+)?", x)]
    return any(abs(abs(float(value)) - n) < 1e-9 for n in nums)


def extracted_paper(pid, reader, reading, ctx, calls, fields):
    """The extracted paper of one AI as one JSON object: the context's tables, the results (every record, with the
    code's additions: source, page, printed, value_found_in_cell), the sources, and the checks."""
    names = list_names(ctx)
    sources_of = {b: pr.source_name(k, s) for k, s in reading["sources"].items() for b in s["blocks"]}
    records, uncovered = [], []
    for call in calls:
        for r in call["records"]:
            r = dict(r)
            at = str(r.get("from") or "").strip()
            page_m = re.fullmatch(r"p(\d+)", at)
            if page_m:
                page = int(page_m.group(1))
                q = r.get("quote") or ""
                # the quoted sentence may run across a page break: on to the next page, on to the page after a page of
                # only a table or figure, or from the end of the page before (the AI names the page of the number)
                # (the page's text, and its tables' and figures' captions and notes: a value printed in a footnote)
                # (the running texts of the span joined first, so a sentence across the break stays whole; the notes
                # after them)
                texts = {p: a.get("text") or "" for p, a, _ in reading["pages"]}
                notes = {p: " ".join(str(b.get(k) or "") for b in (a.get("tables") or []) + (a.get("figures") or [])
                                     for k in ("caption", "notes")) for p, a, _ in reading["pages"]}
                spans = ((page, page + 1), (page - 1, page), (page, page + 2))
                r["source"], r["page"], r["printed"] = "text", page, q

                def found(span):
                    t = " ".join([texts.get(x, "") for x in span] + [notes.get(x, "") for x in span])
                    f = ai_output.quote_found(q, t)
                    return ai_output.quote_found(q, t, min_chars=6) if f is None else f   # a short quote: "species (98.6%)"
                r["value_found_in_cell"] = bool(q) and grounded(r.get("value"), q) and any(found(sp) for sp in spans)
            else:
                cells = expand(at)
                b = cells[0].split()[0] if cells else None
                r["source"] = sources_of.get(b)
                r["page"] = reading["blocks"][b]["page"] if b in reading["blocks"] else None
                r["printed"] = pr.cell(reading, at) if len(cells) == 1 else f"({len(cells)} cells)"
                r["value_found_in_cell"] = grounded(r.get("value"), r["printed"]) if len(cells) == 1 else None
            rep = str(r.get("repeats") or "").strip()
            r["repeats"] = rep
            if rep:      # a repeat of a value printed elsewhere: one record is kept; the two numbers must agree
                other = pr.cell(reading, rep)
                r["repeats_printed"] = other
                r["repeat_agrees"] = grounded(r.get("value"), other)
            # a repeat is dropped only if it prints the same number; if the numbers differ, both are kept as results
            # and flagged (two figures can print different values for the same setup)
            records.append(r)
        uncovered += call["not_covered"]
    resolve_repeats(records)
    undefined = sorted({f"{k}: {r.get(k)}" for r in records if r["is_result"] for k, t in
                        (("evaluation", "evaluations"), ("model", "models"), ("metric", "metrics"))
                        if r.get(k) not in names[t]})
    return {"paper_id": pid, "reader": reader, "fields_version": fields["version"],
            "pages_from": {str(p): run for p, _a, run in reading["pages"]},
            **{t: ctx.get(t) for t in CONTEXT_TABLES if t != "comparisons"},
            "comparisons": comparisons_made(ctx, records),
            "comparisons_as_given": ctx.get("comparisons"),
            "results": records,
            "sources": ctx.get("sources"),
            "notes": ctx.get("notes", ""),
            "checks": {"results": sum(r["is_result"] for r in records),
                       "results_value_found_in_cell": sum(bool(r["value_found_in_cell"]) for r in records if r["is_result"]),
                       "numbers_not_covered": uncovered,
                       "names_not_in_lists": undefined,
                       "repeats_that_disagree": [[r["from"], r.get("value"), r["repeats"], r.get("repeats_printed")]
                                                 for r in records if r.get("repeats") and not r.get("repeat_agrees")],
                       "quotes_not_found": quote_problems(ctx, reading),
                       "missing_records_named": [m for call in calls for m in [call.get("missing")] if m]}}


def n_differences(c):
    return len([x for x in str(c.get("differences") or "").split(";") if x.strip()])


def comparisons_made(ctx, records):
    """The comparisons of the extracted paper: those the AI listed one by one, and, for each factorial record ("vary"),
    every pair of models whose "factors" differ only in that factor (baseline level vs each other level), on every
    evaluation both have results on. Each gets one_factor: "yes" with one difference, "no" with more (None if the AI
    gave none). A listed comparison with the same two sides as a factorial pair (either way round) is left out."""
    factors = {m["name"]: {k: str(v) for k, v in (m.get("factors") or {}).items()}
               for m in ctx.get("models") or [] if isinstance(m.get("factors"), dict)}
    evals_of = {}
    for r in records:
        if r.get("is_result"):
            evals_of.setdefault(r.get("model"), set()).add(r.get("evaluation"))
    out = []
    for c in ctx.get("comparisons") or []:
        v = c.get("vary")
        if not isinstance(v, dict):
            n = n_differences(c)
            out.append({**c, "one_factor": "yes" if n == 1 else "no" if n > 1 else None})
            continue
        f, base = v.get("factor"), str(v.get("baseline"))
        others = [str(x) for x in v.get("levels") or []]
        novel = {str(x) for x in v.get("novel_levels") or []}
        order = [base] + [x for x in others if x != base]
        # the models that differ only in this factor, grouped by their other factors; in each group the baseline
        # level, or, where the group lacks it (e.g. a level that exists for one task only), its first level present
        groups = {}
        for name, fx in factors.items():
            if fx.get(f) in order:
                rest = tuple(sorted((k, x) for k, x in fx.items() if k != f))
                groups.setdefault(rest, {}).setdefault(fx.get(f), []).append(name)
        # the AI's own differences for the factor: more than one item means that something else changes too (e.g.
        # the training-set size with the training data): kept, and the pair is not one-factor
        ai_items = [x.strip() for x in str(c.get("differences") or "").split(";") if x.strip()]
        for by_level in groups.values():
            present = [lv for lv in order if lv in by_level]
            if len(present) < 2:
                continue
            b_level = present[0]
            for lv in present[1:]:
                diffs = f"{f}: {b_level} -> {lv}" + ("; " + "; ".join(ai_items) if len(ai_items) > 1 else "")
                for bm in by_level[b_level]:
                    for cm in by_level[lv]:
                        for e in sorted(evals_of.get(bm, set()) & evals_of.get(cm, set())):
                            out.append({**{k: x for k, x in c.items() if k != "vary"},
                                        "baseline_model": bm, "baseline_evaluation": e, "baseline_subgroup": None,
                                        "comparison_model": cm, "comparison_evaluation": e, "comparison_subgroup": None,
                                        "differences": diffs, "one_factor": "yes" if len(ai_items) <= 1 else "no",
                                        **({"novelty_flag": "yes" if lv in novel or b_level in novel else "no"}
                                           if novel else {}),
                                        "made_by_code": f"factorial: {f}"})
    # a comparison the AI listed one by one that a factorial record also makes (the same two sides, either way round)
    # is the same comparison twice: the code-made pair is kept (it follows the factor's coding), the listed one dropped
    side = lambda c, s: (c.get(f"{s}_model"), c.get(f"{s}_evaluation"), c.get(f"{s}_subgroup") or None)   # noqa: E731
    made = {(side(c, "baseline"), side(c, "comparison")) for c in out if c.get("made_by_code")}
    return [c for c in out if c.get("made_by_code") or ((side(c, "baseline"), side(c, "comparison")) not in made
                                                         and (side(c, "comparison"), side(c, "baseline")) not in made)]


def quote_problems(ctx, reading):
    text = reading["text"]
    bad = []
    for k, e in (ctx.get("study") or {}).items():
        q = (e or {}).get("quote") if isinstance(e, dict) else ""
        if q and not ai_output.quote_found(q, text):
            bad.append([f"study.{k}", q])
    for t in LISTS:
        for i, r in enumerate(ctx.get(t) or [], 1):
            q = r.get("quote") or ""
            if q and not ai_output.quote_found(q, text):
                bad.append([f"{t} {r.get('name') or i}", q])
    return bad


def dumps(x):
    return json.dumps(x, ensure_ascii=False, indent=1)
