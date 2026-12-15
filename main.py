"""The Auto Systematic Review pipeline: every step, from the command line.

The plan:
  stage 1  search (stub, not built yet)
  stage 2  title/abstract screening (stub, not built yet)
  stage 3  full-text screening (helpers/screening/, as built and run on 26-27 Nov 2026): both AIs screen every PDF
           independently; a person decides where they differ, and on a random sample; the included PDFs are copied
           for stage 4
  stage 4  extraction (agreed 5 Dec 2026): each page is read from its image by both AIs separately (pass 1), and the
           data are then extracted from what each AI wrote down (pass 2):
    step 0  conversion (code): the page texts, and which pages go to the AIs (the reference list cut, and the content
            after it kept)
    step 1  page reading (AI, pass 1): every page step 0 sends, rendered as an image, read by A and by B separately
            compare (code): where the two readings of a page differ, and which one the page's text layer supports
    step 2  data extraction (AI, pass 2): from each AI's OWN reading, into the structured format of the field list
            (input/settings/extraction_fields.toml v4.4), with names instead of ids (helpers/extraction/extraction.py):
            call 1 the study, evaluations, models, metrics (each once, under a name), comparisons, and which tables and
            figures report results (input/prompts/context.md); call 2, per group of tables and figures, every number with
            what it is and where it is (input/prompts/results.md). Code checks names, values against their cells, coverage.
    step 3  merge (code, no AI): A's and B's extracted papers into one merged.json per paper (helpers/extraction/merge.py): results
            paired by the printed value they come from, records through the results they share, every field compared,
            code flags; then ids (merged_ids.json) and the checking workbook for the person (helpers/extraction/checking_sheet.py)
            the person: decides every row of 3_merge/checking.xlsx (or 3_merge/decisions/*.csv)
            finalize (code): the decisions applied, the final workbook 4_final/extraction_final.xlsx
            (helpers/extraction/finalize.py, final_tables.py); check (code): what every final workbook must pass (helpers/extraction/test_final.py)

Folder layout (all relative to this file):
  main.py             this file: the logic of each extraction step, and the command line of every stage
  eda_extracted_data.ipynb  the EDA notebook: the review's tables and figures from the final workbook
  input/              everything a person provides:
    pdfs/             the papers, <PaperID>.pdf
    prompts/          the prompts, one .md file per AI step: page_reading, context, results (extraction);
                      screening_prompt, tiab_screening_prompt (screening)
    settings/         config.toml (all settings), extraction_fields.toml (the field list), paper_sets.toml (the paper
                      sets), screening_criteria.toml, screening_output.schema.json, search_strategy.toml, prices.toml
  helpers/            the code: the shared modules (settings_loader.py, review_settings.py, llm_client.py: the API
                      client, ai_output.py, run_log.py, sheets.py, cost_report.py)
  helpers/extraction/ stage 4: the extraction's code, one module per step or role
  helpers/screening/  stages 1-3: the screening code and the stubs
  output/             everything the code makes, for the full run: screening/ (stage 3), extraction/ (stage 4: every
                      included paper; one folder per step: 0_conversion/, 1_page_reading/, 2_extraction/, 3_merge/,
                      4_final/), eda/ (the EDA notebook's tables and figures); a paper set's run: the same folders
                      under output/<set>/
API keys are read only from the local .env file in this folder.

Run (from this folder, with its .venv):
  .venv/bin/python main.py screening screen|finalize|validate [--set SET] [options]   stage 3 (main.py screening --help)
  .venv/bin/python main.py search | tiab                                      stages 1-2 (stubs)
  .venv/bin/python main.py step0      [--set SET]
  .venv/bin/python main.py step1      [--set SET] [--plan] [--dpi 200] [--workers 10] [--run NAME] [PaperID[:page,page] ...]
  .venv/bin/python main.py compare    [--set SET] [--run NAME]
  .venv/bin/python main.py step2      [--set SET] [--plan] [--workers 10] [PaperID ...]
  .venv/bin/python main.py reassemble [--set SET] [PaperID ...]       step 2 from the saved answers, no AI
  .venv/bin/python main.py step3      [--set SET] [PaperID ...]
  .venv/bin/python main.py finalize   [--set SET]
  .venv/bin/python main.py check      [--set SET]
  .venv/bin/python main.py cost                                          the AI calls of every run, priced
  --set SET  a paper set: every stage runs on the papers listed for it in input/settings/paper_sets.toml, with
             every output under output/<SET>/ (e.g. --set test: output/test/screening/, output/test/extraction/);
             without it, the full run (every PDF in input/pdfs/ -> output/screening/, output/extraction/)
  --plan     (steps 1 and 2) how many calls would be sent and how many saved answers reused; nothing is sent
A saved answer is reused when it was asked with the same prompt and model, so a rerun pays only for what changed;
after a code change, use reassemble (not step2) to rebuild step 2 without AI calls.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "helpers" / "screening"))    # stages 1-3 (screening), as they were
sys.path.insert(0, str(ROOT / "helpers" / "extraction"))   # stage 4 (extraction)
sys.path.insert(0, str(ROOT / "helpers"))                  # shared: settings, the API client, sheets, logs


def _paper_set(argv):
    """The value of --set on the command line (read before the helpers are imported: they fix their folders then)."""
    for i, a in enumerate(argv):
        if a == "--set" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--set="):
            return a.split("=", 1)[1]
    return None


if __name__ == "__main__" and _paper_set(sys.argv[1:]):
    os.environ["PAPER_SET"] = _paper_set(sys.argv[1:])

import pymupdf  # noqa: E402
import ai_output  # noqa: E402       (helpers/ai_output.py: reads a JSON answer)
import compare_readings  # noqa: E402  (helpers/extraction/compare_readings.py: where the two readings of a page differ)
import extraction as ex  # noqa: E402  (helpers/extraction/extraction.py: step 2's answer formats, checks and results)
import fields as fl  # noqa: E402  (helpers/extraction/fields.py: the field list, input/settings/extraction_fields.toml)
import merge  # noqa: E402  (helpers/extraction/merge.py: step 3, the merge of A and B)
import ids as idmod  # noqa: E402  (helpers/extraction/ids.py: step 3, the ids of the merged data)
import checking_sheet  # noqa: E402  (helpers/extraction/checking_sheet.py: step 3, the checking workbook)
import finalize as fin  # noqa: E402  (helpers/extraction/finalize.py: step 3, the decisions applied, the final workbook)
import paper_reading as pr  # noqa: E402  (helpers/extraction/paper_reading.py: an AI's reading as step 2's input, with addresses)
import llm_client  # noqa: E402      (helpers/llm_client.py: the API client, with retries, streaming and logging)
import page_text as p2t  # noqa: E402  (helpers/extraction/page_text.py: step 0, the page texts and the reference cut)
import review_settings as rs  # noqa: E402  (the two AI readers and the settings, from input/settings/config.toml)

import paths  # noqa: E402  (helpers/extraction/paths.py: the paper set: the PDFs and the output folder)
PDF_DIR = paths.PDFS
OUT = paths.OUT
PROMPTS = ROOT / "input" / "prompts"
X = rs.section("extraction")


# --- step 0: conversion (code) ----------------------------------------------------------------------------------------
def step0_conversion():
    """Step 0: from every PDF of the set, the page texts and the pages the AIs read (helpers/extraction/page_text.py): the
    reference list is cut, the content after it is kept, a page that is only a picture is read too.

    Writes to <output>/0_conversion/:
      <id>.json   each page's text (for the code checks of what the AIs read), the reference list (where it starts, the
                  stretches cut, why the content after it is kept), pages_to_read;
      <id>.md     the same text for a person, with markers where the AIs' text pauses, continues or ends;
      summary.csv one row per page (characters, read by the AIs, the reference list); summary.md one row per paper."""
    out = OUT / "0_conversion"
    out.mkdir(parents=True, exist_ok=True)
    page_rows, paper_lines = [], []
    if not paths.paper_ids():
        sys.exit(f"ERROR: no PDF in {PDF_DIR}: screening has not included any paper yet (main.py screening screen, "
                 f"then finalize{' --set ' + paths.SET if paths.SET else ''})")
    for pid in paths.paper_ids():
        pdf = PDF_DIR / f"{pid}.pdf"
        paper = p2t.convert_pdf(pdf, pid)
        p2t.save_paper(paper, out)
        read = set(paper["pages_to_read"])
        removed = p2t.removed_intervals(paper)
        rs_ = paper["references_start"]
        for pg in paper["pages"]:
            n = pg["page"]
            cut = removed.get(n, [])
            part = ("all of the page's text" if cut and sum(b - a for a, b in cut) >= len(pg["text"])
                    else "part of the page" if cut else "")
            page_rows.append({"paper_id": pid, "page": n, "chars": pg["n_chars"],
                              "read_by_the_ais": "yes" if n in read else "no (only reference entries)",
                              "reference_heading_here": "yes" if rs_.get("page") == n else "",
                              "reference_entries_cut": part})
        end = paper.get("references_end")
        if paper["references_cut"] and end:
            refs = (f"cut from page {rs_['page']} ('{rs_['heading']}') in {len(paper['references_cuts'])} stretch(es); "
                    f"the text after it is kept ({end['why']})")
        elif paper["references_cut"]:
            refs = f"cut from page {rs_['page']} ('{rs_['heading']}') to the end"
        else:
            refs = "kept: " + "; ".join(paper["references_kept_because"])
        paper_lines.append(f"| {pid} | {paper['n_pages']} | {len(read)} | {refs} |")
        print(f"{pid}: {paper['n_pages']} pages, {len(read)} read by the AIs; references {refs[:60]}")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(page_rows[0]))
        w.writeheader()
        w.writerows(page_rows)
    (out / "summary.md").write_text(
        "# Step 0: conversion\n\nOne row per paper; the per-page detail is in summary.csv, the text in <id>.md.\n\n"
        "| Paper | Pages | Pages the AIs read | Reference list |\n|---|---|---|---|\n" + "\n".join(paper_lines) + "\n",
        encoding="utf-8")
    return out


# --- step 1: page reading (AI, pass 1) ------------------------------------------------------------------------------
PAGE_READING_PROMPT = PROMPTS / "page_reading.md"
DEFAULT_DPI = X["page_image_dpi"]          # input/settings/config.toml [extraction]: 200 dpi (agreed 5 Dec 2026)
MAX_LONG_EDGE = X["max_image_long_edge"]   # Claude's largest image edge; a larger page image is scaled down to it
WORKERS = X["parallel_calls"]              # AI calls at the same time (steps 1 and 2)


MAX_IMAGE_BYTES = 4_500_000   # the providers accept images up to 5 MB: a page whose PNG is larger is rendered smaller


def render_page(pdf_path, page_no, dpi):
    """PNG bytes, width and height of one PDF page at `dpi` (scaled down if its long edge would exceed MAX_LONG_EDGE,
    and, for a page whose PNG would exceed MAX_IMAGE_BYTES, e.g. a full-page photograph, until it does not)."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_no - 1]
        zoom = dpi / 72
        long_edge = max(page.rect.width, page.rect.height) * zoom
        if long_edge > MAX_LONG_EDGE:
            zoom *= MAX_LONG_EDGE / long_edge
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        png = pix.tobytes("png")
        while len(png) > MAX_IMAGE_BYTES and zoom > 0.5:
            zoom *= 0.85 * (MAX_IMAGE_BYTES / len(png)) ** 0.5
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
            png = pix.tobytes("png")
        return png, pix.width, pix.height


def prompt_fingerprint(system):
    return hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]


def saved_answer(path, prompt_sha, model):
    """The answer saved at `path`, if it can be reused: it holds an answer, asked with the same prompt and model. Else None."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("answer") is not None and saved.get("prompt_sha") == prompt_sha and saved.get("model") == model:
            return saved
    return None


def show_plan(plan, what):
    """Print a plan: per AI, the calls that would be sent and the saved answers that would be reused."""
    for name in ("A", "B"):
        n = Counter(action for action, reader, *_ in plan if reader == name)
        print(f"  {what}, AI {name}: send {n['send']}, reuse a saved answer {n['reuse']}")
    return plan


def read_page(reviewer, system, user_t, pid, page_no, n_pages, png, size, out_dir, log):
    """One AI reads one page image. Saved as out_dir/<A|B>_p<n>.json (the answer, or the problem; the calls with their
    tokens; the prompt's fingerprint). A saved answer is reused only if it was read with the same prompt and model.
    One correction call if the answer is not valid JSON."""
    path = out_dir / f"{reviewer['name']}_p{page_no}.json"
    fp = prompt_fingerprint(system)
    saved = saved_answer(path, fp, reviewer["model"])
    if saved:
        return saved
    user = rs.fill_prompt(user_t, {"page": page_no, "n_pages": n_pages, "paper_id": pid})
    info = [{"page": page_no, "width": size[0], "height": size[1]}]
    t0 = time.monotonic()
    res = llm_client.call_model(reviewer, system, user, stage="extraction", paper_id=pid, images=[png], log_path=log,
                                image_info=info)
    calls = [{"ok": res.ok, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
              "stop": res.stop_reason, "error": res.error}]
    answer, problem = None, "" if res.ok else res.error
    if res.ok:
        try:
            answer = ai_output.extract_json(res.text)
        except ValueError as e:
            problem = str(e)
            res2 = llm_client.call_model(reviewer, system, user + f"\n\nYour previous answer could not be read as JSON "
                                         f"({problem[:200]}). Reply with the JSON object only.", stage="extraction",
                                         paper_id=pid, purpose="format_retry", images=[png], log_path=log, image_info=info)
            calls.append({"ok": res2.ok, "input_tokens": res2.input_tokens, "output_tokens": res2.output_tokens,
                          "stop": res2.stop_reason, "error": res2.error})
            if res2.ok:
                try:
                    answer, problem = ai_output.extract_json(res2.text), ""
                except ValueError as e2:
                    problem = str(e2)
    saved = {"paper_id": pid, "page": page_no, "reviewer": reviewer["name"], "model": reviewer["model"],
             "prompt_sha": fp, "image_px": list(size), "answer": answer, "problem": problem, "calls": calls,
             "seconds": round(time.monotonic() - t0, 1)}
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


def step1_page_reading(papers=None, dpi=DEFAULT_DPI, workers=WORKERS, run=None, plan_only=False):
    """Step 1 (pass 1): every page that step 0 sends, rendered at `dpi`, is read by AI A (Claude) and AI B (GPT),
    each separately and alone (one call per page and AI), with input/prompts/page_reading.md. Real AI calls.

    papers: paper ids (default: every PDF of the set); "R04567:7,8" reads only those pages.
    run: the run folder's name (default "<dpi>dpi"), e.g. a re-read of some pages with a changed prompt, kept apart
    from the run it is compared with.
    Writes to <output>/1_page_reading/<run>/<paper>/:
      <A|B>_p<n>.json   one page as one AI read it (text, tables with rows and cells, figures with their printed values,
                        equations, what could not be read), with the tokens and time of the call;
      <A|B>_paper.json  the pages of the paper in order (what step 2 will read);
    and every API call to <output>/1_page_reading/api_calls.jsonl. Check with helpers/extraction/check_step1.py.
    plan_only: nothing is sent or written; returns [(send | reuse, AI, paper, page)] and prints the counts."""
    system, user_t = rs.split_prompt(PAGE_READING_PROMPT.read_text(encoding="utf-8"))
    revs = rs.reviewers()
    if plan_only:
        plan = []
        for arg in papers or paths.paper_ids():
            pid, _, only = arg.partition(":")
            paper = json.loads((OUT / "0_conversion" / f"{pid}.json").read_text(encoding="utf-8"))
            for n in ([int(x) for x in only.split(",")] if only else paper["pages_to_read"]):
                for name in ("A", "B"):
                    path = OUT / "1_page_reading" / (run or f"{dpi}dpi") / pid / f"{name}_p{n}.json"
                    reuse = saved_answer(path, prompt_fingerprint(system), revs[name]["model"])
                    plan.append(("reuse" if reuse else "send", name, pid, n))
        return show_plan(plan, "step 1 (page readings)")
    problems = llm_client.credentials_problems(revs)
    if problems:
        sys.exit("ERROR: " + "; ".join(problems))
    out_root = OUT / "1_page_reading"
    log = out_root / "api_calls.jsonl"
    jobs, by_paper = [], {}
    for arg in papers or paths.paper_ids():
        pid, _, only = arg.partition(":")
        paper = json.loads((OUT / "0_conversion" / f"{pid}.json").read_text(encoding="utf-8"))
        pages = [int(x) for x in only.split(",")] if only else paper["pages_to_read"]
        out_dir = out_root / (run or f"{dpi}dpi") / pid
        out_dir.mkdir(parents=True, exist_ok=True)
        by_paper[pid] = (out_dir, pages)
        for n in pages:
            png, w, h = render_page(PDF_DIR / f"{pid}.pdf", n, dpi)
            for name in ("A", "B"):
                jobs.append((revs[name], system, user_t, pid, n, paper["n_pages"], png, (w, h), out_dir, log))
    print(f"{len(jobs)} calls ({len(jobs) // 2} pages x 2 AIs) at {dpi} dpi")
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda j: read_page(*j), jobs))
    for pid, (out_dir, _) in by_paper.items():   # the paper as each AI read it: every page saved so far, in order
        paper = json.loads((OUT / "0_conversion" / f"{pid}.json").read_text(encoding="utf-8"))
        wanted = paper["pages_to_read"]
        for name in ("A", "B"):
            saved = sorted((json.loads(f.read_text(encoding="utf-8")) for f in out_dir.glob(f"{name}_p*.json")
                            if re.fullmatch(rf"{name}_p\d+\.json", f.name)), key=lambda d: d["page"])
            (out_dir / f"{name}_paper.json").write_text(json.dumps(
                {"paper_id": pid, "reader": name, "dpi": dpi, "prompt_sha": prompt_fingerprint(system),
                 "pages_not_read_yet": [n for n in wanted if n not in {d["page"] for d in saved}],
                 "pages": [{"page": d["page"], **(d["answer"] or {"problem": d["problem"]})} for d in saved]},
                ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [(r["paper_id"], r["page"], r["reviewer"], r["problem"][:80]) for r in results if r["answer"] is None]
    print(f"done in {time.monotonic() - t0:.0f} s; {len(results) - len(bad)} answers, {len(bad)} without a usable answer: "
          f"{bad[:10]}")
    return out_root


def compare_step1(run=None, dpi=DEFAULT_DPI):
    """After step 1 (code, no AI): for every page both AIs read, where their readings differ (helpers/extraction/compare_readings.py):
    cells with different numbers, rows only one reading has, the same values under different labels, figure values only
    one lists, and which reading the page's text layer supports. The AI checkers' page-by-page check of step 1 on the test
    set (5 Dec 2026) found every value error as such a difference.

    Writes to <output>/1_page_reading/<run>/: comparison.json ({paper: {page: [flags]}}) and comparison.md."""
    rdir = OUT / "1_page_reading" / (run or f"{dpi}dpi")
    result = {}
    for pdir in sorted(p for p in rdir.glob("R*") if p.is_dir()):
        pages = compare_readings.compare_paper(pdir.name, rdir.name)
        result[pdir.name] = {str(k): v for k, v in pages.items()}
    (rdir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (rdir / "comparison.md").write_text(compare_readings.summary_md(rdir.name, result), encoding="utf-8")
    return rdir / "comparison.md"


# --- step 2: data extraction (AI, pass 2) --------------------------------------------------------------------------
CONTEXT_PROMPT = PROMPTS / "context.md"
RESULTS_PROMPT = PROMPTS / "results.md"
STEP2 = OUT / "2_extraction"


def ai_answer(reviewer, system, user, pid, path, check, log, purpose="initial", plan=None):
    """One AI call whose answer is a JSON object, saved to `path` (reused if saved for the same prompt and model).
    check(answer) lists the problems that make an answer unusable; if there are any, one correction call names them, and
    the answer with fewer problems is kept. Saved: the answer, its problems, the calls with their tokens.
    plan: a list: nothing is sent; (send | reuse, AI, paper, file) is added to it, and a call to send gives no answer."""
    fp = rs.prompt_sha256(system, user)
    saved = saved_answer(path, fp, reviewer["model"])
    if plan is not None:
        plan.append(("reuse" if saved else "send", reviewer["name"], pid, path.name))
        return saved or {"answer": None, "problems": ["not sent (plan only)"], "calls": []}
    if saved:
        return saved
    t0 = time.monotonic()
    calls, answer, problems = [], None, ["no answer"]
    for attempt in (1, 2):
        u = user if attempt == 1 else (user + "\n\nYour previous answer could not be used, because:\n- " +
                                       "\n- ".join(problems[:30]) + "\nReply with the whole corrected JSON object only.")
        res = llm_client.call_model(reviewer, system, u, stage="extraction", paper_id=pid, log_path=log,
                                    purpose=purpose if attempt == 1 else "format_retry")
        calls.append({"ok": res.ok, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                      "stop": res.stop_reason, "error": res.error})
        if not res.ok:
            problems = [res.error or "the call failed"]
            continue
        try:
            a = ai_output.extract_json(res.text)
            p = check(a)
        except ValueError as e:
            a, p = None, [str(e)[:300]]
        if a is not None and (answer is None or len(p) < len(problems)):
            answer, problems = a, p
        elif answer is None:
            problems = p
        if not problems:
            break
    saved = {"paper_id": pid, "reviewer": reviewer["name"], "model": reviewer["model"], "prompt_sha": fp,
             "answer": answer, "problems": problems, "calls": calls, "seconds": round(time.monotonic() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


def step2_extraction(papers=None, workers=WORKERS, plan_only=False):
    """Step 2 (pass 2), the data extraction: for each paper and AI, from the AI's OWN reading (helpers/extraction/paper_reading.py),
    in the structured format of the field list (input/settings/extraction_fields.toml v4.4), with names instead of ids (step 3
    gives the ids and builds the sheets). Real AI calls, except where a saved answer is reused (same prompt and model).
      call 1 (input/prompts/context.md): the study record, evaluations, models, metrics (each once, under a name),
             comparisons, and which tables and figures report results;
      call 2 (input/prompts/results.md), per group of sources with results: every number as a record (a result with its
             evaluation, model and metric by name; or another number with its kind), with where it is ("from");
             if numbers of the sources are in no record, one re-ask for those numbers only.
    Writes to <output>/2_extraction/<paper>/:
      <A|B>_context.json, <A|B>_results/<n>.json (and <n>_coverage.json)   the calls, with their answers;
      <A|B>_extracted.json   the extracted paper: study, evaluations, models, metrics, comparisons, results (each with
                             the code's additions: source, page, printed, value_found_in_cell, is_result), sources, checks;
    and every API call to <output>/2_extraction/api_calls.jsonl.
    plan_only: nothing is sent or written; returns [(send | reuse, AI, paper, answer file)] and prints the counts. Call
    2's prompts are made from call 1's answer, so they are known only where call 1's answer is saved."""
    fields = fl.load_fields()
    revs = rs.reviewers()
    problems = llm_client.credentials_problems(revs)
    if problems and not plan_only:
        sys.exit("ERROR: " + "; ".join(problems))
    plan = [] if plan_only else None
    log = STEP2 / "api_calls.jsonl"
    c_sys_t, c_user_t = rs.split_prompt(CONTEXT_PROMPT.read_text(encoding="utf-8"))
    r_sys_t, r_user_t = rs.split_prompt(RESULTS_PROMPT.read_text(encoding="utf-8"))
    common = {"review_title": fields["title"], "fields_version": fields["version"],
              "general_rules": fields["general_rules"]}
    c_system = rs.fill_prompt(c_sys_t, {**common, "fields": fl.render_fields(fields, ex.CONTEXT_TABLES)})
    papers = papers or paths.paper_ids()
    jobs = [(pid, name) for pid in papers for name in ("A", "B")]
    readings = {(pid, name): pr.build(pid, name) for pid, name in jobs}

    def context(job):
        pid, name = job
        rd = readings[job]
        names = [pr.source_name(k, s) for k, s in rd["sources"].items()]
        user = rs.fill_prompt(c_user_t, {"paper_id": pid, "paper_reading": rd["text"],
                                         "sources": pr.sources_text(rd["sources"]),
                                         "answer_format": ex.context_format(fields)})
        return ai_answer(revs[name], c_system, user, pid, STEP2 / pid / f"{name}_context.json",
                         lambda a: ex.check_context(a, fields, names), log, plan=plan)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        contexts = dict(zip(jobs, pool.map(context, jobs)))
    print(f"call 1 (context): {sum(c['answer'] is not None for c in contexts.values())} of {len(jobs)} usable "
          f"({time.monotonic() - t0:.0f} s)")

    batches_of = {job: ex.batches(contexts[job]["answer"], readings[job]) for job in jobs if contexts[job]["answer"]}
    plan_jobs = set(batches_of)

    def results(item):
        (pid, name), i, batch = item
        rd, ctx = readings[(pid, name)], contexts[(pid, name)]["answer"]
        system = rs.fill_prompt(r_sys_t, {**common, "paper_id": pid, "paper_reading": rd["text"],
                                          "fields": fl.render_fields(fields, ("results",))})
        user = rs.fill_prompt(r_user_t, {"lists": ex.lists_text(ctx), "sources": ex.sources_text(batch),
                                         "answer_format": ex.results_format(fields)})
        blocks = ex.batch_blocks(batch)
        check = lambda a: ex.check_results(a, fields, ctx, blocks)   # noqa: E731
        out = STEP2 / pid / f"{name}_results"
        first = ai_answer(revs[name], system, user, pid, out / f"{i}.json", check, log, plan=plan)
        records = list((first["answer"] or {}).get("records") or [])
        missing = ex.not_covered(records, rd, batch)
        calls = list(first["calls"])
        if not missing and plan is None and (out / f"{i}_coverage.json").exists():
            (out / f"{i}_coverage.json").unlink()   # the re-ask of an earlier answer: this answer needs none
        if missing and first["answer"] is not None:
            again = ai_answer(revs[name], system, user + ex.coverage_message(missing), pid, out / f"{i}_coverage.json",
                              check, log, purpose="coverage_retry", plan=plan)
            records += list((again["answer"] or {}).get("records") or [])
            calls += again["calls"]
            missing = ex.not_covered(records, rd, batch)
        return {"job": (pid, name), "i": i, "records": records, "not_covered": missing, "calls": calls,
                "missing": (first["answer"] or {}).get("missing", ""), "usable": first["answer"] is not None}

    items = [(job, i, b) for job, bs in batches_of.items() for i, b in enumerate(bs, 1)]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:   # the first call of each paper and AI writes the cache
        done = list(pool.map(results, [it for it in items if it[1] == 1]))
        done += list(pool.map(results, [it for it in items if it[1] > 1]))
    print(f"call 2 (results): {sum(d['usable'] for d in done)} of {len(done)} usable ({time.monotonic() - t0:.0f} s)")
    if plan is not None:
        unknown = [job for job in jobs if job not in plan_jobs]
        if unknown:
            print(f"  (call 2 of {len(unknown)} paper x AI jobs is known only once their call 1 is answered: "
                  f"{', '.join(f'{p} {n}' for p, n in unknown[:10])}{' ...' if len(unknown) > 10 else ''})")
        return show_plan(plan, "step 2 (calls 1 and 2, and the coverage re-asks)")

    for job in batches_of:
        pid, name = job
        calls = sorted((d for d in done if d["job"] == job), key=lambda d: d["i"])
        paper = ex.extracted_paper(pid, name, readings[job], contexts[job]["answer"], calls, fields)
        paper["checks"]["context_problems"] = contexts[job]["problems"]
        (STEP2 / pid / f"{name}_extracted.json").write_text(ex.dumps(paper), encoding="utf-8")
        ch = paper["checks"]
        print(f"{pid} {name}: {len(paper['results'])} records, {ch['results']} results "
              f"({ch['results_value_found_in_cell']} found in their cell); numbers not covered "
              f"{len(ch['numbers_not_covered'])}; names not in lists {len(ch['names_not_in_lists'])}")
    return STEP2


def step2_reassemble(papers=None):
    """Step 2 without any AI call: rebuild each <A|B>_extracted.json from the answers already saved (the context and
    results calls, and their coverage re-asks), with the current code (checks, repeats, factorial pairs, ...). For code
    changes after a run; it never calls an AI, whatever the prompts are now."""
    fields = fl.load_fields()
    papers = papers or sorted(p.name for p in STEP2.glob("R*") if (p / "A_context.json").exists())
    for pid in papers:
        for name in ("A", "B"):
            ctx_file = STEP2 / pid / f"{name}_context.json"
            ctx = json.loads(ctx_file.read_text(encoding="utf-8")) if ctx_file.exists() else {}
            if not ctx.get("answer"):
                continue
            rd = pr.build(pid, name)
            calls = []
            for i, batch in enumerate(ex.batches(ctx["answer"], rd), 1):
                records, cl, missing_txt = [], [], ""
                for f in (STEP2 / pid / f"{name}_results" / f"{i}.json",
                          STEP2 / pid / f"{name}_results" / f"{i}_coverage.json"):
                    # the re-ask is used as step 2 uses it: only when the first answer leaves numbers uncovered (a
                    # re-ask file kept from an earlier answer is not this answer's)
                    if f.exists() and not (f.name.endswith("_coverage.json") and not ex.not_covered(records, rd, batch)):
                        d = json.loads(f.read_text(encoding="utf-8"))
                        records += list((d.get("answer") or {}).get("records") or [])
                        cl += d.get("calls") or []
                        if f.name == f"{i}.json":
                            missing_txt = (d.get("answer") or {}).get("missing", "")
                calls.append({"job": (pid, name), "i": i, "records": records,
                              "not_covered": ex.not_covered(records, rd, batch), "calls": cl, "missing": missing_txt,
                              "usable": True})
            paper = ex.extracted_paper(pid, name, rd, ctx["answer"], calls, fields)
            paper["checks"]["context_problems"] = ctx.get("problems")
            (STEP2 / pid / f"{name}_extracted.json").write_text(ex.dumps(paper), encoding="utf-8")
        print(f"{pid}: reassembled")
    return STEP2


# --- step 3: merge (code) ------------------------------------------------------------------------------------------
STEP3 = OUT / "3_merge"


def step3_merge(papers=None):
    """Step 3 (code only), for each paper:
      merged.json      A's and B's extracted papers (step 2) merged, with no ids (helpers/extraction/merge.py);
      merged_ids.json  the same, with ids (helpers/extraction/ids.py);
    and for all papers together <output>/3_merge/checking.xlsx, the workbook for the person who decides
    (helpers/extraction/checking_sheet.py): 'To decide' (one row per disagreement group), 'Random check', and the merged data.
    If the folder already holds a person's decisions (typed in checking.xlsx, or in decisions/*.csv), they are never
    lost: the decided folder is kept as 3_merge/previous_<n>/ first (every earlier copy is kept too), and every
    decision, random-check answer and correction whose content is unchanged is carried over from them, the latest
    winning, to the new workbook (helpers/extraction/carry.py); rows whose content changed are left to decide again."""
    fields = fl.load_fields()
    previous = _keep_decided_merge()
    papers = papers or sorted(p.name for p in STEP2.glob("R*")
                              if (p / "A_extracted.json").exists() or (p / "B_extracted.json").exists())
    all_ids = []
    for pid in papers:
        got = {s: json.loads(f.read_text(encoding="utf-8")) for s in ("A", "B")
               if (f := STEP2 / pid / f"{s}_extracted.json").exists()}
        if not got:
            continue
        # a paper only one AI could extract (e.g. the provider's content filter blocked the other's answer): merged
        # against an empty extraction, so every item is "only <side>" and goes to the person, and the paper is flagged
        missing = [s for s in ("A", "B") if s not in got]
        for s in missing:
            other = next(iter(got.values()))
            got[s] = {k: ([] if isinstance(v, list) else {} if isinstance(v, dict) else "") for k, v in other.items()}
            got[s].update(paper_id=pid, reader=s, fields_version=other.get("fields_version", ""))
        m = merge.merge_paper(pid, got["A"], got["B"], fields)
        if missing:
            m["one_extraction_only"] = (f"only {'B' if missing == ['A'] else 'A'} extracted this paper (step 2 has no "
                                        f"usable answer of {', '.join(missing)}): every item is checked by the person")
            print(f"{pid}: {m['one_extraction_only']}")
        (STEP3 / pid).mkdir(parents=True, exist_ok=True)
        (STEP3 / pid / "merged.json").write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
        mi = idmod.assign_ids(json.loads(json.dumps(m, default=str)))
        (STEP3 / pid / "merged_ids.json").write_text(json.dumps(mi, ensure_ascii=False, indent=1, default=str),
                                                     encoding="utf-8")
        all_ids.append(mi)
        res = m["results"]
        n = Counter(r["agreement"] for r in res)
        dis = sum(1 for r in res if r["agreement"] == "paired" and not r["agree"])
        print(f"{pid}: {len(res)} results: {n.get('paired', 0)} paired ({dis} disagree), {n.get('only A', 0)} only A, "
              f"{n.get('only B', 0)} only B; records " + ", ".join(
                  f"{t} {sum(1 for r in m[t] if r['A'] and r['B'])}/{len(m[t])} paired" for t in merge.RECORD_TABLES)
              + f"; comparisons {sum(1 for x in m['comparisons'] if x['agreement'] == 'paired')}/{len(m['comparisons'])}")
    # the workbook is always of every merged paper (merging some papers again must not leave the others out of it)
    merged_now = {m["paper_id"] for m in all_ids}
    for d in sorted(STEP3.glob("R*")):
        if d.name not in merged_now and (d / "merged_ids.json").exists():
            all_ids.append(json.loads((d / "merged_ids.json").read_text(encoding="utf-8")))
    all_ids.sort(key=lambda m: m["paper_id"])
    decide, sample = checking_sheet.build(all_ids, STEP3 / "checking.xlsx")
    per = decide.groupby("paper_id").size()
    print(f"checking.xlsx: {len(decide)} rows to decide ({', '.join(f'{k} {v}' for k, v in per.items())}); "
          f"{len(sample)} results in the random check")
    if previous:
        import carry
        n, c_, sk, nr, nf, nc = carry.carry(STEP3, previous)
        print(f"carried over from {', '.join(p.name for p in previous)}: {c_} of {n} rows decided, {n - c_} to decide "
              f"(not carried because the note asks for more: {', '.join(sk) or 'none'}); random check: {nr} results, "
              f"{nf} fields; corrections: {nc}")
    return STEP3


def _snapshots():
    """The kept copies of decided step-3 folders, oldest first: 3_merge/previous_1/, previous_2/, ..."""
    found = [(int(d.name.split("_")[1]), d) for d in STEP3.glob("previous_*") if d.name.split("_")[1].isdigit()]
    return [d for _, d in sorted(found)]


def _keep_decided_merge():
    """If the step-3 folder holds any decision, random-check answer or correction, copy what carrying them over needs
    (checking.xlsx, checking_groups.json, decisions/, each paper's merged_ids.json) to a new 3_merge/previous_<n>/.
    Earlier copies are kept: a decision that could not be carried once (its row changed) stays in its copy, and is
    carried again if a later run gives the same row. Returns every copy, oldest first, or None if nothing is decided."""
    import shutil
    if not (STEP3 / "checking_groups.json").exists():
        return None
    dec, rnd, rnd_fields = fin.read_decisions(STEP3)
    if not (dec or rnd or rnd_fields or fin.read_corrections(STEP3)):
        return _snapshots() or None
    old = _snapshots()
    prev = STEP3 / f"previous_{len(old) + 1 if not old else int(old[-1].name.split('_')[1]) + 1}"
    prev.mkdir(parents=True)
    for name in ("checking.xlsx", "checking_groups.json"):
        if (STEP3 / name).exists():
            shutil.copy2(STEP3 / name, prev / name)
    if (STEP3 / "decisions").is_dir():
        shutil.copytree(STEP3 / "decisions", prev / "decisions")
    for d in sorted(STEP3.glob("R*")):
        if (d / "merged_ids.json").exists():
            (prev / d.name).mkdir()
            shutil.copy2(d / "merged_ids.json", prev / d.name / "merged_ids.json")
    print(f"The decisions made so far ({len(dec)} rows, {len(rnd) + len(rnd_fields)} random-check answers) are kept in "
          f"{os.path.relpath(prev, ROOT)} and carried over below.")
    return old + [prev]


def step3_finalize(papers=None):
    """Step 3d (code): the decisions of the checking workbook (or <output>/3_merge/decisions/*.csv) applied to the
    merged data; <output>/4_final/extraction_final.xlsx (helpers/extraction/final_tables.py makes the derived columns), plus the
    new columns; <output>/4_final/finalize_report.md. Undecided rows use A's version and are counted as pending."""
    counts, sizes = fin.finalize(papers)
    print(f"finalize: {counts['decided']} decision groups applied, {counts['pending']} pending; results kept "
          f"{counts['results_kept']}, left out {counts['results_dropped']}; random check {counts['random_checked']} "
          f"checked, {counts['random_wrong']} wrong; tables {sizes}")
    return fin.FINAL


def check_final():
    """The checks every final workbook must pass (helpers/extraction/test_final.py): ids unique and every reference found, no
    duplicate results, numbers where numbers belong, every record used, consistent comparison flags. Exit code 1 if
    one fails."""
    import test_final
    return test_final.main()


EXTRACTION_STEPS = ("step0", "step1", "compare", "step2", "reassemble", "step3", "finalize", "check")
PASS_THROUGH = {"search": "search_cli", "tiab": "tiab_cli", "screening": "screening_cli", "cost": "cost_report"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in PASS_THROUGH:           # stages 1-3 and the cost report keep their own command lines
        import importlib
        if _paper_set(argv) not in (None, rs.PAPER_SET):
            sys.exit(f"ERROR: --set {_paper_set(argv)} given, but the helpers were loaded for the set "
                     f"{rs.PAPER_SET or '(full run)'}: set PAPER_SET before importing main")
        rest, skip = [], False                     # --set was read before the imports; the stage's own options remain
        for x in argv[1:]:
            if skip or x == "--set" or x.startswith("--set="):
                skip = x == "--set"
                continue
            rest.append(x)
        return importlib.import_module(PASS_THROUGH[argv[0]]).main(rest)
    ap = argparse.ArgumentParser(prog="main.py", description="The Auto Systematic Review pipeline, step by step "
                                 "(stages 1-3 and cost: main.py search | tiab | screening | cost --help).")
    ap.add_argument("step", choices=list(PASS_THROUGH) + list(EXTRACTION_STEPS))
    ap.add_argument("papers", nargs="*", help="paper ids (default: all); step 1 also PaperID:page,page")
    ap.add_argument("--set", help="a paper set of input/settings/paper_sets.toml; outputs in output/<set>/")
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="step 1: resolution of the page images")
    ap.add_argument("--workers", type=int, default=WORKERS, help="steps 1 and 2: AI calls at the same time")
    ap.add_argument("--run", help="step 1 and compare: the run folder's name (default <dpi>dpi)")
    ap.add_argument("--plan", action="store_true", help="steps 1 and 2: only show how many calls would be sent and how "
                                                         "many saved answers reused (nothing is sent or written)")
    a = ap.parse_args(argv)
    if a.set is not None and a.set != paths.SET:   # the folders are fixed when the helpers are imported
        sys.exit(f"ERROR: --set {a.set} given, but the helpers were loaded for the set {paths.SET or '(full run)'}: "
                 f"set PAPER_SET={a.set} before importing main")
    print(f"Papers: {f'the set {paths.SET}' if paths.SET else 'every included paper'} ({len(paths.paper_ids())}), from "
          f"{os.path.relpath(PDF_DIR, ROOT)}; output {os.path.relpath(OUT, ROOT)}")
    papers = a.papers or None
    if a.step == "step0":
        result = step0_conversion()
    elif a.step == "step1":
        result = step1_page_reading(papers, a.dpi, a.workers, a.run, plan_only=a.plan)
        if a.plan:
            return 0
    elif a.step == "compare":
        result = compare_step1(a.run, a.dpi)
    elif a.step == "step2":
        result = step2_extraction(papers, a.workers, plan_only=a.plan)
        if a.plan:
            return 0
    elif a.step == "reassemble":
        result = step2_reassemble(papers)
    elif a.step == "step3":
        result = step3_merge(papers)
    elif a.step == "finalize":
        result = step3_finalize(papers)
    else:
        return check_final()
    print("->", os.path.relpath(result, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
