"""Stage 3 (full-text screening) from the command line (main.py screening ...). Run it from inside the pipeline folder:

  .venv/bin/python main.py screening screen   [--pdf-dir DIR] [--out DIR] [--mock] [--force] [--only ID ...]
  .venv/bin/python main.py screening finalize [--out DIR] [--mock] [--allow-pending]
  .venv/bin/python main.py screening validate [--out DIR] [--mock] [--reference FILE]

screen    converts the PDFs to text, lets the two AI reviewers screen every paper (side by side and
          independently), and writes one sheet per reviewer plus the sheet for the check by a person
          (screening_for_human_review.xlsx). Answers already received are saved and reused, so after an
          interruption simply run the same command again (no new API calls for papers already done).
          --mock: fake answers, no AI and no key needed (output in output/mock_run unless --out is given).
          --force: ask the reviewers again even where a saved answer could be reused.
          --only: limit this run to these papers (the others keep their saved answers; saved answers of the
                  named papers are reused too unless --force is given).
finalize  after a person has filled that sheet: checks the entries, writes the screening log (the review plan's
          §9.6 columns), the counts, the near-miss exclusions and the agreement between the reviewers, and copies the
          included PDFs into their own folder (the input of stage 4).
          --allow-pending: finalize the decided papers and list the undecided ones as pending.
          --mock: finalize the mock run (output/mock_run) when --out is not given.
validate  compares the AI screening of a run with a person's blind screening of the same papers (a CSV with the
          columns paper_id and decision; default: [screening_validation] reference_file) and writes
          screening_validation.csv and .md with PASS / FAIL against the thresholds in config.toml. It does not
          change anything else; exit code 0 when the report is written (PASS or FAIL is printed).

Exit codes: 0 = done; 2 = stopped for the human step (rows need a person's decision, or an entry in the
sheet must be fixed); 1 = error.
"""
import argparse
import sys
import traceback
from collections import Counter
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[2]   # this file is in <pipeline folder>/helpers/screening/
for _d in (PIPELINE_DIR / "helpers" / "screening", PIPELINE_DIR / "helpers"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

EXIT_OK, EXIT_ERROR, EXIT_HUMAN_STEP = 0, 1, 2
import review_settings as _rs  # noqa: E402
_SET_ARG = f" --set {_rs.PAPER_SET}" if _rs.PAPER_SET else ""
CLI = ".venv/bin/python main.py screening" + _SET_ARG


def _shown(path):
    """A path as short as possible: relative to the pipeline folder when it is inside it."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PIPELINE_DIR))
    except ValueError:
        return str(path)


def _out_arg(fts, out_root):
    """The --out / --mock part of a command that uses the same output folder."""
    out_root = Path(out_root).resolve()
    if out_root == fts.default_out_root().resolve():
        return ""
    if out_root == fts.default_out_root(mock=True).resolve():
        return " --mock"
    return f' --out "{_shown(out_root)}"'


def _counts(counter, order=()):
    keys = [k for k in order if counter.get(k)] + sorted(k for k in counter if k not in order and counter.get(k))
    return ", ".join(f"{k} {counter[k]}" for k in keys) or "none"


def _header(title, revs, fts, out_root, mock):
    import review_settings as rs
    print(f"Stage 3: full-text screening – {title}")
    print("Reviewers:")
    for line in rs.describe_reviewers(revs):
        print(f"  {line}")
    print("Settings files used:")
    try:
        for line in fts.describe_settings_files():
            print(f"  {line}")
    except FileNotFoundError as e:
        print(f"  {e}")
        if title == "screen":
            raise
    print(f"Output folder: {_shown(out_root)}" + (f"   ({fts.MOCK_NOTE})" if mock else ""))


def _screen(args, fts):
    import review_settings as rs
    out_root = Path(args.out).resolve() if args.out else fts.default_out_root(mock=args.mock)
    revs = rs.reviewers(mock=args.mock)
    _header("screen", revs, fts, out_root, args.mock)
    import llm_client
    missing = llm_client.credentials_problems(revs)
    if missing:
        raise ValueError("a reviewer cannot call its AI provider: " + "; ".join(missing) + ". Nothing was sent; run "
                         "with --mock to test without AI.")
    pdf_dir = Path(args.pdf_dir).resolve() if args.pdf_dir else None
    import pdf_to_text as p2t
    print(f"PDF folder: {_shown(pdf_dir or p2t.C.PDF_DIR)}")
    print()
    def show_plan(plan):
        print("\nPlan (before any AI call):")
        for name, s in plan.attrs["summary"].items():
            print(f"  reviewer {name} ({s['model']}): send {s['n_send']}, reuse saved answer {s['n_reuse']} "
                  f"(of which rebuild request only {s['n_rebuild_request_only']}), skip {s['n_skip']}; "
                  f"about {s['approx_input_tokens_to_send']:,} input tokens to send (format retries add more)")
        print()

    result = fts.run_screening(pdf_dir=pdf_dir, out_root=out_root, mock=args.mock, force=args.force,
                               only=args.only,
                               on_plan=show_plan)
    papers = result["papers"]
    status = fts.human_sheet_status(out_root)
    print("\nSummary:")
    print(f"  papers: {len(papers)} ({_counts(Counter(papers['text_status']), ('ok', 'no_text'))} – text status)")
    for name in fts.REVIEWERS:
        print(f"  reviewer {name}: {_counts(Counter(result['status_counts'][name]), fts.STATUSES)}; "
              f"API calls made by this run: {result['calls'][name]}")
    print(f"  agreement: {_counts(Counter(result['agreement_counts']), ('agree', 'conflict', 'incomplete'))}")
    print(f"  rows a person must check: {result['n_need_human']} (still without a decision: {len(status['pending'])})")
    print("Sheets:")
    for name, path in result["reviewer_sheets"].items():
        print(f"  reviewer {name}: {_shown(path)}")
    print(f"  for the human check: {_shown(result['merged_sheet'])}")
    print(f"Logs: {_shown(result['paths'].api_log)}, {_shown(result['paths'].event_log)}")
    print(f"Exact requests sent (one file per API call, can be replayed): "
          f"{_shown(result['paths'].screening_dir / 'requests')}")
    finalize = f"{CLI} finalize{_out_arg(fts, out_root)}"
    if status["invalid"]:
        print("Entries in the sheet that cannot be used (fix them before finalize):")
        for pid, problem in status["invalid"]:
            print(f"  - {pid}: {problem}")
    if status["pending"] or status["invalid"]:
        print(f"\nNext step: open {_shown(result['merged_sheet'])}, read its \"About\" sheet, and type include or "
              f"exclude in human_decision for every row with human_check = yes. Save it, then run:\n  {finalize}")
        return EXIT_HUMAN_STEP
    print(f"\nNext step: no row needs a person's decision. Run:\n  {finalize}")
    return EXIT_OK


def _finalize(args, fts):
    import review_settings as rs
    out_root = Path(args.out).resolve() if args.out else fts.default_out_root(mock=args.mock)
    paths = rs.run_paths(out_root)
    mock = fts._is_mock(paths)
    _header("finalize", rs.reviewers(mock=mock), fts, out_root, mock)
    print()
    try:
        result = fts.finalize_screening(out_root, allow_pending=args.allow_pending)
    except fts.HumanCheckNeeded as e:
        print(f"STOPPED for the human step:\n{e}")
        return EXIT_HUMAN_STEP
    print("Summary:")
    print(f"  included: {len(result['included'])}   excluded: {len(result['excluded'])}   "
          f"pending: {len(result['pending'])}")
    if result["pending"]:
        print(f"  pending (left out of the included folder): {', '.join(result['pending'])}")
    print(f"  final decisions: {_shown(result['final_sheet'])} (and .csv)")
    print(f"  counts for the flow diagram: {_shown(result['summary'])}")
    print(f"  near-miss exclusions: {len(result['near_miss_ids'])} ({_shown(result['near_misses'])})")
    if result.get("excluded_without_code"):
        print(f"  excluded without a first failing code (type human_exclusion_code for them): "
              f"{', '.join(result['excluded_without_code'])}")
    print(f"  agreement between the reviewers (and with the final decision): {_shown(result['agreement'])}")
    print(f"  included PDFs: {_shown(result['pdf_dir'])} ({len(result['included'])} exact copies, sha256 checked; "
          f"list in {fts.MANIFEST_FILE})")
    out = _out_arg(fts, out_root)
    if result["pending"]:
        print(f"\nNext step: decide the pending rows in the sheet for the human check, then run finalize again:\n"
              f"  {CLI} finalize{out}")
    if not result["included"]:
        print("\nNo paper is included yet, so there is nothing for stage 4.")
        return EXIT_OK
    if mock and "--mock" not in out:
        out += " --mock"
    if out:
        print(f"\nNext step (stage 4, data extraction): the extraction reads the PDFs screening included in its configured "
              f"folder (input/settings/config.toml [paths] screening_dir), not this run's{out}: copy them there first, then "
              f"run\n  .venv/bin/python main.py step0{_SET_ARG}")
    else:
        print(f"\nNext step (stage 4, data extraction):\n  .venv/bin/python main.py step0{_SET_ARG}")
    return EXIT_OK


def _validate(args, fts):
    import review_settings as rs
    out_root = Path(args.out).resolve() if args.out else fts.default_out_root(mock=args.mock)
    mock = fts._is_mock(rs.run_paths(out_root))
    _header("validate", rs.reviewers(mock=mock), fts, out_root, mock)
    reference = Path(args.reference).resolve() if args.reference else None
    print(f"Reference: {_shown(reference) if reference else '[screening_validation] reference_file in config.toml'}\n")
    report = fts.validation_report(out_root, reference)
    for r in report["results"].values():
        print(f"  {r['screener']:<13} n {r['n']:>3}   sensitivity (includes) {r['sensitivity_include']}   "
              f"agreement {r['agreement']}   kappa {r['kappa']}   -> {r['result']}"
              f"   (limits {r['min_sensitivity']} / {r['min_agreement']})")
        if r["missed_includes"]:
            print(f"      excluded although the person included: {r['missed_includes']}")
        if r["not_compared"]:
            print(f"      not compared (no usable answer): {r['not_compared']}")
    print(f"  in the reference but not screened: {', '.join(report['missing_in_screening']) or 'none'}")
    print(f"  screened but not in the reference: {', '.join(report['missing_in_reference']) or 'none'}")
    print(f"\nReport: {_shown(report['md'])} (and {_shown(report['csv'])})")
    return EXIT_OK


class _Parser(argparse.ArgumentParser):
    """argparse, but a wrong command line exits with code 1 (code 2 means "stopped for a person" here)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"ERROR: {message}", file=sys.stderr)
        sys.exit(EXIT_ERROR)


def main(argv=None):
    parser = _Parser(prog="main.py screening",
                                     description="Stage 3: full-text screening by two AI reviewers and a person.")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("screen", help="convert the PDFs, run both AI reviewers, write the sheets")
    s.add_argument("--pdf-dir", help="folder with one PDF per paper (default: pdf_dir in config.toml)")
    s.add_argument("--out", help="output folder (default: output_dir in config.toml; with --mock: output/mock_run)")
    s.add_argument("--mock", action="store_true", help="fake answers: no AI, no key (for trying the pipeline)")
    s.add_argument("--force", action="store_true", help="ask the reviewers again even where saved answers exist")
    s.add_argument("--only", nargs="+", metavar="ID",
                   help="limit this run to these paper IDs (saved answers are reused unless --force)")
    f = sub.add_parser("finalize", help="after the human check: final decisions and the included PDFs")
    f.add_argument("--out", help="output folder (default: output_dir in config.toml; with --mock: output/mock_run)")
    f.add_argument("--mock", action="store_true", help="finalize the mock run (only chooses the default output folder)")
    f.add_argument("--allow-pending", action="store_true", help="finalize even if some rows have no decision yet")
    v = sub.add_parser("validate", help="compare the AI screening with a person's blind screening (PASS / FAIL)")
    v.add_argument("--out", help="output folder of the run (default: output_dir in config.toml; with --mock: output/mock_run)")
    v.add_argument("--mock", action="store_true", help="the mock run (only chooses the default output folder)")
    v.add_argument("--reference", help="CSV with paper_id, decision (default: [screening_validation] reference_file)")
    args = parser.parse_args(argv)
    try:
        import fulltext_screening as fts
        return {"screen": _screen, "finalize": _finalize, "validate": _validate}[args.command](args, fts)
    except KeyboardInterrupt:
        print("\nStopped by the user. Answers received so far are saved: run the same command again to continue.")
        return EXIT_ERROR
    except (FileNotFoundError, ValueError, RuntimeError, PermissionError) as e:
        print(f"\nERROR: {e}")
        return EXIT_ERROR
    except Exception:
        traceback.print_exc()
        print("\nERROR: an unexpected problem (details above). Answers received so far are saved.")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
