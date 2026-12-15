"""Stage 2: title/abstract screening, then full-text retrieval (STUB: not built yet).

    .venv/bin/python main.py tiab [--records CSV] [--out DIR] [--mock] [--pdf-dir DIR]

Prints what the stage will do (the same two AI reviewers and the same merge and human-check pattern as stage 3,
with the criteria applied leniently: when in doubt, include) and what is still missing, then stops with exit
code 3. No AI is called and nothing is written.
Until stage 2 exists: put the PDFs in one folder, named <PaperID>.pdf, and run stage 3 (then stage 4):
    .venv/bin/python main.py screening screen --pdf-dir <folder>
"""
import argparse
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[2]   # this file is in <pipeline folder>/helpers/screening/
for _d in (PIPELINE_DIR / "helpers" / "screening", PIPELINE_DIR / "helpers"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import review_settings  # noqa: E402
import literature_search as search  # noqa: E402
import tiab_screening as tiab  # noqa: E402

NOT_BUILT = 3


def _sha(name):
    try:
        return review_settings.settings_sha256(name)
    except FileNotFoundError:
        return "MISSING (still to write)"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="main.py tiab", description="Stage 2: title/abstract screening (stub, not built yet).")
    parser.add_argument("--records", help="records file from stage 1 (default: records.csv in the stage-1 output folder)")
    parser.add_argument("--out", help="output root (default: output_dir in config.toml)")
    parser.add_argument("--mock", action="store_true", help="no AI: deterministic fake answers (for testing)")
    parser.add_argument("--pdf-dir", help="folder that receives the retrieved PDFs (<Record_ID>.pdf): stage 3's input")
    args = parser.parse_args(argv)

    paths = review_settings.run_paths(args.out)
    records = Path(args.records) if args.records else paths.search_dir / search.RECORDS_FILE
    cfg = review_settings.section("tiab_screening")
    print("=== Stage 2: title/abstract screening ===")
    print("NOT BUILT YET (stub): no AI is called and nothing is written.\n")
    print("Reviewers (the same two as in stages 3 and 4):")
    for line in review_settings.describe_reviewers(review_settings.reviewers(mock=args.mock)):
        print(f"  {line}")
    print("Settings files:")
    for name in (cfg["tiab_prompt_file"], cfg["tiab_criteria_file"]):
        print(f"  {review_settings.shown_name(name)}  sha256 {_sha(name)}")
    print("\nWhat it will do:")
    print(f"  read the records          {records}" + ("" if records.is_file() else "  (not there yet)"))
    print("  both reviewers screen every title and abstract independently, with the same prompt and the same")
    print("  criteria as full-text screening, applied leniently: a criterion the abstract cannot settle is")
    print("  'unclear', and only a clear 'no' excludes (when in doubt, include)")
    print(f"  merged sheet for a person {paths.tiab_dir / 'tiab_for_human_review.xlsx'}")
    print(f"  included records          {paths.tiab_dir / tiab.INCLUDED_RECORDS_FILE}  (the records-file format)")
    print(f"  then the full texts into  {args.pdf_dir or '<pdf folder>'}/<Record_ID>.pdf  (stage 3's input)\n")
    try:
        result = tiab.run_tiab_screening(records, args.out, mock=args.mock)
    except NotImplementedError as e:
        print(e)
        print()
        print(tiab.todo_message("Full-text retrieval (end of stage 2)", tiab.RETRIEVAL_TODO))
        print("\nUntil this stage exists: put the PDFs in one folder, named <PaperID>.pdf, and run stage 3 (then stage 4):")
        print("  .venv/bin/python main.py screening screen --pdf-dir <folder>")
        print(f"\nExit code {NOT_BUILT}: stage not built.")
        return NOT_BUILT
    print(f"Done: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
