"""Stage 1: literature search (STUB: not built yet).

    .venv/bin/python main.py search [--strategy FILE] [--out DIR]

Prints what the stage will do (the search strategy in input/settings/search_strategy.toml and the records file it will
write) and what is still missing, then stops with exit code 3. Nothing is searched and nothing is written.
Until stage 1 exists: put the PDFs in one folder, named <PaperID>.pdf, and run stage 3 (then stage 4):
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

NOT_BUILT = 3


def main(argv=None):
    parser = argparse.ArgumentParser(prog="main.py search", description="Stage 1: literature search (stub, not built yet).")
    parser.add_argument("--strategy", help="search strategy: a file in helpers/ or a path "
                                           "(default: [search] search_strategy_file in config.toml)")
    parser.add_argument("--out", help="output root (default: output_dir in config.toml)")
    args = parser.parse_args(argv)

    strategy_file = args.strategy or review_settings.section("search")["search_strategy_file"]
    paths = review_settings.run_paths(args.out)
    print("=== Stage 1: literature search ===")
    print("NOT BUILT YET (stub): nothing is searched and nothing is written.\n")
    print(f"What it will do: run the search strategy {strategy_file} in every database, remove duplicates and write")
    print(f"  {paths.search_dir / search.RECORDS_FILE}")
    print(f"  columns: {', '.join(search.record_columns())}")
    print("  (the input of stage 2, title/abstract screening)\n")
    try:
        strategy = search.load_strategy(strategy_file)
        print(f"Search strategy ({strategy_file}):")
        for line in search.describe_strategy(strategy):
            print(f"  {line}")
    except (OSError, ValueError) as e:
        print(f"The search strategy cannot be read: {e}")
    print()
    try:
        records = search.run_search(strategy_file, out_dir=paths.search_dir if args.out else None)
    except NotImplementedError as e:
        print(e)
        print("\nUntil this stage exists: put the PDFs in one folder, named <PaperID>.pdf, and run stage 3 (then stage 4):")
        print("  .venv/bin/python main.py screening screen --pdf-dir <folder>")
        print(f"\nExit code {NOT_BUILT}: stage not built.")
        return NOT_BUILT
    print(f"Records file written: {records}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
