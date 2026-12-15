"""Which papers the extraction runs on, where their PDFs are, and where its outputs go.

The PDFs are those screening included (<screening_dir>/pdfs_included/, from input/settings/config.toml), and the
extraction runs on all of them.
- The full run (default): output/screening/... -> output/extraction/.
- A paper set, chosen with `main.py <step> --set <name>` (or the environment variable PAPER_SET): every stage runs on
  the papers listed for it in input/settings/paper_sets.toml, with every output under output/<name>/: its screening
  in output/<name>/screening/, its extraction in output/<name>/extraction/ (the test set: --set test). A set's runs
  never touch the full run's outputs or another set's."""
from pathlib import Path

import review_settings as rs

ROOT = Path(__file__).resolve().parents[2]   # this file is in <pipeline folder>/helpers/extraction/
SET = rs.PAPER_SET
_run = rs.run_paths()
PDFS = _run.included_pdf_dir
OUT = _run.extraction_dir


def paper_ids():
    """The papers of this run, sorted: every PDF screening included (for a set: the set's screening)."""
    return sorted(p.stem for p in PDFS.glob("*.pdf")) if PDFS.is_dir() else []
