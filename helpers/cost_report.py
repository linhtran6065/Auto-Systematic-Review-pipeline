"""Cost of the AI calls, from the call logs: every api_calls.jsonl under output/ (one line per API attempt, with the token
counts the provider returned), priced with input/settings/prices.toml.

Usage: .venv/bin/python main.py cost [--md FILE]

Prints (and with --md writes): per run folder (output/screening, output/extraction, output/<set>/...) x stage
x model: calls, input / cached / output tokens, dollars; per stage; and the grand total. Calls that failed (ok =
false) are counted as calls, with the tokens the provider reported. Exit code 1 if a run called AI outside screening
and extraction."""
import argparse
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent


def price_table():
    return tomllib.loads((PIPELINE_DIR / "input" / "settings" / "prices.toml").read_text(encoding="utf-8"))["models"]


def cost(line, prices):
    p = prices.get(line.get("model") or "", prices.get(line.get("provider") or "", None))
    if p is None:
        return None
    inp = line.get("input_tokens") or 0
    read = line.get("cache_read_tokens") or 0
    write = line.get("cache_write_tokens") or 0
    plain = max(inp - read - write, 0)   # input_tokens already includes the cached parts
    return (plain * p["input"] + read * p["cache_read"] + write * p["cache_write"]
            + (line.get("output_tokens") or 0) * p["output"]) / 1e6


def collect(root):
    rows = []
    for log in sorted(Path(root).rglob("api_calls.jsonl")):
        if ".venv" in log.parts:
            continue
        run = str(log.parent.parent.relative_to(PIPELINE_DIR)) if log.is_relative_to(PIPELINE_DIR) else str(log.parent.parent)
        for raw in log.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                d = json.loads(raw)
                d["_run"] = run
                rows.append(d)
    return rows


def table(rows, prices, keys):
    agg = defaultdict(lambda: {"calls": 0, "failed": 0, "input": 0, "cached": 0, "output": 0, "usd": 0.0, "unpriced": 0})
    for d in rows:
        a = agg[tuple(d.get(k) or "" for k in keys)]
        a["calls"] += 1
        a["failed"] += 0 if d.get("ok") else 1
        a["input"] += d.get("input_tokens") or 0
        a["cached"] += (d.get("cache_read_tokens") or 0)
        a["output"] += d.get("output_tokens") or 0
        c = cost(d, prices)
        if c is None:
            a["unpriced"] += 1
        else:
            a["usd"] += c
    return agg


def md_table(agg, keys):
    head = [*keys, "calls", "failed", "input tokens", "of which cache reads", "output tokens", "USD"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k in sorted(agg):
        a = agg[k]
        lines.append("| " + " | ".join([*k, str(a["calls"]), str(a["failed"]), f"{a['input']:,}", f"{a['cached']:,}",
                                         f"{a['output']:,}", f"{a['usd']:.2f}"]) + " |")
    total = {f: sum(a[f] for a in agg.values()) for f in ("calls", "failed", "input", "cached", "output", "usd")}
    lines.append("| " + " | ".join(["**total**", *[""] * (len(keys) - 1), str(total["calls"]), str(total["failed"]),
                                     f"{total['input']:,}", f"{total['cached']:,}", f"{total['output']:,}",
                                     f"**{total['usd']:.2f}**"]) + " |")
    return "\n".join(lines), total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--md", default="", help="also write the tables to this markdown file")
    a = ap.parse_args(argv)
    prices = price_table()
    rows = [d for d in collect(PIPELINE_DIR / "output") if d.get("provider") != "mock"]
    parts = ["## All real API calls, by run folder, stage and model",
             md_table(table(rows, prices, ["_run", "stage", "model"]), ["run", "stage", "model"])[0],
             "", "## Calls per stage (all runs)", md_table(table(rows, prices, ["stage"]), ["stage"])[0]]
    _, grand = md_table(table(rows, prices, ["model"]), ["model"])
    parts += ["", f"**Grand total of all real calls: {grand['calls']} calls, ${grand['usd']:.2f}.**",
              "", "Prices (input/settings/prices.toml): " + "; ".join(f"{m}: ${p['input']}/{p['output']} per MTok in/out"
                                                             for m, p in prices.items() if m != "mock")]
    text = "\n".join(parts)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n", encoding="utf-8")
    stages = {d.get("stage") for d in rows}       # the pipeline calls AI only in screening and extraction
    if stages - {"fulltext_screening", "extraction"}:
        print(f"WARNING: AI calls outside screening and extraction: {sorted(stages)}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
