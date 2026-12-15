"""Event log for everything the pipeline does that is NOT an AI call.

AI calls are logged by llm_client.py (logs/api_calls.jsonl). This module logs the other events of a run
(logs/run_events.jsonl): a PDF whose text could not be extracted, a sheet that was written, PDFs copied,
a problem in a sheet filled by a person, and so on.

The log is a "JSON lines" file: one line per event, each line a small JSON object such as
  {"time": "2026-11-26T10:15:02.123+00:00", "stage": "fulltext_screening", "event": "sheet_written", "path": "..."}
Lines are only ever added (never changed), so the file is a complete history of every run. Several threads
may write at the same time; each line is written whole.

Never put an API key or a prompt text into an event: the log is meant to be read and shared.
"""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

_LOCK = threading.Lock()   # one line at a time, also when several threads log at once


def now_iso():
    """The current time (UTC) as an ISO text with milliseconds, e.g. 2026-11-26T10:15:02.123+00:00."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _plain(value):
    """Turn values JSON does not know (paths, sets, dates, ...) into plain text or lists."""
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):   # numpy numbers
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _default_log_path():
    import review_settings
    return review_settings.run_paths().event_log


def append_line(path, line):
    """Add one line to a text file (creating its folder), safely when several threads write at once. If the file
    does not end with a line break (a run was killed while writing), the new line still starts on its own line."""
    path = Path(path)
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            if f.tell() > 0:
                with open(path, "rb") as r:
                    r.seek(-1, 2)
                    if r.read(1) != b"\n":
                        f.write(b"\n")
            f.write(line.encode("utf-8") + b"\n")


def log_event(log_path, stage, event, **fields):
    """Add one event to the log: {"time", "stage", "event", ...fields}. The folder is created if needed.

    log_path None = the configured event log (logs/run_events.jsonl of the default output folder).
    Example: log_event(paths.event_log, "fulltext_screening", "no_text", paper_id="R00012", problem="...")"""
    if not isinstance(stage, str) or not stage:
        raise ValueError("log_event needs a stage name (a non-empty text)")
    if not isinstance(event, str) or not event:
        raise ValueError("log_event needs an event name (a non-empty text)")
    if "time" in fields:
        raise ValueError('"time" is filled in by log_event itself; use another field name')
    path = Path(log_path) if log_path else _default_log_path()
    line = json.dumps({"time": now_iso(), "stage": stage, "event": event, **fields},
                      ensure_ascii=False, default=_plain)
    append_line(path, line)


def read_events(log_path, stage=None, event=None):
    """All events in the log, oldest first, as dicts ([] if the log does not exist yet).
    stage / event: keep only the events of that stage / with that event name.
    A damaged line (for example the last line of a run that was killed while writing) is skipped."""
    path = Path(log_path)
    if not path.is_file():
        return []
    out = []
    with _LOCK:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        if (stage is None or item.get("stage") == stage) and (event is None or item.get("event") == event):
            out.append(item)
    return out
