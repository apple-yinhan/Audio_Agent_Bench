"""Tool handlers: the code that runs when the LLM calls a tool."""
import json
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path

# plugin/hermes-ears/tools.py -> project root (resolve() follows the symlink)
ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "db/events.sqlite"
FMT = "%Y-%m-%d %H:%M:%S"
MAX_EVENTS = 50
MERGE_GAP_S = 5  # same-label events closer than this count as one occurrence


def _merge(rows):
    """Merge same-label events separated by <= MERGE_GAP_S seconds."""
    merged, last = [], {}
    for label, on, off, conf in rows:
        on_t, off_t = datetime.strptime(on, FMT), datetime.strptime(off, FMT)
        i = last.get(label)
        if i is not None and (on_t - merged[i][2]).total_seconds() <= MERGE_GAP_S:
            merged[i][2] = max(merged[i][2], off_t)
            merged[i][3] = max(merged[i][3], conf)
        else:
            last[label] = len(merged)
            merged.append([label, on_t, off_t, conf])
    return [(l, a.strftime(FMT), b.strftime(FMT), c) for l, a, b, c in merged]


def _parse(t):
    t = str(t).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%H:%M"):
        try:
            dt = datetime.strptime(t, fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            dt = datetime.combine(date.today(), dt.time())
        return dt
    raise ValueError(f"cannot parse time '{t}', use 'HH:MM' or 'YYYY-MM-DD HH:MM'")


def _time_range(params, now):
    if params.get("last_minutes"):
        return now - timedelta(minutes=int(params["last_minutes"])), now
    if params.get("start"):
        start = _parse(params["start"])
        end = _parse(params["end"]) if params.get("end") else now
        return start, end
    return datetime.combine(date.today(), datetime.min.time()), now  # default: today so far


def query_event_log(params, **kwargs):
    now = datetime.now().replace(microsecond=0)
    try:
        start, end = _time_range(params, now)
    except (ValueError, TypeError) as e:
        return json.dumps({"error": str(e)})
    if not DB.exists():
        return json.dumps({"error": "the event log is empty"})

    sql = "SELECT label, onset, offset, confidence FROM events WHERE onset <= ? AND offset >= ?"
    args = [end.strftime(FMT), start.strftime(FMT)]
    if params.get("event_type"):
        sql += " AND label = ?"
        args.append(params["event_type"])
    sql += " ORDER BY onset"

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute(sql, args).fetchall()
    con.close()

    events, summary = [], {}
    for label, on, off, conf in _merge(rows):
        events.append({"label": label, "onset": on, "offset": off, "confidence": conf})
        dur = (datetime.strptime(off, FMT) - datetime.strptime(on, FMT)).total_seconds()
        s = summary.setdefault(label, {"count": 0, "total_seconds": 0.0})
        s["count"] += 1
        s["total_seconds"] = round(s["total_seconds"] + dur, 1)

    return json.dumps({
        "now": now.strftime(FMT),
        "start": start.strftime(FMT), "end": end.strftime(FMT),
        "summary": summary,
        "events": events[:MAX_EVENTS],
        "truncated": len(events) > MAX_EVENTS,
    })
