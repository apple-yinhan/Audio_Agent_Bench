"""Print accuracy tables for a result file written by run.py or run_audio.py.

Usage: python benchmark/summarize.py results/qa_long_log.jsonl
       python benchmark/summarize.py results/qa_audio.jsonl
"""
import json
import sys
from collections import defaultdict

TYPE = {  # question type -> one of the seven types in the paper
    "c_recent": "recent", "just_now": "recent",
    "c_exists": "exists", "g_exists": "exists", "exists_window": "exists", "exists_so_far": "exists",
    "c_range": "range", "g_range": "range", "range": "range",
    "c_last_time": "last_time", "last_time": "last_time",
    "c_count": "count", "g_count": "count", "count_window": "count", "count_so_far": "count",
    "c_duration": "duration", "g_duration": "duration", "duration_window": "duration",
    "duration_so_far": "duration",
    "c_order": "order", "order": "order",
}
ORDER = ["recent", "exists", "range", "last_time", "count", "duration", "order"]


def table(title, rows, row_key, col_key, rows_order, cols_order):
    cells = defaultdict(list)
    for r in rows:
        cells[row_key(r), col_key(r)].append(r["correct"])
    width = max(17, *(len(str(c)) + 2 for c in cols_order))
    print(f"\n{title}")
    print(f"{'':<12}" + "".join(f"{str(c):>{width}}" for c in cols_order))
    for k in rows_order:
        line = f"{str(k):<12}"
        for c in cols_order:
            v = cells.get((k, c))
            line += f"{f'{100 * sum(v) / len(v):.1f} ({sum(v)}/{len(v)})':>{width}}" if v else f"{'-':>{width}}"
        print(line)


def main(path):
    rows = [json.loads(line) for line in open(path)]
    if "minutes" in rows[0]:                       # Track 1: Long-Log
        methods = sorted({r["method"] for r in rows})
        lengths = sorted({r["minutes"] for r in rows})
        for name, pick in [("controlled", "c_"), ("growing", "g_"), ("all", "")]:
            sel = [r for r in rows if r["type"].startswith(pick)]
            table(f"Long-Log, {name} questions: accuracy % by log length (minutes)",
                  sel, lambda r: r["method"], lambda r: r["minutes"], methods, lengths)
        table("Long-Log: accuracy % by question type (all lengths)",
              rows, lambda r: TYPE[r["type"]], lambda r: r["method"], ORDER, methods)
    else:                                          # Track 2: Audio
        cols = sorted({f"{r['method']}/{r['log']}" for r in rows})
        col = lambda r: f"{r['method']}/{r['log']}"
        table("Audio: accuracy % by question type", rows, lambda r: TYPE[r["type"]], col, ORDER, cols)
        table("Audio: overall accuracy %", rows, lambda r: "all", col, ["all"], cols)
        table("Audio: accuracy % by quarter of the hour", rows,
              lambda r: f"{15 * ((r['second'] - 1) // 900)}-{15 * ((r['second'] - 1) // 900 + 1)} min",
              col, ["0-15 min", "15-30 min", "30-45 min", "45-60 min"], cols)


if __name__ == "__main__":
    main(sys.argv[1])
