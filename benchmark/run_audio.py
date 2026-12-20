"""Track 2 (Audio): {ground-truth log, PANNs log} x {full log in prompt, query tool ("sql")}.

Question k sees only events that ended before its time. Both methods see the same events:
the tool merges same-label events <= 5 s apart, so the full log is merged the same way.
Needs a llama-server. Re-running with the same --out skips questions already answered.
Usage: python benchmark/run_audio.py --out results/my_audio.jsonl
"""
import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
import run
from run import FMT, LABELS, read_jsonl
from common import AUDIO as DATA
TIME_TOL_S = 3                      # detected onsets are never exact, so tolerances are
DUR_TOL_S, DUR_TOL = 2, 0.20        # wider than in the text-only test


def grade(q, text):
    ok, pred = run.grade(q, text)
    try:
        if q["answer_type"] == "seconds" and pred is not None:
            ok = (float(pred) > 0 and       # "0 s" for a sound that did occur is a miss
                  abs(float(pred) - q["answer"]) <= max(DUR_TOL_S, DUR_TOL * q["answer"]))
        elif q["answer_type"] == "time" and pred is not None:
            t = lambda s: datetime.strptime(str(s).strip()[-8:], "%H:%M:%S")
            ok = abs((t(pred) - t(q["answer"])).total_seconds()) <= TIME_TOL_S
    except (ValueError, TypeError):
        ok = False
    return ok, pred


def set_now(now):
    run.NOW = now                   # also moves the clock seen by the query tool
    run.BASE = (f"You are a home sound assistant. The current time is {now:%Y-%m-%d %H:%M:%S}. "
                f"These sounds are monitored: {', '.join(LABELS)}. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--step", type=int, default=1, help="use every Nth question")
    args = ap.parse_args()
    args.think = False
    run.tools.DB = Path(tempfile.mkdtemp()) / "qa.sqlite"
    p = lambda s: datetime.strptime(s, FMT)

    out = Path(args.out)
    done = {(r["id"], r["log"], r["method"]) for r in read_jsonl(out)} if out.exists() else set()
    questions = read_jsonl(DATA / "questions.jsonl")[::args.step]
    with open(out, "a") as f:
        for log in ("truth", "panns"):
            rows = read_jsonl(DATA / f"{log}_log.jsonl")
            for method in ("full", "sql"):
                for q in questions:
                    if (q["id"], log, method) in done:
                        continue
                    set_now(p(q["time"]))
                    seen = [r for r in rows if p(r["offset"]) <= run.NOW]
                    merged = [(l, p(a), p(b)) for l, a, b, _ in run.tools._merge(
                        sorted(((r["label"], r["onset"], r["offset"], 0.9) for r in seen),
                               key=lambda r: r[1]))]
                    t0 = time.time()
                    if method == "full":
                        res = run.ask_full(args, merged, q)
                    else:
                        run.fill_db(run.tools.DB, [(r["label"], p(r["onset"]), p(r["offset"])) for r in seen])
                        res = run.ask_sql(args, None, q)
                    text, ptok, ctok, calls, fin = res
                    ok, pred = grade(q, text)
                    f.write(json.dumps({
                        **q, "log": log, "method": method, "n_visible": len(merged),
                        "prediction": pred, "correct": ok, "raw": text, "calls": calls,
                        "finish": fin, "prompt_tokens": ptok, "completion_tokens": ctok,
                        "latency": round(time.time() - t0, 2)}) + "\n")
                    f.flush()
                print(f"{log} / {method} done", flush=True)


if __name__ == "__main__":
    main()
