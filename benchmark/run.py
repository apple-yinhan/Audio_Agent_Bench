"""Track 1 (Long-Log): full log in the prompt ("full") vs the query_event_log tool ("sql").

Also defines the grader used by both tracks. Needs a running llama-server.
Uses a temporary database. Re-running with the same --out skips questions already answered.
Usage: python benchmark/run.py --out results/my_long_log.jsonl
"""
import argparse
import importlib.util
import json
import re
import sqlite3
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from common import FMT, LABELS, LENGTHS, LONG_LOG, NOW, ROOT


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"plugin/hermes-ears/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


schemas, tools = load("schemas"), load("tools")


class FakeDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(*NOW.timetuple()[:6])


class FakeDate(datetime):
    @classmethod
    def today(cls):
        return NOW.date()


tools.datetime, tools.date = FakeDatetime, FakeDate  # the tool's "now" is the benchmark's

HINT = {"set": '{"answer": ["label1", "label2"]} listing each kind once, or [] if none',
        "bool": '{"answer": true} or {"answer": false}',
        "time": '{"answer": "HH:MM:SS"}', "int": '{"answer": <integer>}',
        "seconds": '{"answer": <integer>} in seconds', "label": '{"answer": "label"}'}
BASE = (f"You are a home sound assistant. The current time is {NOW:%Y-%m-%d %H:%M:%S}. "
        f"These sounds are monitored: {', '.join(LABELS)}. ")


def user_prompt(q):
    return f"{q['question']}\nEnd your reply with JSON only: {HINT[q['answer_type']]}"


def grade(q, text):
    """Returns (correct, parsed answer). Unparseable output counts as wrong."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            ans = json.loads(m)["answer"]
            break
        except (ValueError, KeyError, TypeError):
            continue
    else:
        return False, None
    g, kind = q["answer"], q["answer_type"]
    try:
        if kind == "set":
            return set(ans) == set(g), ans
        if kind == "bool":
            return isinstance(ans, bool) and ans == g, ans
        if kind == "int":
            return int(ans) == g, ans
        if kind == "seconds":   # 5% tolerance
            return abs(float(ans) - g) <= max(1, 0.05 * g), ans
        if kind == "time":
            t = lambda s: datetime.strptime(str(s).strip()[-8:], "%H:%M:%S")
            return abs((t(ans) - t(g)).total_seconds()) <= 2, ans
        return str(ans).strip() == g, ans
    except (ValueError, TypeError):
        return False, ans


def chat(args, messages, use_tools=False):
    body = {"messages": messages, "temperature": 0, "max_tokens": 6000 if args.think else 600,
            "chat_template_kwargs": {"enable_thinking": args.think}, "cache_prompt": True}
    if use_tools:
        body["tools"] = [{"type": "function", "function": schemas.QUERY_EVENT_LOG}]
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    return d["choices"][0]["message"], d["usage"], d["choices"][0]["finish_reason"]


def ask_full(args, events, q):
    log = "\n".join(f"{a:%H:%M:%S}-{b:%H:%M:%S} {l}" for l, a, b in events)
    msgs = [{"role": "system", "content": BASE + "Below is the complete sound log. Each line is "
             f"'start-end kind' and counts as one event. Answer from this log.\n\n{log}"},
            {"role": "user", "content": user_prompt(q)}]
    m, u, fin = chat(args, msgs)
    return m.get("content"), u["prompt_tokens"], u["completion_tokens"], [], fin


def ask_sql(args, events, q):
    msgs = [{"role": "system", "content": BASE + "Query the sound log with the tool before answering."},
            {"role": "user", "content": user_prompt(q)}]
    calls, out = [], 0
    for _ in range(5):
        m, u, fin = chat(args, msgs, use_tools=True)
        out += u["completion_tokens"]
        if not m.get("tool_calls"):
            break
        msgs.append({k: m[k] for k in ("role", "content", "tool_calls") if k in m})
        for c in m["tool_calls"]:
            try:
                params = json.loads(c["function"]["arguments"])
                res = tools.query_event_log(params)
            except Exception as e:
                params, res = c["function"]["arguments"], json.dumps({"error": str(e)})
            calls.append({"params": params, "truncated": json.loads(res).get("truncated")})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": res})
    return m.get("content"), u["prompt_tokens"], out, calls, fin


def fill_db(path, events):
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, label TEXT, onset TEXT, "
                "offset TEXT, confidence REAL, scene TEXT, source TEXT)")
    con.executemany("INSERT INTO events (label, onset, offset, confidence) VALUES (?,?,?,0.9)",
                    [(l, a.strftime(FMT), b.strftime(FMT)) for l, a, b in events])
    con.commit()
    con.close()


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--timelines", type=int, default=12, help="use only the first N timelines")
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    ap.add_argument("--methods", nargs="+", default=["full", "sql"])
    ap.add_argument("--think", action="store_true")
    args = ap.parse_args()
    tools.DB = Path(tempfile.mkdtemp()) / "qa.sqlite"

    out = Path(args.out)
    done = {(r["id"], r["method"], r["think"]) for r in read_jsonl(out)} if out.exists() else set()
    groups = {}
    for q in read_jsonl(LONG_LOG / "questions.jsonl"):
        if q["timeline"] < args.timelines and q["minutes"] in args.lengths:
            groups.setdefault((q["timeline"], q["minutes"]), []).append(q)

    with open(out, "a") as f:
        for (i, minutes), qs in groups.items():
            events = [(e["label"], datetime.strptime(e["onset"], FMT), datetime.strptime(e["offset"], FMT))
                      for e in read_jsonl(LONG_LOG / f"logs/timeline_{i:02d}.jsonl")]
            events = [e for e in events if e[1] >= NOW - timedelta(minutes=minutes)]
            fill_db(tools.DB, events)
            for method in args.methods:
                ask = ask_full if method == "full" else ask_sql
                for q in qs:
                    if (q["id"], method, args.think) in done:
                        continue
                    t0 = time.time()
                    text, ptok, ctok, calls, fin = ask(args, events, q)
                    ok, pred = grade(q, text)
                    f.write(json.dumps({
                        **q, "method": method, "think": args.think, "prediction": pred,
                        "correct": ok, "raw": text, "calls": calls, "finish": fin,
                        "prompt_tokens": ptok, "completion_tokens": ctok,
                        "latency": round(time.time() - t0, 2)}) + "\n")
                    f.flush()
            print(f"timeline {i}, {minutes} min done", flush=True)


if __name__ == "__main__":
    main()
