"""Run the agent's detector over the Track 2 recording as in live listening (independent
10 s chunks), write the detected log, and score it against data/audio/truth_log.jsonl.
The released data/audio/panns_log.jsonl was produced this way. Needs the PANNs checkpoint.
Usage: python benchmark/detect_audio.py [--out results/panns_log.jsonl]
"""
import argparse
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import soundfile as sf
from common import AUDIO, AUDIO_PARTS, AUDIO_START as START, FMT, LABELS, ROOT, SR

sys.path.insert(0, str(ROOT / "scripts"))
from detect import detect  # noqa: E402

CHUNK_S = 10      # same as live listening
MERGE_GAP_S = 5   # same as the query tool
COLLAR_S = 1      # tolerance when matching a detection to a true event


def merge(events):
    """Join same-label events at most MERGE_GAP_S apart, as the query tool does."""
    out, last = [], {}
    for label, on, off in sorted(events, key=lambda e: e[1]):
        m = last.get(label)
        if m and (on - m[2]).total_seconds() <= MERGE_GAP_S:
            m[2] = max(m[2], off)
        else:
            last[label] = m = [label, on, off]
            out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/panns_log.jsonl"))
    out = Path(ap.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # each part is a whole number of 10 s chunks, so chunks match the original single file
    blocks = itertools.chain.from_iterable(
        sf.blocks(p, blocksize=SR * CHUNK_S, dtype="float32") for p in AUDIO_PARTS)
    rows = []
    for i, block in enumerate(blocks):
        t0 = START + timedelta(seconds=i * CHUNK_S)
        for e in detect(block):
            rows.append({"label": e["label"],      # onsets rounded down, offsets up, as in the live event log
                         "onset": (t0 + timedelta(seconds=math.floor(e["onset"]))).strftime(FMT),
                         "offset": (t0 + timedelta(seconds=math.ceil(e["offset"]))).strftime(FMT),
                         "confidence": e["confidence"]})
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    p = lambda s: datetime.strptime(s, FMT)
    det = merge([(r["label"], p(r["onset"]), p(r["offset"])) for r in rows])
    truth = [(r["label"], p(r["onset"]), p(r["offset"]))
             for r in map(json.loads, open(AUDIO / "truth_log.jsonl"))]
    c = timedelta(seconds=COLLAR_S)
    used, tp, confused = set(), Counter(), Counter()
    for label, on, off in truth:
        hits = [j for j, d in enumerate(det) if j not in used and d[0] == label
                and d[1] < off + c and d[2] > on - c]
        if hits:
            used.add(hits[0])
            tp[label] += 1
    for j, d in enumerate(det):
        if j not in used:
            src = next((l for l, on, off in truth if d[1] < off + c and d[2] > on - c), "background")
            confused[d[0], src] += 1
    n_true, n_det = Counter(t[0] for t in truth), Counter(d[0] for d in det)
    print(f"{len(rows)} raw detections, {len(det)} after merging, {len(truth)} true events")
    print(f"{'label':<16}{'true':>5}{'hit':>5}{'miss':>5}{'false':>6}")
    for l in LABELS:
        print(f"{l:<16}{n_true[l]:>5}{tp[l]:>5}{n_true[l] - tp[l]:>5}{n_det[l] - tp[l]:>6}")
    t, d, n = sum(tp.values()), len(det), len(truth)
    print(f"overall P={t / max(d, 1):.2f} R={t / n:.2f} F1={2 * t / (d + n):.2f}")
    print("false detections (label, actual sound):", confused.most_common())


if __name__ == "__main__":
    main()
