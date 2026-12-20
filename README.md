# Hermes-Ears: AAQA Benchmark and Agent Evaluation

This repository contains the **AAQA** (Audio Agent QA) benchmark and the code that evaluates
the **Hermes-Ears** agent on it. Hermes-Ears is a fully local agent that listens to a home,
turns sound into a timestamped event log, and answers questions about that log.

AAQA asks: *can a small language model answer questions about what a home microphone heard?*
Every question has one exact answer, computed by a program from a ground-truth event log.
Grading is rule-based; no LLM judge is used.

The benchmark has two tracks:

| Track | What it tests | Logs | Questions |
|---|---|---|---|
| **1. Long-Log** | Does a longer event history hurt answers? Perception is assumed perfect. | 12 synthetic 8-hour logs, each cut to its last 5, 15, 60, 240 and 480 minutes | 660 |
| **2. Audio** | What do real detection errors cost? | One 60-minute recording, its ground-truth log, and the log detected by the agent | 180 (one every 20 s) |

The scripts that generated the benchmark are not included. This repository holds the
finished data and the evaluation code.

## Main results

Qwen3-4B (Q4_K_M), temperature 0, thinking off. The **full log** method puts every event
in the prompt. The **tool** method gives the model one query tool, `query_event_log`.

**Track 1, controlled questions** (identical questions at every length; only older history is added):

| Log length (min) | 5 | 15 | 60 | 240 | 480 |
|---|---|---|---|---|---|
| Full log | 61.9 | 29.8 | 21.4 | 19.0 | 16.7 |
| Tool | 89.3 | 83.3 | 83.3 | 83.3 | 83.3 |

**Track 2, all 180 questions:**

| Method | Ground-truth log | Detected log |
|---|---|---|
| Full log | 38.9 | 32.2 |
| Tool | 80.0 | 58.3 |

The model outputs behind these numbers are in `results/`. Run `benchmark/summarize.py` to
get the full breakdown.

## Repository layout

```
benchmark/
  common.py         shared constants and data paths
  run.py            Track 1 runner; also defines the grader used by both tracks
  run_audio.py      Track 2 runner
  detect_audio.py   re-run the agent's detector on the Track 2 recording and score it
  summarize.py      accuracy tables from a result file
  plot.py           the paper's result figures
data/
  long_log/         Track 1: questions.jsonl and logs/timeline_00..11.jsonl
  audio/            Track 2: audio_part{1,2}.flac, questions.jsonl, truth_log.jsonl, panns_log.jsonl
plugin/hermes-ears/ the agent's tool: query_event_log (schemas.py, tools.py) and its Hermes plugin wrapper
scripts/            the agent's sound event detector (detect.py, vocab.py)
config/             per-label detection thresholds
results/            model outputs reported in the paper
```

## Setup

Python 3.10 or newer.

**Evaluating answers** (`run.py`, `run_audio.py`, `summarize.py`) needs only the Python
standard library and an OpenAI-compatible chat server with tool calling. We used
[llama.cpp](https://github.com/ggml-org/llama.cpp):

```bash
llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M --jinja -c 28672 -np 1 --port 8080
```

**Re-running detection** (`detect_audio.py`) and **plots** (`plot.py`) need the packages in
`requirements.txt`:

```bash
pip install -r requirements.txt
```

`detect_audio.py` also needs the PANNs CNN14 DecisionLevelMax checkpoint at
`models/panns/Cnn14_DecisionLevelMax.pth`:

```bash
mkdir -p models/panns
curl -L -o models/panns/Cnn14_DecisionLevelMax.pth \
  "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
```

## Usage

```bash
# Track 1: 12 timelines x 5 lengths x 11 questions x {full, sql}
python benchmark/run.py --out results/my_long_log.jsonl
# quick check: one timeline, two lengths
python benchmark/run.py --out results/smoke.jsonl --timelines 1 --lengths 5 60

# Track 2: 180 questions x {truth, panns} logs x {full, sql}
python benchmark/run_audio.py --out results/my_audio.jsonl
# quick check: every 30th question
python benchmark/run_audio.py --out results/smoke_audio.jsonl --step 30

# Accuracy tables
python benchmark/summarize.py results/my_long_log.jsonl

# Optional: re-run detection on the recording (writes results/panns_log.jsonl; about 1 min on CPU)
python benchmark/detect_audio.py
```

Both runners take `--url` (default `http://127.0.0.1:8080`) and resume an interrupted run:
re-running with the same `--out` skips questions already answered. The tool reads a
temporary SQLite database, and its clock is set to each question's time.

To evaluate another model, serve it behind the same API and pass its `--url`. Each question
is sent on its own, with no chat history.

## Task and methods

Each instance has an event log, a current time, a question, and a gold answer. Two methods
are compared on the same events:

- **Full log** (`full`): the system prompt holds every event, one per line
  (`19:57:07-19:57:12 baby_cry`), then the question.
- **Tool** (`sql`): the prompt holds no events. The model calls `query_event_log` with
  `last_minutes`, or with `start`/`end`, plus an optional `event_type`. Fixed code builds
  the SQL, merges same-label events at most 5 s apart, and returns the current time, a
  per-label summary (count, total seconds), and up to 50 events, oldest first. The model
  never writes SQL and never does arithmetic.

Both prompts give the current time and the 12 monitored labels: `dog_bark`, `baby_cry`,
`knock`, `glass_break`, `vacuum_cleaner`, `alarm_clock`, `siren`, `toilet_flush`,
`keyboard_typing`, `cat`, `snoring`, `cough`.

## Question types

| Type | Example | Answer |
|---|---|---|
| Recent | Which kinds of sounds occurred in the last 5 minutes? | set of labels |
| Exists | Did knock occur in the last 5 minutes? | true / false |
| Range | Which kinds of sounds occurred between 19:55 and 19:57? | set of labels |
| Last time | At what time did the most recent baby_cry start? | `HH:MM:SS` |
| Count | How many times did toilet_flush occur in the last 5 minutes? | integer |
| Duration | How many seconds did cat last in total in the last 5 minutes? | integer (seconds) |
| Order | Considering first occurrences in the last 5 minutes, which came first: cat or toilet_flush? | label |

The model must end its reply with JSON, for example `{"answer": 3}`. The grader reads the
last parsable JSON object in the reply. A reply without one is wrong.

| Answer type | Correct if |
|---|---|
| set | exactly the same labels, in any order |
| bool, int, label | equal |
| time | within 2 s (Track 2: 3 s) |
| seconds | within max(1 s, 5%) (Track 2: max(2 s, 20%), and not 0) |

## Data

### Track 1: Long-Log (`data/long_log/`)

- `logs/timeline_XX.jsonl`: 12 independent logs, each covering 12:00 to 20:00 on
  2026-12-15. One event per line: `{"label", "onset", "offset"}`, times as
  `YYYY-MM-DD HH:MM:SS`. Each log has about 100 events per hour (800 to 846 in total).
  Two labels never occur in each log. Events never overlap and are more than 5 s apart.
- The five lengths are the last 5, 15, 60, 240 and 480 minutes of each log, all ending at
  20:00, the time every question is asked. On average they contain 8, 26, 105, 414 and 822
  events.
- `questions.jsonl`: 660 questions, 11 per (timeline, length). Fields: `id`, `timeline`,
  `minutes`, `n_events`, `type`, `question`, `answer`, `answer_type`.
  - `c_*` (**controlled**, 7 per log): about the last 5 minutes only. The same questions,
    with the same answers, appear at every length.
  - `g_*` (**growing**, 4 per log): about the entire log, or a random 2-minute range in it.

### Track 2: Audio (`data/audio/`)

- `audio_part1.flac`, `audio_part2.flac`: one 60-minute, 32 kHz mono recording
  (19:00 to 20:00), split at 19:30 to stay under GitHub's file-size limit. It contains 100
  ESC-50 clips from folds 4 and 5, mixed at 10 to 25 dB SNR over pink noise with a faint
  60 Hz hum. Folds 4 and 5 were not used to choose the detection thresholds.
- `truth_log.jsonl`: the 100 inserted events: `{"label", "onset", "offset", "clip", "snr_db"}`.
  All gold answers come from this log.
- `panns_log.jsonl`: the agent's detector output, before merging:
  `{"label", "onset", "offset", "confidence"}`. `detect_audio.py` reproduces it exactly.
  After merging it has 96 events (90 hits, 10 misses, 6 false detections; P 0.94, R 0.90).
- `questions.jsonl`: 180 questions, one every 20 s. Fields: `id`, `time` (when it is
  asked), `second`, `n_events`, `type`, `question`, `answer`, `answer_type`. A question only
  sees events that ended before its `time`. Windowed (`*_window`) and "so far today"
  (`*_so_far`) variants alternate.

### Results (`results/`)

One JSON line per (question, method[, log]). The line has the question's fields plus
`method` (`full` or `sql`), `log` (Track 2: `truth` or `panns`), `prediction`, `correct`,
`raw` (the model's final reply), `calls` (tool arguments, and whether the result was
truncated), `finish`, `prompt_tokens`, `completion_tokens` and `latency` (seconds).

## Using the tool with Hermes

`plugin/hermes-ears/` is a plugin for the Hermes agent framework that registers
`query_event_log`. To install it, link the folder into Hermes's plugin directory:

```bash
ln -s "$PWD/plugin/hermes-ears" ~/.hermes/plugins/hermes-ears
```

The tool reads `db/events.sqlite` in this repository and appends every call to
`results/tool_calls.jsonl`. Live microphone capture is not part of this repository, so the
database must be filled by other means.

## Limitations

- Track 1 logs are synthetic and evenly spread over the day. They isolate the effect of log
  length but do not follow real daily patterns.
- Track 2 is a single recording of clean, non-overlapping clips over synthetic noise. This
  is easier than a real room.
- Questions are templated, single-turn and in English.

## Acknowledgements

The Track 2 recording is built from [ESC-50](https://github.com/karolpiczak/ESC-50)
(K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015).
`truth_log.jsonl` names the source clip of every event. Sound detection uses
[PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) (Kong et al., 2020).
