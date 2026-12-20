"""Shared constants and paths of the benchmark. These values are fixed: the data was built with them."""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONG_LOG = ROOT / "data/long_log"     # Track 1: questions.jsonl + logs/timeline_XX.jsonl
AUDIO = ROOT / "data/audio"           # Track 2: audio, questions, ground-truth and detected logs
AUDIO_PARTS = [AUDIO / "audio_part1.flac", AUDIO / "audio_part2.flac"]  # 19:00-19:30, 19:30-20:00

FMT = "%Y-%m-%d %H:%M:%S"
LENGTHS = [5, 15, 60, 240, 480]       # Track 1 log lengths in minutes, all ending at NOW
NOW = datetime(2026, 12, 15, 20, 0, 0)  # Track 1 question time
AUDIO_START = datetime(2026, 12, 15, 19, 0, 0)  # Track 2 recording start
SR = 32000
LABELS = ["dog_bark", "baby_cry", "knock", "glass_break", "vacuum_cleaner", "alarm_clock",
          "siren", "toilet_flush", "keyboard_typing", "cat", "snoring", "cough"]
