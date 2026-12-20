"""Home sound vocabulary: maps our labels to AudioSet classes."""
import numpy as np
from panns_inference import labels

VOCAB = {
    "dog_bark": ["Dog", "Bark", "Bow-wow", "Yip", "Howl", "Growling"],
    "baby_cry": ["Baby cry, infant cry", "Crying, sobbing"],
    "doorbell": ["Doorbell", "Ding-dong"],
    "knock": ["Knock"],
    "glass_break": ["Glass", "Shatter", "Breaking"],
    "smoke_alarm": ["Smoke detector, smoke alarm", "Fire alarm", "Alarm"],
    "vacuum_cleaner": ["Vacuum cleaner"],
    "running_water": ["Water tap, faucet", "Sink (filling or washing)", "Water"],
    "speech": ["Speech"],
    "music": ["Music"],
    "alarm_clock": ["Alarm clock"],  # not "Beep, bleep": it also fires on other appliances
    "siren": ["Siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)"],
    "toilet_flush": ["Toilet flush"],
    "keyboard_typing": ["Typing", "Computer keyboard"],
    "cat": ["Cat", "Meow", "Purr", "Caterwaul", "Hiss"],
    "snoring": ["Snoring", "Snort"],
    "cough": ["Cough", "Throat clearing"],
}

# ESC-50 category -> our label. Only these labels can be calibrated, and only
# calibrated labels (those in config/thresholds.json) are actually detected.
ESC_TO_VOCAB = {
    "dog": "dog_bark",
    "crying_baby": "baby_cry",
    "door_wood_knock": "knock",
    "glass_breaking": "glass_break",
    "vacuum_cleaner": "vacuum_cleaner",
    "clock_alarm": "alarm_clock",
    "siren": "siren",
    "toilet_flush": "toilet_flush",
    "keyboard_typing": "keyboard_typing",
    "cat": "cat",
    "snoring": "snoring",
    "coughing": "cough",
}

VOCAB_LABELS = list(VOCAB)
_IDX = {}
for key, names in VOCAB.items():
    missing = [n for n in names if n not in labels]
    if missing:
        raise ValueError(f"{key}: unknown AudioSet labels {missing}")
    _IDX[key] = [labels.index(n) for n in names]


def group_frames(frames):
    """(time, 527) -> (time, len(VOCAB_LABELS)), max over each group."""
    return np.stack([frames[:, _IDX[k]].max(axis=1) for k in VOCAB_LABELS], axis=1)
