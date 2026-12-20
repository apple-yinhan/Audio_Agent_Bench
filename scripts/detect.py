"""Detect home sound events with onset/offset times (PANNs SED + calibrated vocab)."""
import sys
import json
from pathlib import Path
import numpy as np
import librosa
from panns_inference import SoundEventDetection
from vocab import VOCAB_LABELS, group_frames

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "models/panns/Cnn14_DecisionLevelMax.pth"
SR, FPS = 32000, 100

with open(ROOT / "config/thresholds.json") as f:
    THRESHOLDS = json.load(f)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SoundEventDetection(checkpoint_path=str(CKPT), device="cpu")
    return _model


def _runs(active):
    d = np.diff(np.concatenate([[0], active.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect(audio, merge_gap=1.0):
    """audio: file path or 32 kHz mono numpy array. Returns a list of events."""
    if isinstance(audio, (str, Path)):
        audio, _ = librosa.load(audio, sr=SR, mono=True)
    frames = group_frames(get_model().inference(audio[None, :])[0])
    events = []
    for label, thr in THRESHOLDS.items():
        col = frames[:, VOCAB_LABELS.index(label)]
        merged = []
        for s, e in _runs(col >= thr):
            if merged and (s - merged[-1][1]) / FPS <= merge_gap:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for s, e in merged:
            events.append({
                "label": label,
                "onset": round(s / FPS, 2),
                "offset": round(e / FPS, 2),
                "confidence": round(float(col[s:e].max()), 3),
            })
    return sorted(events, key=lambda x: x["onset"])


if __name__ == "__main__":
    print(json.dumps(detect(sys.argv[1]), indent=2))
