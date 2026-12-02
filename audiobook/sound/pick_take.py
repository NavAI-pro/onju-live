"""Rank candidate audio files against a text description with LAION CLAP.

usage: python audiobook/sound/pick_take.py "<description>" file1.wav file2.wav ...
Prints one line per file, best first: score and path.
"""
import subprocess
import sys

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

text, files = sys.argv[1], sys.argv[2:]
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")


def load(path, sr=48000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


with torch.no_grad():
    t = model.get_text_features(**proc(text=[text], return_tensors="pt", padding=True))
    t = t / t.norm(dim=-1, keepdim=True)
    scores = []
    for f in files:
        x = load(f)
        # Score 10 s windows and average, so long music cues are judged throughout.
        wins = [x[i:i + 480000] for i in range(0, max(1, len(x) - 240000), 480000)] or [x]
        a = model.get_audio_features(**proc(audios=wins, sampling_rate=48000, return_tensors="pt"))
        a = a / a.norm(dim=-1, keepdim=True)
        scores.append((float((a @ t.T).mean()), f))
for s, f in sorted(scores, reverse=True):
    print(f"{s:.3f} {f}")
