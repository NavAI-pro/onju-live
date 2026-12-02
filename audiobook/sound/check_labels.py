"""What does a sound file actually contain? Zero-shot check with LAION CLAP.

usage: python audiobook/sound/check_labels.py "label a|label b|label c" file1.wav file2.wav ...

Prints the three most likely labels per file. Run it on every sound before it goes into a mix,
with the label you expect plus the things it could be mistaken for, for example
  "camel bells|goat or sheep bell|cow mooing|birds|music|people talking".
A library sound called "dawn at a cow pasture" or a generated "children shouting" is not always
what its name says.
"""
import subprocess
import sys

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

labels, files = sys.argv[1].split("|"), sys.argv[2:]
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
with torch.no_grad():
    text = model.get_text_features(**proc(text=labels, return_tensors="pt", padding=True))
    text = text / text.norm(dim=-1, keepdim=True)
    for f in files:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32)
        audio = model.get_audio_features(**proc(audios=[x[:480000]], sampling_rate=48000, return_tensors="pt"))
        audio = audio / audio.norm(dim=-1, keepdim=True)
        probs = (audio @ text.T * 100).softmax(-1)[0]
        top = sorted(zip(probs.tolist(), labels), reverse=True)[:3]
        print(f"{f:48s}", " | ".join(f"{label} {p:.2f}" for p, label in top))
