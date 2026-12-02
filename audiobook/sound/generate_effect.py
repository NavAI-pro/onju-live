"""Generate sound effects from text with AudioLDM2, three takes per prompt.

usage: python audiobook/sound/generate_effect.py <out_dir> "name|seconds|prompt" ...

Writes <name>_take0.wav .. _take2.wav (16 kHz). The model is a last resort: its audio is low-fidelity
and it often produces something other than what was asked. Always run check_labels.py on the takes
and prefer a real recording when one exists. AudioLDM2's weights are licensed for non-commercial use.
"""
import os
import sys
import time

import soundfile as sf
import torch
from diffusers import AudioLDM2Pipeline

torch.set_num_threads(int(os.environ.get("SFX_THREADS", "4")))
dest = sys.argv[1]
pipe = AudioLDM2Pipeline.from_pretrained("cvssp/audioldm2", torch_dtype=torch.float32)
negative = "low quality, muffled, music, speech, distortion, noise"
for job in sys.argv[2:]:
    name, secs, prompt = job.split("|", 2)
    started = time.time()
    takes = pipe(prompt, negative_prompt=negative, num_inference_steps=100, audio_length_in_s=float(secs),
                 num_waveforms_per_prompt=3, generator=torch.Generator().manual_seed(1)).audios
    for k, audio in enumerate(takes):
        sf.write(f"{dest}/{name}_take{k}.wav", audio, 16000)
    print(name, f"{time.time() - started:.0f}s", flush=True)
