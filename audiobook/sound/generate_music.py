"""Instrumental music cues with ACE-Step 1.5 turbo (DiT only, no language model).

usage: ACE_REPO=<ACE-Step-1.5 checkout> python audiobook/sound/generate_music.py <out_dir> "name|seconds|seed|caption" ...

Environment:
  ACE_REPO     path to a checkout of https://github.com/ACE-Step/ACE-Step-1.5 (required)
  ACE_DEVICE   "cpu" (default, the only one verified) or "auto" / "mps" / "cuda"
  ACE_THREADS  CPU threads (default 2)

Checkpoints are downloaded on first use into <repo>/out/sound_design/ace (about 6 GB).
On CPU it needs the whole machine: about 14 GB of RAM at peak and roughly 4x the cue's length.
Generate several seeds per cue and choose with pick_take.py.
"""
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["ACE_REPO"])
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("ACE_THREADS", "2")))
from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402
from acestep.core.generation.handler.vae_decode import VaeDecodeMixin  # noqa: E402

# On CPU the default 256-frame decode chunks exhaust RAM; decode in small tiles instead.
_orig_tiled = VaeDecodeMixin.tiled_decode


def _small_tiles(self, latents, chunk_size=None, overlap=64, offload_wav_to_cpu=None):
    import gc
    gc.collect()
    return _orig_tiled(self, latents, chunk_size=48, overlap=12, offload_wav_to_cpu=True)


VaeDecodeMixin.tiled_decode = _small_tiles

out_dir = Path(sys.argv[1])
root = Path(__file__).resolve().parents[2] / "out/sound_design/ace"
dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=str(root), config_path="acestep-v15-turbo",
                                 device=os.environ.get("ACE_DEVICE", "cpu"))
print(msg, ok, flush=True)
for job in sys.argv[2:]:
    name, secs, seed, caption = job.split("|", 3)
    t = time.time()
    params = GenerationParams(caption=caption, lyrics="[Instrumental]", instrumental=True, duration=float(secs),
                              inference_steps=8, seed=int(seed), thinking=False, use_cot_metas=False,
                              use_cot_caption=False, use_cot_language=False)
    res = generate_music(dit, None, params, GenerationConfig(batch_size=1, audio_format="wav"),
                         save_dir=str(root / "tmp"))
    if not res.success:
        print(name, "FAILED", res.error, flush=True)
        continue
    shutil.copy(res.audios[0]["path"], out_dir / f"{name}.wav")
    print(name, f"{time.time() - t:.0f}s", flush=True)
