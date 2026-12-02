"""Sparse sound design for the showcase demo (Saodat sohili, sections 4 and 14, voice 090).

Rules taken from audiobook / audio-drama practice:
  * the narrator is the show; most of the runtime is dry narration
  * establish a place with a few seconds of sound at the start of a scene, then take it away
  * only sounds the text itself calls for; no effect per noun
  * music at transitions and the ending, not under ordinary narration
  * one accent on the key moment, slow fades, nothing sudden

usage: python audiobook/sound/scenes/saodat_sohili_bazaar.py <out.mp3>      (also writes <out>_bed_only.mp3 for checking)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
DATA = Path(__file__).resolve().parents[3] / "out"      # generated files live in <repo>/out (not in git)
RAW = DATA / "sound_design/raw"
VOICE_DIR = DATA / "saodat_sohili/voice_090"
out_path = Path(sys.argv[1])
rng = np.random.default_rng(5)

PRE = 3.5          # bazaar alone before the first word
A_END = 139.6      # section 4 up to "Hofiz Ko'ykiy sekin iziga qaytdi."
GAP = 7.0          # musical bridge between the two scenes
B_LEN = 50.92      # all of section 14
OUTRO = 13.0


def load(path, mono=True):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1" if mono else "2", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).copy()
    return x if mono else x.reshape(-1, 2)


db = lambda v: 10 ** (v / 20)
rms = lambda x: float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def norm(x):
    flat = np.abs(x).reshape(len(x), -1).max(1)
    return x / max(rms(x[flat > 1e-4]), 1e-6)


def lowpass(x, hz):
    return sosfilt(butter(2, hz, "low", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def highpass(x, hz):
    return sosfilt(butter(2, hz, "high", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def tile(x, n):
    """Loop with 0.25 s crossfades."""
    xf = int(0.25 * SR)
    out = np.zeros((n,) + x.shape[1:], np.float32)
    ramp = np.linspace(0, 1, xf, dtype=np.float32)
    ramp = ramp[:, None] if x.ndim == 2 else ramp
    pos = 0
    while pos < n:
        seg = x.copy()
        seg[:xf] *= ramp
        seg[-xf:] *= ramp[::-1]
        m = min(len(seg), n - pos)
        out[pos:pos + m] += seg[:m]
        pos += len(x) - xf
    return out


def wide(x, delay=0.023):
    d = int(delay * SR)
    return np.stack([x, np.concatenate([np.zeros(d, np.float32), x[:-d]])], 1)


def keys(n, pts):
    s, d = zip(*pts)
    return db(np.interp(np.arange(n) / SR, s, d)).astype(np.float32)


# ---- narration timeline ----------------------------------------------------------------
sec4 = load(VOICE_DIR / "004.mp3")[: int(A_END * SR)]
sec14 = load(VOICE_DIR / "014.mp3")
A0, B0 = PRE, PRE + A_END + GAP
N = int((B0 + len(sec14) / SR + OUTRO) * SR)
END = N / SR
a = lambda t: A0 + t
b = lambda t: B0 + t
voice = np.zeros(N, np.float32)
voice[int(A0 * SR):int(A0 * SR) + len(sec4)] = sec4
voice[int(B0 * SR):int(B0 * SR) + len(sec14)] = sec14
ref = rms(voice[np.abs(voice) > 0.02])

bed = np.zeros((N, 2), np.float32)


def add(x, at, level, env=None):
    """x: stereo, RMS-normalised. level: dB relative to the narrator's speech level."""
    i = int(at * SR)
    x = x[: max(0, N - i)]
    g = np.full(len(x), ref * db(level), np.float32)
    if env is not None:
        g = g * env[i:i + len(x)]
    bed[i:i + len(x)] += x * g[:, None]


SILENT = -70

# ---- CUE 1: establish the caravanserai, then take it away ---------------------------------
# The first sentence is itself about the noise ("har qachongidan ko'ra sershovqin: ... savdogarlar,
# hammollar, tilanchilar, sayoq sozandalar"), so the crowd plays under that sentence only.
crowd = lowpass(wide(norm(tile(highpass(norm(load(RAW / "ld2_bazaar_take0.wav")), 150), N))), 6500)
crowd_env = keys(N, [(0, SILENT), (0.3, -30), (2.5, 0), (PRE - 0.3, 0), (PRE + 1.2, -9),       # dips as the voice enters
                     (a(19.0), -9), (a(22.6), -8), (a(27.0), SILENT), (END, SILENT)])
add(crowd, 0, -13, crowd_env)
# The wandering musicians named at the end of that sentence: distant, and gone with the crowd.
mus = lowpass(norm(load(RAW / "acx_musicians_11.wav", mono=False)), 3800)
mus_env = keys(N, [(0, SILENT), (1.0, -8), (PRE, -6), (PRE + 1.2, -14), (a(19.0), -12), (a(22.4), -8),
                   (a(27.5), SILENT), (END, SILENT)])
add(tile(mus, N), 0, -18, mus_env)

# ---- CUE 2: one accent on the key moment, the madman's first cry ----------------------------
t = np.arange(int(4.0 * SR)) / SR
hit = np.sin(2 * np.pi * np.cumsum(50 * np.exp(-t * 1.0) + 30) / SR) * np.exp(-t * 1.3)
hit = norm(hit.astype(np.float32))
add(np.stack([hit, hit], 1), a(61.77) - 0.03, -17)

# ---- CUE 3: a musical bridge between the two scenes (music only where nobody is speaking) ---
theme = norm(load(RAW / "acx_finale_22.wav", mono=False))
bridge = theme[: int(11 * SR)]
bridge_env = keys(N, [(0, SILENT), (a(A_END) - 0.4, SILENT), (a(A_END) + 1.8, 0), (b(0) - 1.0, 0),
                      (b(0) + 0.6, -12), (b(4.5), SILENT), (END, SILENT)])
add(bridge, a(A_END) - 0.4, -11, bridge_env)

# ---- CUE 4: the caravan bell, only from the sentence that mentions it -----------------------
# "Karvon qo'ng'irog'idan atrofga ... hazin sadolar taraladi" starts at 28.64 s of section 14.
bells = lowpass(norm(tile(highpass(norm(load(RAW / "ld2_bells_take2.wav")), 250), N)), 6000)
bell_env = keys(N, [(0, SILENT), (b(27.4), SILENT), (b(29.5), -3), (b(33.2), -3), (b(33.8), 0), (b(34.4), -4),
                    (b(B_LEN), -4), (b(B_LEN) + 1.5, 0), (b(B_LEN) + 5, -8), (END - 1, -30), (END, SILENT)])
add(wide(bells, 0.031), 0, -21, bell_env)

# ---- CUE 5: closing music, quiet under the last sentence, opening up after the final line ---
fin_env = keys(N, [(0, SILENT), (b(38.4), SILENT), (b(41), -13), (b(B_LEN), -11), (b(B_LEN) + 2.5, 0),
                   (END - 4.5, 0), (END, SILENT)])
start = b(38.4)
add(theme[: N - int(start * SR)], start, -10, fin_env)

# ---- master: fixed gain to audiobook loudness, no automatic level riding ---------------------
mix = bed + np.stack([voice, voice], 1)


def write(data, path, gain_db):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                    "-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.89:attack=5:release=80",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(path)], input=data.astype(np.float32).tobytes(), check=True)


probe = subprocess.run(["ffmpeg", "-hide_banner", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-af", "loudnorm=I=-16:print_format=json", "-f", "null", "-"],
                       input=mix.tobytes(), capture_output=True).stderr.decode()
measured = float(json.loads(re.search(r"\{[^{}]*\}", probe, re.S).group(0))["input_i"])
gain = -16.0 - measured
write(mix, out_path, gain)
write(bed, out_path.with_name(out_path.stem + "_bed_only.mp3"), gain)

# Report how much of the runtime carries any sound besides the narrator.
frame = SR // 10
level = np.sqrt(np.mean(bed[: N // frame * frame].reshape(-1, frame, 2) ** 2, axis=(1, 2)))
audible = level > ref * db(-45)
speaking = np.sqrt(np.mean(voice[: N // frame * frame].reshape(-1, frame) ** 2, axis=1)) > ref * db(-30)
print(f"{END:.1f}s, gain {gain:+.1f} dB -> {out_path}")
print(f"sound besides the narrator: {audible.mean() * 100:.0f}% of runtime; "
      f"under speech: {(audible & speaking).sum() / speaking.sum() * 100:.0f}% of speech time")
