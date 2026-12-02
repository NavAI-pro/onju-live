"""Showcase demo: the last scene of "Sirli yulduz" (the teacher leaves on the tractor), voice 090.

Every sound here is one the author names in the text. Cues are placed by sentence, looked up in the
narration manifest, so they stay in sync if the narration is regenerated.

usage: python audiobook/sound/scenes/sirli_yulduz_tractor.py <out.mp3> [theme.wav]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

SR = 44100
DATA = Path(__file__).resolve().parents[3] / "out"      # generated files live in <repo>/out (not in git)
RAW = DATA / "sound_design/raw2"
VOICE_DIR = DATA / "sirli_yulduz/voice_090"
out_path = Path(sys.argv[1])
THEME = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(9)

START_KEY = "oğir tebranib örnidan turganini"           # first sentence of the excerpt
END_KEY = "singib borar edi"                               # last sentence (the closing "1982." is left out)
LEAD, OUTRO = 0.8, 15.0
SILENT = -70


# ---------------------------------------------------------------- helpers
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


def lp(x, hz):
    return sosfilt(butter(2, hz, "low", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def hp(x, hz):
    return sosfilt(butter(2, hz, "high", fs=SR, output="sos"), x, axis=0).astype(np.float32)


def fade(x, fin=0.01, fout=0.05):
    n = len(x)
    a, b = min(int(fin * SR), n // 2), min(int(fout * SR), n // 2)
    e = np.ones(n, np.float32)
    if a: e[:a] = np.linspace(0, 1, a)
    if b: e[-b:] = np.linspace(1, 0, b)
    return x * (e[:, None] if x.ndim == 2 else e)


def tile(x, n):
    xf = int(0.2 * SR)
    out = np.zeros(n, np.float32)
    ramp = np.linspace(0, 1, xf, dtype=np.float32)
    pos = 0
    while pos < n:
        seg = x.copy()
        seg[:xf] *= ramp
        seg[-xf:] *= ramp[::-1]
        m = min(len(seg), n - pos)
        out[pos:pos + m] += seg[:m]
        pos += len(x) - xf
    return out


def pan(x, p=0.0):
    l, r = np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)
    return np.stack([x * l, x * r], 1) * 1.414


def wide(x, delay=0.021):
    d = int(delay * SR)
    return np.stack([x, np.concatenate([np.zeros(d, np.float32), x[:-d]])], 1)


def repitch(x, cents):
    """Small pitch/length change so repeated footsteps never sound identical."""
    ratio = 2 ** (cents / 1200)
    return resample_poly(x, 1000, int(round(1000 * ratio))).astype(np.float32)


def keys(n, pts):
    pts = sorted(pts)
    s, d = zip(*pts)
    return db(np.interp(np.arange(n) / SR, s, d)).astype(np.float32)


# ---------------------------------------------------------------- narration and sentence map
sentences = json.loads((VOICE_DIR / "manifest.json").read_text())["chapters"]["009"]["sentences"]


def find(key, after=0):
    for i, s in enumerate(sentences):
        if i >= after and key in s["text"]:
            return i
    raise SystemExit(f"sentence not found: {key!r}")


first, last = find(START_KEY), find(END_KEY)
cut0 = sentences[first]["start"] - 0.15
cut1 = sentences[last]["start"] + sentences[last]["duration"] + 0.25
voice_src = load(VOICE_DIR / "009.mp3")[int(cut0 * SR):int(cut1 * SR)]
voice_src = fade(voice_src, 0.05, 0.1)
N = int((LEAD + len(voice_src) / SR + OUTRO) * SR)
END = N / SR
voice = np.zeros(N, np.float32)
voice[int(LEAD * SR):int(LEAD * SR) + len(voice_src)] = voice_src
ref = rms(voice_src[np.abs(voice_src) > 0.02])
V_END = LEAD + len(voice_src) / SR


def S(key, after=None):
    """(start, end) of a sentence in mix time."""
    i = find(key, first if after is None else after)
    s = sentences[i]
    t0 = LEAD + s["start"] - cut0
    return t0, t0 + s["duration"]


# Sidechain follower for ducking.
hop = SR // 100
lev = np.sqrt(np.convolve(voice ** 2, np.ones(hop) / hop, "same"))[::hop]
act = np.clip((20 * np.log10(lev + 1e-9) - 20 * np.log10(ref) + 30) / 12, 0, 1)
fol, y = np.empty_like(act), 0.0
for i, v in enumerate(act):
    c = np.exp(-1 / 3.0) if v > y else np.exp(-1 / 45.0)
    y = c * y + (1 - c) * v
    fol[i] = y
duck = np.interp(np.arange(N), np.arange(len(fol)) * hop, fol).astype(np.float32)

bed = np.zeros((N, 2), np.float32)
log = []


def add(x, at, level, env=None, ducking=0.0, name=None):
    """x stereo, RMS-normalised; level in dB relative to the narrator's speech."""
    i = max(0, int(at * SR))
    x = x[: max(0, N - i)]
    g = np.full(len(x), ref * db(level), np.float32)
    if env is not None:
        g = g * env[i:i + len(x)]
    if ducking:
        g = g * db(-ducking * duck[i:i + len(x)])
    bed[i:i + len(x)] += x * g[:, None]
    if name:
        log.append((at, name))


def spot(file, at, level, p=0.0, ducking=3.0, lowpass=None, fout=0.15, cents=0, name=None):
    x = norm(load(RAW / file))
    if cents: x = repitch(x, cents)
    if lowpass: x = lp(x, lowpass)
    add(pan(fade(x, 0.005, fout), p), at, level, ducking=ducking, name=name or file)


# ================================================================ INSIDE THE BARRACK (quiet)
# "Plash tagida osig'liq turgan rubobning torlari ingrab yuborganday bo'ldi."
t0, t1 = S("rubobning torlari")
spot("synth_rubab_strings.wav", t1 - 0.85, -15, p=0.25, ducking=3, fout=1.0, name="rubab strings brushed by the coat")

# "Eshik yoniga yetib, chiroqni yoqdi."
t0, t1 = S("çiroqni yoqdi")
spot("x-physical-light-switch.wav", t1 + 0.12, -23, p=-0.3, ducking=0, name="light switch")

# "...direktorga ergashib, eshikdan chiqib ketdi."
t0, t1 = S("eşikdan çiqib ketdi")
spot("x-apartment-door-close.wav", t1 + 0.2, -21, p=-0.3, ducking=0, lowpass=5000, name="door closes behind him")

# ================================================================ THE TRACTOR
# One engine, followed from "Tashqarida traktor tarilladi" until it dissolves in the fog.
ign0, ign1 = S("traktor tarilladi")
_, t_out = S("eşikka otildi")                    # he bursts outside: the sound opens up
t_move, _ = S("yöl tomonga burilar")             # the tractor is already moving off
_, t_rev = S("tezlab yurib ketdi")               # "qattiq tarillagancha tezlab yurib ketdi"
dro0, dro1 = S("anglab bölmasdi")                # the engine drowns the teacher's words
far0, far1 = S("ança uzoqlaşib ketdi")
kid0, _ = S("bolalar körindi")
fin0, fin1 = S(END_KEY)

T_IGN = ign1 - 0.25
_, cry1 = S("titroqli yiği")                    # his first cry from the bunk
_, turn1 = S("yöl tomonga burilar")
_, r1 = S("turtib ötib yugurdi")
in0, _ = S("içkari kir")
k0, k1 = S("kuçi boriça yugurdi")
m0, m1 = S("hansirab qolgandi")
s0, s1 = S("sirğanib-sirğanib")
f0, f1 = S("yuztuban yiqildi")
c0, c1 = S("havoni titratdi")
idle = tile(norm(load(RAW / "x-tractor-diesel-idle-loop.wav")), N)
steady = tile(norm(load(RAW / "x-tractor-diesel-steady-emitter.wav")), N)
lane = tile(norm(load(RAW / "x-orchard-tractor-farm-lane-transit-loop.wav")), N)
moving_mix = keys(N, [(0, SILENT), (t_move - 0.5, SILENT), (t_move + 2.0, 0), (END, 0)])
idle_mix = keys(N, [(0, 0), (t_move, 0), (t_move + 3.0, -12), (END, -12)])
engine = idle * idle_mix + (0.7 * lane + 0.6 * steady) * moving_mix
wobble = keys(N, [(t, rng.uniform(-1.2, 1.2)) for t in np.arange(0, END + 4, 2.7)])
engine = norm(engine) * wobble

# Perspective: 0 = beside it in the open, 1 = far away. Inside the barrack it is heard through the wall.
bank = [engine, lp(engine, 2600), lp(engine, 1100), lp(engine, 420)]
dist = np.interp(np.arange(N) / SR,
                 [0, T_IGN, t_out - 0.05, t_out + 0.25, t_rev, dro0, far1, kid0, fin0, fin1 + 2.5, END],
                 [2.6, 2.6, 2.6, 0.0, 0.0, 0.5, 1.4, 2.0, 2.6, 3.0, 3.0]).astype(np.float32)
eng = np.zeros(N, np.float32)
for k, layer in enumerate(bank):
    eng += layer * np.clip(1 - np.abs(dist - k), 0, 1)
eng_env = keys(N, [
    # The engine is brought forward only at the beats the text gives it, and pulled right back between them.
    (0, SILENT), (T_IGN + 1.2, SILENT), (T_IGN + 2.2, -10),          # 1. it starts outside: muffled idle
    (cry1, -10), (cry1 + 2.5, -26), (t_out - 0.05, -26),             #    ...and sinks under the boy's cries
    (t_out + 0.3, 0), (turn1 + 0.4, 0),                              # 2. he bursts out: there it is, turning for the road
    (r1, -14), (in0 - 0.4, -14),                                     #    low while he runs behind it
    (t_rev - 0.3, -4), (t_rev + 0.8, 3), (k1, 2),                    # 3. "qattiq tarillagancha tezlab yurib ketdi"
    (m0 + 1.5, -8), (dro0, -6), (dro1 - 0.2, -3), (dro1 + 0.5, 5),   #    swells where it covers the teacher's words
    (dro1 + 1.5, 0), (far1, -8), (s0 + 1.0, -16), (f0, -30),
    (f1 - 0.3, SILENT), (kid0, SILENT),                              #    silence for the fall and his last cry
    (kid0 + 1.5, -22), (c0, -22), (fin0 - 0.5, -24),                 # 4. far off as the children come
    (fin0 + 1.5, -10), (fin1 - 0.5, -12), (fin1 + 3.5, SILENT), (END, SILENT),   # 5. alone, then gone
])
eng_pan = np.interp(np.arange(N) / SR, [0, t_out, far1, END], [0.15, 0.0, 0.35, 0.45]).astype(np.float32)
l, r = np.cos((eng_pan + 1) * np.pi / 4), np.sin((eng_pan + 1) * np.pi / 4)
add(np.stack([eng * l, eng * r], 1) * 1.414, 0, -16, env=eng_env, ducking=7, name=None)
log.append((T_IGN, "tractor starts outside (heard through the wall)"))
log.append((t_out, "outside: engine in the open"))
log.append((t_rev, "engine revs and pulls away"))
log.append((far1, "engine far off"))
log.append((fin1 + 3.5, "engine gone"))

spot("x-tractor-diesel-ignition.wav", T_IGN, -17, p=0.15, ducking=4, lowpass=700, fout=0.5,
     name=None)
spot("x-tractor-diesel-pullaway.wav", t_rev - 0.2, -12, p=0.1, ducking=6, fout=0.6, name=None)

# ================================================================ THE BOY
# "Ikkinchi 'qavatdan' sakrab tushdi."
_, t1 = S("sakrab tuşdi")
spot("x-wood-planks-drop-landing-and-recovery.wav", t1 - 0.15, -19, p=0.1, ducking=2, name="jumps down from the bunk")
# "...ko'ylakchan eshikka otildi."
spot("x-room-door-slam.wav", t_out - 0.1, -18, p=-0.2, ducking=0, name="bursts through the door")

STEPS = ["x-sticky-mud-running-push-off.wav", "x-stride-mud.wav", "x-mud-squelch-footstep.wav"]
step_bank = [norm(load(RAW / f)) for f in STEPS]


def run(t_from, t_to, interval=0.31, level=-25, slipping=False, name="running in the mud"):
    t, k = t_from, 0
    while t < t_to:
        x = repitch(step_bank[rng.integers(len(step_bank))], rng.uniform(-90, 90))
        x = fade(x[: int(0.42 * SR)], 0.003, 0.12)
        add(pan(x, 0.12 if k % 2 else -0.12), t, level + rng.uniform(-2, 1), ducking=7)
        t += interval + rng.uniform(-0.03, 0.03) + (rng.uniform(0, 0.18) if slipping else 0)
        k += 1
    log.append((t_from, name))


r0, r1 = S("turtib ötib yugurdi")
_, c1 = S("yiğlab yubordi")
run(r1 - 1.0, c1 + 0.6)                                            # he runs after the trailer, crying out
k0, k1 = S("kuçi boriça yugurdi")
m0, m1 = S("hansirab qolgandi")
run(k0 + 0.3, m0 + 4.5, interval=0.29, name="running flat out")
spot("x-mud-slaps-wheel-arch-on-pullaway.wav", m0 + 3.0, -25, p=0.25, ducking=6, name=None)
s0, s1 = S("sirğanib-sirğanib")
f0, f1 = S("yuztuban yiqildi")
run(s0 + 0.5, f1 - 0.75, interval=0.36, level=-26, slipping=True, name="slipping")
spot("x-sticky-mud-stagger-and-catch.wav", s1 - 0.9, -23, p=-0.1, ducking=5, name=None)
# "...tiyg'onib, yuztuban yiqildi."
spot("x-heavy-fall-into-wet-leaves.wav", f1 - 0.3, -16, ducking=2, fout=0.3, name="falls face down in the mud")
spot("x-sticky-mud-drop-landing-and-recovery.wav", f1 - 0.22, -19, ducking=2, name=None)

# ================================================================ THE CHILDREN
# "Qorong'ilik qo'ynida: 'Ma'lim! Ma'lim!' degan nidolar tumanli havoni titratdi."
kids_file = next((f for f in ("kids_pick.wav",) if (RAW / f).exists()), None)
if kids_file:
    c0, c1 = S("havoni titratdi")
    sol0, sol1 = S("aniq eşitdi")
    kids = lp(hp(norm(load(RAW / kids_file)), 300), 3200)
    kids = wide(tile(kids, int((fin0 - c1 + 2.5) * SR)))
    k_env = keys(N, [(0, SILENT), (c1 - 0.6, SILENT), (c1 + 0.3, 0), (sol1, -2), (sol1 + 1.6, 1),
                     (fin0 + 0.5, -6), (fin0 + 2.3, SILENT), (END, SILENT)])
    add(kids, c1 - 0.6, -13, env=k_env, ducking=6, name="the children's cries in the fog")

# ================================================================ CLOSING THEME
if THEME:
    theme = norm(load(THEME, mono=False))
    start = fin0 + 1.0
    m_env = keys(N, [(0, SILENT), (start, SILENT), (start + 3, -15), (fin1, -12), (fin1 + 3.5, 0),
                     (END - 4.5, 0), (END, SILENT)])
    add(theme[: N - int(start * SR)], start, -6, env=m_env, ducking=5, name="closing rubab theme")

# ================================================================ master
mix = bed + np.stack([voice, voice], 1)


def write(data, path, gain_db):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                    "-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.89:attack=5:release=80",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(path)], input=data.astype(np.float32).tobytes(), check=True)


probe = subprocess.run(["ffmpeg", "-hide_banner", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-af", "loudnorm=I=-16:print_format=json", "-f", "null", "-"],
                       input=mix.tobytes(), capture_output=True).stderr.decode()
gain = -16.0 - float(json.loads(re.search(r"\{[^{}]*\}", probe, re.S).group(0))["input_i"])
write(mix, out_path, gain)
write(bed, out_path.with_name(out_path.stem + "_bed_only.mp3"), gain)

frame = SR // 10
m = N // frame * frame
level = np.sqrt(np.mean(bed[:m].reshape(-1, frame, 2) ** 2, axis=(1, 2)))
audible = level > ref * db(-45)
speaking = np.sqrt(np.mean(voice[:m].reshape(-1, frame) ** 2, axis=1)) > ref * db(-30)
print(f"{END:.1f}s (narration {V_END - LEAD:.1f}s), gain {gain:+.1f} dB -> {out_path}")
print(f"sound besides the narrator: {audible.mean() * 100:.0f}% of runtime; under speech: "
      f"{(audible & speaking).sum() / speaking.sum() * 100:.0f}% of speech time")
for t, name in sorted(log):
    print(f"  {int(t // 60)}:{t % 60:04.1f}  {name}")
