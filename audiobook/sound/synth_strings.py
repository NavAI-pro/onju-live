"""Open strings of a rubab brushed by a coat: Karplus-Strong plucks, soft and slightly uneven."""
import subprocess, sys
import numpy as np
SR = 44100
rng = np.random.default_rng(4)

def pluck(freq, dur, bright=0.5, amp=1.0):
    n = int(SR / freq)
    buf = rng.uniform(-1, 1, n).astype(np.float64)
    # soften the excitation: a brush, not a pick
    for _ in range(3):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.empty(int(dur * SR))
    decay = 0.9965
    for i in range(len(out)):
        out[i] = buf[i % n]
        nxt = buf[(i + 1) % n]
        buf[i % n] = decay * ((1 - bright) * 0.5 * (buf[i % n] + nxt) + bright * buf[i % n])
    return amp * out

total = np.zeros(int(4.5 * SR))
# five strings in fourths, brushed low to high and back, unevenly
notes = [(146.8, 0.00, 0.9), (196.0, 0.11, 1.0), (261.6, 0.19, 0.8), (293.7, 0.31, 0.7), (392.0, 0.38, 0.5), (196.0, 0.62, 0.45), (146.8, 0.71, 0.4)]
for f, t, a in notes:
    f *= 1 + rng.uniform(-0.004, 0.004)          # an instrument left hanging is never quite in tune
    p = pluck(f, 3.6, bright=0.25, amp=a)
    i = int(t * SR)
    total[i:i + len(p)] += p[: len(total) - i]
# skin-topped body: gentle resonances, rolled-off top
from scipy.signal import butter, sosfilt
body = sosfilt(butter(2, [180, 900], "band", fs=SR, output="sos"), total) * 0.8 + sosfilt(butter(2, 3200, "low", fs=SR, output="sos"), total)
body *= np.minimum(1, np.arange(len(body)) / (0.004 * SR)) * np.exp(-np.arange(len(body)) / (1.6 * SR))
body = (body / np.abs(body).max() * 0.6).astype(np.float32)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", sys.argv[1]], input=body.tobytes(), check=True)
