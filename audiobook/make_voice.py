"""Sample narrator voices from the model with no voice prompt.

    python -m audiobook.make_voice --count 8 --out voices/synthetic

Each candidate is the model reading one sentence with nothing to imitate; the
speaker it lands on differs per seed. Listen, pick one, and pass it to
`audiobook.generate --voice`.

These are NOT rights-free voices. With no prompt the model falls back on the
narrators it was trained on, and the candidates can be recognisably one of
them. Treat a candidate like a clone of that narrator: use it only with their
consent.
"""

import argparse
import wave
from pathlib import Path

from audiobook.engine import NO_VOICE, Engine
from audiobook.generate import DEFAULT_MODEL_DIR
from audiobook.text import to_model_alphabet

DEFAULT_TEXT = "Kitob insonning eng yaqin do'stidir, u bizga bilim va quvonch bag'ishlaydi."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("voices/synthetic"))
    parser.add_argument("--text", default=DEFAULT_TEXT, help="one sentence, about 5 seconds when read")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--cfg", type=float, default=1.5)
    parser.add_argument("--temp", type=float, help="sampling temperature; higher gives more varied voices (default 0.3)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.model_dir, NO_VOICE, cfg=args.cfg, temp=args.temp, threads=args.threads)
    sentence = to_model_alphabet(args.text)
    for n in range(args.count):
        take = engine.synthesize(sentence, seed=args.seed + n)
        audio, complete = take.audio, take.complete
        path = args.out / f"voice_{args.seed + n:03d}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(engine.sample_rate)
            wav.writeframes((audio * 32767).astype("<i2").tobytes())
        note = "" if complete else "  [did not end cleanly, skip this one]"
        print(f"{path}  {audio.size / engine.sample_rate:.1f}s{note}", flush=True)


if __name__ == "__main__":
    main()
