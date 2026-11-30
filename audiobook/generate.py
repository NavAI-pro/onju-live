"""Turn a text file into an audiobook, one WAV (or MP3) per chapter.

    python -m audiobook.generate book.txt --out out/book
    python -m audiobook.generate book.txt --dry-run        # show the sentences only

Lines starting with `#` open a chapter and are read as its title; blank lines
separate paragraphs. Finished chapters are skipped on a re-run, so a long book
can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from audiobook.text import Chapter, parse_book

DEFAULT_MODEL_DIR = "models/pocket-tts-uz-audiobook/teacher-24l"


def _write(wav: wave.Wave_write, audio: np.ndarray) -> None:
    wav.writeframes((audio * 32767).astype("<i2").tobytes())


def _to_mp3(wav_path: Path, bitrate: str) -> Path:
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", bitrate, str(mp3_path)],
        check=True,
    )
    wav_path.unlink()
    return mp3_path


def render_chapter(engine, chapter: Chapter, wav_path: Path, args, limit: int | None) -> dict:
    """Synthesise one chapter into wav_path and return its manifest entry."""
    rate = engine.sample_rate
    silence = lambda seconds: np.zeros(int(seconds * rate), dtype=np.float32)  # noqa: E731
    sentences, position, done = [], 0.0, 0
    part = wav_path.with_suffix(".part")
    with wave.open(str(part), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        for p, paragraph in enumerate(chapter.paragraphs):
            for s, sentence in enumerate(paragraph):
                if limit is not None and done >= limit:
                    break
                if done:
                    gap = silence(args.sentence_pause if s else args.paragraph_pause)
                    _write(wav, gap)
                    position += gap.size / rate
                started = time.monotonic()
                for attempt in range(args.retries + 1):
                    seed = None if args.seed is None else args.seed + done + 100_000 * attempt
                    audio, complete = engine.synthesize(sentence, seed=seed)
                    if complete:
                        break
                _write(wav, audio)
                duration = audio.size / rate
                took = time.monotonic() - started
                sentences.append(
                    {"text": sentence, "start": round(position, 3), "duration": round(duration, 3), "complete": complete}
                )
                position += duration
                done += 1
                flag = "" if complete else "  [no end-of-speech, check this one]"
                print(f"  {done}/{chapter.sentence_count}  {duration:5.1f}s audio in {took:5.1f}s{flag}", flush=True)
    part.rename(wav_path)
    return {"title": chapter.title, "duration": round(position, 3), "sentences": sentences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("book", type=Path, help="UTF-8 text file")
    parser.add_argument("--out", type=Path, help="output folder (default: out/<book name>)")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--voice", type=Path, help="5 s narrator clip (default: the model's default_voice.wav)")
    parser.add_argument("--cfg", type=float, default=1.5, help="guidance; 1.5 for the teacher, 1.0 for the student")
    parser.add_argument("--temp", type=float, help="sampling temperature (default: the model's, 0.3)")
    parser.add_argument("--eos-threshold", type=float, default=-1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="makes a run repeatable")
    parser.add_argument("--retries", type=int, default=2, help="re-tries for a sentence that never ends")
    parser.add_argument("--sentence-pause", type=float, default=0.45)
    parser.add_argument("--paragraph-pause", type=float, default=0.9)
    parser.add_argument("--max-chars", type=int, default=280, help="longer sentences are split at commas")
    parser.add_argument("--format", choices=["wav", "mp3"], default="wav")
    parser.add_argument("--bitrate", default="64k", help="MP3 bitrate")
    parser.add_argument("--limit", type=int, help="only the first N sentences of each chapter (for a quick test)")
    parser.add_argument("--dry-run", action="store_true", help="print the sentences and exit")
    args = parser.parse_args()

    chapters = parse_book(args.book.read_text(encoding="utf-8"), args.max_chars)
    total = sum(c.sentence_count for c in chapters)
    print(f"{len(chapters)} chapter(s), {total} sentence(s)")
    if args.dry_run:
        for n, chapter in enumerate(chapters, 1):
            print(f"\n== {n}. {chapter.title or '(untitled)'}")
            for paragraph in chapter.paragraphs:
                print()
                for sentence in paragraph:
                    print(f"  {sentence}")
        return

    out = args.out or Path("out") / args.book.stem
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"chapters": {}}

    from audiobook.engine import Engine  # imported late: loading torch is slow

    engine = None
    for n, chapter in enumerate(chapters, 1):
        name = f"{n:03d}"
        final = out / f"{name}.{args.format}"
        if final.exists() and name in manifest["chapters"]:
            print(f"Chapter {n}: already done, skipping")
            continue
        if engine is None:
            print(f"Loading {args.model_dir} ...", flush=True)
            engine = Engine(
                args.model_dir, args.voice, cfg=args.cfg, temp=args.temp,
                eos_threshold=args.eos_threshold, threads=args.threads,
            )
        print(f"Chapter {n}/{len(chapters)}: {chapter.title or '(untitled)'}", flush=True)
        wav_path = out / f"{name}.wav"
        entry = render_chapter(engine, chapter, wav_path, args, args.limit)
        entry["file"] = (_to_mp3(wav_path, args.bitrate) if args.format == "mp3" else wav_path).name
        manifest["chapters"][name] = entry
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
