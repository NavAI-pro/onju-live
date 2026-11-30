"""Turn a text file into an audiobook, one WAV (or MP3) per chapter.

    python -m audiobook.generate book.txt --out out/book
    python -m audiobook.generate book.txt --dry-run        # show the sentences only

Lines starting with `#` open a chapter and are read as its title; `* * *`
opens an untitled one; blank lines separate paragraphs. Every finished
sentence is cached, so a long book can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from audiobook.text import Chapter, parse_book

DEFAULT_MODEL_DIR = "models/pocket-tts-uz-audiobook/teacher-24l-longform"
# A sentence read far outside the narrators' pace has skipped or repeated words.
_MIN_RATE, _MAX_RATE = 8.0, 24.0  # characters per second


def pause_after(sentence: str, args) -> float:
    """The narrators' pause, by the mark the sentence ends on."""
    last = sentence.rstrip("\"')")[-1:]
    if last == ",":
        return args.comma_pause
    return args.sentence_pause if last == "." and not sentence.endswith("...") else args.strong_pause


class RoomTone:
    """Fills pauses with the recording's own faint background instead of digital silence.

    Pure silence between sentences makes the background of the speech itself
    audible as noise that switches on and off.
    """

    _WINDOW = 3600  # 150 ms at 24 kHz

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)
        self._shape: np.ndarray | None = None
        self._level = 0.0

    def learn(self, audio: np.ndarray) -> None:
        if audio.size < 4 * self._WINDOW:
            return
        usable = audio[: audio.size // self._WINDOW * self._WINDOW].reshape(-1, self._WINDOW)
        rms = np.sqrt((usable**2).mean(axis=1))
        quiet = usable[int(np.argmin(rms[1:])) + 1]  # skip the faded-in first window
        shape = np.abs(np.fft.rfft(quiet * np.hanning(self._WINDOW)))
        level = float(np.sqrt((quiet**2).mean()))
        if self._shape is None:
            self._shape, self._level = shape, level
        else:  # slow running average keeps the tone steady across a chapter
            self._shape = 0.8 * self._shape + 0.2 * shape
            self._level = 0.8 * self._level + 0.2 * level

    def make(self, samples: int) -> np.ndarray:
        if self._shape is None or samples <= 0:
            return np.zeros(max(samples, 0), dtype=np.float32)
        spectrum = np.fft.rfft(self._rng.standard_normal(samples))
        shape = np.interp(np.linspace(0, 1, spectrum.size), np.linspace(0, 1, self._shape.size), self._shape)
        noise = np.fft.irfft(spectrum * shape, n=samples)
        noise *= self._level / (np.sqrt((noise**2).mean()) + 1e-12)
        return noise.astype(np.float32)


class SentenceCache:
    """One file per finished sentence, so an interrupted book resumes where it stopped."""

    def __init__(self, folder: Path, fingerprint: str):
        self.folder = folder
        self.fingerprint = fingerprint
        folder.mkdir(parents=True, exist_ok=True)

    def _path(self, chapter: int, index: int, sentence: str) -> Path:
        digest = hashlib.sha1(f"{self.fingerprint}|{sentence}".encode()).hexdigest()[:12]
        return self.folder / f"{chapter:03d}_{index:04d}_{digest}.npz"

    def load(self, chapter: int, index: int, sentence: str):
        from audiobook.engine import Take
        import torch

        path = self._path(chapter, index, sentence)
        if not path.exists():
            return None
        data = np.load(path)
        take = Take(data["audio"], bool(data["complete"]), torch.from_numpy(data["tokens"]), torch.from_numpy(data["latents"]))
        similarity = float(data["similarity"])
        return take, (None if similarity < 0 else similarity), int(data["takes"])

    def save(self, chapter: int, index: int, sentence: str, take, similarity, takes: int) -> None:
        path = self._path(chapter, index, sentence)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp, audio=take.audio, complete=take.complete, tokens=take.tokens.numpy(), latents=take.latents.numpy(),
            similarity=-1.0 if similarity is None else similarity, takes=takes,
        )
        tmp.rename(path)


def best_take(engine, matcher, sentence: str, index: int, previous, args):
    """Read a sentence, re-taking it while it fails a check, and keep the best take.

    Checks: it reached end-of-speech, its pace is plausible, and (with a
    matcher) its voice is close enough to the narrator prompt. Returns
    (take, similarity, takes used).
    """
    best = None
    for attempt in range(max(1, args.takes)):
        seed = None if args.seed is None else args.seed + index + 100_000 * attempt
        take = engine.synthesize(sentence, seed=seed, previous=previous)
        seconds = take.audio.size / engine.sample_rate
        pace_ok = len(sentence) < 20 or _MIN_RATE <= len(sentence) / seconds <= _MAX_RATE
        similarity = round(matcher.similarity(take.audio, engine.sample_rate), 3) if matcher else None
        voice_ok = similarity is None or seconds < 3 or similarity >= args.min_similarity
        rank = (take.complete, pace_ok, voice_ok, similarity or 0.0)
        if best is None or rank > best[0]:
            best = (rank, take, similarity)
        if take.complete and pace_ok and voice_ok:
            break
    return best[1], best[2], attempt + 1


def trim(audio: np.ndarray, rate: int) -> np.ndarray:
    """Cut the near-silence the model leaves around a sentence, so pauses are exactly as asked."""
    frame = rate // 100
    count = audio.size // frame
    if count < 20:
        return audio
    level = np.sqrt((audio[: count * frame].reshape(count, frame) ** 2).mean(axis=1))
    loud = np.flatnonzero(level > max(level.max() * 10 ** (-40 / 20), 10 ** (-55 / 20)))
    if loud.size == 0:
        return audio
    start = max(0, loud[0] - 4) * frame  # keep 40 ms before the first sound
    end = min(count, loud[-1] + 7) * frame  # and 60 ms after the last
    out = audio[start:end].copy()
    fade = frame
    out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


def _write(wav: wave.Wave_write, audio: np.ndarray) -> None:
    wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def _to_mp3(wav_path: Path, bitrate: str) -> Path:
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", bitrate, str(mp3_path)],
        check=True,
    )
    wav_path.unlink()
    return mp3_path


def render_chapter(engine, matcher, cache, number: int, chapter: Chapter, wav_path: Path, args) -> dict:
    """Synthesise one chapter into wav_path and return its manifest entry."""
    rate = engine.sample_rate
    tone = RoomTone(seed=number)
    sentences, position, done, previous, pending_pause = [], 0.0, 0, None, 0.0
    part = wav_path.with_suffix(".part")
    with wave.open(str(part), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        for paragraph in chapter.paragraphs:
            for s, sentence in enumerate(paragraph):
                if args.limit is not None and done >= args.limit:
                    break
                started = time.monotonic()
                cached = cache.load(number, done, sentence)
                if cached:
                    take, similarity, takes = cached
                else:
                    context = previous if args.context else None
                    take, similarity, takes = best_take(engine, matcher, sentence, done, context, args)
                    cache.save(number, done, sentence, take, similarity, takes)
                tone.learn(take.audio)
                audio = trim(take.audio, rate)
                if done:
                    if s == 0:
                        pending_pause = max(pending_pause, args.paragraph_pause)
                    gap = tone.make(int(pending_pause * rate))
                    _write(wav, gap)
                    position += gap.size / rate
                _write(wav, audio)
                duration = audio.size / rate
                sentences.append(
                    {
                        "text": sentence, "start": round(position, 3), "duration": round(duration, 3),
                        "complete": take.complete, "voice_similarity": similarity, "takes": takes,
                    }
                )
                position += duration
                pending_pause = pause_after(sentence, args)
                previous = take
                done += 1
                flag = "" if take.complete else "  [no end-of-speech, check this one]"
                source = "cached" if cached else f"{time.monotonic() - started:5.1f}s, {takes} take(s)"
                print(f"  {done}/{chapter.sentence_count}  {duration:5.1f}s audio ({source}){flag}", flush=True)
        _write(wav, tone.make(int(args.paragraph_pause * rate)))
    part.rename(wav_path)
    return {"title": chapter.title, "duration": round(position, 3), "sentences": sentences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("book", type=Path, help="UTF-8 text file")
    parser.add_argument("--out", type=Path, help="output folder (default: out/<book name>)")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--voice", type=Path, help="5 s narrator clip (default: the model's default_voice.wav)")
    parser.add_argument("--cfg", type=float, default=1.5, help="guidance; 1.5 for the teachers, 1.0 for the students")
    parser.add_argument("--no-context", dest="context", action="store_false",
                        help="read each sentence on its own (required for the non-longform models)")
    parser.add_argument("--temp", type=float, help="sampling temperature (default: the model's, 0.3)")
    parser.add_argument("--eos-threshold", type=float, default=-1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="makes a run repeatable")
    parser.add_argument("--takes", type=int, default=3, help="most takes of a sentence that fails a check")
    parser.add_argument("--min-similarity", type=float, default=0.0,
                        help="re-take a sentence whose voice similarity to the prompt is below this (0 = off)")
    parser.add_argument("--sentence-pause", type=float, default=0.95, help="after a full stop")
    parser.add_argument("--strong-pause", type=float, default=1.0, help="after ? ! : and ...")
    parser.add_argument("--comma-pause", type=float, default=0.75, help="where a long sentence was cut at a comma")
    parser.add_argument("--paragraph-pause", type=float, default=1.3)
    parser.add_argument("--max-chars", type=int, default=280, help="longer sentences are split at commas")
    parser.add_argument("--format", choices=["wav", "mp3"], default="wav")
    parser.add_argument("--bitrate", default="96k", help="MP3 bitrate")
    parser.add_argument("--limit", type=int, help="only the first N sentences of each chapter (for a quick test)")
    parser.add_argument("--chapters", help="only these chapters, e.g. 1-3 or 2,5")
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

    wanted = None
    if args.chapters:
        wanted = set()
        for piece in args.chapters.split(","):
            first, _, last = piece.partition("-")
            wanted.update(range(int(first), int(last or first) + 1))

    out = args.out or Path("out") / args.book.stem
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"chapters": {}}
    voice = args.voice or args.model_dir / "default_voice.wav"
    fingerprint = "|".join(
        [str(args.model_dir), hashlib.sha1(voice.read_bytes()).hexdigest(), str(args.cfg), str(args.temp),
         str(args.seed), str(args.context), str(args.takes), str(args.min_similarity)]
    )
    cache = SentenceCache(out / "cache", fingerprint)

    from audiobook.engine import Engine  # imported late: loading torch is slow

    engine = matcher = None
    for n, chapter in enumerate(chapters, 1):
        name = f"{n:03d}"
        final = out / f"{name}.{args.format}"
        if (wanted and n not in wanted) or (final.exists() and name in manifest["chapters"] and args.limit is None):
            continue
        if engine is None:
            print(f"Loading {args.model_dir} ...", flush=True)
            engine = Engine(
                args.model_dir, args.voice, cfg=args.cfg, temp=args.temp,
                eos_threshold=args.eos_threshold, threads=args.threads,
            )
            if args.min_similarity > 0:
                from audiobook.select import VoiceMatcher

                matcher = VoiceMatcher(voice)
        print(f"Chapter {n}/{len(chapters)}: {chapter.title or '(untitled)'}", flush=True)
        wav_path = out / f"{name}.wav"
        entry = render_chapter(engine, matcher, cache, n, chapter, wav_path, args)
        entry["file"] = (_to_mp3(wav_path, args.bitrate) if args.format == "mp3" else wav_path).name
        manifest["chapters"][name] = entry
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
