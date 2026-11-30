# Audiobook generation

Turns a text file into an audiobook with the NavAI Pocket TTS Uzbek models
([navai-uz/pocket-tts-uz-audiobook](https://huggingface.co/navai-uz/pocket-tts-uz-audiobook)).
Independent of the speaker pipeline; it only borrows its number normaliser.

## Setup

```bash
uv venv .venv-tts --python 3.12
uv pip install --python .venv-tts/bin/python -e ".[audiobook]"
HF_TOKEN=hf_... .venv-tts/bin/python -m audiobook.download   # teacher-24l, 1.3 GB
```

## Use

```bash
.venv-tts/bin/python -m audiobook.generate book.txt --dry-run      # check the text first
.venv-tts/bin/python -m audiobook.generate book.txt --out out/book --format mp3
```

- A line starting with `#` opens a chapter and is read as its title. Blank lines separate paragraphs.
- Output is one file per chapter (`001.wav`, …) plus `manifest.json` with every sentence's start time.
- Finished chapters are skipped on a re-run, so a long book can be stopped and resumed.
- `--voice clip.wav` clones a narrator from a 5 s clip (16-bit WAV). `--limit 3` renders only the first sentences of each chapter.
- For the 6-layer student: `--model-dir models/pocket-tts-uz-audiobook/student-6l --cfg 1.0`.

## What happens to the text

Ordinary Uzbek Latin goes in. `audiobook/text.py` spells out numbers, lowercases,
rewrites `o' g' sh ch` as the model's `ö ğ ş ç`, drops quotes, and splits the
text into sentences (over-long ones at commas). Each sentence is generated on
its own and joined with a pause. Cyrillic input is not converted.

## Guidance

pocket-tts has no classifier-free guidance, which the teacher needs (1.5).
`audiobook/engine.py` adds it on the backbone output, using a branch with no
voice and no text as the unconditional one. With the real weights this gives
clear speech and every sentence ends cleanly, but the recipe is **not confirmed
against the training code**. Other unconditional branches (voice kept, padded
text) scored the same on a Whisper transcription check, which is too noisy for
Uzbek to tell them apart. Judge by ear against `samples/teacher_24l.wav`, and
change `Engine.synthesize` if the training code differs.

## Speed

On a 4-core CPU the teacher with guidance runs about 2x slower than real time
(3 minutes of audio in about 6 minutes); `--cfg 1.0` is about real time.
