# Audiobook generation

Turns a text file into an audiobook with the NavAI Pocket TTS Uzbek models
([navai-uz/pocket-tts-uz-audiobook](https://huggingface.co/navai-uz/pocket-tts-uz-audiobook)).
Independent of the speaker pipeline; it only borrows its number normaliser.

## Setup

```bash
HF_TOKEN=hf_... bash audiobook/setup_local.sh      # everything below, plus the sound-design tools
```

or by hand:

```bash
uv venv .venv-tts --python 3.12
uv pip install --python .venv-tts/bin/python -e ".[audiobook]"
HF_TOKEN=hf_... .venv-tts/bin/python -m audiobook.download teacher-24l-longform   # the default model, 1.3 GB
```

`ffmpeg` must be on the PATH for MP3 output.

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
`audiobook/engine.py` adds it on the backbone output; the unconditional branch
has no voice and no text, only the BOS marker. This is **not confirmed against
the training code**, but it was the best of five variants measured: with the
default voice it matches `samples/teacher_24l.wav` on speaker similarity and
DNSMOS, and it keeps a cloned voice steadier across sentences than the others.

## Voice prompts

Use about 5 seconds, ending on a pause. An 11 s prompt made most sentences run
past their end; 9 s was less stable than 5 s. Voices unlike the training
narrators clone less faithfully than the default voice.

`--takes 3` generates each sentence three times and keeps the take closest to
the prompt voice (speaker-embedding similarity). It triples the run time and
gave only a marginal gain in tests.

## Synthetic voices

```bash
.venv-tts/bin/python -m audiobook.make_voice --count 8 --out voices/synthetic
```

Samples candidate narrators with no voice prompt. Pick one by ear and pass it
to `--voice`. The model reproduces these more faithfully than an outside clip.

**They are not rights-free.** With no prompt the model falls back on its
training narrators: the candidates are all similar male voices and have been
recognised as a specific real narrator. Treat one like a clone of that person
and use it only with their consent.

## Speed

On a 4-core CPU the teacher with guidance runs about 2x slower than real time
(3 minutes of audio in about 6 minutes); `--cfg 1.0` is about real time.

## Sound design

`audiobook/sound/` adds effects and music under a finished chapter, placed by sentence.
Start with the rules in [sound/README.md](sound/README.md).

## Notes

[NOTES.md](NOTES.md) records what has been read so far, the voices chosen, measurements,
and what is still open.
