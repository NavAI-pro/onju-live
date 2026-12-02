# Audiobook project: working notes

State of the work when it moved from a cloud session to a local machine (December 2026).
Read this before continuing; it holds what the code and the READMEs do not.

## What exists

- **Narration pipeline** (`audiobook/`): text to chaptered audiobook with the NavAI Pocket TTS
  Uzbek models. See `README.md`.
- **Sound design** (`audiobook/sound/`): cue-sheet mixing of effects and music under narration.
  See `sound/README.md`, especially its rules.
- **Not in git** (it travels in the asset bundle, unpacked into the repo root): `voices/`,
  the two cleaned book texts, the narration of the demo scenes, the sound assets and the demos.
- **Not moved at all**: model weights (download again), virtual environments, the per-sentence
  caches, and the finished full audiobooks (delivered to the owner, then deleted to free space).

## Books read so far

| Book | Sections | Sentences | Length per voice |
|---|---|---|---|
| Oʻtkir Hoshimov, *Sirli yulduz* | 9 | 1,229 | 81 to 89 min |
| Xayriddin Sultonov, *Saodat sohili* | 14 | 1,076 | 98 to 108 min |

Both were read in four voices. No sentence was cut off in any of the eight readings.

The command used, once per voice:

```bash
.venv-tts/bin/python -m audiobook.generate out/<book>/book.txt --out out/<book>/voice_090 \
    --voice voices/synthetic2/voice_090.wav --threads 1 --min-similarity 0.8 --paragraph-pause 1.2 --format mp3
```

Chapters were then joined into one file per voice with 2.5 s of silence between them (ffmpeg
concat with an MP3 gap file; a WAV gap in the list corrupts the decode).

Text preparation done by hand in `out/<book>/book.txt`:

- *Sirli yulduz*: the title line removed (the owner did not want it read); the closing "1982" is
  read by the model as a year and is left out of the demo.
- *Saodat sohili*: title page, footnote numbers, footnote list, "1981" and the e-book credit
  removed; three Cyrillic letters inside Latin words and the typos `yo‘1`, `elt kofir` fixed;
  `vofir-r, kofir-r` made plain. Persian lines are read as written, without their footnote
  translations.

## Voices

The owner chose four of the prompt-free voices in `voices/synthetic2/`: **034, 090, 063, 094**.

| Voice | Retaken sentences (Sirli / Saodat) | Note |
|---|---|---|
| 090 | 8 / 25 | Steadiest. Used for all sound-design demos. |
| 034 | 23 / 33 | Steady. Slowest reader. |
| 094 | 62 / 50 | Drifts more often. |
| 063 | 100 / 82 | Drifts most; possibly a faint hiss. |

A sentence is retaken when its voice similarity to the prompt falls below 0.8 or its pace is
implausible. The similarity score is unreliable on sentences of a second or two.

**These voices are not rights-free.** With no prompt the model falls back on its training
narrators, and the owner recognised them as close to the dubbing actor Muhammadjon Xoʻjayev.
Nobody knows whose voice each one is. Treat them as clones of a real person.

`voices/mirzaev_*.wav` are cuts of the owner's ElevenLabs "Mirzaev" clip. Cloning it worked only
moderately (similarity 0.82, steadiness 0.89); the clip itself is inconsistent.

## Narration settings and findings

- Model: `teacher-24l-longform`, guidance 1.5, one previous sentence as context.
- Pauses follow the model card: 0.95 s after a full stop, 1.0 s after `? ! :`, 0.75 s after a
  comma split, filled with room tone. Paragraph pause 1.2 s.
- A grid over temperature, guidance and end-of-speech threshold gave no gain over the defaults.
- Best-of-three takes gave a marginal gain for three times the run time.
- The guidance implementation is our own and **not confirmed against NavAI's training code**.
- The model has no emotion controls. Expression comes from keeping `! ? ...`, from pauses, and
  from the long-form context.
- The student models (`student-6l`, `student-6l-longform`) were never downloaded or tried.
- Whisper large-v3 is too inaccurate on Uzbek to score output (about 23% character error on the
  reference sample).
- Speed on 4 CPU cores, no GPU: about 3.2x real time per process on one thread, about 2.3x
  with all four.

## Sound design: where it stands

Five demos were made. The owner's reactions, in order:

1. Wind under a whole scene: "the background of the desert is too much".
2. Dense bazaar and caravan design: "only 60% of what I wanted"; music quality, fake-sounding
   effects and too little drama were named.
3. More takes, hits and echoes added: "you are doing too much. There shouldn't be 100% background
   audio, use when needed." The owner also caught goat and cow sounds in the caravan scene.
4. Sparse version after research (`scenes/saodat_sohili_bazaar.py`): no reaction recorded.
5. Tractor scene from *Sirli yulduz* (`scenes/sirli_yulduz_tractor.py`): **awaiting feedback.**

The owner wants open-source tools only (ElevenLabs was offered and declined) and is not using
the results commercially yet.

Nobody has listened to any demo on the producing side: every choice was made from timings,
level measurements and CLAP scores. The owner's ears are the only real test so far.

## Open items

- Feedback on the tractor-scene demo.
- Sound design for a whole book does not exist. Cue sheets are written by hand per scene; there
  is no step that reads a chapter and proposes cues.
- If anything is published or sold: the voice rights above; Lumina's library licence (it names
  games, apps and videos, not audiobooks); AudioLDM2's non-commercial weights (the bazaar scene
  uses its crowd and bell sounds); credits for third-party recordings.
- The Hugging Face read token pasted into the cloud session should be revoked and a new one made
  for the local download.
- ACE-Step and the setup script have not been run on macOS.
