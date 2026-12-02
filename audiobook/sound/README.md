# Sound design for narrated audiobooks

Adds sound effects, ambience and music to a chapter that `audiobook.generate` has already read.
Each scene is a small Python cue sheet that places sounds against the narration's sentence
timings (`manifest.json`), mixes them under the voice and writes an MP3.

Two finished examples are in `scenes/`:

| Scene | Book | What it shows |
|---|---|---|
| `sirli_yulduz_tractor.py` | Sirli yulduz, last scene | One story sound (the tractor) followed through a whole scene; spot effects; closing theme |
| `saodat_sohili_bazaar.py` | Saodat sohili, sections 4 and 14 | Establish a place for a few seconds, then leave the narrator alone |

## Rules

These came out of four rejected demos and a look at how professionals do it. They matter more
than any of the code.

1. **The narrator is the show.** Most of the runtime is narration alone.
2. **No continuous background.** A bed that runs under everything was rejected every time, even
   at 26 dB below the voice. Establish a place with a few seconds of sound at the start of a
   scene, then take it away.
3. **Only sounds the text names.** Do not add a sound for every noun (camels, elephant, dog).
   If the author writes that the rubab's strings groaned, that is a cue; a market in general is not.
4. **Music at transitions and endings**, not under ordinary narration. One theme per book.
5. **Check every sound before using it** (`check_labels.py`). A library loop named "dawn at a
   cow pasture" was used as dawn birds, and goat bells as camel bells; the listener noticed both.
   All six AI-generated "children shouting" takes turned out to be birdsong or music.
6. **Prefer real recordings.** Generated effects (AudioLDM2) are low-fidelity and often wrong.
7. **Nothing sudden or loud.** Short sounds are placed 10 to 17 dB below the narrator's peaks.
8. **A story sound may run longer, but sculpted.** The tractor comes forward only at the beats
   the text gives it and drops back, or to silence, between them.

Sources: [ACX on music in audiobooks](https://help.acx.com/s/article/can-i-add-music-to-my-audiobook),
[Star Wars audiobook sound design](https://www.barnesandnoble.com/blog/star-wars-audiobooks-sound-design-going-beyond-the-whoosh-and-the-buzz),
[KCRW: sound design tricks](https://www.kcrw.com/stories/5-sound-design-tricks-inspired-by-literature),
[Spines: effects without distracting the listener](https://spines.com/how-to-incorporate-sound-effects-into-audiobooks/),
[iZotope: mixing a fiction podcast](https://www.izotope.com/en/learn/11-tips-for-mixing-and-sound-designing-a-fiction-podcast).
These are practitioner guides, not studies.

## Setup

`audiobook/setup_local.sh` creates the environments described here. By hand:

```bash
# checking, picking and generating effects (CLAP + AudioLDM2); these pins are the ones that work together
uv venv .venv-sfx --python 3.12
uv pip install --python .venv-sfx/bin/python torch torchaudio "diffusers==0.32.2" "transformers==4.48.3" \
    "huggingface_hub<1.0" accelerate soundfile scipy sentencepiece

# recorded effects: Lumina SFX (needs Node.js 22.12 or newer)
git clone https://github.com/LuminaBench/lumina-sfx .third_party/lumina-sfx
```

`ffmpeg` must be on the PATH.

## Workflow

**1. Read the chapter** and note its sentence timings:

```bash
.venv-tts/bin/python -m audiobook.generate out/book/book.txt --out out/book/voice_090 \
    --voice voices/synthetic2/voice_090.wav --chapters 9 --format mp3
```

**2. List the sounds the text names**, sentence by sentence. That list is the cue sheet.

**3. Find each sound.** Search the Lumina catalogue (`.third_party/lumina-sfx/catalog.json`) and render:

```bash
cd .third_party/lumina-sfx
node --experimental-strip-types --disable-warning=ExperimentalWarning scripts/remix.mjs \
    tractor-diesel-idle-loop --id x-tractor-diesel-idle-loop --format wav --dest ../../out/sound_design/raw2
```

The JSON it prints includes each source recording's licence. Only when nothing recorded exists:

```bash
.venv-sfx/bin/python audiobook/sound/generate_effect.py out/sound_design/raw2 \
    "gate|6|heavy old wooden door creaking slowly open, large iron hinges, close"
```

**4. Check what you got:**

```bash
.venv-sfx/bin/python audiobook/sound/check_labels.py \
    "tractor diesel engine|car or truck engine|a door closing|people talking|music|birds" out/sound_design/raw2/x-*.wav
```

**5. Music**, several seeds, then pick:

```bash
ACE_REPO=.third_party/ACE-Step-1.5 .venv-ace/bin/python audiobook/sound/generate_music.py out/sound_design/raw2 \
    "theme_41|45|41|solo rubab, plucked lute, slow melancholic farewell melody, sparse, instrumental" \
    "theme_42|45|42|solo rubab, plucked lute, slow melancholic farewell melody, sparse, instrumental"
.venv-sfx/bin/python audiobook/sound/pick_take.py "solo plucked lute playing a slow sad melody" out/sound_design/raw2/theme_*.wav
```

**6. Write the scene** by copying one in `scenes/`. Cues are keyed to sentences, not to times:

```python
t0, t1 = S("çiroqni yoqdi")          # start and end of the sentence containing this text
spot("x-physical-light-switch.wav", t1 + 0.12, -23, p=-0.3, name="light switch")
```

The key is the sentence as the model reads it (`ö ğ ş ç`); see the `text` fields in `manifest.json`.

**7. Build and read the report:**

```bash
.venv-sfx/bin/python audiobook/sound/scenes/sirli_yulduz_tractor.py out/sound_design/demo.mp3 out/sound_design/raw2/theme_42.wav
```

It prints every cue with its time and how much of the runtime carries sound besides the narrator.
It also writes `<name>_bed_only.mp3`, the mix without the voice, for checking levels.

## Conventions in the scene files

- Every level is in dB relative to the narrator's speech level, so a scene keeps its balance when
  the narration is regenerated.
- Backgrounds dip automatically while the narrator speaks (`ducking`, in dB).
- The master is a fixed gain to -16 LUFS plus a limiter. Do not use an automatic leveller: it
  raises effect-only passages to the level of speech.
- Scene files find their inputs under `<repo>/out/`, which is not in git.

## Tools tried

| Tool | Verdict |
|---|---|
| [Lumina SFX](https://github.com/LuminaBench/lumina-sfx) | First choice for effects. Real recordings, the ones used here are all CC0. Loops are short (3 to 14 s): layer two of different lengths. Its library licence names games, apps and videos, not audiobooks. |
| [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) | Best open music model tried; MIT, outputs usable commercially. On CPU: about 14 GB RAM, about 4x the cue length. |
| AudioLDM2 | Last resort for effects. 16 kHz, often not what was asked. Non-commercial weights. |
| MusicGen | Dropped. Weaker than ACE-Step, 16 GB download, non-commercial weights. |
| LAION CLAP | Stands in for ears: checks what a file contains and ranks takes. It judges "matches the words", not "sounds good". |
| Wikimedia Commons | Has usable public-domain recordings (the children in the tractor scene). Rate-limits hard; download one file at a time. |
