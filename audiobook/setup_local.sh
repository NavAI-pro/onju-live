#!/usr/bin/env bash
# Set up the audiobook pipeline on a local machine (macOS or Linux).
#
#   HF_TOKEN=hf_... bash audiobook/setup_local.sh            # narration + sound-effect tools
#   HF_TOKEN=hf_... bash audiobook/setup_local.sh --music    # also ACE-Step for music (about 8 GB more)
#
# Run it from the repository root. It is safe to run again: finished steps are skipped.
# Written on Linux; the macOS branches have not been run. If a step fails, the commands are
# short enough to run by hand, and audiobook/README.md and audiobook/sound/README.md explain them.
set -euo pipefail
cd "$(dirname "$0")/.."

WITH_MUSIC=0
[ "${1:-}" = "--music" ] && WITH_MUSIC=1
OS="$(uname -s)"

need() {  # need <command> <how to install>
  command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1. Install it with: $2"; exit 1; }
}
if [ "$OS" = "Darwin" ]; then
  need uv "brew install uv"
  need ffmpeg "brew install ffmpeg"
  need node "brew install node"
  TORCH_INDEX=()                       # PyPI's macOS wheels are already the right ones
else
  need uv "curl -LsSf https://astral.sh/uv/install.sh | sh"
  need ffmpeg "sudo apt-get install -y ffmpeg"
  need node "see https://nodejs.org (version 22.12 or newer)"
  # Without this, Linux pulls the multi-gigabyte CUDA build of torch.
  TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match)
fi
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
[ "$NODE_MAJOR" -ge 22 ] || { echo "Node.js 22.12 or newer is needed for Lumina SFX (found $(node --version))."; exit 1; }

echo "== 1/5 narration environment (.venv-tts)"
[ -x .venv-tts/bin/python ] || uv venv .venv-tts --python 3.12
uv pip install --python .venv-tts/bin/python -e ".[audiobook]"

echo "== 2/5 narration model (teacher-24l-longform, 1.3 GB)"
MODEL=models/pocket-tts-uz-audiobook/teacher-24l-longform
if [ -d "$MODEL" ] && [ -n "$(ls "$MODEL" 2>/dev/null)" ]; then
  echo "   already downloaded"
elif [ -n "${HF_TOKEN:-}" ]; then
  .venv-tts/bin/python -m audiobook.download teacher-24l-longform
else
  echo "   skipped: set HF_TOKEN (a read token for navai-uz/pocket-tts-uz-audiobook) and run again"
fi

echo "== 3/5 sound tools environment (.venv-sfx)"
[ -x .venv-sfx/bin/python ] || uv venv .venv-sfx --python 3.12
uv pip install --python .venv-sfx/bin/python ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} torch torchaudio \
  "diffusers==0.32.2" "transformers==4.48.3" "huggingface_hub<1.0" accelerate soundfile scipy sentencepiece

echo "== 4/5 Lumina SFX (recorded effects)"
mkdir -p .third_party out/sound_design/raw out/sound_design/raw2
[ -d .third_party/lumina-sfx ] || git clone --depth 1 https://github.com/LuminaBench/lumina-sfx .third_party/lumina-sfx

echo "== 5/5 ACE-Step (music)"
if [ "$WITH_MUSIC" = 1 ]; then
  [ -d .third_party/ACE-Step-1.5 ] || git clone https://github.com/ACE-Step/ACE-Step-1.5 .third_party/ACE-Step-1.5
  if [ "$OS" = "Darwin" ]; then
    # Use the project's own macOS install; point .venv-ace at the environment it creates.
    (cd .third_party/ACE-Step-1.5 && uv sync)
    ln -sfn .third_party/ACE-Step-1.5/.venv .venv-ace
  else
    [ -x .venv-ace/bin/python ] || uv venv .venv-ace --python 3.12
    uv pip install --python .venv-ace/bin/python ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} "torch==2.10.0" "torchaudio==2.10.0" "torchvision==0.25.0" \
      "transformers>=4.51.0,<4.58.0" "diffusers>=0.37.0" scipy soundfile loguru einops accelerate diskcache numba \
      vector-quantize-pytorch "torchao>=0.16.0,<0.17.0" toml peft huggingface_hub matplotlib
  fi
  echo "   checkpoints (about 6 GB) download on the first run of audiobook/sound/generate_music.py"
else
  echo "   skipped: run again with --music to install it"
fi

cat <<'EOF'

Done. Try it:

  # read the first two sentences of each section of a book
  .venv-tts/bin/python -m audiobook.generate out/sirli_yulduz/book.txt --out out/test \
      --voice voices/synthetic2/voice_090.wav --limit 2 --format mp3

  # rebuild the tractor-scene demo (needs the asset bundle unpacked into this folder)
  .venv-sfx/bin/python audiobook/sound/scenes/sirli_yulduz_tractor.py out/sound_design/demo_check.mp3 \
      out/sound_design/raw2/theme_42.wav
EOF
