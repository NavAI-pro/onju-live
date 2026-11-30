"""Download a NavAI Pocket TTS audiobook model from Hugging Face.

    HF_TOKEN=hf_... python -m audiobook.download            # teacher-24l
    HF_TOKEN=hf_... python -m audiobook.download student-6l
"""

import argparse

from huggingface_hub import snapshot_download

REPO = "navai-uz/pocket-tts-uz-audiobook"
LOCAL_DIR = "models/pocket-tts-uz-audiobook"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="teacher-24l", choices=["teacher-24l", "student-6l", "teacher-24l-longform", "student-6l-longform"])
    args = parser.parse_args()
    path = snapshot_download(REPO, allow_patterns=[f"{args.model}/*", "samples/*"], local_dir=LOCAL_DIR)
    print(f"Downloaded {args.model} to {path}/{args.model}")


if __name__ == "__main__":
    main()
