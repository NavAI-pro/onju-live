"""Pick the take of a sentence whose voice is closest to the narrator prompt."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np


class VoiceMatcher:
    """Scores audio by speaker similarity to a reference clip (1.0 = same voice)."""

    def __init__(self, reference: str | Path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from resemblyzer import VoiceEncoder, preprocess_wav

        self._preprocess = preprocess_wav
        self._encoder = VoiceEncoder("cpu", verbose=False)
        self._reference = self._encoder.embed_utterance(preprocess_wav(Path(reference)))

    def similarity(self, audio: np.ndarray, sample_rate: int) -> float:
        wav = self._preprocess(audio, source_sr=sample_rate)
        if wav.size < 1600:  # under 0.1 s of speech left after trimming silence
            return 0.0
        return float(self._encoder.embed_utterance(wav) @ self._reference)
