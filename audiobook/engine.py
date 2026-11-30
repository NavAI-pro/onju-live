"""Sentence-level synthesis with a NavAI Pocket TTS model.

Wraps pocket-tts with the two things the audiobook teacher needs that the
stock `generate_audio` does not offer: classifier-free guidance, and knowing
whether a sentence actually reached end-of-speech (so it can be retried).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from pocket_tts import TTSModel
from pocket_tts.default_parameters import DEFAULT_NOISE_CLAMP, DEFAULT_SAMPLER_DECODE_STEPS
from pocket_tts.models import flow_lm as flow_lm_module
from pocket_tts.models.text_chunking import prepare_text_prompt
from pocket_tts.modules.stateful_module import increment_steps, init_states
from pocket_tts.utils.config import load_config

logger = logging.getLogger(__name__)

_DECODERS = {
    "lsd": flow_lm_module.lsd_decode,
    "flow_matching": flow_lm_module.ot_decode,
    "drifting": flow_lm_module.drifting_decode,
    "pointwise": flow_lm_module.pointwise_decode,
}
NO_VOICE = "none"
_SAMPLER_STEPS = DEFAULT_SAMPLER_DECODE_STEPS
_NOISE_CLAMP = DEFAULT_NOISE_CLAMP


def _load_model(model_dir: Path, temp: float | None, eos_threshold: float, random_weights: bool):
    """Load `<model_dir>/*.yaml`, resolving its relative paths against model_dir.

    pocket-tts resolves them against the working directory, which is why the
    model card says to run inside the model folder.
    """
    yaml_path = next(iter(sorted(model_dir.glob("*.yaml"))), None)
    if yaml_path is None:
        raise FileNotFoundError(f"No .yaml config in {model_dir}. Run `python -m audiobook.download` first.")
    config = load_config(yaml_path)

    def resolve(value: str | None) -> str | None:
        if value is None or "://" in value or Path(value).is_absolute():
            return value
        return str(model_dir / value)

    config.weights_path = None if random_weights else resolve(config.weights_path)
    config.flow_lm.weights_path = resolve(config.flow_lm.weights_path)
    config.mimi.weights_path = resolve(config.mimi.weights_path)
    config.flow_lm.lookup_table.tokenizer_path = resolve(config.flow_lm.lookup_table.tokenizer_path)
    if config.weights_path and not Path(config.weights_path).exists():
        raise FileNotFoundError(f"{config.weights_path} is missing. Run `python -m audiobook.download` first.")
    return TTSModel._from_pydantic_config_with_weights(
        config,
        config.default_temperature if temp is None else temp,
        _SAMPLER_STEPS,
        _NOISE_CLAMP,
        eos_threshold,
        origin=yaml_path,
    )


@dataclass
class Take:
    audio: np.ndarray  # mono float32
    complete: bool  # reached end-of-speech
    # What a long-form model needs to read the next sentence after this one.
    tokens: torch.Tensor
    latents: torch.Tensor


class Engine:
    def __init__(
        self,
        model_dir: str | Path,
        voice: str | Path | None = None,
        cfg: float = 1.5,
        temp: float | None = None,
        eos_threshold: float = -1.0,
        threads: int | None = None,
        uncond_hears_previous: bool = True,
        _random_weights: bool = False,  # tests only: exercises the code path without the weights
    ):
        model_dir = Path(model_dir)
        self.model = _load_model(model_dir, temp, eos_threshold, _random_weights).eval()
        # Importing pocket-tts pins torch to one thread; the 24-layer model wants them all.
        if threads:
            torch.set_num_threads(threads)
        self.cfg = cfg
        self.uncond_hears_previous = uncond_hears_previous
        self.sample_rate = self.model.sample_rate
        if voice == NO_VOICE:
            # No prompt at all: the model invents a speaker, a different one per seed.
            self.voice_state = self._unconditional_state(0)
        else:
            voice = Path(voice) if voice else model_dir / "default_voice.wav"
            self.voice_state = self.model.get_state_for_audio_prompt(voice)

    @torch.no_grad()
    def _unconditional_state(self, max_len: int):
        """The guidance branch: the same audio history with no voice and no text.

        It keeps the BOS marker the model always saw before a voice in training;
        without it the cloned voice drifts more from sentence to sentence.
        """
        model, lm = self.model, self.model.flow_lm
        state = init_states(lm, batch_size=1, sequence_length=max_len + 1)
        if lm.insert_bos_before_voice:
            model._run_flow_lm_and_increment_step(model_state=state, audio_conditioning=lm.bos_before_voice)
        return state

    def _backbone_step(self, state, latent: torch.Tensor) -> torch.Tensor:
        lm = self.model.flow_lm
        latent = torch.where(torch.isnan(latent), lm.bos_emb, latent)
        no_prefix = torch.empty((1, 0, lm.dim), dtype=lm.dtype)
        z = lm.backbone(lm.input_linear(latent), no_prefix, latent, model_state=state)
        increment_steps(lm, state, increment=1)
        return z[:, -1].to(torch.float32)

    @torch.no_grad()
    def synthesize(self, sentence: str, seed: int | None = None, previous: Take | None = None) -> Take:
        """Read one sentence.

        `previous` is for the long-form models: the sentence is read after the
        previous sentence's text and speech, `[voice][previous text][previous
        speech][text]`, which keeps tone and pace continuous across sentences.
        """
        model, lm = self.model, self.model.flow_lm
        if seed is not None:
            torch.manual_seed(seed)
        text, frames_guess = prepare_text_prompt(
            sentence,
            model.pad_with_spaces_for_short_inputs,
            model.remove_semicolons,
            model.append_terminal_punctuation,
            model.capitalize_first_letter,
            model.replace_characters,
        )
        frames_after_eos = model.model_recommended_frames_after_eos
        if frames_after_eos is None:
            frames_after_eos = frames_guess + 2
        tokens = lm.conditioner.prepare(text)
        max_len = model._estimate_max_gen_len(tokens.shape[1])
        bos = torch.full((1, 1, lm.ldim), float("nan"), dtype=lm.dtype)

        cond = copy.deepcopy(self.voice_state)
        history = 0 if previous is None else previous.tokens.shape[1] + previous.latents.shape[1] + 1
        model._expand_kv_cache(cond, model._flow_lm_current_end(cond) + history + tokens.shape[1] + max_len)
        guided = self.cfg != 1.0
        uncond = self._unconditional_state(history + max_len) if guided else None
        if previous is not None:
            speech = torch.cat([bos, previous.latents], dim=1)
            model._run_flow_lm_and_increment_step(model_state=cond, text_tokens=previous.tokens)
            model._run_flow_lm_and_increment_step(model_state=cond, backbone_input_latents=speech)
            if guided and self.uncond_hears_previous:
                model._run_flow_lm_and_increment_step(model_state=uncond, backbone_input_latents=speech)
        model._run_flow_lm_and_increment_step(model_state=cond, text_tokens=tokens)

        decode = _DECODERS[lm.flow_type]
        latent = bos
        latents: list[torch.Tensor] = []
        eos_step = None
        for step in range(max_len):
            z = self._backbone_step(cond, latent)
            is_eos = (lm.out_eos(z) > model.eos_threshold).item()
            if guided:
                z_uncond = self._backbone_step(uncond, latent)
                z = z_uncond + self.cfg * (z - z_uncond)
            if is_eos and eos_step is None and step >= model._MIN_FRAMES_BEFORE_EOS:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break
            noise = torch.randn(z.shape[:-1] + (lm.ldim,)) * model.temp**0.5
            latent = decode(partial(lm.flow_net, z), noise, model.sampler_decode_steps)[:, None, :]
            latents.append(latent)

        latents_t = torch.cat(latents, dim=1)
        steps_per_latent = int(model.mimi.encoder_frame_rate / model.mimi.frame_rate)
        mimi_state = init_states(model.mimi, batch_size=1, sequence_length=len(latents) * steps_per_latent)
        audio = model.mimi.decode_from_latent(latents_t * lm.emb_std + lm.emb_mean, mimi_state)
        audio = audio[0, 0].clamp(-1, 1).numpy().astype(np.float32)
        fade = min(self.sample_rate // 200, audio.size)  # 5 ms, hides the decoder's start-up click
        audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        return Take(audio, eos_step is not None, tokens, latents_t)
