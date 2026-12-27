"""OpenSourceGen VoxCPM2 nodes (Apache-2.0 weights: openbmb/VoxCPM2).

  OSGVoxCPM2Speech   text -> AUDIO (48 kHz mono)
                     with ref_audio: speaks in that person's voice. The words of the recording make
                     the copy closer, so Whisper writes them when ref_text is empty.
                     without ref_audio: speaks in a voice the model picks, or the one described in
                     voice_description.
  OSGVoxCPM2SaveWav  AUDIO -> 16-bit mono WAV at the model's own rate, reported as an "audio" output

Weights are baked into the image under models/voxcpm2/ (HF_HUB_OFFLINE=1). Models load on first use
and stay in memory.
"""
import hashlib
import os
import random
import tempfile
import threading
import time
import wave
from collections import OrderedDict

import numpy as np
import torch

import folder_paths

from .check import asked_for, extra_words, pitch, voice_miss
from .text import split_text

MODEL_ROOT = os.path.join(folder_paths.models_dir, "voxcpm2")
WHISPER_RATE = 16000
# Whisper hears 30 seconds at a time. A longer recording is cut there, so that the words and the
# audio the model gets are always the same stretch.
MAX_REF_SECONDS = 30
# How often a part is said before the best one is kept (check.py).
TRIES = 3
HEARD_SECONDS = 6

_models = {}
_lock = threading.Lock()

# The encoded recording and its words. People often make several clips from one recording.
_CACHE_MAX = 32
_prompts = OrderedDict()


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _speech_model():
    with _lock:
        if "speech" not in _models:
            from voxcpm.model.voxcpm2 import VoxCPM2Model
            # optimize=False: torch.compile's reduce-overhead graphs belong to the thread that made
            # them, and ComfyUI may run a job on another one.
            _models["speech"] = VoxCPM2Model.from_local(
                os.path.join(MODEL_ROOT, "VoxCPM2"), optimize=False, device=_device())
        return _models["speech"]


def _whisper():
    with _lock:
        if "whisper" not in _models:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            path = os.path.join(MODEL_ROOT, "whisper-large-v3-turbo")
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            _models["whisper"] = (
                WhisperProcessor.from_pretrained(path),
                WhisperForConditionalGeneration.from_pretrained(path, dtype=dtype).to(_device()).eval())
        return _models["whisper"]


def _transcribe(wav, sr):
    import librosa
    processor, model = _whisper()
    audio = librosa.resample(wav, orig_sr=sr, target_sr=WHISPER_RATE) if sr != WHISPER_RATE else wav
    feats = processor(audio, sampling_rate=WHISPER_RATE, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = model.generate(feats.to(model.device, model.dtype), task="transcribe", max_new_tokens=400)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _mono(audio):
    waveform = audio["waveform"]
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().float().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=0)
    return waveform.reshape(-1), int(audio["sample_rate"])


def _end_at_pause(wav, sr):
    """The recording up to its last pause. One that stops in the middle of a word makes the model say
    the rest of that word before the text ("Finally, this mug ..." in 3 of 18 runs, 2026-12-26)."""
    n = int(sr * 0.02)
    frames = len(wav) // n
    level = np.sqrt((wav[: frames * n].reshape(frames, n) ** 2).mean(axis=1)) if frames else np.zeros(0)
    quiet = level < 0.08 * np.percentile(level, 90) if frames else level
    pause = 8  # 0.16 s
    if frames <= pause or quiet[-4:].all():
        return wav
    for end in range(frames, pause, -1):
        if quiet[end - pause:end].all():
            cut = (end - pause // 2) * n
            # What is left has to be enough to know the voice by.
            return wav[:cut] if cut >= max(3 * sr, len(wav) // 2) else wav
    return wav


def _write_wav(path, wav, sr):
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _voice_prompt(model, wav, sr, ref_text, transcribe):
    wav = wav[: MAX_REF_SECONDS * sr]
    h = hashlib.sha1(np.ascontiguousarray(wav).tobytes())
    h.update(f"{sr}|{int(transcribe)}|{ref_text}".encode("utf-8"))
    key = h.hexdigest()
    if key in _prompts:
        _prompts.move_to_end(key)
        return _prompts[key]
    if not ref_text and transcribe:
        wav = _end_at_pause(wav, sr)
        ref_text = _transcribe(wav, sr)
        print(f"[VoxCPM2] heard {len(ref_text.split())} words in {len(wav) / sr:.1f}s of recording", flush=True)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        _write_wav(path, wav, sr)
        words = {"prompt_text": ref_text, "prompt_wav_path": path} if ref_text else {}
        prompt = model.build_prompt_cache(reference_wav_path=path, **words)
    finally:
        os.unlink(path)
    _prompts[key] = prompt
    while len(_prompts) > _CACHE_MAX:
        _prompts.popitem(last=False)
    return prompt


def _seed_everything(seed):
    seed = int(seed) & 0xFFFFFFFF
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _trim_end(wav, sr):
    loud = np.flatnonzero(np.abs(wav) > 1e-3)
    return wav[: loud[-1] + int(sr * 0.05)] if loud.size else wav


class OSGVoxCPM2Speech:
    CATEGORY = "audio/voxcpm2"
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": ""}),
            "ref_text": ("STRING", {"multiline": True, "default": ""}),
            "voice_description": ("STRING", {"multiline": True, "default": ""}),
            "transcribe": ("BOOLEAN", {"default": True}),
            "cfg_value": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 5.0, "step": 0.1}),
            "steps": ("INT", {"default": 10, "min": 4, "max": 50}),
            "chunk_chars": ("INT", {"default": 300, "min": 0, "max": 2000}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
        }, "optional": {"ref_audio": ("AUDIO",)}}

    def run(self, text, ref_text, voice_description, transcribe, cfg_value, steps, chunk_chars, seed, ref_audio=None):
        parts = split_text(text, int(chunk_chars))
        if not parts:
            raise ValueError("text is empty")
        model = _speech_model()
        sr = int(model.sample_rate)
        t0 = time.time()
        prompt = None
        if ref_audio is not None:
            wav, ref_sr = _mono(ref_audio)
            prompt = _voice_prompt(model, wav, ref_sr, " ".join(str(ref_text or "").split()), bool(transcribe))
        t1 = time.time()
        _seed_everything(seed)
        description = " ".join(str(voice_description or "").split())
        out = []
        for i, part in enumerate(parts):
            # A description only steers a voice that has no recording's words to continue from.
            steer = description and (prompt is None or prompt["mode"] == "reference")
            who = asked_for(description) if steer and not i else None
            best = None
            for attempt in range(TRIES):
                if attempt:
                    _seed_everything(int(seed) + 7919 * attempt)
                wav, _, feats = model.generate_with_prompt_cache(
                    target_text=f"({description}){part}" if steer else part,
                    prompt_cache=prompt,
                    max_len=4096,
                    inference_timesteps=int(steps),
                    cfg_value=float(cfg_value),
                    retry_badcase=True)
                wav = wav.reshape(-1).float().cpu().numpy()
                hz = pitch(wav, sr) if who else None
                extra = extra_words(part, _transcribe(wav[: HEARD_SECONDS * sr], sr)) if ref_audio is not None else 0
                wrong = voice_miss(who, hz) + 100 * extra
                if best is None or wrong < best[0]:
                    best = (wrong, wav, feats)
                if not wrong:
                    break
                print(f"[VoxCPM2] part {i + 1}, try {attempt + 1}: "
                      + (f"{extra} word(s) before the text" if extra else f"asked for a {who}, pitch {hz:.0f} Hz"), flush=True)
            _, wav, feats = best
            if prompt is None and len(parts) > 1:
                # No recording: the first part picks the voice, and the rest carry on in it.
                prompt = model.merge_prompt_cache(None, part, feats.cpu())
            if len(parts) > 1:
                wav = _trim_end(wav, sr)
                if i:
                    out.append(np.zeros(int(sr * 0.22), dtype=np.float32))
            out.append(wav)
        speech = np.clip(np.concatenate(out), -1.0, 1.0)
        secs = len(speech) / sr
        print(f"[VoxCPM2] {len(parts)} part(s): recording {t1 - t0:.1f}s, {secs:.1f}s of speech in "
              f"{time.time() - t1:.1f}s", flush=True)
        return ({"waveform": torch.from_numpy(speech)[None, None], "sample_rate": sr},)


class OSGVoxCPM2SaveWav:
    CATEGORY = "audio/voxcpm2"
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "filename_prefix": ("STRING", {"default": "voice"}),
        }}

    def save(self, audio, filename_prefix):
        wav, sr = _mono(audio)
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        name = f"{filename}_{counter:05}_.wav"
        _write_wav(os.path.join(folder, name), wav, sr)
        return {"ui": {"audio": [{"filename": name, "subfolder": subfolder, "type": "output"}]}}


NODE_CLASS_MAPPINGS = {"OSGVoxCPM2Speech": OSGVoxCPM2Speech, "OSGVoxCPM2SaveWav": OSGVoxCPM2SaveWav}
NODE_DISPLAY_NAME_MAPPINGS = {"OSGVoxCPM2Speech": "VoxCPM2 Speech (OSG)", "OSGVoxCPM2SaveWav": "VoxCPM2 Save WAV (OSG)"}
