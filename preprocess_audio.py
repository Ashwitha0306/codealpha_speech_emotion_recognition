"""
preprocess_audio.py
--------------------
Handles all audio preprocessing steps:
- Loading audio files
- Trimming silence
- Normalizing amplitude
- Resampling to a standard rate

Simple and beginner-friendly with clear comments.
"""

import numpy as np
import librosa
import soundfile as sf
import os


# ── Constants ──────────────────────────────────────────────────────────────────
TARGET_SR = 22050          # Standard sample rate for all audio
MAX_DURATION = 3.0         # Maximum audio length in seconds
N_SAMPLES = int(TARGET_SR * MAX_DURATION)   # 66,150 samples


def load_audio(file_path: str, sr: int = TARGET_SR):
    """
    Load an audio file and resample it to TARGET_SR.

    Parameters
    ----------
    file_path : path to the .wav file
    sr        : desired sample rate (default 22050 Hz)

    Returns
    -------
    audio : numpy array of audio samples
    sr    : sample rate used
    """
    audio, sr = librosa.load(file_path, sr=sr, mono=True)
    return audio, sr


def trim_silence(audio: np.ndarray, top_db: int = 20):
    """
    Remove leading and trailing silence from audio.

    top_db : silence threshold in decibels.
             Higher value → more aggressive trimming.
    """
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return audio_trimmed


def normalize_audio(audio: np.ndarray):
    """
    Normalize audio amplitude to the range [-1, 1].
    This ensures all clips have consistent loudness.
    """
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio


def pad_or_truncate(audio: np.ndarray, n_samples: int = N_SAMPLES):
    """
    Ensure every clip is exactly n_samples long.
    - If shorter  → zero-pad on the right
    - If longer   → truncate
    """
    if len(audio) < n_samples:
        # Pad with zeros
        pad_width = n_samples - len(audio)
        audio = np.pad(audio, (0, pad_width), mode='constant')
    else:
        # Truncate
        audio = audio[:n_samples]
    return audio


def preprocess(file_path: str):
    """
    Full preprocessing pipeline for a single audio file.

    Steps:
    1. Load audio at TARGET_SR
    2. Trim silence
    3. Normalize amplitude
    4. Pad / truncate to fixed length

    Returns
    -------
    audio : preprocessed numpy array (shape: [N_SAMPLES])
    sr    : sample rate
    """
    audio, sr = load_audio(file_path)
    audio = trim_silence(audio)
    audio = normalize_audio(audio)
    audio = pad_or_truncate(audio)
    return audio, sr


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
        audio, sr = preprocess(path)
        print(f"Loaded  : {path}")
        print(f"Shape   : {audio.shape}")
        print(f"SR      : {sr}")
        print(f"Duration: {len(audio)/sr:.2f}s")
    else:
        print("Usage: python preprocess_audio.py <path_to_wav>")
