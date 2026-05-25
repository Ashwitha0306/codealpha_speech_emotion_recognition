"""
feature_extraction.py
----------------------
Extracts audio features used to train the emotion recognition model.

Features extracted:
  • MFCCs         – capture the "shape" of the vocal tract (most important!)
  • Chroma        – pitch class energy (harmonic content)
  • Spectral Contrast – difference between peaks and valleys in the spectrum
  • Zero Crossing Rate – how often the signal crosses zero (roughness / noise)

All features are concatenated into a single 1-D feature vector per clip.
"""

import numpy as np
import librosa
from preprocess_audio import preprocess, TARGET_SR


# ── Feature settings ───────────────────────────────────────────────────────────
N_MFCC = 40          # Number of MFCC coefficients
HOP_LENGTH = 512     # Samples between successive frames
N_FFT = 2048         # FFT window size


def extract_mfcc(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Mel-Frequency Cepstral Coefficients (MFCCs)
    ─────────────────────────────────────────────
    MFCCs represent the short-term power spectrum of sound.
    They mimic how the human ear perceives audio — closely spaced
    at low frequencies, farther apart at high frequencies.

    Why important for emotion recognition?
    Emotions change the way we speak (pitch, speed, energy).
    MFCCs capture all of that in a compact form.

    Returns mean of each coefficient across all frames → shape (N_MFCC,)
    """
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=N_MFCC,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    return np.mean(mfcc.T, axis=0)   # (N_MFCC,)


def extract_chroma(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Chroma Features
    ───────────────
    Represent the 12 pitch classes (C, C#, D, … B).
    Captures harmonic and melodic content.
    Returns mean across time → shape (12,)
    """
    stft = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    return np.mean(chroma.T, axis=0)   # (12,)


def extract_spectral_contrast(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Spectral Contrast
    ─────────────────
    Measures the difference in amplitude between peaks and valleys
    in a sound spectrum. Helps distinguish voiced vs. unvoiced speech.
    Returns mean → shape (7,)
    """
    stft = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    return np.mean(contrast.T, axis=0)   # (7,)


def extract_zcr(audio: np.ndarray) -> np.ndarray:
    """
    Zero Crossing Rate (ZCR)
    ─────────────────────────
    How often the signal crosses the zero axis.
    High ZCR → noisy / unvoiced sounds (like 's', 'sh')
    Low ZCR  → voiced, tonal sounds
    Returns mean → shape (1,)
    """
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)
    return np.mean(zcr.T, axis=0)   # (1,)


def extract_features(file_path: str) -> np.ndarray:
    """
    Full feature extraction pipeline for one audio file.

    1. Preprocess the audio (trim, normalize, pad)
    2. Extract MFCC, Chroma, Spectral Contrast, ZCR
    3. Concatenate into a single feature vector

    Returns
    -------
    features : 1-D numpy array of shape (60,)
               40 MFCCs + 12 Chroma + 7 Spectral Contrast + 1 ZCR = 60
    """
    audio, sr = preprocess(file_path)

    mfcc     = extract_mfcc(audio, sr)         # (40,)
    chroma   = extract_chroma(audio, sr)        # (12,)
    contrast = extract_spectral_contrast(audio, sr)  # (7,)
    zcr      = extract_zcr(audio)               # (1,)

    features = np.concatenate([mfcc, chroma, contrast, zcr])  # (60,)
    return features


def extract_features_from_array(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Same as extract_features but takes a pre-loaded numpy array.
    Used in the Streamlit app for uploaded files.
    """
    mfcc     = extract_mfcc(audio, sr)
    chroma   = extract_chroma(audio, sr)
    contrast = extract_spectral_contrast(audio, sr)
    zcr      = extract_zcr(audio)
    return np.concatenate([mfcc, chroma, contrast, zcr])


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        feats = extract_features(sys.argv[1])
        print(f"Feature vector shape : {feats.shape}")
        print(f"First 10 values      : {feats[:10].round(4)}")
    else:
        print("Usage: python feature_extraction.py <path_to_wav>")
