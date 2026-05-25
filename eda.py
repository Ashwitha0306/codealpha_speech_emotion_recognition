"""
eda.py
-------
Exploratory Data Analysis for the Speech Emotion Recognition dataset.

Run with:  python eda.py

Generates and saves the following plots to models/:
  1. Emotion distribution bar chart
  2. Sample waveforms (one per emotion)
  3. Sample spectrograms
  4. MFCC heatmap comparison across emotions
  5. Feature correlation heatmap
"""

import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import librosa
import librosa.display
from tqdm import tqdm

from preprocess_audio import preprocess, TARGET_SR
from feature_extraction import extract_features

DATASET_DIR = "dataset"
OUTPUT_DIR  = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Re-use the same emotion label logic as train_model.py
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprise",
}
VALID_EMOTIONS = {"happy", "sad", "angry", "neutral", "fearful", "surprise"}

EMOTION_COLORS = {
    "happy": "#fbbf24", "sad": "#60a5fa", "angry": "#f87171",
    "neutral": "#d1d5db", "fearful": "#a78bfa", "surprise": "#34d399",
}


def get_label_from_path(filepath):
    parent = os.path.basename(os.path.dirname(filepath)).lower()
    if parent in VALID_EMOTIONS:
        return parent
    basename = os.path.basename(filepath)
    parts = basename.split("-")
    if len(parts) >= 3:
        emotion = RAVDESS_EMOTIONS.get(parts[2])
        if emotion in VALID_EMOTIONS:
            return emotion
    return None


def collect_file_list():
    """Return list of (path, label) tuples for all valid wav files."""
    wav_files = glob.glob(os.path.join(DATASET_DIR, "**", "*.wav"), recursive=True)
    result = []
    for path in wav_files:
        label = get_label_from_path(path)
        if label:
            result.append((path, label))
    return result


# ── Plot 1: Emotion distribution ──────────────────────────────────────────────

def plot_distribution(file_list):
    labels = [label for _, label in file_list]
    counts = pd.Series(labels).value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=[EMOTION_COLORS.get(e, "#888") for e in counts.index],
                  edgecolor='white', linewidth=0.8, alpha=0.9)

    # Value labels on bars
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(int(bar.get_height())),
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_title("Emotion Distribution in Dataset", fontsize=16, fontweight='bold', pad=14)
    ax.set_xlabel("Emotion", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 2: Sample waveforms ───────────────────────────────────────────────────

def plot_sample_waveforms(file_list):
    """Show one waveform per emotion in a grid."""
    emotions_done = {}
    for path, label in file_list:
        if label not in emotions_done:
            emotions_done[label] = path
        if len(emotions_done) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.suptitle("Sample Waveforms per Emotion", fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (emo, path) in enumerate(emotions_done.items()):
        audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        times = np.linspace(0, len(audio)/sr, len(audio))
        color = EMOTION_COLORS.get(emo, "#888")
        axes[i].plot(times, audio, color=color, linewidth=0.7, alpha=0.9)
        axes[i].fill_between(times, audio, alpha=0.12, color=color)
        axes[i].set_title(emo.capitalize(), fontsize=13, fontweight='bold', color=color)
        axes[i].set_xlabel("Time (s)", fontsize=9)
        axes[i].set_ylabel("Amplitude", fontsize=9)
        axes[i].grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_waveforms.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 3: Sample spectrograms ────────────────────────────────────────────────

def plot_sample_spectrograms(file_list):
    emotions_done = {}
    for path, label in file_list:
        if label not in emotions_done:
            emotions_done[label] = path
        if len(emotions_done) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.suptitle("Mel Spectrograms per Emotion", fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (emo, path) in enumerate(emotions_done.items()):
        audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(mel_db, sr=sr, x_axis='time',
                                       y_axis='mel', ax=axes[i], cmap='magma')
        axes[i].set_title(emo.capitalize(), fontsize=13, fontweight='bold')
        axes[i].set_xlabel("Time (s)", fontsize=9)
        axes[i].set_ylabel("Hz", fontsize=9)
        plt.colorbar(img, ax=axes[i], format='%+2.0f dB')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_spectrograms.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 4: MFCC comparison ────────────────────────────────────────────────────

def plot_mfcc_comparison(file_list):
    emotions_done = {}
    for path, label in file_list:
        if label not in emotions_done:
            emotions_done[label] = path
        if len(emotions_done) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.suptitle("MFCC Heatmaps per Emotion", fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (emo, path) in enumerate(emotions_done.items()):
        audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        img = librosa.display.specshow(mfcc, x_axis='time', ax=axes[i], cmap='coolwarm')
        axes[i].set_title(emo.capitalize(), fontsize=13, fontweight='bold')
        axes[i].set_ylabel("MFCC #", fontsize=9)
        axes[i].set_xlabel("Time (s)", fontsize=9)
        plt.colorbar(img, ax=axes[i])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_mfcc_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 5: Feature correlation heatmap ───────────────────────────────────────

def plot_feature_correlation(file_list, max_samples=200):
    """
    Extract features from up to max_samples files and show
    a correlation heatmap of the first 20 MFCC features.
    """
    features, labels = [], []
    sample = file_list[:max_samples]

    print(f"  Extracting features for correlation heatmap ({len(sample)} files)…")
    for path, label in tqdm(sample):
        try:
            feat = extract_features(path)
            features.append(feat[:20])   # first 20 MFCCs only
            labels.append(label)
        except Exception:
            pass

    if not features:
        print("  Skipping correlation heatmap — no features extracted.")
        return

    X = np.array(features)
    col_names = [f"MFCC_{i+1}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=col_names)
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=False, cmap='RdYlBu_r', center=0,
                square=True, linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("MFCC Feature Correlation Matrix (first 20 coefficients)",
                 fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_feature_correlation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("   Speech Emotion Recognition — EDA")
    print("=" * 55)

    file_list = collect_file_list()
    if not file_list:
        print(f"\n[ERROR] No labelled .wav files found in '{DATASET_DIR}/'")
        print("Please add your dataset first. See README.md.")
        return

    print(f"\n Found {len(file_list)} labelled audio files.\n")

    print("Generating plots …")
    plot_distribution(file_list)
    plot_sample_waveforms(file_list)
    plot_sample_spectrograms(file_list)
    plot_mfcc_comparison(file_list)
    plot_feature_correlation(file_list)

    print(f"\n All EDA plots saved to '{OUTPUT_DIR}/'")
    print("Open them in any image viewer or they will appear in the Streamlit app.\n")


if __name__ == "__main__":
    main()
