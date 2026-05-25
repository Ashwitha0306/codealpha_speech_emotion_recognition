"""
train_model.py
---------------
Complete training pipeline:
  1. Scan dataset folder for .wav files
  2. Extract features from every file
  3. Encode labels
  4. Build a 1-D CNN model
  5. Train with early stopping
  6. Evaluate and save the model + scaler + label encoder
  7. Plot accuracy/loss curves and confusion matrix

Dataset expected structure (RAVDESS / TESS / EMO-DB style):
  dataset/
    ├── happy/   *.wav
    ├── sad/     *.wav
    ├── angry/   *.wav
    ├── neutral/ *.wav
    ├── fearful/ *.wav
    └── surprise/*.wav

OR flat files with emotion label embedded in the filename,
e.g. RAVDESS format: 03-01-05-01-01-01-12.wav  (field 3 = emotion)

The script auto-detects BOTH structures.
"""

import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Conv1D, MaxPooling1D,
    GlobalAveragePooling1D, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from feature_extraction import extract_features

# ── Paths ──────────────────────────────────────────────────────────────────────
DATASET_DIR = "dataset"
MODEL_DIR   = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── RAVDESS emotion map (index → label) ────────────────────────────────────────
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "neutral",   # calm → neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprise",
}

# Emotions we actually want to keep
VALID_EMOTIONS = {"happy", "sad", "angry", "neutral", "fearful", "surprise"}


# ── Dataset loader ─────────────────────────────────────────────────────────────

def get_label_from_path(filepath: str) -> str | None:
    """
    Try to infer emotion label from file path.

    Strategy 1: parent folder name  (happy/xxx.wav → 'happy')
    Strategy 2: RAVDESS filename    (XX-XX-03-XX-XX-XX-XX.wav → 'happy')
    """
    # Strategy 1 – folder name
    parent = os.path.basename(os.path.dirname(filepath)).lower()
    if parent in VALID_EMOTIONS:
        return parent

    # Strategy 2 – RAVDESS filename
    basename = os.path.basename(filepath)
    parts = basename.split("-")
    if len(parts) >= 3:
        code = parts[2]
        emotion = RAVDESS_EMOTIONS.get(code)
        if emotion in VALID_EMOTIONS:
            return emotion

    return None


def build_dataset():
    """
    Scan DATASET_DIR recursively for .wav files,
    extract features, and return X (features) and y (labels).
    """
    wav_files = glob.glob(os.path.join(DATASET_DIR, "**", "*.wav"), recursive=True)

    if not wav_files:
        print(f"\n[ERROR] No .wav files found in '{DATASET_DIR}/'")
        print("Please add audio files. See README.md for dataset setup.")
        sys.exit(1)

    print(f"\n Found {len(wav_files)} .wav files. Extracting features …\n")

    features, labels = [], []

    for path in tqdm(wav_files, desc="Extracting features"):
        label = get_label_from_path(path)
        if label is None:
            continue
        try:
            feat = extract_features(path)
            features.append(feat)
            labels.append(label)
        except Exception as e:
            print(f"  [SKIP] {path}: {e}")

    if not features:
        print("[ERROR] No valid samples found. Check your dataset structure.")
        sys.exit(1)

    X = np.array(features)
    y = np.array(labels)
    print(f"\n Dataset: {X.shape[0]} samples | {X.shape[1]} features each")
    print(f" Emotion counts:\n{pd.Series(y).value_counts().to_string()}\n")
    return X, y


# ── Model architecture ─────────────────────────────────────────────────────────

def build_cnn_model(input_shape: tuple, n_classes: int):
    """
    1-D CNN for sequence-like feature vectors.

    Architecture:
      Input → [Conv1D → BN → MaxPool → Dropout] × 2
            → GlobalAvgPool
            → Dense(128) → Dropout
            → Dense(n_classes, softmax)

    Why CNN for audio?
    - Conv1D treats the feature vector as a 1-D sequence
    - Local filters learn patterns at different positions (e.g., formants)
    - Very fast to train even on CPU
    """
    model = Sequential([
        # Block 1
        Conv1D(64, kernel_size=3, activation='relu', padding='same',
               input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),

        # Block 2
        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),

        # Block 3
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dropout(0.3),

        # Classifier head
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(n_classes, activation='softmax'),
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ── Plotting helpers ───────────────────────────────────────────────────────────

def plot_training_history(history, save_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=16, fontweight='bold')

    # Accuracy
    axes[0].plot(history.history['accuracy'],    label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'],     label='Train', linewidth=2, color='orange')
    axes[1].plot(history.history['val_loss'],  label='Val',   linewidth=2, color='red')
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_true, y_pred, class_names: list, save_dir: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d',
        xticklabels=class_names,
        yticklabels=class_names,
        cmap='Blues', linewidths=0.5
    )
    plt.title("Confusion Matrix", fontsize=16, fontweight='bold')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_emotion_distribution(labels, save_dir: str):
    counts = pd.Series(labels).value_counts()
    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts.index, y=counts.values,
                palette='viridis')
    plt.title("Emotion Distribution in Dataset", fontsize=15, fontweight='bold')
    plt.xlabel("Emotion")
    plt.ylabel("Count")
    plt.tight_layout()
    path = os.path.join(save_dir, "emotion_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── Main training script ───────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("   Speech Emotion Recognition – Model Training")
    print("=" * 60)

    # 1. Load data
    X, y_raw = build_dataset()

    # 2. Encode labels (angry → 0, fearful → 1, happy → 2, …)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    n_classes  = len(le.classes_)
    print(f"Classes ({n_classes}): {list(le.classes_)}")

    # 3. Scale features (zero mean, unit variance)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Reshape for Conv1D: (samples, timesteps, channels)
    X_cnn = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)

    # 5. One-hot encode labels
    y_ohe = to_categorical(y_encoded, num_classes=n_classes)

    # 6. Train / test split (80 / 20)
    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
        X_cnn, y_ohe, y_encoded,
        test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 7. Build model
    model = build_cnn_model(
        input_shape=(X_cnn.shape[1], 1),
        n_classes=n_classes
    )
    model.summary()

    # 8. Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=7, verbose=1, min_lr=1e-6),
    ]

    # 9. Train
    print("\n Training …\n")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    # 10. Evaluate
    print("\n Evaluation:\n")
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    report = classification_report(
        y_test_raw, y_pred,
        target_names=le.classes_
    )
    print(report)

    # 11. Save artefacts
    model.save(os.path.join(MODEL_DIR, "emotion_model.h5"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(le,     os.path.join(MODEL_DIR, "label_encoder.pkl"))

    # Save class names for the app
    with open(os.path.join(MODEL_DIR, "classes.json"), "w") as f:
        json.dump(list(le.classes_), f)

    print(f"\n  Saved model → {MODEL_DIR}/emotion_model.h5")
    print(f"  Saved scaler → {MODEL_DIR}/scaler.pkl")
    print(f"  Saved encoder → {MODEL_DIR}/label_encoder.pkl")

    # 12. Plots
    print("\n Generating plots …")
    plot_training_history(history, MODEL_DIR)
    plot_confusion_matrix(y_test_raw, y_pred, list(le.classes_), MODEL_DIR)
    plot_emotion_distribution(y_raw, MODEL_DIR)

    # Save report to txt
    with open(os.path.join(MODEL_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    print("\n Training complete!\n")


if __name__ == "__main__":
    train()
