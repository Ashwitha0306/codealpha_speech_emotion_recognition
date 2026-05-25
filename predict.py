"""
predict.py
-----------
Standalone prediction script.
  Usage: python predict.py path/to/audio.wav

Loads the saved model, extracts features, and prints the predicted emotion
with confidence scores for all classes.
"""

import os
import sys
import json
import numpy as np
import joblib
import tensorflow as tf

from preprocess_audio import preprocess, TARGET_SR
from feature_extraction import extract_features_from_array


MODEL_DIR = "models"


def load_artifacts():
    """Load the trained model, scaler, and label encoder."""
    model_path  = os.path.join(MODEL_DIR, "emotion_model.h5")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    classes_path = os.path.join(MODEL_DIR, "classes.json")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at '{model_path}'")
        print("Please run  python train_model.py  first.")
        sys.exit(1)

    model  = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    with open(classes_path) as f:
        classes = json.load(f)

    return model, scaler, classes


def predict_emotion(file_path: str):
    """
    Full prediction pipeline for a single .wav file.

    Returns
    -------
    emotion     : str  – predicted emotion label
    confidence  : float – confidence for the top prediction (0–1)
    all_scores  : dict  – {emotion: confidence} for every class
    """
    model, scaler, classes = load_artifacts()

    # Preprocess
    audio, sr = preprocess(file_path)

    # Extract features
    features = extract_features_from_array(audio, sr)   # (60,)
    features_scaled = scaler.transform(features.reshape(1, -1))  # (1, 60)
    features_cnn    = features_scaled.reshape(1, features_scaled.shape[1], 1)  # (1, 60, 1)

    # Predict
    probs = model.predict(features_cnn, verbose=0)[0]   # (n_classes,)

    # Top prediction
    top_idx   = np.argmax(probs)
    emotion   = classes[top_idx]
    confidence = float(probs[top_idx])

    all_scores = {classes[i]: float(probs[i]) for i in range(len(classes))}

    return emotion, confidence, all_scores


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_wav>")
        sys.exit(1)

    path = sys.argv[1]
    emotion, conf, scores = predict_emotion(path)

    print(f"\n File      : {path}")
    print(f" Prediction : {emotion.upper()}  ({conf*100:.1f}%)")
    print("\n All scores:")
    for emo, score in sorted(scores.items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 30)
        print(f"   {emo:<10} {score*100:5.1f}%  {bar}")
