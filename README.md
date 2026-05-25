# 🎙️ Speech Emotion Recognition System

A beginner-friendly, internship-ready Deep Learning project that detects human emotions from speech audio using **MFCC features** and a **1-D CNN model**.

---

## 🎯 What This Project Does

Upload a `.wav` audio file → the system processes it → extracts features → predicts the emotion with a confidence score.

**Detectable Emotions:** Happy 😄 | Sad 😢 | Angry 😠 | Neutral 😐 | Fearful 😨 | Surprise 😲

---

## 🖼️ App Preview

| Home Page | Prediction Page | Model Insights |
|-----------|----------------|----------------|
| Hero + emotion cards | Upload → waveform → result | Training plots + architecture |

---

## 🗂️ Project Structure

```
Speech-Emotion-Recognition/
│
├── dataset/                  ← Put your audio files here
│   ├── happy/   *.wav
│   ├── sad/     *.wav
│   ├── angry/   *.wav
│   ├── neutral/ *.wav
│   ├── fearful/ *.wav
│   └── surprise/*.wav
│
├── models/                   ← Auto-created after training
│   ├── emotion_model.h5
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── classes.json
│   ├── training_history.png
│   ├── confusion_matrix.png
│   └── emotion_distribution.png
│
├── app.py                    ← Streamlit web app (UI)
├── train_model.py            ← Full training pipeline
├── feature_extraction.py     ← MFCC + audio feature extraction
├── preprocess_audio.py       ← Audio loading, trimming, normalization
├── predict.py                ← CLI prediction utility
├── requirements.txt          ← All Python dependencies
└── README.md                 ← This file
```

---

## 📦 Dataset — RAVDESS

**Recommended Dataset:** [RAVDESS](https://zenodo.org/record/1188976)  
*(Ryerson Audio-Visual Database of Emotional Speech and Song)*

- **Size:** ~24 actors × 8 emotions × 2 statements = ~1440 files
- **Format:** `.wav` files, 16-bit PCM, 48kHz
- **License:** Free for research

### RAVDESS Filename Format
```
03-01-05-01-01-01-12.wav
│  │  │  │  │  │  └── Actor ID
│  │  │  │  │  └───── Repetition
│  │  │  │  └──────── Statement
│  │  │  └─────────── Intensity
│  │  └────────────── Emotion (01=neutral, 03=happy, 04=sad, 05=angry...)
│  └───────────────── Vocal channel
└──────────────────── Modality
```

### Emotion Mapping
| Code | Emotion  |
|------|----------|
| 01   | Neutral  |
| 02   | Calm → Neutral |
| 03   | Happy    |
| 04   | Sad      |
| 05   | Angry    |
| 06   | Fearful  |
| 07   | Disgust  |
| 08   | Surprise |

### Dataset Setup Options

**Option A — Folder structure (recommended):**
```
dataset/
  happy/    ← copy files with emotion code 03
  sad/      ← emotion code 04
  angry/    ← emotion code 05
  neutral/  ← emotion codes 01, 02
  fearful/  ← emotion code 06
  surprise/ ← emotion code 08
```

**Option B — Flat RAVDESS files:**  
Drop all `.wav` files directly into `dataset/` — the script auto-reads emotion codes from filenames.

---

## ⚙️ Installation

### 1. Clone / Download the project
```bash
git clone https://github.com/yourusername/speech-emotion-recognition.git
cd speech-emotion-recognition
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** On some systems you may also need:
> ```bash
> pip install ffmpeg-python
> ```
> Or install ffmpeg via your package manager: `brew install ffmpeg` / `apt install ffmpeg`

---

## 🚀 How to Run

### Step 1 — Add your dataset
Place audio files in the `dataset/` folder as described above.

### Step 2 — Train the model
```bash
python train_model.py
```
This will:
- Extract features from all audio files
- Train a 1-D CNN for up to 100 epochs (early stopping included)
- Save the model to `models/`
- Generate accuracy/loss graphs and confusion matrix

**Expected training time:** ~5–15 minutes on CPU depending on dataset size.

### Step 3 — Launch the web app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`

### (Optional) CLI prediction
```bash
python predict.py path/to/your/audio.wav
```

---

## 🧠 Deep Learning Model

### Architecture — 1-D CNN
```
Input: (60, 1)  ← 60 features reshaped as sequence
│
├── Conv1D(64, kernel=3) → BatchNorm → MaxPool → Dropout(0.25)
├── Conv1D(128, kernel=3) → BatchNorm → MaxPool → Dropout(0.25)
├── Conv1D(64, kernel=3) → BatchNorm → GlobalAvgPool → Dropout(0.3)
│
├── Dense(128, relu) → Dropout(0.4)
└── Dense(n_classes, softmax)
```

**Why CNN for audio?**  
Conv1D treats the feature vector as a local sequence and learns filters that activate on emotion-relevant patterns (pitch, energy distribution, formants). It trains fast even on CPU.

---

## 🎛️ Feature Extraction

| Feature | Shape | Description |
|---------|-------|-------------|
| MFCC | (40,) | Vocal tract shape — most important for emotions |
| Chroma | (12,) | Pitch class energy (harmonic content) |
| Spectral Contrast | (7,) | Peak vs valley amplitude difference |
| Zero Crossing Rate | (1,) | Signal roughness / noisiness |
| **Total** | **(60,)** | Single feature vector per clip |

---

## 📊 Evaluation Metrics

After training you'll see:
- Accuracy / Loss curves
- Confusion matrix heatmap
- Per-class Precision, Recall, F1-score

Typical accuracy on RAVDESS: **70–85%** depending on emotions kept and dataset size.

---

## 💡 Interview / Viva Tips

**Q: Why MFCCs?**  
A: MFCCs compress the spectral shape of audio into a small vector. Since emotions change how we pronounce words (pitch, energy, speed), MFCCs capture those changes efficiently.

**Q: Why CNN instead of LSTM?**  
A: For a fixed-length feature vector, CNN is faster and often more accurate. LSTM works better on raw waveforms or long sequences.

**Q: How do you handle different audio lengths?**  
A: All clips are padded or truncated to exactly 3 seconds (66,150 samples at 22,050 Hz) before feature extraction.

**Q: What is data preprocessing here?**  
A: Load → trim silence → normalize amplitude → pad/truncate to fixed length.

---

## 📁 Output Files

After training, `models/` contains:

| File | Purpose |
|------|---------|
| `emotion_model.h5` | Trained Keras model |
| `scaler.pkl` | StandardScaler for feature normalization |
| `label_encoder.pkl` | LabelEncoder mapping |
| `classes.json` | List of emotion class names |
| `training_history.png` | Accuracy & loss curves |
| `confusion_matrix.png` | Per-class prediction heatmap |
| `emotion_distribution.png` | Dataset class balance chart |
| `classification_report.txt` | Precision/recall/F1 per emotion |

---

## 🔧 Configuration

Edit these constants to tune the project:

**`preprocess_audio.py`**
```python
TARGET_SR    = 22050   # Sample rate (Hz)
MAX_DURATION = 3.0     # Clip length (seconds)
```

**`feature_extraction.py`**
```python
N_MFCC      = 40   # Number of MFCC coefficients
N_FFT       = 2048 # FFT window size
HOP_LENGTH  = 512  # Frame hop
```

**`train_model.py`**
```python
epochs      = 100  # Max training epochs (early stopping kicks in)
batch_size  = 32
test_size   = 0.2  # 80/20 train-test split
```

---

## 🤝 Contributing

Pull requests welcome! For major changes please open an issue first.

---

## 📄 License

MIT License — free to use for academic and personal projects.

---

**Built with ❤️ using TensorFlow · Librosa · Streamlit**
