"""
app.py
-------
Speech Emotion Recognition — Streamlit Web Application

Run with:  streamlit run app.py

Features:
  • Upload .wav audio file
  • Real-time audio preview
  • Waveform + Spectrogram visualization
  • MFCC heatmap
  • Emotion prediction with confidence bar chart
  • Model evaluation charts (if training has been run)
"""

import os
import json
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display
from io import BytesIO
import base64

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  /* ── Global ── */
  html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
  }

  /* ── Background ── */
  .stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #e8e8f0;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  /* ── Cards ── */
  .glass-card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
  }

  /* ── Hero title ── */
  .hero-title {
    font-size: 3.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
  }
  .hero-sub {
    font-size: 1.15rem;
    color: rgba(232,232,240,0.6);
    margin-top: 8px;
  }

  /* ── Emotion badge ── */
  .emotion-badge {
    display: inline-block;
    font-size: 2rem;
    font-weight: 700;
    padding: 12px 32px;
    border-radius: 50px;
    text-transform: uppercase;
    letter-spacing: 3px;
    margin: 12px 0;
  }

  /* ── Metric cards ── */
  .metric-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 18px;
    text-align: center;
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #a78bfa;
  }
  .metric-label {
    font-size: 0.8rem;
    color: rgba(232,232,240,0.55);
    text-transform: uppercase;
    letter-spacing: 1px;
  }

  /* ── Step badges ── */
  .step-badge {
    background: linear-gradient(135deg, #7c3aed, #3b82f6);
    color: white;
    border-radius: 50%;
    width: 28px;
    height: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    font-weight: 700;
    margin-right: 10px;
  }

  /* ── Upload zone ── */
  .uploadedFile {
    background: rgba(167, 139, 250, 0.08) !important;
    border: 2px dashed rgba(167, 139, 250, 0.4) !important;
    border-radius: 12px !important;
  }

  /* ── Buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #3b82f6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 2rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.88; }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: rgba(232,232,240,0.6);
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed44, #3b82f644) !important;
    color: white !important;
  }

  /* ── Remove Streamlit branding ── */
  #MainMenu { visibility: hidden; }
  footer    { visibility: hidden; }
  header    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Emotion emoji / colour map ─────────────────────────────────────────────────
EMOTION_META = {
    "happy":    {"emoji": "😄", "color": "#fbbf24", "gradient": "linear-gradient(135deg,#f59e0b,#fbbf24)"},
    "sad":      {"emoji": "😢", "color": "#60a5fa", "gradient": "linear-gradient(135deg,#2563eb,#60a5fa)"},
    "angry":    {"emoji": "😠", "color": "#f87171", "gradient": "linear-gradient(135deg,#dc2626,#f87171)"},
    "neutral":  {"emoji": "😐", "color": "#d1d5db", "gradient": "linear-gradient(135deg,#6b7280,#d1d5db)"},
    "fearful":  {"emoji": "😨", "color": "#a78bfa", "gradient": "linear-gradient(135deg,#7c3aed,#a78bfa)"},
    "surprise": {"emoji": "😲", "color": "#34d399", "gradient": "linear-gradient(135deg,#059669,#34d399)"},
    "disgust":  {"emoji": "🤢", "color": "#86efac", "gradient": "linear-gradient(135deg,#16a34a,#86efac)"},
}


# ── Model loading (cached) ─────────────────────────────────────────────────────
MODEL_DIR = "models"

@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    """Load TF model, scaler, label encoder — cached for performance."""
    model_path   = os.path.join(MODEL_DIR, "emotion_model.h5")
    scaler_path  = os.path.join(MODEL_DIR, "scaler.pkl")
    classes_path = os.path.join(MODEL_DIR, "classes.json")

    if not os.path.exists(model_path):
        return None, None, None

    import joblib
    import tensorflow as tf

    model  = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    with open(classes_path) as f:
        classes = json.load(f)
    return model, scaler, classes


def predict_from_array(audio: np.ndarray, sr: int, model, scaler, classes):
    """Run the full prediction pipeline on a numpy audio array."""
    from preprocess_audio import trim_silence, normalize_audio, pad_or_truncate
    from feature_extraction import extract_features_from_array

    audio = trim_silence(audio)
    audio = normalize_audio(audio)
    audio = pad_or_truncate(audio)

    features = extract_features_from_array(audio, sr)
    features_scaled = scaler.transform(features.reshape(1, -1))
    features_cnn    = features_scaled.reshape(1, features_scaled.shape[1], 1)

    probs = model.predict(features_cnn, verbose=0)[0]
    top_idx = np.argmax(probs)

    return classes[top_idx], float(probs[top_idx]), {classes[i]: float(probs[i]) for i in range(len(classes))}


# ── Visualization helpers ──────────────────────────────────────────────────────

def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches='tight',
                facecolor='none', transparent=True)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def plot_waveform(audio, sr):
    fig, ax = plt.subplots(figsize=(10, 2.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')
    times = np.linspace(0, len(audio)/sr, len(audio))
    ax.plot(times, audio, color='#a78bfa', linewidth=0.8, alpha=0.9)
    ax.fill_between(times, audio, alpha=0.15, color='#a78bfa')
    ax.set_xlabel("Time (s)", color='#d1d5db', fontsize=10)
    ax.set_ylabel("Amplitude", color='#d1d5db', fontsize=10)
    ax.tick_params(colors='#9ca3af', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor((1, 1, 1, 0.1))   # rgba as tuple
    ax.grid(axis='y', color=(1, 1, 1, 0.05), linewidth=0.5)
    plt.tight_layout()
    return fig


def plot_spectrogram(audio, sr):
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')
    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz',
                                   ax=ax, cmap='magma')
    plt.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set_title("Spectrogram", color='#e8e8f0', pad=8, fontsize=11)
    ax.tick_params(colors='#9ca3af')
    ax.xaxis.label.set_color('#d1d5db')
    ax.yaxis.label.set_color('#d1d5db')
    plt.tight_layout()
    return fig


def plot_mfcc(audio, sr, n_mfcc=40):
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    img = librosa.display.specshow(mfcc, x_axis='time', ax=ax, cmap='coolwarm')
    plt.colorbar(img, ax=ax)
    ax.set_title(f"MFCC ({n_mfcc} coefficients)", color='#e8e8f0', pad=8, fontsize=11)
    ax.tick_params(colors='#9ca3af')
    ax.set_ylabel("MFCC #", color='#d1d5db')
    ax.set_xlabel("Time (s)", color='#d1d5db')
    plt.tight_layout()
    return fig


def plotly_confidence_chart(scores: dict):
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    emotions = [e for e, _ in sorted_items]
    values   = [v * 100 for _, v in sorted_items]
    colors   = [EMOTION_META.get(e, {}).get("color", "#a78bfa") for e in emotions]
    emojis   = [EMOTION_META.get(e, {}).get("emoji", "🎭") for e in emotions]

    labels = [f"{em} {emo.capitalize()}" for emo, em in zip(emotions, emojis)]

    fig = go.Figure(go.Bar(
        x=values, y=labels,
        orientation='h',
        marker=dict(color=colors, opacity=0.85,
                    line=dict(color='rgba(255,255,255,0.1)', width=1)),
        text=[f"{v:.1f}%" for v in values],
        textposition='outside',
        textfont=dict(color='#e8e8f0', size=12),
        hovertemplate='<b>%{y}</b>: %{x:.1f}%<extra></extra>',
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 115], showgrid=True,
                   gridcolor='rgba(255,255,255,0.06)',
                   tickfont=dict(color='#9ca3af'),
                   title_font=dict(color='#9ca3af')),
        yaxis=dict(tickfont=dict(color='#e8e8f0', size=13)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=60, t=20, b=20),
        height=320,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 16px'>
      <span style='font-size:2.8rem'>🎙️</span>
      <div style='font-size:1.1rem; font-weight:700; color:#a78bfa; margin-top:6px;'>SER System</div>
      <div style='font-size:0.75rem; color:rgba(232,232,240,0.45); margin-top:2px;'>Speech Emotion Recognition</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📌 Navigation")
    page = st.radio("", ["🏠 Home", "🎯 Predict", "📊 Model Insights", "📚 About"],
                    label_visibility="collapsed")

    st.markdown("---")
    st.markdown("#### 🏷️ Supported Emotions")
    for emo, meta in EMOTION_META.items():
        if emo != "disgust":
            st.markdown(f"{meta['emoji']} **{emo.capitalize()}**")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:rgba(232,232,240,0.35); text-align:center;'>
      Built with TensorFlow · Librosa · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.markdown("""
    <div class='glass-card'>
      <div class='hero-title'>Speech Emotion<br>Recognition</div>
      <div class='hero-sub'>Detect human emotions from voice using Deep Learning & MFCC features</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    stats = [
        ("🧠", "CNN Model", "1-D Convolutional"),
        ("🎛️", "60 Features", "MFCC + Chroma + ZCR"),
        ("🎭", "6 Emotions", "Full emotion spectrum"),
        ("⚡", "Real-time", "< 1s prediction"),
    ]
    for col, (icon, val, lbl) in zip([col1, col2, col3, col4], stats):
        col.markdown(f"""
        <div class='metric-box'>
          <div style='font-size:1.8rem'>{icon}</div>
          <div class='metric-value' style='font-size:1.1rem'>{val}</div>
          <div class='metric-label'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class='glass-card'>
          <h4 style='color:#a78bfa; margin-top:0'>🔬 How It Works</h4>
          <p style='color:rgba(232,232,240,0.75); line-height:1.8; margin:0'>
            <span class='step-badge'>1</span> Upload a <b>.wav</b> audio clip<br>
            <span class='step-badge'>2</span> Audio is <b>preprocessed</b> (trim, normalize)<br>
            <span class='step-badge'>3</span> <b>MFCC features</b> are extracted<br>
            <span class='step-badge'>4</span> CNN model <b>predicts emotion</b><br>
            <span class='step-badge'>5</span> Results shown with <b>confidence scores</b>
          </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class='glass-card'>
          <h4 style='color:#60a5fa; margin-top:0'>🎛️ Tech Stack</h4>
          <div style='display:flex; flex-wrap:wrap; gap:8px; margin-top:4px'>
            <span style='background:rgba(124,58,237,0.25);border:1px solid rgba(124,58,237,0.5);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#c4b5fd'>TensorFlow/Keras</span>
            <span style='background:rgba(59,130,246,0.2);border:1px solid rgba(59,130,246,0.4);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#93c5fd'>Librosa</span>
            <span style='background:rgba(52,211,153,0.2);border:1px solid rgba(52,211,153,0.4);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#6ee7b7'>Streamlit</span>
            <span style='background:rgba(251,191,36,0.18);border:1px solid rgba(251,191,36,0.35);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#fcd34d'>NumPy/Pandas</span>
            <span style='background:rgba(248,113,113,0.18);border:1px solid rgba(248,113,113,0.35);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#fca5a5'>Scikit-learn</span>
            <span style='background:rgba(167,139,250,0.18);border:1px solid rgba(167,139,250,0.35);border-radius:20px;padding:4px 14px;font-size:0.82rem;color:#c4b5fd'>Plotly</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Emotion cards row
    st.markdown("#### 🎭 Detectable Emotions")
    cols = st.columns(6)
    for i, (emo, meta) in enumerate(list(EMOTION_META.items())[:6]):
        cols[i].markdown(f"""
        <div style='background:{meta["gradient"]};border-radius:14px;padding:16px 8px;text-align:center;'>
          <div style='font-size:2rem'>{meta["emoji"]}</div>
          <div style='font-size:0.85rem;font-weight:600;color:white;margin-top:6px;text-transform:capitalize'>{emo}</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🎯 Predict":
    st.markdown("## 🎯 Emotion Prediction")
    st.markdown("""
    <div class='glass-card' style='padding:16px 20px;'>
      Upload a <b>.wav</b> audio file to instantly detect the emotion.
      For best results use clear speech recordings of 2–4 seconds.
    </div>
    """, unsafe_allow_html=True)

    # ── Load model ──
    model, scaler, classes = load_model_artifacts()
    model_ready = model is not None

    if not model_ready:
        st.warning("""
        ⚠️ **Model not found.**
        Please train the model first:
        ```
        python train_model.py
        ```
        After training completes the model will be saved to `models/` and loaded here automatically.
        """)

    # ── File upload ──
    uploaded_file = st.file_uploader(
        "Drop your .wav file here",
        type=["wav"],
        help="Supported format: WAV (16-bit PCM recommended)"
    )

    if uploaded_file:
        # Write to temp file so librosa can read it
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # Load audio
        import soundfile as sf
        try:
            audio_data, file_sr = librosa.load(tmp_path, sr=22050, mono=True)
        except Exception as e:
            st.error(f"Could not load audio: {e}")
            st.stop()

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Audio player ──
        col_play, col_info = st.columns([2, 1])
        with col_play:
            st.markdown("""<div class='glass-card' style='padding:14px 20px'>
            <b style='color:#a78bfa'>🔊 Audio Preview</b></div>""",
            unsafe_allow_html=True)
            st.audio(tmp_path, format="audio/wav")

        with col_info:
            duration = len(audio_data) / file_sr
            st.markdown(f"""
            <div class='glass-card' style='padding:14px 20px'>
              <b style='color:#60a5fa'>📋 File Info</b><br><br>
              <span style='color:rgba(232,232,240,0.7)'>
              🎵 {uploaded_file.name}<br>
              ⏱️ {duration:.2f} seconds<br>
              📡 {file_sr} Hz sample rate<br>
              📦 {len(audio_data):,} samples
              </span>
            </div>
            """, unsafe_allow_html=True)

        # ── Visualizations ──
        st.markdown("### 📈 Audio Visualizations")
        viz_tab1, viz_tab2, viz_tab3 = st.tabs(["🌊 Waveform", "🌈 Spectrogram", "🎛️ MFCC"])

        with viz_tab1:
            fig = plot_waveform(audio_data, file_sr)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with viz_tab2:
            fig = plot_spectrogram(audio_data, file_sr)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with viz_tab3:
            fig = plot_mfcc(audio_data, file_sr)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── Predict ──
        if model_ready:
            st.markdown("---")
            if st.button("🔮  Analyse Emotion", use_container_width=True):
                with st.spinner("Analysing audio…"):
                    from preprocess_audio import trim_silence, normalize_audio, pad_or_truncate
                    from feature_extraction import extract_features_from_array

                    audio_proc = trim_silence(audio_data)
                    audio_proc = normalize_audio(audio_proc)
                    audio_proc = pad_or_truncate(audio_proc)

                    try:
                        features = extract_features_from_array(audio_proc, file_sr)
                        features_scaled = scaler.transform(features.reshape(1, -1))
                        features_cnn    = features_scaled.reshape(1, features_scaled.shape[1], 1)
                        probs = model.predict(features_cnn, verbose=0)[0]
                        top_idx = int(np.argmax(probs))
                        emotion = classes[top_idx]
                        confidence = float(probs[top_idx])
                        all_scores = {classes[i]: float(probs[i]) for i in range(len(probs))}

                        meta = EMOTION_META.get(emotion, {"emoji": "🎭", "color": "#a78bfa",
                                                           "gradient": "linear-gradient(135deg,#7c3aed,#a78bfa)"})

                        # Result hero card
                        st.markdown(f"""
                        <div style='{meta["gradient"].replace("linear-gradient","background:linear-gradient")};
                             border-radius:20px;padding:30px;text-align:center;margin:16px 0;'>
                          <div style='font-size:4rem'>{meta["emoji"]}</div>
                          <div style='font-size:2.2rem;font-weight:700;color:white;
                               text-transform:uppercase;letter-spacing:4px;margin-top:8px'>
                            {emotion}
                          </div>
                          <div style='font-size:1.1rem;color:rgba(255,255,255,0.8);margin-top:6px'>
                            Confidence: <b>{confidence*100:.1f}%</b>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Confidence bar chart
                        st.markdown("#### 📊 Confidence Scores")
                        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                        fig_conf = plotly_confidence_chart(all_scores)
                        st.plotly_chart(fig_conf, use_container_width=True)
                        st.markdown("</div>", unsafe_allow_html=True)

                        # Score table
                        df = pd.DataFrame([
                            {"Emotion": f"{EMOTION_META.get(e,{}).get('emoji','🎭')} {e.capitalize()}",
                             "Confidence": f"{v*100:.2f}%",
                             "Score": round(v, 4)}
                            for e, v in sorted(all_scores.items(), key=lambda x: -x[1])
                        ])
                        st.dataframe(df, use_container_width=True, hide_index=True)

                    except Exception as e:
                        st.error(f"Prediction error: {e}")
        else:
            st.info("Train the model first to enable predictions.")

        # Cleanup temp file
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Model Insights":
    st.markdown("## 📊 Model Insights")

    model, scaler, classes = load_model_artifacts()

    if model is None:
        st.warning("No trained model found. Run `python train_model.py` first.")
        st.stop()

    # Model summary
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""<div class='glass-card'>
        <h4 style='color:#a78bfa;margin-top:0'>🏗️ Model Architecture</h4>""",
        unsafe_allow_html=True)

        layers_info = []
        for layer in model.layers:
            layers_info.append({
                "Layer": layer.name,
                "Type": type(layer).__name__,
                "Output Shape": str(layer.output_shape),
                "Params": f"{layer.count_params():,}",
            })
        df_arch = pd.DataFrame(layers_info)
        st.dataframe(df_arch, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        total_params = model.count_params()
        st.markdown(f"""
        <div class='glass-card'>
          <h4 style='color:#60a5fa;margin-top:0'>📐 Model Stats</h4>
          <div class='metric-box' style='margin:8px 0'>
            <div class='metric-value'>{total_params:,}</div>
            <div class='metric-label'>Total Parameters</div>
          </div>
          <div class='metric-box' style='margin:8px 0'>
            <div class='metric-value'>{len(classes)}</div>
            <div class='metric-label'>Emotion Classes</div>
          </div>
          <div class='metric-box' style='margin:8px 0'>
            <div class='metric-value'>60</div>
            <div class='metric-label'>Input Features</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Saved plots
    st.markdown("### 📈 Training Results")
    plot_files = {
        "Training History": os.path.join(MODEL_DIR, "training_history.png"),
        "Confusion Matrix": os.path.join(MODEL_DIR, "confusion_matrix.png"),
        "Emotion Distribution": os.path.join(MODEL_DIR, "emotion_distribution.png"),
    }

    found_any = False
    for title, path in plot_files.items():
        if os.path.exists(path):
            found_any = True
            st.markdown(f"<div class='glass-card'><b style='color:#a78bfa'>{title}</b></div>",
                        unsafe_allow_html=True)
            st.image(path, use_column_width=True)

    if not found_any:
        st.info("Training plots will appear here after running `python train_model.py`.")

    # Classification report
    report_path = os.path.join(MODEL_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        with open(report_path) as f:
            report_txt = f.read()
        st.markdown("### 📋 Classification Report")
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.code(report_txt, language="text")
        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: ABOUT
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📚 About":
    st.markdown("## 📚 About This Project")

    st.markdown("""
    <div class='glass-card'>
      <h4 style='color:#a78bfa;margin-top:0'>🎯 Project Overview</h4>
      <p style='color:rgba(232,232,240,0.8);line-height:1.9'>
        This <b>Speech Emotion Recognition (SER)</b> system uses deep learning to
        classify human emotions directly from raw audio signals.
        It is designed to be simple, understandable, and internship-ready.
      </p>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class='glass-card'>
          <h4 style='color:#60a5fa;margin-top:0'>🎛️ MFCC Explained</h4>
          <p style='color:rgba(232,232,240,0.75);line-height:1.8'>
            <b>Mel-Frequency Cepstral Coefficients</b> mimic how the human ear
            perceives sound. They convert raw audio into a compact numerical
            representation that captures the vocal tract's shape and phonetic content.
            <br><br>
            <b>Why they work:</b> Emotions change how we speak — pitch, speed, energy.
            MFCCs capture all of this in just 40 numbers per audio frame.
          </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class='glass-card'>
          <h4 style='color:#34d399;margin-top:0'>🧠 CNN Architecture</h4>
          <p style='color:rgba(232,232,240,0.75);line-height:1.8'>
            A <b>1-D Convolutional Neural Network</b> treats the feature vector
            as a time-series sequence. Local filters detect patterns at different
            positions (e.g., formants, energy peaks).
            <br><br>
            Three Conv1D blocks progressively extract higher-level patterns,
            followed by a Dense classifier head.
          </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class='glass-card'>
      <h4 style='color:#fbbf24;margin-top:0'>📂 Dataset Setup (RAVDESS)</h4>
      <p style='color:rgba(232,232,240,0.75)'>
        Download from <a href='https://zenodo.org/record/1188976' target='_blank'
        style='color:#a78bfa'>zenodo.org/record/1188976</a> and place as:
      </p>
      <pre style='background:rgba(0,0,0,0.3);border-radius:8px;padding:14px;color:#c4b5fd;font-size:0.85rem'>
dataset/
  happy/    → copy .wav files with emotion 03
  sad/      → emotion 04
  angry/    → emotion 05
  neutral/  → emotion 01, 02
  fearful/  → emotion 06
  surprise/ → emotion 08</pre>
      <p style='color:rgba(232,232,240,0.55);font-size:0.85rem'>
        The train_model.py script also auto-detects RAVDESS filenames directly.
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='glass-card'>
      <h4 style='color:#f87171;margin-top:0'>🚀 Quick Start</h4>
      <pre style='background:rgba(0,0,0,0.3);border-radius:8px;padding:14px;color:#c4b5fd;font-size:0.85rem'>
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add dataset (see above)

# 3. Train the model
python train_model.py

# 4. Run the app
streamlit run app.py</pre>
    </div>
    """, unsafe_allow_html=True)
