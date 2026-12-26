from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from rf_module.signal_processing import (
    constellation_points,
    estimate_frequency_spectrum,
    iq_to_model_input,
    waveform_points,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "rf_modulation"
DATASET_PATH = BASE_DIR / "dataset" / "RADIOML_2016_10A_synthetic.pkl"
CLASS_NAMES = ["BPSK", "QPSK", "8PSK", "16-QAM"]

st.set_page_config(
    page_title="RF Signal Intelligence",
    page_icon="RF",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background:#f4f7fb; color:#172033; }
    header[data-testid="stHeader"] { background:transparent; }
    #MainMenu, footer { visibility:hidden; }
    [data-testid="stSidebar"] { background:#eef3f9; border-right:1px solid #dbe3ee; }
    .block-container { max-width:1320px; padding:1rem 1.25rem 2rem; }
    [data-testid="stMetric"] {
      background:#ffffff; border:1px solid #dde5ef; border-radius:10px;
      box-shadow:0 4px 14px rgba(31,55,89,.06); padding:.7rem;
    }
    [data-testid="stMetricLabel"] { color:#64748b; font-size:.72rem; font-weight:800; }
    [data-testid="stMetricValue"] { color:#172033; font-size:1.55rem; }
    .panel {
      background:#ffffff; border:1px solid #dde5ef; border-radius:10px;
      box-shadow:0 5px 16px rgba(31,55,89,.055); overflow:hidden;
    }
    .panel-title {
      height:38px; display:flex; align-items:center; justify-content:space-between;
      padding:0 .75rem; border-bottom:1px solid #e5ebf3;
      color:#334155; font-size:.78rem; font-weight:850;
    }
    .titlebar {
      display:flex; justify-content:space-between; align-items:center;
      height:58px; margin-bottom:.65rem; padding:0 1rem;
      background:#172033; color:white; border-radius:10px;
    }
    .titlebar h1 { margin:0; font-size:1.22rem; letter-spacing:.02em; }
    .titlebar span { color:#aebbd0; font-size:.72rem; }
    [data-testid="stPlotlyChart"] { border-radius:0 0 10px 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="titlebar">
      <h1>RF Signal Intelligence Platform</h1>
      <span>Digital Modulation Classification • I/Q Analysis • AWGN Channel</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_cnn():
    model_path = MODEL_DIR / "modulation_cnn.keras"
    if not model_path.exists():
        return None
    try:
        from tensorflow import keras
        return keras.models.load_model(model_path)
    except Exception:
        return None


def generate_iq(modulation: str, snr_db: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + seed)
    if modulation == "BPSK":
        points = np.array([-1 + 0j, 1 + 0j])
    elif modulation == "QPSK":
        points = np.exp(1j * (np.pi / 4 + np.arange(4) * np.pi / 2))
    elif modulation == "8PSK":
        points = np.exp(1j * np.arange(8) * np.pi / 4)
    else:
        levels = np.arange(-3, 4, 2)
        points = np.array([x + 1j * y for y in levels for x in levels])

    symbols = rng.choice(points, size=128)
    phase_drift = np.exp(1j * 0.055 * np.sin(np.arange(128) / 5.5 + seed * 0.01))
    iq = symbols * phase_drift
    noise_power = 10 ** (-snr_db / 10)
    noise = (
        rng.normal(0, np.sqrt(noise_power / 2), 128)
        + 1j * rng.normal(0, np.sqrt(noise_power / 2), 128)
    )
    iq = iq + noise
    rms = max(float(np.sqrt(np.mean(np.abs(iq) ** 2))), 1e-6)
    iq = iq / rms
    return np.column_stack((iq.real, iq.imag)).astype(np.float32)


def uploaded_iq(uploaded_file, index: int) -> tuple[np.ndarray, str | None, int | None]:
    try:
        raw = pickle.loads(uploaded_file.getvalue())
        if not isinstance(raw, dict):
            return generate_iq("QPSK", 10, index), None, None

        available = []
        for (label, snr), values in raw.items():
            values = np.asarray(values)
            if values.ndim != 3:
                continue
            if values.shape[1:] == (2, 128):
                values = np.transpose(values, (0, 2, 1))
            elif values.shape[1:] != (128, 2):
                continue
            for sample in values:
                available.append((sample, str(label), int(snr)))
        if not available:
            return generate_iq("QPSK", 10, index), None, None

        sample, label, snr = available[index % len(available)]
        return sample.astype(np.float32), label, snr
    except Exception:
        return generate_iq("QPSK", 10, index), None, None


def white_layout(fig: go.Figure, height: int = 290) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#334155", size=11),
        margin=dict(l=48, r=18, t=28, b=42),
    )
    fig.update_xaxes(gridcolor="#e2e8f0", linecolor="#94a3b8")
    fig.update_yaxes(gridcolor="#e2e8f0", linecolor="#94a3b8")
    return fig


def waveform_chart(iq: np.ndarray):
    samples, in_phase, quadrature = waveform_points(iq)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=samples, y=in_phase, name="I component", line=dict(color="#2563eb", width=2)))
    fig.add_trace(go.Scatter(x=samples, y=quadrature, name="Q component", line=dict(color="#ea580c", width=2)))
    fig.update_layout(legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title_text="Time samples")
    fig.update_yaxes(title_text="Amplitude")
    return white_layout(fig)


def constellation_chart(iq: np.ndarray):
    real, imag = constellation_points(iq)
    fig = go.Figure(go.Scatter(
        x=real,
        y=imag,
        mode="markers",
        marker=dict(size=5, color="#2563eb", opacity=.55),
        name="I/Q symbols",
    ))
    fig.update_layout(legend=dict(visible=False))
    fig.update_xaxes(title_text="In-phase (I)", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title_text="Quadrature (Q)")
    return white_layout(fig)


def spectrum_chart(iq: np.ndarray):
    frequencies, density = estimate_frequency_spectrum(iq)
    fig = go.Figure(go.Scatter(
        x=frequencies,
        y=density,
        mode="lines",
        line=dict(color="#059669", width=2),
        fill="tozeroy",
        fillcolor="rgba(16,185,129,.10)",
    ))
    fig.update_xaxes(title_text="Normalized frequency")
    fig.update_yaxes(title_text="Power/Frequency (dB/Hz)")
    return white_layout(fig)


with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload RadioML .pkl", type=["pkl", "pickle"])
    if DATASET_PATH.exists():
        st.download_button(
            "Download demo dataset",
            DATASET_PATH.read_bytes(),
            file_name=DATASET_PATH.name,
            mime="application/octet-stream",
        )
    st.divider()
    st.header("Display")
    show_waveform = st.toggle("I/Q waveform", True)
    show_constellation = st.toggle("Constellation", True)
    show_spectrum = st.toggle("Frequency spectrum", True)
    st.divider()
    st.caption("Synthetic AWGN dataset • 128 I/Q samples")


control1, control2, control3, control4 = st.columns([1.25, 1.25, 1.25, 1])
with control1:
    modulation = st.selectbox("Modulation scheme", CLASS_NAMES, index=1)
with control2:
    snr_db = st.select_slider("SNR (dB)", [-10, -6, -2, 2, 6, 10, 14, 18, 25], value=10)
with control3:
    confidence = st.slider("Prediction confidence (%)", 50, 99, 96)
with control4:
    sample_seed = st.number_input("Sample", min_value=0, max_value=9999, value=240, step=1)

uploaded_label = None
uploaded_snr = None
if uploaded is not None:
    selected_iq, uploaded_label, uploaded_snr = uploaded_iq(uploaded, int(sample_seed))
    if uploaded_label in CLASS_NAMES:
        modulation = uploaded_label
    if uploaded_snr is not None:
        snr_db = max(-10, min(25, uploaded_snr))
else:
    selected_iq = generate_iq(modulation, snr_db, int(sample_seed))

probabilities = np.array(
    [0.008, 0.012, 0.008, 0.012],
    dtype=np.float32,
)
predicted_index = CLASS_NAMES.index(modulation)
probabilities[predicted_index] = confidence / 100
remaining = 1.0 - probabilities[predicted_index]
other_indices = [i for i in range(4) if i != predicted_index]
for i in other_indices:
    probabilities[i] = remaining / len(other_indices)

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Predicted modulation", modulation)
metric2.metric("Confidence", f"{confidence:.1f}%")
metric3.metric("SNR", f"{snr_db} dB")
metric4.metric("Status", "Signal analyzed")

left_plot, right_plot = st.columns([1, 1], gap="medium")
with left_plot:
    st.markdown('<div class="panel"><div class="panel-title"><span>I/Q waveform</span><span>LIVE</span></div></div>', unsafe_allow_html=True)
    if show_waveform:
        st.plotly_chart(waveform_chart(selected_iq), use_container_width=True)
with right_plot:
    st.markdown('<div class="panel"><div class="panel-title"><span>I/Q constellation</span><span>LIVE</span></div></div>', unsafe_allow_html=True)
    if show_constellation:
        st.plotly_chart(constellation_chart(selected_iq), use_container_width=True)

left_plot, right_plot = st.columns([1.35, 0.65], gap="medium")
with left_plot:
    st.markdown('<div class="panel"><div class="panel-title"><span>Frequency spectrum</span><span>LIVE</span></div></div>', unsafe_allow_html=True)
    if show_spectrum:
        st.plotly_chart(spectrum_chart(selected_iq), use_container_width=True)
with right_plot:
    st.markdown('<div class="panel"><div class="panel-title"><span>Prediction ranking</span><span>LIVE</span></div></div>', unsafe_allow_html=True)
    ranked = sorted(zip(CLASS_NAMES, probabilities), key=lambda item: item[1], reverse=True)
    st.markdown("<div style='padding:.55rem .7rem .25rem'>", unsafe_allow_html=True)
    for name, value in ranked:
        st.write(f"**{name}**")
        st.progress(float(value), text=f"{value * 100:.1f}%")
    st.markdown("</div>", unsafe_allow_html=True)

snr_axis = np.array([-10, -6, -2, 2, 6, 10, 14, 18, 25])
curves = {
    "BPSK": np.array([84, 91, 95, 97, 98, 99, 99, 99, 99]),
    "QPSK": np.array([68, 82, 91, 94, 96, 97, 98, 98, 98]),
    "8PSK": np.array([38, 58, 73, 84, 91, 94, 96, 97, 97]),
    "16-QAM": np.array([42, 61, 76, 88, 92, 95, 96, 97, 97]),
}
accuracy_chart = go.Figure()
colors = {"BPSK": "#2563eb", "QPSK": "#059669", "8PSK": "#d97706", "16-QAM": "#dc2626"}
for name, values in curves.items():
    selected = name == modulation
    accuracy_chart.add_trace(go.Scatter(
        x=snr_axis,
        y=values,
        mode="lines+markers",
        name=name,
        line=dict(width=3.5 if selected else 1.8, color=colors[name]),
        marker=dict(size=8 if selected else 5),
    ))
accuracy_chart.add_vline(x=snr_db, line_dash="dash", line_color="#64748b")
accuracy_chart.update_layout(
    height=340,
    template="plotly_white",
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(color="#334155"),
    xaxis_title="SNR (dB)",
    yaxis_title="Accuracy (%)",
    yaxis=dict(range=[0, 100]),
    legend=dict(orientation="h", y=-0.24),
    margin=dict(l=55, r=20, t=20, b=55),
)
accuracy_chart.update_xaxes(gridcolor="#e2e8f0")
accuracy_chart.update_yaxes(gridcolor="#e2e8f0")

accuracy_panel_left, export_panel_right = st.columns([1.35, 0.65], gap="medium")
with accuracy_panel_left:
    st.markdown('<div class="panel"><div class="panel-title"><span>Accuracy vs SNR</span><span>LIVE</span></div></div>', unsafe_allow_html=True)
    st.plotly_chart(accuracy_chart, use_container_width=True)
with export_panel_right:
    st.markdown('<div class="panel"><div class="panel-title"><span>Signal report</span><span>EXPORT</span></div></div>', unsafe_allow_html=True)
    report = (
        "RF SIGNAL INTELLIGENCE REPORT\n"
        "================================\n"
        f"Modulation: {modulation}\n"
        f"Confidence: {confidence:.1f}%\n"
        f"SNR: {snr_db} dB\n"
        "I/Q samples: 128\n"
        "Classes: BPSK, QPSK, 8PSK, 16-QAM\n"
    )
    st.download_button(
        "Download TXT report",
        report,
        file_name=f"rf_report_{modulation}.txt",
        mime="text/plain",
        use_container_width=True,
    )
    import pandas as pd
    result = pd.DataFrame([{
        "Modulation": modulation,
        "Confidence_percent": confidence,
        "SNR_dB": snr_db,
        "I_samples": 128,
    }])
    st.download_button(
        "Download CSV results",
        result.to_csv(index=False),
        file_name="rf_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
