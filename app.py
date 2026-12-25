import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predict_anomaly import predict_reading


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "anomaly_results.csv"
SOURCE_DATASET_PATH = BASE_DIR / "dataset" / "sensor_data.csv"
METRICS_PATH = BASE_DIR / "outputs" / "performance_metrics.txt"
MODEL_PATH = BASE_DIR / "models" / "anomaly_model.pkl"


@st.cache_resource(show_spinner=False)
def ensure_project_artifacts() -> None:
    """Create training artifacts automatically when deploying a clean repository."""
    if not SOURCE_DATASET_PATH.exists():
        from generate_data import generate_sensor_data

        SOURCE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_sensor_data().to_csv(SOURCE_DATASET_PATH, index=False)

    if not DATASET_PATH.exists() or not MODEL_PATH.exists() or not METRICS_PATH.exists():
        from train_model import train_and_evaluate

        source_data = pd.read_csv(SOURCE_DATASET_PATH)
        train_and_evaluate(source_data)


def load_results() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        return pd.DataFrame()
    data = pd.read_csv(DATASET_PATH)
    if "Timestamp" in data.columns:
        data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
    return data


def parse_metrics() -> dict:
    defaults = {
        "Accuracy": None,
        "Precision": None,
        "Recall": None,
        "F1-score": None,
        "Confusion Matrix": None,
    }
    if not METRICS_PATH.exists():
        return defaults

    text = METRICS_PATH.read_text(encoding="utf-8")
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key in ["Accuracy", "Precision", "Recall", "F1-score"]:
                try:
                    defaults[key] = float(value)
                except ValueError:
                    pass
    matrix_marker = "Matrix (rows=True 0/1, columns=Predicted 0/1):"
    if "Confusion" in text and matrix_marker in text:
        line = next(
            (item.strip() for item in text.splitlines()
             if item.strip().startswith("[[") and item.strip().endswith("]]")),
            None,
        )
        if line:
            try:
                defaults["Confusion Matrix"] = ast.literal_eval(line)
            except (SyntaxError, ValueError):
                pass
    return defaults


def status_badge(status: str) -> str:
    if status == "Anomaly":
        return "red"
    return "green"


SIMULATED_LOCATIONS = [
    {"City": "New Delhi", "Device": "IoT-DEL-01", "lat": 28.6139, "lon": 77.2090},
    {"City": "Mumbai", "Device": "IoT-BOM-02", "lat": 19.0760, "lon": 72.8777},
    {"City": "Bengaluru", "Device": "IoT-BLR-03", "lat": 12.9716, "lon": 77.5946},
    {"City": "Chennai", "Device": "IoT-MAA-04", "lat": 13.0827, "lon": 80.2707},
    {"City": "Kolkata", "Device": "IoT-CCU-05", "lat": 22.5726, "lon": 88.3639},
]


st.set_page_config(
    page_title="Smart IoT Anomaly Detection",
    page_icon="I",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #080d18;
        --panel: #111827;
        --panel-2: #172033;
        --border: #263248;
        --text: #f8fafc;
        --muted: #98a2b3;
        --green: #2dd4bf;
        --red: #fb7185;
        --blue: #60a5fa;
    }
    .stApp {
        background:
            radial-gradient(circle at top right, rgba(37, 99, 235, 0.12), transparent 28rem),
            var(--bg);
        color: var(--text);
    }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stSidebar"] {
        background: #0d1422;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }
    [data-testid="stSidebarNav"] { display: none; }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.25rem;
    }
    .block-container {
        max-width: 1180px;
        padding: 2rem 2.5rem 3rem;
    }
    .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        margin: 0 0 1.5rem;
        padding: 1.35rem 1.5rem;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.98), rgba(23, 32, 51, 0.88));
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
    }
    .hero h1 {
        margin: 0;
        font-size: clamp(1.5rem, 3vw, 2.25rem);
        line-height: 1.08;
        letter-spacing: -0.035em;
        color: var(--text);
    }
    .hero p {
        margin: 0.55rem 0 0;
        color: var(--muted);
        font-size: 0.92rem;
    }
    .live-pill {
        flex: 0 0 auto;
        padding: 0.55rem 0.75rem;
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 999px;
        background: rgba(45, 212, 191, 0.08);
        color: #99f6e4;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin: 0 0 1.25rem;
    }
    .metric-card {
        min-height: 118px;
        padding: 1.05rem 1.15rem;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: linear-gradient(145deg, var(--panel), var(--panel-2));
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.16);
    }
    .metric-card.normal { border-top: 3px solid var(--green); }
    .metric-card.anomaly { border-top: 3px solid var(--red); }
    .metric-card.info { border-top: 3px solid var(--blue); }
    .metric-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    .metric-value {
        margin-top: 0.55rem;
        color: var(--text);
        font-size: clamp(1.55rem, 3vw, 2.15rem);
        font-weight: 800;
        line-height: 1;
    }
    .section-panel {
        margin-top: 0.25rem;
        padding: 1.1rem;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: rgba(17, 24, 39, 0.78);
    }
    .section-heading {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        margin: 1.15rem 0 0.55rem;
        padding: 0 0.15rem;
    }
    .section-heading span {
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.12em;
    }
    .section-heading strong {
        color: var(--text);
        font-size: 1.2rem;
    }
    [data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: var(--panel);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--text); }
    [data-testid="stDataFrame"], [data-testid="stDataFrameResizable"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stPlotlyChart"] {
        padding: 0.35rem 0.45rem 0;
        border: 1px solid var(--border);
        border-radius: 16px;
        background:
            radial-gradient(circle at 50% 55%, rgba(59, 130, 246, 0.09), transparent 48%),
            linear-gradient(145deg, rgba(17, 24, 39, 0.92), rgba(23, 32, 51, 0.82));
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.025),
            0 18px 45px rgba(0, 0, 0, 0.20);
    }
    .stButton > button {
        border: 1px solid var(--border);
        border-radius: 10px;
        background: var(--panel-2);
        color: var(--text);
        font-weight: 700;
        transition: 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #3b82f6;
        background: #1d4ed8;
        color: white;
    }
    .stSelectbox > div > div, .stNumberInput > div > div {
        background: var(--panel);
        border-color: var(--border);
    }
    @media (max-width: 900px) {
        .block-container { padding: 1.25rem 1rem 2rem; }
        .metrics-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
        .hero { align-items: flex-start; }
    }
    @media (max-width: 640px) {
        .metrics-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
        .metric-card { padding: 0.8rem; }
        .metric-label { font-size: 0.64rem; }
        .metric-value { font-size: 1.25rem; }
        .live-pill { display: none; }
        .hero { padding: 1.1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div>
        <h1>SMART IoT SENSOR<br>ANOMALY DETECTION SYSTEM</h1>
        <p>ECE + AI/ML project dashboard · Simulated sensor data</p>
      </div>
      <div class="live-pill">● SYSTEM ONLINE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

ensure_project_artifacts()

if "live_history" not in st.session_state:
    st.session_state.live_history = pd.DataFrame(
        columns=["Timestamp", "Temperature", "Humidity", "Vibration",
                 "Predicted_Status", "Anomaly_Score", "Device", "City",
                 "Latitude", "Longitude"]
    )
if "live_running" not in st.session_state:
    st.session_state.live_running = False

results = load_results()
if results.empty:
    st.error(
        "Processed dataset is missing. Run "
        "`python generate_data.py` and `python train_model.py`."
    )
    st.stop()

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Live Monitoring", "Sensor Visualization",
     "Anomaly Results", "Manual Prediction", "Dataset Explorer",
     "Model Performance"],
)

if page == "Dashboard Overview":
    total = len(results)
    anomalies = int((results["Predicted_Status"] == "Anomaly").sum())
    normal = total - anomalies
    anomaly_percentage = (anomalies / total * 100) if total else 0.0

    st.markdown(
        f"""
        <div class="metrics-grid">
          <div class="metric-card info">
            <div class="metric-label">Total readings</div>
            <div class="metric-value">{total:,}</div>
          </div>
          <div class="metric-card normal">
            <div class="metric-label">Normal readings</div>
            <div class="metric-value">{normal:,}</div>
          </div>
          <div class="metric-card anomaly">
            <div class="metric-label">Detected anomalies</div>
            <div class="metric-value">{anomalies:,}</div>
          </div>
          <div class="metric-card info">
            <div class="metric-label">Anomaly percentage</div>
            <div class="metric-value">{anomaly_percentage:.2f}%</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-heading">
          <span>REAL-TIME SENSOR SPACE</span>
          <strong>3D anomaly visualization</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    normal_rows = results[results["Predicted_Status"] == "Normal"]
    anomaly_rows = results[results["Predicted_Status"] == "Anomaly"]
    chart = go.Figure()
    chart.add_trace(go.Scatter3d(
        x=normal_rows["Temperature"],
        y=normal_rows["Humidity"],
        z=normal_rows["Vibration"],
        mode="markers",
        name="Normal",
        marker={
            "size": 2.5,
            "color": normal_rows["Vibration"],
            "colorscale": [[0, "#27d3c2"], [1, "#60a5fa"]],
            "opacity": 0.48,
        },
        hovertemplate="Temperature %{x:.1f}<br>Humidity %{y:.1f}%<br>Vibration %{z:.1f}<extra>Normal</extra>",
    ))
    chart.add_trace(go.Scatter3d(
        x=anomaly_rows["Temperature"],
        y=anomaly_rows["Humidity"],
        z=anomaly_rows["Vibration"],
        mode="markers",
        name="Anomaly",
        marker={
            "size": 4.8,
            "color": "#fb7185",
            "opacity": 0.95,
            "symbol": "diamond",
        },
        hovertemplate="Temperature %{x:.1f}<br>Humidity %{y:.1f}%<br>Vibration %{z:.1f}<extra>Anomaly</extra>",
    ))
    chart.update_layout(
        height=430,
        paper_bgcolor="rgba(8,13,24,0)",
        plot_bgcolor="rgba(17,24,39,0.25)",
        font={"color": "#a9b4c7", "family": "Inter, Segoe UI"},
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        scene={
            "bgcolor": "rgba(17,24,39,0.24)",
            "xaxis": {
                "title": "Temperature",
                "color": "#98a2b3",
                "gridcolor": "#263248",
                "backgroundcolor": "rgba(17,24,39,0.55)",
                "showbackground": True,
            },
            "yaxis": {
                "title": "Humidity",
                "color": "#98a2b3",
                "gridcolor": "#263248",
                "backgroundcolor": "rgba(17,24,39,0.55)",
                "showbackground": True,
            },
            "zaxis": {
                "title": "Vibration",
                "color": "#98a2b3",
                "gridcolor": "#263248",
                "backgroundcolor": "rgba(17,24,39,0.55)",
                "showbackground": True,
            },
            "camera": {
                "eye": {"x": 1.55, "y": 1.25, "z": 0.85},
            },
        },
        legend={
            "orientation": "h",
            "x": 0.02,
            "y": 0.98,
            "bgcolor": "rgba(17,24,39,0.75)",
            "bordercolor": "#263248",
            "borderwidth": 1,
        },
    )
    sensor_view, map_view = st.columns([1.45, 0.85], gap="medium")
    with sensor_view:
        st.plotly_chart(chart, use_container_width=True)

    with map_view:
        location_index = np.arange(len(results)) % len(SIMULATED_LOCATIONS)
        map_data = pd.DataFrame([
            SIMULATED_LOCATIONS[int(index)] for index in location_index
        ])
        map_data["Status"] = results["Predicted_Status"].values

        st.markdown(
            """
            <div class="section-heading">
              <span>DEVICE NETWORK</span>
              <strong>Simulated locations</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        normal_map = map_data[map_data["Status"] == "Normal"]
        anomaly_map = map_data[map_data["Status"] == "Anomaly"]
        device_map = go.Figure()
        device_map.add_trace(go.Scattermapbox(
            lat=normal_map["lat"],
            lon=normal_map["lon"],
            mode="markers",
            name="Normal",
            marker={"size": 8, "color": "#2dd4bf", "opacity": 0.75},
            customdata=normal_map[["Device", "City"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Status: Normal<extra></extra>",
        ))
        device_map.add_trace(go.Scattermapbox(
            lat=anomaly_map["lat"],
            lon=anomaly_map["lon"],
            mode="markers",
            name="Anomaly",
            marker={"size": 11, "color": "#fb7185", "symbol": "circle"},
            customdata=anomaly_map[["Device", "City"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Status: Anomaly<extra></extra>",
        ))
        device_map.update_layout(
            height=430,
            margin={"l": 0, "r": 0, "t": 8, "b": 0},
            paper_bgcolor="rgba(8,13,24,0)",
            mapbox={
                "style": "open-street-map",
                "center": {"lat": 20.5937, "lon": 78.9629},
                "zoom": 3.25,
            },
            legend={
                "orientation": "h",
                "x": 0.02,
                "y": 0.98,
                "bgcolor": "rgba(17,24,39,0.78)",
                "bordercolor": "#263248",
                "borderwidth": 1,
            },
        )
        st.plotly_chart(device_map, use_container_width=True)

elif page == "Live Monitoring":
    st.subheader("Live-style simulated sensor monitoring")
    c1, c2, c3 = st.columns(3)

    with c1:
        start = st.button("Start")
    with c2:
        pause = st.button("Pause")
    with c3:
        generate = st.button("Generate reading")

    if start:
        st.session_state.live_running = True
    if pause:
        st.session_state.live_running = False

    def generate_reading() -> pd.DataFrame:
        recent = results.tail(1).iloc[0] if len(results) else None
        temperature = np.random.normal(30.0, 2.5)
        humidity = np.random.normal(55.0, 7.0)
        vibration = np.random.normal(20.0, 4.0)
        location = SIMULATED_LOCATIONS[
            int(np.random.choice(len(SIMULATED_LOCATIONS)))
        ]

        if np.random.random() < 0.08:
            sensor_type = np.random.choice(["temperature", "humidity", "vibration", "combined"])
            if sensor_type in ("temperature", "combined"):
                temperature = np.random.choice([np.random.uniform(48, 55), np.random.uniform(10, 15)])
            if sensor_type in ("humidity", "combined"):
                humidity = np.random.choice([np.random.uniform(92, 100), np.random.uniform(5, 20)])
            if sensor_type in ("vibration", "combined"):
                vibration = np.random.uniform(55, 70)

        temperature = float(np.clip(temperature, 0, 80))
        humidity = float(np.clip(humidity, 0, 100))
        vibration = float(np.clip(vibration, 0, 100))
        prediction = predict_reading(
            temperature, humidity, vibration, MODEL_PATH
        )
        row = pd.DataFrame([{
            "Timestamp": pd.Timestamp.now(),
            "Temperature": temperature,
            "Humidity": humidity,
            "Vibration": vibration,
            "Predicted_Status": prediction["status"],
            "Anomaly_Score": prediction["anomaly_score"],
            "Device": location["Device"],
            "City": location["City"],
            "Latitude": location["lat"],
            "Longitude": location["lon"],
        }])
        st.session_state.live_history = pd.concat(
            [st.session_state.live_history, row], ignore_index=True
        ).tail(100)
        return row

    if generate or st.session_state.live_running:
        if not st.session_state.live_running or generate:
            latest = generate_reading()
        else:
            latest = generate_reading()
            time.sleep(0.5)
            st.rerun()
    elif not st.session_state.live_history.empty:
        latest = st.session_state.live_history.tail(1)
    else:
        latest = pd.DataFrame([{
            "Timestamp": pd.Timestamp.now(),
            "Temperature": np.nan,
            "Humidity": np.nan,
            "Vibration": np.nan,
            "Predicted_Status": "Waiting",
            "Anomaly_Score": np.nan,
        }])

    m1, m2, m3 = st.columns(3)
    m1.metric("Temperature", f"{latest.iloc[0]['Temperature']:.2f}" if pd.notna(latest.iloc[0]['Temperature']) else "--")
    m2.metric("Humidity", f"{latest.iloc[0]['Humidity']:.2f}%" if pd.notna(latest.iloc[0]['Humidity']) else "--")
    m3.metric("Vibration", f"{latest.iloc[0]['Vibration']:.2f}" if pd.notna(latest.iloc[0]['Vibration']) else "--")

    if not st.session_state.live_history.empty:
        current_status = st.session_state.live_history.tail(1).iloc[0]["Predicted_Status"]
        if current_status == "Anomaly":
            st.error("Anomaly alert: one or more simulated sensor readings are abnormal.")
        else:
            st.success("Status: Normal")

        live_map = go.Figure()
        live_normal = st.session_state.live_history[
            st.session_state.live_history["Predicted_Status"] == "Normal"
        ].tail(100)
        live_anomaly = st.session_state.live_history[
            st.session_state.live_history["Predicted_Status"] == "Anomaly"
        ].tail(100)

        live_map.add_trace(go.Scattermapbox(
            lat=live_normal["Latitude"],
            lon=live_normal["Longitude"],
            mode="markers",
            name="Normal",
            marker={"size": 9, "color": "#2dd4bf", "opacity": 0.85},
            customdata=live_normal[["Device", "City", "Timestamp"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<br>Normal<extra></extra>",
        ))
        live_map.add_trace(go.Scattermapbox(
            lat=live_anomaly["Latitude"],
            lon=live_anomaly["Longitude"],
            mode="markers",
            name="Anomaly",
            marker={"size": 13, "color": "#fb7185", "symbol": "circle"},
            customdata=live_anomaly[["Device", "City", "Timestamp"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<br>Anomaly<extra></extra>",
        ))
        live_map.update_layout(
            height=360,
            margin={"l": 0, "r": 0, "t": 8, "b": 0},
            paper_bgcolor="rgba(8,13,24,0)",
            mapbox={
                "style": "open-street-map",
                "center": {"lat": 20.5937, "lon": 78.9629},
                "zoom": 3.25,
            },
            legend={
                "orientation": "h",
                "x": 0.02,
                "y": 0.98,
                "bgcolor": "rgba(17,24,39,0.78)",
                "bordercolor": "#263248",
                "borderwidth": 1,
            },
        )
        st.plotly_chart(live_map, use_container_width=True)

        st.caption(
            "Simulated GPS locations are used for dashboard demonstration. "
            "No real devices or live vehicle tracking are connected."
        )
        st.dataframe(
            st.session_state.live_history.sort_values("Timestamp", ascending=False),
            use_container_width=True,
        )

elif page == "Sensor Visualization":
    st.subheader("Interactive sensor history")
    for sensor in ["Temperature", "Humidity", "Vibration"]:
        normal = results[results["Predicted_Status"] == "Normal"]
        anomalies = results[results["Predicted_Status"] == "Anomaly"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=normal["Timestamp"] if "Timestamp" in normal else normal.index,
            y=normal[sensor],
            mode="lines",
            name="Normal",
            line={"color": "#22c55e"},
        ))
        fig.add_trace(go.Scatter(
            x=anomalies["Timestamp"] if "Timestamp" in anomalies else anomalies.index,
            y=anomalies[sensor],
            mode="markers",
            name="Anomaly",
            marker={"color": "#ef4444", "size": 6},
        ))
        fig.update_layout(height=260, margin={"l": 20, "r": 20, "t": 30, "b": 20})
        st.plotly_chart(fig, use_container_width=True)

elif page == "Anomaly Results":
    st.subheader("Anomaly detection results")
    display_columns = [c for c in [
        "Timestamp", "Temperature", "Humidity", "Vibration",
        "Predicted_Status", "Anomaly_Score"
    ] if c in results.columns]
    st.dataframe(results[display_columns].sort_values(
        "Timestamp" if "Timestamp" in results else "Temperature",
        ascending=False,
    ), use_container_width=True)

    anomaly_history = results[results["Predicted_Status"] == "Anomaly"]
    st.subheader("Anomaly history")
    st.dataframe(anomaly_history[display_columns], use_container_width=True)

elif page == "Manual Prediction":
    st.subheader("Manual sensor input")
    temperature = st.number_input("Temperature", min_value=0.0, max_value=200.0, value=30.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0)
    vibration = st.number_input("Vibration", min_value=0.0, max_value=200.0, value=20.0)

    if st.button("Predict"):
        try:
            prediction = predict_reading(
                temperature, humidity, vibration, MODEL_PATH
            )
            if prediction["status"] == "Anomaly":
                st.error("Anomaly detected")
            else:
                st.success("Normal reading")
            st.json({
                "Temperature": prediction["temperature"],
                "Humidity": prediction["humidity"],
                "Vibration": prediction["vibration"],
                "Predicted status": prediction["status"],
                "Anomaly score": prediction["anomaly_score"],
            })
        except (FileNotFoundError, ValueError, OSError) as exc:
            st.error(str(exc))

elif page == "Dataset Explorer":
    st.subheader("Processed sensor dataset")
    source = results.copy()
    filter_value = st.selectbox("Filter by predicted status", ["All", "Normal", "Anomaly"])
    if filter_value != "All":
        source = source[source["Predicted_Status"] == filter_value]
    st.write(f"Showing {len(source):,} records")
    st.dataframe(source, use_container_width=True)
    st.download_button(
        "Download processed CSV",
        data=source.to_csv(index=False),
        file_name="processed_sensor_data.csv",
        mime="text/csv",
    )

elif page == "Model Performance":
    st.subheader("Model performance")
    metrics = parse_metrics()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['Accuracy']:.4f}" if metrics["Accuracy"] is not None else "--")
    c2.metric("Precision", f"{metrics['Precision']:.4f}" if metrics["Precision"] is not None else "--")
    c3.metric("Recall", f"{metrics['Recall']:.4f}" if metrics["Recall"] is not None else "--")
    c4.metric("F1-score", f"{metrics['F1-score']:.4f}" if metrics["F1-score"] is not None else "--")

    if metrics["Confusion Matrix"]:
        matrix = np.array(metrics["Confusion Matrix"])
        fig = go.Figure(go.Heatmap(
            z=matrix,
            x=["Predicted Normal", "Predicted Anomaly"],
            y=["Actual Normal", "Actual Anomaly"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues",
        ))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    st.info(
        "Isolation Forest is unsupervised. The simulated ground-truth labels "
        "are used only to measure performance."
    )
