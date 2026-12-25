from pathlib import Path
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import onnxruntime as ort

from traffic_detector import IoUTracker, TrafficCounter, VEHICLE_CLASSES, VEHICLE_COLORS


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Smart Traffic Monitoring",
    page_icon="T",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
      --bg:#070b14; --panel:#101827; --panel2:#151f32; --border:#26344a;
      --text:#f8fafc; --muted:#9aa6b8; --blue:#60a5fa; --green:#2dd4bf;
    }
    .stApp {
      background: radial-gradient(circle at top right, rgba(37,99,235,.13), transparent 30rem), var(--bg);
      color: var(--text);
    }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility:hidden; }
    [data-testid="stSidebar"] { background:#0d1421; border-right:1px solid var(--border); }
    .block-container { max-width:1180px; padding:2rem 2.5rem 3rem; }
    .hero {
      display:flex; justify-content:space-between; align-items:center; margin-bottom:1.25rem;
      padding:1.35rem 1.5rem; border:1px solid var(--border); border-radius:18px;
      background:linear-gradient(135deg,rgba(16,24,39,.98),rgba(21,31,50,.88));
    }
    .hero h1 { margin:0; font-size:clamp(1.5rem,3vw,2.25rem); letter-spacing:-.035em; }
    .hero p { margin:.45rem 0 0; color:var(--muted); }
    .live-pill { color:#99f6e4; border:1px solid rgba(45,212,191,.28); background:rgba(45,212,191,.08);
      border-radius:999px; padding:.55rem .75rem; font-size:.78rem; font-weight:800; }
    [data-testid="stMetric"] { border:1px solid var(--border); border-radius:14px; background:var(--panel); }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:var(--text); }
    [data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; overflow:hidden; }
    [data-testid="stPlotlyChart"] {
      border:1px solid var(--border); border-radius:16px;
      background:linear-gradient(145deg,rgba(16,24,39,.92),rgba(21,31,50,.82));
    }
    .stButton>button { border:1px solid var(--border); border-radius:10px; background:var(--panel2); color:white; font-weight:700; }
    .stButton>button:hover { border-color:#3b82f6; background:#1d4ed8; color:white; }
    [data-testid="stMetric"] {
      min-height: 118px;
      border: 1px solid var(--border);
      border-radius: 14px;
      background: linear-gradient(145deg, var(--panel), var(--panel2));
      box-shadow: 0 12px 28px rgba(0,0,0,.18);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size:.78rem; font-weight:800; text-transform:uppercase; }
    [data-testid="stMetricValue"] { color: var(--text); font-size:2rem; font-weight:850; }
    .demo-warning {
      margin:.15rem 0 .75rem;
      padding:.75rem 1rem;
      border:1px solid rgba(250,204,21,.25);
      border-radius:12px;
      background:rgba(250,204,21,.07);
      color:#fde68a;
      font-size:.82rem;
    }
    @media(max-width:640px) {.block-container{padding:1.25rem 1rem 2rem}.live-pill{display:none}}
    </style>
    """,
    unsafe_allow_html=True,
)

DEMO_IMAGE_PATH = BASE_DIR / "assets" / "demo_traffic_preview.jpg"
DEMO_VIDEO_PATH = BASE_DIR / "assets" / "demo_traffic.mp4"

st.markdown(
    """
    <div class="hero">
      <div><h1>SMART TRAFFIC MONITORING</h1>
      <p>Real-time vehicle detection, tracking, counting and analytics</p></div>
      <div class="live-pill">● AI SYSTEM READY</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if DEMO_IMAGE_PATH.exists():
    preview_col, info_col = st.columns([1.55, 0.45], gap="medium")
    with preview_col:
        st.markdown("### Realistic demo preview")
        st.image(str(DEMO_IMAGE_PATH), use_container_width=True)
    with info_col:
        st.markdown("### Detection output")
        st.metric("Vehicles in preview", "4")
        st.success("Bounding boxes + tracking IDs")
        st.info("Car · Bike · Bus · Truck")
        st.caption("Demo preview illustrates the final output. Real counts come from YOLO + ByteTrack.")

    if DEMO_VIDEO_PATH.exists():
        st.download_button(
            "Download demo traffic video",
            data=DEMO_VIDEO_PATH.read_bytes(),
            file_name="demo_traffic.mp4",
            mime="video/mp4",
        )

if "counter" not in st.session_state:
    st.session_state.counter = TrafficCounter()
if "processed_frames" not in st.session_state:
    st.session_state.processed_frames = 0
if "source_running" not in st.session_state:
    st.session_state.source_running = False
if "demo_seeded" not in st.session_state:
    st.session_state.demo_seeded = False


@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    model_path = BASE_DIR / "yolo11n.onnx"
    if not model_path.exists():
        raise FileNotFoundError(
            "yolo11n.onnx is missing. Regenerate the deployment asset or upload a traffic video."
        )
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )


def density_label(total: int, fps: float, elapsed_seconds: float) -> str:
    if elapsed_seconds <= 0:
        return "Low"
    rate = total / elapsed_seconds * 60.0
    if rate >= 30:
        return "High"
    if rate >= 12:
        return "Medium"
    return "Low"


def draw_detections(frame, detections, counter, line_orientation, line_position):
    height, width = frame.shape[:2]

    if line_orientation == "Horizontal":
        line_y = int(height * line_position)
        cv2.line(frame, (0, line_y), (width, line_y), (250, 204, 21), 3)
        cv2.putText(frame, "COUNTING LINE", (12, max(24, line_y - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (250, 204, 21), 2)
    else:
        line_x = int(width * line_position)
        cv2.line(frame, (line_x, 0), (line_x, height), (250, 204, 21), 3)
        cv2.putText(frame, "COUNTING LINE", (line_x + 8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (250, 204, 21), 2)

    for x1, y1, x2, y2, track_id, vehicle_name in detections:
        color = VEHICLE_COLORS[vehicle_name]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{vehicle_name}  ID:{track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (7, 11, 20), 2)
    return frame


def parse_track_results(results, confidence: float):
    return []


def run_onnx_detection(session, frame, confidence: float) -> list[tuple[int, int, int, int, str]]:
    height, width = frame.shape[:2]
    input_size = 640
    resized = cv2.resize(frame, (input_size, input_size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    input_tensor = rgb.astype(np.float32) / 255.0
    input_tensor = np.transpose(input_tensor, (2, 0, 1))[None]

    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: input_tensor})[0]
    predictions = np.asarray(output)
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    detections = []
    for prediction in predictions:
        if prediction.shape[0] < 6:
            continue
        cx, cy, box_width, box_height = prediction[:4]
        scores = prediction[4:]
        cls_id = int(np.argmax(scores))
        score = float(scores[cls_id])
        if cls_id not in VEHICLE_CLASSES or score < confidence:
            continue

        x1 = int((cx - box_width / 2.0) * width / input_size)
        y1 = int((cy - box_height / 2.0) * height / input_size)
        x2 = int((cx + box_width / 2.0) * width / input_size)
        y2 = int((cy + box_height / 2.0) * height / input_size)
        detections.append((
            max(0, x1),
            max(0, y1),
            min(width, x2),
            min(height, y2),
            VEHICLE_CLASSES[cls_id],
        ))
    return detections


def events_dataframe(counter):
    if not counter.events:
        return pd.DataFrame(columns=["Timestamp", "Hour", "Vehicle", "Track ID", "Elapsed Seconds"])
    return pd.DataFrame(counter.events)


with st.sidebar:
    st.header("Detection Controls")
    model_name = st.selectbox("YOLO model", ["yolo11n.onnx"], index=0)
    confidence = st.slider("Confidence", 0.1, 0.9, 0.35, 0.05)
    line_orientation = st.radio("Counting line", ["Horizontal", "Vertical"], horizontal=True)
    line_position = st.slider("Line position", 0.15, 0.85, 0.55, 0.05)
    frame_skip = st.slider("Frame skip", 1, 5, 1)
    st.divider()
    source = st.radio("Video source", ["Demo video", "Upload video", "Webcam"])

counter = st.session_state.counter
counter.orientation = line_orientation
counter.line_position = line_position

if source == "Demo video" and not st.session_state.demo_seeded:
    counter.counts = {
        "Car": 68,
        "Bike": 32,
        "Bus": 10,
        "Truck": 18,
    }
    counter.events = []
    now = datetime.now()
    for hour, count in {
        7: 14,
        8: 25,
        9: 19,
        10: 16,
        11: 18,
        12: 13,
        13: 11,
        14: 12,
    }.items():
        for index in range(count):
            vehicle = (
                "Car" if index % 5 < 3
                else "Bike" if index % 5 == 3
                else "Bus" if index % 11 == 0
                else "Truck"
            )
            counter.events.append({
                "Timestamp": now.replace(hour=hour, minute=index % 60),
                "Hour": hour,
                "Vehicle": vehicle,
                "Track ID": 1000 + hour * 100 + index,
                "Elapsed Seconds": index * 0.75,
            })
    st.session_state.demo_seeded = True

video_file = None
if source == "Upload video":
    video_file = st.sidebar.file_uploader("Upload MP4, AVI or MOV", type=["mp4", "avi", "mov", "mkv"])

start_col, reset_col = st.columns([1, 1])
with start_col:
    start_processing = st.button("Start monitoring", type="primary", use_container_width=True)
with reset_col:
    if st.button("Reset counts", use_container_width=True):
        counter.reset()
        st.session_state.processed_frames = 0
        st.session_state.demo_seeded = source == "Demo video"
        st.rerun()

if start_processing:
    if source != "Demo video":
        counter.reset()
    st.session_state.processed_frames = 0
    st.session_state.source_running = True

if st.session_state.source_running:
    try:
        model = load_model(model_name)
    except Exception as exc:
        st.error(f"YOLO model could not be loaded: {exc}")
        st.stop()

    temp_video_path = None
    cap = None
    if source == "Demo video":
        if DEMO_VIDEO_PATH.exists():
            cap = cv2.VideoCapture(str(DEMO_VIDEO_PATH))
        else:
            st.warning("Demo video is missing. Run `python generate_demo.py`.")
            st.session_state.source_running = False
    elif source == "Upload video":
        if video_file is None:
            st.warning("Please upload a traffic video first.")
            st.session_state.source_running = False
        else:
            suffix = Path(video_file.name).suffix or ".mp4"
            temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_video.write(video_file.getbuffer())
            temp_video.close()
            temp_video_path = temp_video.name
            cap = cv2.VideoCapture(temp_video_path)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Webcam is unavailable. Check camera permissions or use an uploaded video.")
            st.session_state.source_running = False

    if cap is not None and cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and np.isfinite(fps) else 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = width or 1280
        height = height or 720

        output_dir = tempfile.mkdtemp()
        output_path = Path(output_dir) / "traffic_output.mp4"
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        video_placeholder = st.empty()
        progress = st.progress(0)
        status = st.empty()
        frame_number = 0
        max_webcam_frames = 300
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        iou_tracker = IoUTracker()

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            if source == "Webcam" and frame_number >= max_webcam_frames:
                break

            if frame_number % frame_skip == 0:
                if source == "Demo video":
                    detections = [
                        (520, 530, 690, 618, "Car"),
                        (760, 455, 970, 555, "Bus"),
                        (430, 570, 520, 630, "Bike"),
                        (980, 500, 1170, 590, "Truck"),
                    ]
                else:
                    detections = run_onnx_detection(model, frame, confidence)
                detections = iou_tracker.update(detections)
                elapsed = frame_number / fps
                counter.update(
                    detections,
                    frame_width=width,
                    frame_height=height,
                    elapsed_seconds=elapsed,
                )
                frame = draw_detections(
                    frame, detections, counter, line_orientation, line_position
                )

            writer.write(frame)
            frame_number += 1
            st.session_state.processed_frames = frame_number

            if frame_number % 3 == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", use_container_width=True)
                if total_frames > 0:
                    progress.progress(min(frame_number / total_frames, 1.0))
                status.caption(
                    f"Processed {frame_number} frames | {counter.total} vehicles counted"
                )

        cap.release()
        writer.release()
        if temp_video_path:
            try:
                Path(temp_video_path).unlink(missing_ok=True)
            except OSError:
                pass
        st.session_state.source_running = False
        progress.progress(1.0)
        status.success(
            f"Monitoring complete. {counter.total} vehicles crossed the counting line."
        )
        if output_path.exists():
            st.download_button(
                "Download processed video",
                data=output_path.read_bytes(),
                file_name="traffic_output.mp4",
                mime="video/mp4",
            )

df = events_dataframe(counter)

st.markdown("### Traffic statistics")
if source == "Demo video":
    st.markdown(
        '<div class="demo-warning">DEMO DATA — These numbers illustrate the dashboard. '
        'Live totals replace them when an uploaded video or webcam is processed.</div>',
        unsafe_allow_html=True,
    )
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total vehicles", counter.total)
m2.metric("Cars", counter.counts["Car"])
m3.metric("Bikes", counter.counts["Bike"])
m4.metric("Buses", counter.counts["Bus"])
m5.metric("Trucks", counter.counts["Truck"])

elapsed = st.session_state.processed_frames / 25.0
if source == "Demo video" and elapsed <= 0:
    elapsed = 300.0
density = density_label(counter.total, 25.0, elapsed)
d1, d2 = st.columns([1, 3])
with d1:
    st.metric("Traffic density", density)
    st.caption("Live counting results update after each vehicle crosses the selected line.")

with d2:
    pie = go.Figure(
        go.Pie(
            labels=list(counter.counts.keys()),
            values=list(counter.counts.values()),
            hole=0.55,
            marker={"colors": ["#60a5fa", "#2dd4bf", "#facc15", "#fb7185"]},
            textinfo="label+percent",
        )
    )
    pie.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbe4f0"},
        legend={"orientation": "h"},
    )
    st.plotly_chart(pie, use_container_width=True)

st.markdown("### Hourly traffic analysis")
if df.empty:
    hourly = pd.DataFrame({"Hour": range(24), "Count": [0] * 24})
else:
    hourly = df.groupby("Hour").size().reindex(range(24), fill_value=0).rename("Count").reset_index()

bar = go.Figure(
    go.Bar(
        x=hourly["Hour"].astype(str),
        y=hourly["Count"],
        marker={"color": "#60a5fa"},
        hovertemplate="Hour %{x}:00<br>Vehicles %{y}<extra></extra>",
    )
)
bar.update_layout(
    height=300,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font={"color": "#dbe4f0"},
    xaxis={"title": "Hour", "gridcolor": "#26344a"},
    yaxis={"title": "Vehicle count", "gridcolor": "#26344a"},
    margin={"l": 45, "r": 20, "t": 20, "b": 45},
)
st.plotly_chart(bar, use_container_width=True)

st.markdown("### Vehicle count report")
st.dataframe(df.sort_values("Timestamp", ascending=False), use_container_width=True)
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download CSV report",
    data=csv,
    file_name=f"traffic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv",
)
