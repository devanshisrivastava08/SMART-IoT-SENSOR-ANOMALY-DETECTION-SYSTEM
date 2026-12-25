# Smart Real-Time Vehicle Detection and Counting

A complete Python and Streamlit computer vision project that detects, tracks and counts
cars, bikes, buses and trucks in uploaded traffic videos or a webcam feed.

## Features

- YOLO-based vehicle detection
- ByteTrack vehicle tracking with unique track IDs
- Counting-line crossing detection
- Horizontal or vertical counting line
- Per-class vehicle counts
- Total vehicles and traffic-density indicators
- Vehicle distribution pie chart
- Hourly traffic analysis
- Processed video download
- CSV traffic report download
- Adjustable confidence and frame-skip settings

## Technology

- Python
- Ultralytics YOLO
- OpenCV
- Streamlit
- Plotly
- Pandas
- NumPy

## Installation

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

The first run downloads the selected YOLO model automatically. `yolo11n.pt` is the faster
default; `yolo11s.pt` is more accurate but uses more memory and compute.

## Streamlit Community Cloud deployment

**Live app:** https://world-wide-app-6jby8m94u8ghz43zceckwx.streamlit.app/

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub.
3. Select **Deploy an app**.
4. Choose this repository, the `main` branch and `app.py`.
5. Use Python 3.12 from `runtime.txt`.
6. Deploy and wait for dependencies and the YOLO model to finish loading.

The demo preview and demo video work on Streamlit Cloud. Webcam access depends on browser
and host camera support; uploaded traffic videos work in cloud deployments.

## How to use

1. Open the Streamlit app.
2. Choose a YOLO model and confidence threshold.
3. Select Horizontal or Vertical counting line.
4. Move the line-position slider to match the road.
5. Upload an MP4, AVI, MOV or MKV traffic video, or choose Webcam.
6. Select **Start monitoring**.
7. Review counts, traffic density, charts and the CSV report.
8. Download the processed video and report.

## Demo assets

The dashboard includes a realistic road photo preview and an animated demo video.

```powershell
python generate_demo.py
```

Select **Demo video** in the sidebar and press **Start monitoring** to test the dashboard
without first uploading a local traffic recording.

## Counting logic

The YOLO COCO class IDs used for road vehicles are:

- Car: class 2
- Bike: class 3
- Bus: class 5
- Truck: class 7

Ultralytics ByteTrack assigns a persistent ID to each detected vehicle. The system marks
the track as counted only after its center point crosses the counting line. This prevents
the same tracked vehicle from being counted repeatedly in every video frame.

## Traffic density

Density is estimated from the number of counted vehicles per minute:

- Low: fewer than 12 vehicles/minute
- Medium: 12 to 29 vehicles/minute
- High: 30 or more vehicles/minute

This is a demonstration estimate; real deployments should calibrate thresholds using
their camera angle and road capacity.

## Project structure

```text
Smart_IoT_Anomaly_Detection/
  app.py
  traffic_detector.py
  requirements.txt
  README.md
```

## Limitations

- Counting accuracy depends on camera angle, lighting, occlusion and the selected YOLO model.
- Webcam input runs on the computer hosting Streamlit and requires local camera access.
- The downloaded YOLO model requires internet access on first use.
- This project is an academic real-time monitoring prototype, not a certified traffic-control system.
