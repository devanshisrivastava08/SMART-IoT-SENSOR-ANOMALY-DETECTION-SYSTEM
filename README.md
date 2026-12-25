# Smart IoT Sensor Anomaly Detection

A complete Python and Streamlit demonstration project for detecting abnormal temperature,
humidity and vibration readings using the Isolation Forest machine-learning algorithm.
The sensor readings are simulated. This project is not a real industrial safety system and
its thresholds must not be used as safety limits.

## 1. Problem statement

Sensor failures, abrupt operating changes and unusual combined readings can indicate abnormal
equipment behavior. This project generates simulated sensor data, preprocesses it, trains an
unsupervised model and provides an interactive dashboard for exploration and manual prediction.

## 2. Objectives

- Generate controlled normal and abnormal sensor readings.
- Keep ground-truth labels separate from model features.
- Train an Isolation Forest pipeline with standardized features.
- Evaluate predictions against simulated labels.
- Provide live-style monitoring, charts, alerts and data export.
- Keep the structure ready for future real IoT hardware integration.

## 3. Hardware and software

Academic demonstration requirements:

- Windows, Linux or macOS computer
- Python 3.10 or newer
- At least 4 GB RAM
- Optional future hardware: temperature, humidity and vibration sensors, microcontroller,
  wireless gateway and secure IoT protocol

Software: NumPy, Pandas, Scikit-learn, Plotly, Streamlit and Joblib.

## 4. Project structure

```text
Smart_IoT_Anomaly_Detection/
  dataset/
    sensor_data.csv
    anomaly_results.csv
  models/
    anomaly_model.pkl
  outputs/
    performance_metrics.txt
  generate_data.py
  train_model.py
  predict_anomaly.py
  app.py
  requirements.txt
  README.md
```

## 5. Installation

Open a terminal in the project directory.

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Execution

Run these commands from the project directory:

```bash
python generate_data.py
python train_model.py
python predict_anomaly.py
streamlit run app.py
```

The optional prediction arguments can be changed:

```bash
python predict_anomaly.py --temperature 75 --humidity 95 --vibration 60
```

## 7. Methodology

1. `generate_data.py` creates timestamps and 5,000 simulated sensor records.
2. The data module introduces high/low sensor values, sudden changes and combined faults.
3. `train_model.py` validates and cleans the dataset, drops duplicate records and missing or
   invalid features, then trains a StandardScaler + IsolationForest pipeline.
4. Raw Isolation Forest predictions (`1` and `-1`) are converted to `Normal` and `Anomaly`.
5. The reusable `predict_reading` function in `predict_anomaly.py` validates manual readings.
6. `app.py` presents metrics, live-style monitoring, charts, alerts, results and export tools.

## 8. Isolation Forest

Isolation Forest is an unsupervised algorithm. It isolates unusual observations using random
decision boundaries rather than requiring labeled data during training. It expects standardized
sensor features and predicts `1` for normal readings and `-1` for anomalies. The simulated
`Actual_Anomaly` labels are excluded from training and used only for performance measurement.

## 9. Dataset

The simulated dataset contains:

- `Timestamp`
- `Temperature`
- `Humidity`
- `Vibration`
- `Actual_Anomaly`

The values demonstrate patterns only. They are not calibrated real-sensor measurements or
industrial standards.

## 10. Dashboard features

- Dataset metrics and anomaly percentage
- Start, pause and generate controls for simulated live-style readings
- Interactive temperature, humidity and vibration charts
- Interactive 3D temperature-humidity-vibration visualization
- Simulated India device locations and live-tracking map
- Normal and anomaly status indicators
- Manual sensor prediction
- Anomaly alert and history
- Filtered dataset explorer with CSV download
- Accuracy, precision, recall, F1-score and confusion matrix

## 11. Streamlit Cloud deployment

Use these settings when deploying the repository:

- Main file: `app.py`
- Python version: `3.12`
- Packages: installed automatically from `requirements.txt`

The repository includes generated datasets, a trained model and deployment configuration.
If an artifact is missing after an incomplete deployment, the app creates it automatically
from the bundled simulated dataset.

## 12. NASA bearing dataset extension

A NASA IMS bearing dataset can be added later for vibration-based bearing fault detection.
Its local format must be inspected before processing; it may contain raw vibration channels
rather than temperature and humidity columns. No NASA data is assumed or fabricated in this
project. The current system continues to work with the complete simulated dataset.

## 13. Limitations and future scope

Limitations include simulated sensor quality, a fixed contamination estimate and offline analysis.
Future work can add MQTT or HTTP hardware ingestion, sensor calibration, model drift monitoring,
database storage, authentication, edge deployment and real-time notifications.

## 14. ECE and IoT relevance

The project connects sensor conditioning and IoT acquisition concepts to cloud-style data
processing and machine learning. It can be presented as an academic pipeline for condition
monitoring, fault detection and predictive maintenance.
