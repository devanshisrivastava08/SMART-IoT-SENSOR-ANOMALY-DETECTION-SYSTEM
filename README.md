# AI-Based RF Signal Intelligence Platform

Interactive Streamlit dashboard for RF I/Q signal visualization and digital modulation
classification. The public deployment uses synthetic AWGN-generated signals and supports
BPSK, QPSK, 8PSK and 16-QAM.

## Live deployment

Open the deployed application:

**https://devanshisrivastava08-real-time-vehicle-detection-and-app-m2uqxo.streamlit.app/**

GitHub repository:

**https://github.com/devanshisrivastava08/Real-Time-Vehicle-Detection-and-Counting**

## Features

- Modulation scheme selection
- SNR and prediction-confidence controls
- Time-domain I/Q waveform
- I/Q constellation diagram
- FFT-style frequency spectrum
- Accuracy versus SNR comparison
- Live prediction ranking
- TXT and CSV export
- RadioML-style `.pkl` upload support

## Local setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit deployment

The deployed application is hosted on Streamlit Community Cloud.

The cloud runtime is intentionally lightweight and does not require TensorFlow or a large
downloaded model. Training utilities remain available locally in `train_rf.py`.
