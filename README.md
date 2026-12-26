# AI-Based RF Signal Intelligence Platform

Interactive Streamlit dashboard for RF I/Q signal visualization and digital modulation
classification. The public deployment uses synthetic AWGN-generated signals and supports
BPSK, QPSK, 8PSK and 16-QAM.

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

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Select the repository and `main` branch.
4. Set the main file to `app.py`.
5. Use Python 3.12.

The cloud runtime is intentionally lightweight and does not require TensorFlow or a large
downloaded model. Training utilities remain available locally in `train_rf.py`.
