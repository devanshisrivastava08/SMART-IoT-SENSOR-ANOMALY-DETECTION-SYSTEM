# AI-Based RF Signal Modulation Classification

An academic ECE project that uses TensorFlow/Keras and a 1D CNN to classify I/Q RF signals
from RadioML 2016.10a. The Streamlit dashboard displays waveform, constellation, spectrum,
prediction confidence and model evaluation results.

## Features

- RadioML 2016.10a `.pkl` dataset upload
- I/Q normalization and DC removal
- 1D CNN for modulation classification
- BPSK, QPSK, 8PSK, QAM16, QAM64 and other modulation classes
- I/Q waveform, constellation and frequency spectrum plots
- Confidence comparison chart
- Test accuracy, test loss and confusion matrix
- Synthetic RadioML-like fallback dataset

## Setup

Use Python 3.12 for TensorFlow compatibility.

```powershell
py -3.12 -m venv .rfvenv
.rfvenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_rf.txt
```

## Generate demo data

```powershell
python generate_synthetic_rf.py --samples-per-class-snr 300
```

## Train

```powershell
python train_rf.py --dataset dataset/RADIOML_2016_10A_synthetic.pkl --epochs 20
```

For the real dataset, place `RADIOML2016.10a_dict.pkl` in `dataset/` and run:

```powershell
python train_rf.py --dataset dataset/RADIOML2016.10a_dict.pkl --epochs 30
```

## Run dashboard

```powershell
streamlit run app_rf.py
```

Upload the `.pkl` dataset through the sidebar, move the sample slider and inspect all plots.

## Dataset formats

The loader accepts a standard RadioML 2016.10a dictionary:

```python
dataset[(modulation_name, snr_db)]
```

Each value is accepted as `(samples, 2, 128)` or `(samples, 128, 2)`. The training pipeline
converts every sample to `(128, 2)` I/Q format.

## Project structure

```text
app_rf.py
train_rf.py
generate_synthetic_rf.py
rf_module/
  data_utils.py
  model.py
  signal_processing.py
models/rf_modulation/
outputs/rf_modulation/
dataset/
```
