# NeuroAI: EEG Analysis & Seizure Prediction

A CNN + bidirectional LSTM trained from scratch (no pretrained weights) with a desktop GUI.

## Run
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m neuroai.download             # about 700 MB
python -m neuroai.train
python main.py                  # GUI (can also download and train)
```

## Task
Predict a seizure: raise an alarm 1 to 31 minutes before onset.
EDF → 18 channels → 0.5–40 Hz → 128 Hz → 10 s windows → CNN + LSTM → alarm (8 of 12 windows).

## Evaluation
Leave-one-seizure-out, written to `models/metrics.json`: seizures predicted and false alarms per hour.
Interictal data is at least 4 h from any seizure.

## Limitations
One patient (chb01) and few seizures. The zero-phase band-pass filter in `data_loader.py` uses
later samples, so this is an offline study, not a real-time system. Not a medical device.
