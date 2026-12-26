"""Run the trained model on a recording and score every window."""
import numpy as np
import torch
from .config import MODEL_PATH
from .data_loader import load_edf
from .model import CNNLSTM
from .preprocessing import make_windows

@torch.no_grad()
def predict(model, X, batch=256):
    model.eval()
    dev = next(model.parameters()).device
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + batch]).to(dev))).cpu().numpy()
                           for i in range(0, len(X), batch)])

def analyze(path):
    """Return (signal, probabilities, saved threshold)."""
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = CNNLSTM()
    model.load_state_dict(ck["state"])
    signal = load_edf(path)
    return signal, predict(model, make_windows(signal)), ck["threshold"]
