"""Cut signals into normalized windows."""
import numpy as np
from .config import FS, WIN_SEC

def make_windows(signal):
    """(channels, samples) -> (windows, channels, time). Each window is normalized
    on its own, so no information from the future is used."""
    size = WIN_SEC * FS
    n = signal.shape[1] // size
    X = signal[:, :n * size].reshape(len(signal), n, size).transpose(1, 0, 2)
    return ((X - X.mean(2, keepdims=True)) / (X.std(2, keepdims=True) + 1e-8)).astype(np.float32)
