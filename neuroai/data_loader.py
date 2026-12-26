"""Read EDF recordings."""
import mne
import numpy as np
from .config import CHANNELS, FS

def load_edf(path):
    """Return (channels, samples), band-pass filtered and resampled."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    names = {n.upper(): n for n in raw.ch_names}
    picks = []
    for c in CHANNELS:
        found = names.get(c) or names.get(c + "-0")
        if found is None:
            raise ValueError(f"Missing EEG channel: {c}")
        picks.append(found)
    raw.filter(0.5, 40, picks=picks, verbose="ERROR")
    raw.resample(FS, verbose="ERROR")
    return raw.get_data(picks=picks).astype(np.float32)
