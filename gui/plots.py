"""Plotting for the GUI."""
import numpy as np
from neuroai.config import CHANNELS, FS, WIN_SEC

def draw_results(fig, signal, probs, thr, events, channel=0):
    fig.clear()
    top, bottom = fig.subplots(2, 1, sharex=True)
    t = np.arange(signal.shape[1]) / FS
    top.plot(t[::4], signal[channel, ::4] * 1e6, linewidth=0.5)
    top.set_ylabel(f"{CHANNELS[channel]} (µV)")
    bottom.plot((np.arange(len(probs)) + 1) * WIN_SEC, probs)
    bottom.axhline(thr, color="red", linestyle="--")
    bottom.set(ylim=(0, 1), ylabel="Preictal probability", xlabel="Time (s)")
    for t, _ in events:
        top.axvline(t, color="red", linewidth=2)
        bottom.axvline(t, color="red", linewidth=2)
    return top
