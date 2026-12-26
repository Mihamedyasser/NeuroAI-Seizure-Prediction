"""Alarm logic and event-based evaluation."""
import numpy as np
from .config import ALARM_K, ALARM_N, HORIZON, PREICTAL, WIN_SEC

def alarms(probs, thr):
    """Alarm times in seconds (causal). Silent for PREICTAL after each alarm."""
    hits, out, quiet_until = probs >= thr, [], 0
    for i in range(ALARM_N - 1, len(probs)):
        t = (i + 1) * WIN_SEC
        if t >= quiet_until and hits[i - ALARM_N + 1:i + 1].sum() >= ALARM_K:
            out.append((t, float(probs[i - ALARM_N + 1:i + 1].max())))
            quiet_until = t + PREICTAL
    return out

def predicted(times, onset):
    """True if any absolute alarm time falls in the valid period before onset."""
    return any(onset - HORIZON - PREICTAL <= t <= onset - HORIZON for t in times)
