"""Recording timeline, window labels and seizure-wise folds."""
import re
from pathlib import Path
import numpy as np
from .config import FAR_FROM, HORIZON, POSTICTAL, PREICTAL, WIN_SEC

def read_summary(path):
    """Return (files {name: (start, end)}, seizures [(onset, end)]) in seconds."""
    files, seizures, name, clock, onset = {}, [], None, 0, 0
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(":")
        if key == "File Name":
            name = value.strip()
        elif key in ("File Start Time", "File End Time"):
            h, m, s = map(int, value.split(":"))
            t = h * 3600 + m * 60 + s
            while t < clock:          # passed midnight
                t += 86400
            clock = t
            if key == "File Start Time":
                files[name] = (t, t)
            else:
                files[name] = (files[name][0], t)
        elif m := re.match(r"Seizure.*?(Start|End) Time", key):
            t = files[name][0] + int(value.split()[0])
            if m[1] == "Start":
                onset = t
            else:
                seizures.append((onset, t))
    return files, seizures

def labels(start, n, seizures):
    """Per window: 1 preictal, 0 interictal, -1 ignored."""
    y = np.full(n, -1)
    for i in range(n):
        a, b = start + i * WIN_SEC, start + (i + 1) * WIN_SEC
        if all(b <= s - FAR_FROM or a >= e + FAR_FROM for s, e in seizures):
            y[i] = 0
        elif (any(s - HORIZON - PREICTAL <= a and b <= s - HORIZON for s, e in seizures)
              and not any(a < e + POSTICTAL and b > s for s, e in seizures)):
            y[i] = 1
    return y

def plan(summary):
    """Choose the files to use. One fold = one seizure plus one interictal hour."""
    files, seizures = read_summary(summary)
    y = {f: labels(a, (b - a) // WIN_SEC, seizures) for f, (a, b) in files.items()}
    groups = []
    for s, _ in seizures:
        lo, hi = s - HORIZON - PREICTAL, s - HORIZON
        g = [f for f, (a, b) in files.items() if a < hi and b > lo
             and ((y[f] == 1) & _inside(files[f][0], len(y[f]), lo, hi)).any()]
        if g:
            groups.append((s, g))
    quiet = [f for f in files if len(y[f]) and (y[f] == 0).all()]
    if len(groups) < 3 or len(quiet) < len(groups):
        raise ValueError("Not enough seizures or interictal recordings")
    picks = np.linspace(0, len(quiet) - 1, len(groups)).round().astype(int)
    folds = [{"onset": s, "pre": g, "inter": quiet[i]} for (s, g), i in zip(groups, picks)]
    return files, seizures, folds

def _inside(start, n, lo, hi):
    a = start + np.arange(n) * WIN_SEC
    return (a >= lo) & (a + WIN_SEC <= hi)
