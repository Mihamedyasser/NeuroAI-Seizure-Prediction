"""All project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "chb01"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "predictor.pt"
FS, WIN_SEC = 128, 10
CHANNELS = ("FP1-F7 F7-T7 T7-P7 P7-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 "
            "C4-P4 P4-O2 FP2-F8 F8-T8 T8-P8 P8-O2 FZ-CZ CZ-PZ").split()

PREICTAL = 30 * 60        # alarm period before a seizure
HORIZON = 60              # an alarm must come at least this long before onset
POSTICTAL = 30 * 60       # ignored after a seizure
FAR_FROM = 4 * 3600       # interictal = at least this far from any seizure
ALARM_N, ALARM_K = 12, 8  # alarm when 8 of the last 12 windows are positive
EPOCHS = 12
