"""CNN + LSTM network."""
from torch import nn
from .config import CHANNELS

class CNNLSTM(nn.Module):
    """CNN extracts waveform features; LSTM models how they change over time."""
    def __init__(self, n_ch=len(CHANNELS)):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2),
                                 nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(4))
        self.cnn = nn.Sequential(block(n_ch, 32, 7), block(32, 64, 5), block(64, 128, 3))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(128, 1))

    def forward(self, x):                      # (batch, channels, time)
        seq = self.cnn(x).transpose(1, 2)      # (batch, steps, features)
        out, _ = self.lstm(seq)
        return self.head(out.mean(1)).squeeze(1)
