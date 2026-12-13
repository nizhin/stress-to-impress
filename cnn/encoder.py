"""Trainable MaxPool ECG encoder for separate classification and regression runs."""
from pathlib import Path

import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from dataset import StressDataset
from processing import everything_df

FIGURES = Path(__file__).parent / 'figures'
SEED = 5526
THRESHOLD = 36
SAMPLE_RATE = 250
TRIM_SECONDS = 2


def preprocess(ecgs):
    """Filter and normalize each recording at its original 250 Hz."""
    sos = butter(4, (0.5, 40), btype='bandpass', fs=SAMPLE_RATE, output='sos')
    x = sosfiltfilt(sos, ecgs.numpy(), axis=-1)[:, TRIM_SECONDS * SAMPLE_RATE:]
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)
    return torch.from_numpy(x.clip(-8, 8).astype('float32')).unsqueeze(1)


class MaxPoolCNN(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        layers = []
        channels = (1, 8, 16, 24, 32)
        for cin, cout in zip(channels, channels[1:]):
            layers.extend([
                nn.Conv1d(cin, cout, 9, stride=3, padding=4, bias=False),
                nn.BatchNorm1d(cout),
                nn.SiLU(),
            ])
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.Sequential(nn.AdaptiveMaxPool1d(1), nn.Flatten())
        self.head = nn.Sequential(
            nn.BatchNorm1d(32),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def embed(self, x):
        return self.pool(self.encoder(x))

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


def folds():
    """Match fm test folds. Exclude any ID sharing a test waveform from training."""
    ds = StressDataset(everything_df)
    x = preprocess(ds.ecgs)
    scores = ds.stress_scores
    groups = everything_df['username']
    waveforms = everything_df['waveform_samples'].map(tuple)
    cv = StratifiedGroupKFold(n_splits=4)
    for fold, (train, test) in enumerate(cv.split(x, scores > THRESHOLD, groups)):
        shared = groups[waveforms.isin(waveforms.iloc[test])]
        train = train[~groups.iloc[train].isin(shared)]
        torch.manual_seed(SEED + fold)
        yield x[train], scores[train], x[test], scores[test], test
