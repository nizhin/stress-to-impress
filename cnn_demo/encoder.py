"""MaxPool ECG model with an additive age and sex contribution."""
from pathlib import Path

import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from cnn.encoder import MaxPoolCNN, SEED, THRESHOLD, preprocess
from dataset import StressDataset
from processing import everything_df

FIGURES = Path(__file__).parent / 'figures'


class DemographicCNN(MaxPoolCNN):
    def __init__(self, dropout=0.4):
        super().__init__(dropout)
        # Start with the same prediction and dropout random stream as the ECG-only model.
        self.demo_weights = nn.Parameter(torch.zeros(2))

    def embed(self, inputs):
        ecg, demographics = inputs
        return torch.cat([super().embed(ecg), demographics], dim=1)

    def predict_from_features(self, features, demographics):
        ecg_score = self.head(self.pool(features)).squeeze(-1)
        return ecg_score + demographics @ self.demo_weights

    def forward(self, inputs):
        ecg, demographics = inputs
        return self.predict_from_features(self.encoder(ecg), demographics)


def folds():
    """Use the ECG-only test folds and exclude training IDs sharing a test waveform."""
    ds = StressDataset(everything_df)
    x = preprocess(ds.ecgs)
    demo = torch.stack([ds.age, ds.is_male], dim=1)
    scores = ds.stress_scores
    groups = everything_df['username']
    waveforms = everything_df['waveform_samples'].map(tuple)
    cv = StratifiedGroupKFold(n_splits=4)
    for fold, (train, test) in enumerate(cv.split(x, scores > THRESHOLD, groups)):
        shared = groups[waveforms.isin(waveforms.iloc[test])]
        train = train[~groups.iloc[train].isin(shared)]
        mean = demo[train].mean(dim=0)
        std = demo[train].std(dim=0).clamp_min(1e-8)
        scaled = (demo - mean) / std
        torch.manual_seed(SEED + fold)
        yield (x[train], scaled[train]), scores[train], (x[test], scaled[test]), scores[test], test
