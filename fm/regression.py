import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

from dataset import StressDataset
from fm import encoder as ecgfounder, normwear
from processing import everything_df


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, in_dim) -> (batch,) predicted scores"""
        return self.linear(x).squeeze(-1)


class MLPRegressor(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, in_dim) -> (batch,) predicted scores"""
        return self.net(x).squeeze(-1)


def fit(model, X_train, y_train, epochs=100, lr=1e-3, weight_decay=1e-2):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    return model.eval()


def main():
    ds = StressDataset(everything_df)

    device = ecgfounder.get_device()
    encoder = normwear

    STAI_STRESS_THRESHOLD = 36
    X_embed = encoder.embed(ds, 'all', device)
    y = ds.stress_scores
    # Only used to stratify, so that the folds are the same as in classification.py
    is_stressed = (y > STAI_STRESS_THRESHOLD).float()
    groups = everything_df['username']

    probe_maes = []
    probe_rmses = []
    probe_r2s = []
    mlp_maes = []
    mlp_rmses = []
    mlp_r2s = []
    pca_maes = []
    pca_rmses = []
    pca_r2s = []
    mean_maes = []
    mean_rmses = []
    mean_r2s = []
    cv = StratifiedGroupKFold(n_splits=4)
    for i, (train_indices, test_indices) in enumerate(cv.split(X_embed, is_stressed, groups)):
        ### PCA + Linear Regression ###
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=7),
            LinearRegression(),
        )
        X_embed_train, y_train = X_embed[train_indices], y[train_indices]
        model.fit(X_embed_train, y_train)

        X_embed_test, y_test = X_embed[test_indices], y[test_indices]
        preds = model.predict(X_embed_test)
        pca_maes.append(mean_absolute_error(y_test, preds))
        pca_rmses.append(root_mean_squared_error(y_test, preds))
        pca_r2s.append(r2_score(y_test, preds))

        ### Training Mean Baseline ###
        preds = np.full(test_indices.shape[0], y_train.mean().item())
        mean_maes.append(mean_absolute_error(y_test, preds))
        mean_rmses.append(root_mean_squared_error(y_test, preds))
        mean_r2s.append(r2_score(y_test, preds))

        ### Linear Probe & MLP ###
        scaler = StandardScaler()
        X_embed_train_scaled = torch.tensor(scaler.fit_transform(X_embed_train), dtype=torch.float32)
        X_embed_test_scaled = torch.tensor(scaler.transform(X_embed_test), dtype=torch.float32)
        in_dim = X_embed_train_scaled.shape[1]

        # Train on standardized scores, then convert predictions back to STAI points
        y_mean, y_std = y_train.mean(), y_train.std()
        y_train_scaled = (y_train - y_mean) / y_std

        # Linear Probe
        model = fit(LinearProbe(in_dim), X_embed_train_scaled, y_train_scaled)
        with torch.no_grad():
            preds = model(X_embed_test_scaled) * y_std + y_mean
        probe_maes.append(mean_absolute_error(y_test, preds))
        probe_rmses.append(root_mean_squared_error(y_test, preds))
        probe_r2s.append(r2_score(y_test, preds))

        # MLP
        model = fit(
            MLPRegressor(in_dim, hidden_dim=128, dropout=0.4),
            X_embed_train_scaled, y_train_scaled
        )
        with torch.no_grad():
            preds = model(X_embed_test_scaled) * y_std + y_mean
        mlp_maes.append(mean_absolute_error(y_test, preds))
        mlp_rmses.append(root_mean_squared_error(y_test, preds))
        mlp_r2s.append(r2_score(y_test, preds))

    results = {
        'PCA + linreg': (pca_maes, pca_rmses, pca_r2s),
        'Linear probe': (probe_maes, probe_rmses, probe_r2s),
        'MLP': (mlp_maes, mlp_rmses, mlp_r2s),
        'Training mean': (mean_maes, mean_rmses, mean_r2s),
    }
    table = pd.DataFrame({
        name: {
            'MAE': f'{np.mean(maes):.3f} ± {np.std(maes):.3f}',
            'RMSE': f'{np.mean(rmses):.3f} ± {np.std(rmses):.3f}',
            'R²': f'{np.mean(r2s):.3f} ± {np.std(r2s):.3f}',
        }
        for name, (maes, rmses, r2s) in results.items()
    }).T
    print(table)


if __name__ == "__main__":
    main()
