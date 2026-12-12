import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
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
        """(batch, in_dim) -> (batch,) logits"""
        return self.linear(x).squeeze(-1)


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, in_dim) -> (batch,) logits"""
        return self.net(x).squeeze(-1)


def fit(model, X_train, y_train, epochs=100, lr=1e-3, weight_decay=1e-2):
    n_pos = y_train.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y_train) - n_pos) / n_pos)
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
    y = (ds.stress_scores > STAI_STRESS_THRESHOLD).float()
    groups = everything_df['username']

    probe_aurocs = []
    probe_recalls = []
    probe_auprcs = []
    mlp_aurocs = []
    mlp_recalls = []
    mlp_auprcs = []
    pca_aurocs = []
    pca_recalls = []
    pca_auprcs = []
    all_stressed_aurocs = []
    all_stressed_recalls = []
    all_stressed_auprcs = []
    random_aurocs = []
    random_recalls = []
    random_auprcs = []
    cv = StratifiedGroupKFold(n_splits=4)
    for i, (train_indices, test_indices) in enumerate(cv.split(X_embed, y, groups)):
        ### PCA + Logistic Regression ###
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=7),
            LogisticRegression(class_weight='balanced'),
        )
        X_embed_train, y_train = X_embed[train_indices], y[train_indices]
        model.fit(X_embed_train, y_train)
        
        X_embed_test, y_test = X_embed[test_indices], y[test_indices]
        scores = model.decision_function(X_embed_test)
        preds = model.predict(X_embed_test)
        pca_aurocs.append(roc_auc_score(y_test, scores))
        pca_recalls.append(recall_score(y_test, preds))
        pca_auprcs.append(average_precision_score(y_test, scores))

        ### All Stressed Baseline ###
        all_stressed_baseline = np.ones(test_indices.shape[0])
        all_stressed_aurocs.append(roc_auc_score(y_test, all_stressed_baseline))
        all_stressed_recalls.append(recall_score(y_test, all_stressed_baseline))
        all_stressed_auprcs.append(average_precision_score(y_test, all_stressed_baseline))

        ### Random Guessing Baseline ###
        scores = np.random.uniform(size=(test_indices.shape[0]))
        preds = scores > 0.5
        random_aurocs.append(roc_auc_score(y_test, scores))
        random_recalls.append(recall_score(y_test, preds))
        random_auprcs.append(average_precision_score(y_test, scores))

        ### Linear Probe & MLP ###
        scaler = StandardScaler()
        X_embed_train_scaled = torch.tensor(scaler.fit_transform(X_embed_train), dtype=torch.float32)
        X_embed_test_scaled = torch.tensor(scaler.transform(X_embed_test), dtype=torch.float32)
        in_dim = X_embed_train_scaled.shape[1]

        # Linear Probe
        model = fit(LinearProbe(in_dim), X_embed_train_scaled, y_train)
        with torch.no_grad():
            scores = model(X_embed_test_scaled)
        preds = (scores > 0).float()
        probe_aurocs.append(roc_auc_score(y_test, scores))
        probe_recalls.append(recall_score(y_test, preds))
        probe_auprcs.append(average_precision_score(y_test, scores))
        
        # MLP
        model = fit(
            MLPClassifier(in_dim, hidden_dim=128, dropout=0.4),
            X_embed_train_scaled, y_train
        )
        with torch.no_grad():
            scores = model(X_embed_test_scaled)
        preds = (scores > 0).float()
        mlp_aurocs.append(roc_auc_score(y_test, scores))
        mlp_recalls.append(recall_score(y_test, preds))
        mlp_auprcs.append(average_precision_score(y_test, scores))

    results = {
        'PCA + logreg': (pca_aurocs, pca_auprcs, pca_recalls),
        'Linear probe': (probe_aurocs, probe_auprcs, probe_recalls),
        'MLP': (mlp_aurocs, mlp_auprcs, mlp_recalls),
        'All stressed': (all_stressed_aurocs, all_stressed_auprcs, all_stressed_recalls),
        'Random': (random_aurocs, random_auprcs, random_recalls),
    }
    table = pd.DataFrame({
        name: {
            'AUROC': f'{np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}',
            'AUPRC': f'{np.mean(auprcs):.3f} ± {np.std(auprcs):.3f}',
            'Recall': f'{np.mean(recalls):.3f} ± {np.std(recalls):.3f}',
        }
        for name, (aurocs, auprcs, recalls) in results.items()
    }).T
    print(table)


if __name__ == "__main__":
    main()
