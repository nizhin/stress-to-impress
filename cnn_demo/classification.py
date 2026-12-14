"""Run from the repository root with python -m cnn_demo.classification."""
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, average_precision_score, recall_score, roc_auc_score

from cnn_demo.encoder import DemographicCNN, THRESHOLD, folds
from fm.classification import LinearProbe, MLPClassifier, fit


def fit_classifier(x_train, y_train):
    return fit(DemographicCNN(dropout=0.4), x_train, y_train, epochs=50, lr=0.003, weight_decay=0.01)


def main():
    torch.set_num_threads(2)
    rows = []
    rng = np.random.default_rng(5526)
    for x_train, train_scores, x, scores, _ in folds():
        y_train = (train_scores > THRESHOLD).float()
        model = fit_classifier(x_train, y_train)
        with torch.no_grad():
            pred = model(x)
            train_embed = model.embed(x_train)
            test_embed = model.embed(x)

        # Fit each downstream method on this fold's training embeddings only.
        scaler = StandardScaler()
        train = torch.from_numpy(scaler.fit_transform(train_embed.numpy()))
        test = torch.from_numpy(scaler.transform(test_embed.numpy()))
        pca = PCA(n_components=7, svd_solver='covariance_eigh')
        clf = LogisticRegression(class_weight='balanced')
        clf.fit(pca.fit_transform(train), y_train)
        probe = fit(LinearProbe(train.size(1)), train, y_train)
        mlp = fit(MLPClassifier(train.size(1), hidden_dim=128, dropout=0.4), train, y_train)
        with torch.no_grad():
            predictions = {
                'CNN + age + sex': pred.sigmoid().numpy(),
                'PCA + logreg': clf.predict_proba(pca.transform(test))[:, 1],
                'Linear probe': probe(test).sigmoid().numpy(),
                'MLP': mlp(test).sigmoid().numpy(),
                'All stressed': np.ones(len(scores)),
                'Random': rng.random(len(scores)),
            }
        labels = scores > THRESHOLD
        for name, pred in predictions.items():
            rows.append([name, roc_auc_score(labels, pred),
                         average_precision_score(labels, pred), recall_score(labels, pred > 0.5),
                         accuracy_score(labels, pred > 0.5)])

    table = pd.DataFrame(rows, columns=['Model', 'AUROC', 'AUPRC', 'Recall', 'Accuracy'])
    print(table.groupby('Model', sort=False).agg(
        lambda col: f'{col.mean():.3f} ± {col.std(ddof=0):.3f}'
    ))


if __name__ == '__main__':
    main()
