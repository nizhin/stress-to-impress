"""Run from the repository root with python -m cnn_demo.regression."""
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from cnn_demo.encoder import DemographicCNN, folds
from fm.regression import LinearProbe, MLPRegressor, fit


def main():
    torch.set_num_threads(2)
    rows = []
    for x_train, train_scores, x, scores, _ in folds():
        mean, std = train_scores.mean(), train_scores.std()
        y_train = (train_scores - mean) / std
        model = fit(DemographicCNN(dropout=0.2), x_train, y_train, epochs=100, lr=0.003, weight_decay=0.1)
        with torch.no_grad():
            pred = model(x)
            train_embed = model.embed(x_train)
            test_embed = model.embed(x)

        # Fit each downstream method on this fold's training embeddings only.
        scaler = StandardScaler()
        train = torch.from_numpy(scaler.fit_transform(train_embed.numpy()))
        test = torch.from_numpy(scaler.transform(test_embed.numpy()))
        pca = PCA(n_components=7, svd_solver='covariance_eigh')
        reg = LinearRegression().fit(pca.fit_transform(train), train_scores)
        probe = fit(LinearProbe(train.size(1)), train, y_train)
        mlp = fit(MLPRegressor(train.size(1), hidden_dim=128, dropout=0.4), train, y_train)
        with torch.no_grad():
            predictions = {
                'CNN + age + sex': pred * std + mean,
                'PCA + linreg': reg.predict(pca.transform(test)),
                'Linear probe': probe(test) * std + mean,
                'MLP': mlp(test) * std + mean,
                'Training mean': torch.full_like(scores, mean),
            }
        for name, values in predictions.items():
            rows.append([name, mean_absolute_error(scores, values),
                         root_mean_squared_error(scores, values), r2_score(scores, values)])

    table = pd.DataFrame(rows, columns=['Model', 'MAE', 'RMSE', 'R²'])
    print(table.groupby('Model', sort=False).agg(
        lambda col: f'{col.mean():.3f} ± {col.std(ddof=0):.3f}'
    ))


if __name__ == '__main__':
    main()
