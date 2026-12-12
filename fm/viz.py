"""
PCA and t-SNE of the frozen ECGFounder or NormWear embeddings of every recording, colored by
binary stress outcome (STAI score > 36) and by the device-reported heart rate.

Run from the repo root:
    python -m fm.viz --encoder ecgfounder
    python -m fm.viz --encoder normwear
Saves fm/figures/embeddings-<encoder>.png.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from dataset import StressDataset
from fm import encoder as ecgfounder, normwear
from fm.encoder import FM_DIR, get_device
from processing import QOL_DATA_PATH, everything_df


SEED = 5526


def scatter(ax: plt.Axes, points: np.ndarray, stressed: np.ndarray, title: str) -> None:
    ax.scatter(*points[~stressed].T, c='tab:blue', label=f'Not stressed (n={(~stressed).sum()})')
    ax.scatter(*points[stressed].T, c='tab:orange', label=f'Stressed (n={stressed.sum()})')
    ax.set_title(title)
    ax.legend()


def scatter_hr(ax: plt.Axes, points: np.ndarray, heart_rate: np.ndarray, title: str) -> None:
    sc = ax.scatter(*points.T, c=heart_rate, cmap='viridis')
    ax.figure.colorbar(sc, ax=ax, label='Heart rate (bpm)')
    ax.set_title(title)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', choices=['ecgfounder', 'normwear'], default='ecgfounder')
    args = parser.parse_args()
    encoder = ecgfounder if args.encoder == 'ecgfounder' else normwear

    ds = StressDataset(everything_df)
    X = encoder.embed(ds, 'all', get_device()).numpy()
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    stressed = (ds.stress_scores > 36).numpy()

    hr_df = pd.read_csv(QOL_DATA_PATH / 'ecg.csv', usecols=['username', 'phase', 'heart_rate'])
    heart_rate = (
        everything_df[['username', 'phase']]
        .merge(hr_df, on=['username', 'phase'], how='left', validate='one_to_one')
        ['heart_rate'].to_numpy()
    )

    # covariance_eigh: with torch loaded, scipy's SVD/QR segfault in this environment
    pca = PCA(n_components=50, svd_solver='covariance_eigh').fit(X)
    pcs = pca.transform(X)

    # t-SNE on the top 50 PCs, initialized from PC1-2 (avoids sklearn's PCA init, which segfaults)
    init = pcs[:, :2] / pcs[:, 0].std() * 1e-4
    tsne = TSNE(n_components=2, perplexity=30, init=init, random_state=SEED).fit_transform(pcs)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    scatter(axes[0, 0], pcs[:, :2], stressed, 'PCA: stress')
    scatter(axes[0, 1], tsne, stressed, 't-SNE: stress')
    scatter_hr(axes[1, 0], pcs[:, :2], heart_rate, 'PCA: heart rate')
    scatter_hr(axes[1, 1], tsne, heart_rate, 't-SNE: heart rate')
    for ax in axes[:, 0]:
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)')
    fig.suptitle(f'{"ECGFounder" if args.encoder == "ecgfounder" else "NormWear"} embeddings')
    fig.tight_layout()

    out = FM_DIR / 'figures' / f'embeddings-{args.encoder}.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
