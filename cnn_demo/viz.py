"""Run python -m cnn_demo.viz to inspect held-out embeddings from one shared encoder."""
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from cnn_demo.encoder import FIGURES, SEED, THRESHOLD, folds
from cnn_demo.classification import fit_classifier
from fm.viz import scatter, scatter_hr
from processing import QOL_DATA_PATH, everything_df


def main():
    torch.set_num_threads(2)
    # Use one fold so every held-out point shares the same learned feature space.
    x_train, train_scores, x, scores, test = next(folds())
    model = fit_classifier(x_train, (train_scores > THRESHOLD).float())
    with torch.no_grad():
        embeddings = model.embed(x).numpy()
    heart_rates = pd.read_csv(QOL_DATA_PATH / 'ecg.csv', usecols=['username', 'phase', 'heart_rate'])
    hr = everything_df.iloc[test][['username', 'phase']].merge(
        heart_rates, on=['username', 'phase'], how='left', validate='one_to_one'
    )['heart_rate'].to_numpy()
    features = StandardScaler().fit_transform(embeddings)
    pcs = PCA(n_components=2, svd_solver='covariance_eigh').fit_transform(features)
    tsne = TSNE(perplexity=8, init='random', random_state=SEED).fit_transform(features)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    stressed = scores.numpy() > THRESHOLD
    for col, (points, title) in enumerate([(pcs, 'PCA'), (tsne, 't-SNE')]):
        scatter(axes[0, col], points, stressed, f'{title}: stress')
        scatter_hr(axes[1, col], points, hr, f'{title}: heart rate')
    fig.suptitle(f'CNN + age + sex · first held-out fold (n={len(scores)})')
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / 'embeddings-maxpool.png'
    fig.savefig(path, dpi=150)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
