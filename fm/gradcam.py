"""
Grad-CAM on ECGFounder + MLP: which parts of an ECG pushed the model toward its prediction.

Every recording is scored by the CV fold that held it out. The most confident example of each
outcome (correct / incorrect, predicted stressed / not stressed) is then plotted.

Run from the repo root:
    python -m fm.gradcam
Saves fm/figures/gradcam-<outcome>.png.
"""

import numpy as np

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import torch

from dataset import StressDataset
from fm import encoder as ecgfounder
from fm.classification import MLPClassifier, fit
from processing import everything_df


SEED = 5526
STAI_STRESS_THRESHOLD = 36


def grad_cam(net, layer, head, scaler, ecg, device, predicted_stressed):
    """
    Returns:
        (n_windows, n_steps) heatmap of the evidence for the predicted class, and the logit
    """
    saved = {}

    def hook(module, inputs, out):
        # The encoder is frozen, so start tracking gradients from this layer
        saved['A'] = out.detach().requires_grad_()
        return saved['A']

    handle = layer.register_forward_hook(hook)
    windows = torch.from_numpy(ecgfounder.preprocess(ecg)).to(device)
    embedding = net(windows).mean(dim=0).cpu()
    handle.remove()

    mean = torch.tensor(scaler.mean_, dtype=torch.float32)
    scale = torch.tensor(scaler.scale_, dtype=torch.float32)
    logit = head(((embedding - mean) / scale)[None])[0]

    # A negative logit means "not stressed", so flip it to explain that prediction instead
    target = logit if predicted_stressed else -logit
    A = saved['A']                               # (windows, features, steps)
    grads = torch.autograd.grad(target, A)[0]
    weights = grads.mean(dim=-1, keepdim=True)   # importance of each feature
    cam = torch.relu((weights * A).sum(dim=1))
    return cam.detach().cpu().numpy(), logit.item()


def plot_cam(ecg, cam, title, path):
    """One row per 10 s window: the filtered ECG, colored by its Grad-CAM heatmap."""
    fs, window_len = ecgfounder.SOURCE_FS, ecgfounder.WINDOW_LEN
    filtered = ecgfounder.filter_ecg(ecg.astype(np.float64), fs)
    starts = np.linspace(0, len(ecg) - window_len, len(cam)).round().astype(int)
    heat = cam / (cam.max() + 1e-8)
    # Skip the palest blues, which would be invisible as a line on white
    cmap = ListedColormap(plt.get_cmap('Blues')(np.linspace(0.3, 1, 256)))

    fig, axes = plt.subplots(len(cam), 1, figsize=(14, 7), layout='constrained')
    for ax, start, window_heat in zip(axes, starts, heat):
        window = filtered[start:start + window_len]
        t = np.arange(start, start + window_len) / fs
        # Robust limits, so that one artifact does not flatten the heartbeats
        low, high = np.percentile(window, [0.2, 99.8])
        pad = 0.2 * (high - low)
        # One short segment per pair of samples, colored by the Grad-CAM step it falls in
        points = np.column_stack([t, window])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        steps = np.arange(window_len - 1) * len(window_heat) // window_len
        line = LineCollection(segments, cmap=cmap, linewidths=1.8, capstyle='round')
        line.set_array(window_heat[steps])
        line.set_clim(0, 1)
        ax.add_collection(line)
        ax.set_xlim(start / fs, (start + window_len) / fs)
        ax.set_ylim(low - pad, high + pad)
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(title)
    fig.colorbar(line, ax=axes, label='Evidence for the prediction\n(relative to this recording)')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ds = StressDataset(everything_df)

    device = ecgfounder.get_device()
    X_embed = ecgfounder.embed(ds, 'all', device)
    y = (ds.stress_scores > STAI_STRESS_THRESHOLD).float()
    groups = everything_df['username']

    ### Score every recording with the fold that held it out ###
    logits = torch.zeros(len(ds))
    fold_of = np.zeros(len(ds), dtype=int)
    folds = []
    aurocs = []
    cv = StratifiedGroupKFold(n_splits=4)
    for i, (train_indices, test_indices) in enumerate(cv.split(X_embed, y, groups)):
        scaler = StandardScaler()
        X_train = torch.tensor(scaler.fit_transform(X_embed[train_indices]), dtype=torch.float32)
        X_test = torch.tensor(scaler.transform(X_embed[test_indices]), dtype=torch.float32)

        torch.manual_seed(SEED)
        model = fit(
            MLPClassifier(X_train.shape[1], hidden_dim=128, dropout=0.4),
            X_train, y[train_indices]
        )
        with torch.no_grad():
            logits[test_indices] = model(X_test)
        aurocs.append(roc_auc_score(y[test_indices], logits[test_indices]))
        fold_of[test_indices] = i
        folds.append((model, scaler))

    stressed = y.numpy() == 1
    predicted = logits.numpy() > 0
    probs = torch.sigmoid(logits).numpy()
    confidence = np.where(predicted, probs, 1 - probs)  # probability of the predicted class
    print(f'Held-out AUROC: {np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}')

    ### Plot the most confident example of each outcome ###
    net = ecgfounder.load_encoder(device)
    out_dir = ecgfounder.FM_DIR / 'figures'
    out_dir.mkdir(exist_ok=True)
    names = {True: 'stressed', False: 'not stressed'}
    for is_correct in (True, False):
        for pred in (True, False):
            candidates = np.flatnonzero((predicted == pred) & ((predicted == stressed) == is_correct))
            if len(candidates) == 0:
                continue
            idx = candidates[np.argmax(confidence[candidates])]
            model, scaler = folds[fold_of[idx]]
            ecg = ds.ecgs[idx].numpy()
            cam, logit = grad_cam(net, net.stage_list[-1], model, scaler, ecg, device, pred)
            assert np.isclose(logit, logits[idx].item(), atol=0.05)

            outcome = 'Correct' if is_correct else 'Incorrect'
            title = (f'{outcome}: predicted {names[pred]} ({confidence[idx]:.1%} confidence')
            path = out_dir / f'gradcam-{outcome.lower()}-{names[pred].replace(" ", "-")}.png'
            plot_cam(ecg, cam, title, path)
            print(f'{title}  [1 of {len(candidates)}]\n  Saved {path}')

    correct = predicted == stressed
    print(f'Mean confidence: {confidence[correct].mean():.1%} when correct, '
          f'{confidence[~correct].mean():.1%} when incorrect')


if __name__ == '__main__':
    main()
