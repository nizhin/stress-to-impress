"""
Frozen NormWear encoder: preprocessing, model loading and cached embeddings.

NormWear (Luo et al., "Toward Foundation Model for Multivariate Wearable Sensing of
Physiological Signals") was pretrained on wearable signals resampled to 65 Hz, turned into
wavelet scalograms of the signal and its 1st/2nd differences, in 388-sample (~6 s) segments.
Each 30 s ECG here goes through NormWear's own preprocessing (signal_preprocess.preproc_all),
is cut into 388-sample windows, and each window's 768-dim embedding (mean over all patch
tokens and [CLS], as in the repo's downstream NormWear_API) is averaged per recording.
"""

import hashlib

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from scipy.ndimage import gaussian_filter

from dataset import StressDataset
from fm.encoder import CACHE_DIR, FM_DIR
from fm.normwear_net.normwear import NormWear, cwt_wrap


CHECKPOINT_PATH = FM_DIR / 'checkpoints' / 'normwear_pretrain_ckpt.pth'
CHECKPOINT_URL = ('https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/'
                  'releases/download/v1.0.0-alpha/normwear_pretrain_ckpt.pth')

SOURCE_FS = 250
TARGET_FS = 65
WINDOW_LEN = 388   # pretraining segment length; its scalogram is exactly the 43x13 patch grid
EMBED_DIM = 768


def basic_preproc(ts: np.ndarray, sr: int, tr: int, outlier_p: float = 0.95,
                  smooth_c: float = 0.02) -> np.ndarray:
    """
    NormWear's modules/signal_preprocess.basic_preproc: drop the largest 5% of
    sample-to-sample jumps, linearly resample sr -> tr, detrend, Gaussian-smooth and
    scale by mean absolute value. Same steps, vectorized.
    """
    diffs = np.abs(np.diff(ts))
    outliers = np.append(diffs > np.quantile(diffs, outlier_p), False)
    keep = ~outliers

    # Their impute(): interpolate the kept points on a grid upsampled by tr, then take
    # every sr-th point, i.e. sample at t = j * sr / tr (in source-sample units)
    n_out = int(np.ceil(len(ts) * tr / sr))
    out = np.interp(np.arange(n_out) * sr / tr, np.flatnonzero(keep), ts[keep])

    out = signal.detrend(out)
    out = gaussian_filter(out, sigma=tr * smooth_c)
    return out / np.mean(np.abs(out))


def preprocess(ecg: np.ndarray) -> np.ndarray:
    """
    Args:
        ecg: (n_samples,) raw single-lead ECG at SOURCE_FS Hz

    Returns:
        (n_windows, WINDOW_LEN) float32 array. Windows are spread evenly over the
        recording, so neighbouring windows overlap slightly.
    """
    x = basic_preproc(np.asarray(ecg, dtype=np.float64), SOURCE_FS, TARGET_FS)
    n_windows = int(np.ceil(len(x) / WINDOW_LEN))
    starts = np.linspace(0, len(x) - WINDOW_LEN, n_windows).round().astype(int)
    return np.stack([x[s:s + WINDOW_LEN] for s in starts]).astype(np.float32)


def load_encoder(device: torch.device) -> nn.Module:
    """NormWear backbone with pretrained weights, frozen."""
    if not CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading NormWear checkpoint to {CHECKPOINT_PATH}')
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT_PATH))

    # Same constructor as the repo's main_model.NormWearModel / NormWear_API
    model = NormWear(img_size=(387, 65), patch_size=(9, 5), mask_scheme='random',
                     mask_prob=0.8, use_cwt=True, nvar=4, comb_freq=False)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    state_dict = checkpoint.get('model', checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)


@torch.no_grad()
def embed_windows(model: nn.Module, windows: np.ndarray, device: torch.device) -> torch.Tensor:
    """(n_windows, WINDOW_LEN) -> (n_windows, EMBED_DIM)"""
    x = torch.from_numpy(windows).to(device)
    spec = cwt_wrap(x, 0.1, 64)                         # (n, 3, 387, 65) scalograms
    out = model.get_signal_embedding(spec.unsqueeze(1), device=device)  # (n, 1, P, E)
    return out[:, 0].mean(dim=1)                        # mean over [CLS] + patch tokens


@torch.no_grad()
def embed(ds: StressDataset, name: str, device: torch.device) -> torch.Tensor:
    """
    Returns:
        (len(ds), EMBED_DIM) tensor of mean-over-windows embeddings, on CPU. Cached in
        CACHE_DIR, keyed by name and a hash of the ECGs.
    """
    ecgs = ds.ecgs.numpy()
    digest = hashlib.sha1(ecgs.tobytes()).hexdigest()[:12]
    cache_path = CACHE_DIR / f'normwear-{name}-{digest}.pt'
    if cache_path.exists():
        return torch.load(cache_path)

    model = load_encoder(device)
    embeddings = torch.stack([
        embed_windows(model, preprocess(ecg), device).mean(dim=0).cpu() for ecg in ecgs
    ])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    return embeddings
