"""
Frozen ECGFounder (1-lead) encoder: preprocessing, model loading and cached embeddings.

ECGFounder was pretrained on 10 s windows at 500 Hz (5000 samples). Our Fitbit ECGs are
single-lead, 30 s at 250 Hz, so each recording is filtered with ECGFounder's filter, cut
into three 10 s windows, upsampled to 5000 samples and z-scored. The three window
embeddings are averaged into one 1024-dim vector per recording.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, iirnotch, medfilt

from dataset import StressDataset
from fm.net1d import Net1D


FM_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = FM_DIR / 'checkpoints' / '1_lead_ECGFounder.pth'
CHECKPOINT_URL = 'https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth'
CACHE_DIR = FM_DIR / 'cache'

SOURCE_FS = 250                     # Fitbit ECG sampling rate (Hz)
WINDOW_SEC = 10                     # ECGFounder input duration (s)
WINDOW_LEN = SOURCE_FS * WINDOW_SEC # 2500 samples at 250 Hz
TARGET_LEN = 5000                   # ECGFounder input length (10 s at 500 Hz)
EMBED_DIM = 1024                    # Net1D output after global average pooling


def filter_ecg(signal: np.ndarray, fs: int) -> np.ndarray:
    """Reused from ECGFounder GitHub source"""
    b, a = iirnotch(50, 30, fs)
    filtered = filtfilt(b, a, signal)

    b, a = butter(N=4, Wn=[0.67, 40], btype='bandpass', fs=fs)
    filtered = filtfilt(b, a, filtered)

    kernel_size = int(0.4 * fs) + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    baseline = medfilt(filtered, kernel_size=kernel_size)
    return filtered - baseline


def preprocess(ecg: np.ndarray) -> np.ndarray:
    """
    Args:
        ecg: (n_samples,) raw single-lead ECG at SOURCE_FS Hz, n_samples >= WINDOW_LEN

    Returns:
        (n_windows, 1, TARGET_LEN) float32 array ready for the encoder. Windows are
        WINDOW_LEN long and spread evenly over the recording, so a recording slightly
        shorter than a multiple of WINDOW_LEN gets windows that overlap by a few samples.
    """
    ecg = np.asarray(ecg, dtype=np.float64)
    filtered = filter_ecg(ecg, SOURCE_FS)

    n_windows = int(np.ceil(len(filtered) / WINDOW_LEN))
    starts = np.linspace(0, len(filtered) - WINDOW_LEN, n_windows).round().astype(int)

    source_t = np.linspace(0, 1, WINDOW_LEN)
    target_t = np.linspace(0, 1, TARGET_LEN)
    windows = []
    for start in starts:
        window = np.interp(target_t, source_t, filtered[start:start + WINDOW_LEN])
        window = (window - window.mean()) / (window.std() + 1e-8)
        windows.append(window)

    return np.stack(windows)[:, None, :].astype(np.float32)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_encoder(device: torch.device) -> nn.Module:
    """1-lead ECGFounder with its classification head replaced by Identity, frozen."""
    if not CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading ECGFounder checkpoint to {CHECKPOINT_PATH}')
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT_PATH))

    # Same configuration as ft_1lead_ECGFounder in ECGFounder's finetune_model.py
    model = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=1,
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    state_dict = {k: v for k, v in checkpoint['state_dict'].items() if not k.startswith('dense.')}
    result = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith('dense.')]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f'Checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}'
        )

    model.dense = nn.Identity()
    model.requires_grad_(False)
    return model.eval().to(device)


@torch.no_grad()
def embed(ds: StressDataset, name: str, device: torch.device) -> torch.Tensor:
    """
    Returns:
        (len(ds), EMBED_DIM) tensor of mean-over-windows encoder embeddings, on CPU.
        Cached in CACHE_DIR, keyed by name and a hash of the ECGs, so a changed split
        or changed preprocessing input never reuses stale embeddings.
    """
    ecgs = ds.ecgs.numpy()
    digest = hashlib.sha1(ecgs.tobytes()).hexdigest()[:12]
    cache_path = CACHE_DIR / f'{name}-{digest}.pt'
    if cache_path.exists():
        return torch.load(cache_path)

    encoder = load_encoder(device)
    embeddings = []
    for ecg in ecgs:
        windows = torch.from_numpy(preprocess(ecg)).to(device)
        embeddings.append(encoder(windows).mean(dim=0).cpu())
    embeddings = torch.stack(embeddings)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    return embeddings
