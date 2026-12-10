from pathlib import Path
import re

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from dataset import StressDataset


qol_data_path = Path("qol-data/data/")


def parse_waveform(s: str) -> np.ndarray:
    """Parse a space-separated ECG string into a float32 array.

    Some recordings contain a corrupted sample written as "- NN" (a lone dash
    followed by a digit fragment). Each one is a single unrecoverable sample,
    so it becomes NaN and is filled by linear interpolation from its neighbors.
    """
    s = re.sub(r"(?<!\S)-\s+\d+", "nan", s.strip())
    w = np.array(s.split(" "), dtype=np.float32)
    bad = np.isnan(w)
    if bad.any():
        idx = np.arange(len(w))
        w[bad] = np.interp(idx[bad], idx[~bad], w[~bad])
    return w


stai_df = pd.read_csv(qol_data_path / "stai.csv", index_col=0).loc[:, ['score', 'phase']]

partipants_df = (
    pd.read_csv(qol_data_path / "participants.csv", index_col=0,)
    .loc[:, ['age', 'sex']]
    .assign(sex=lambda d: (d['sex'] == 'Male').astype(np.int64))
)

demographic_df = stai_df.join(partipants_df)

ecg_df = (
    pd.read_csv(qol_data_path / 'ecg.csv', index_col=0)
    .loc[:, ['username', 'phase', 'waveform_samples']]
)

df = (
    demographic_df.reset_index()
    .merge(ecg_df, on=['username', 'phase'], validate='one_to_one')
    .reset_index(drop=True)
)

waves = [parse_waveform(s) for s in df.pop('waveform_samples')]
L = min(len(w) for w in waves)
ecgs = np.stack([w[:L] for w in waves])

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(df, groups=df['username']))

train_ds = StressDataset(df.iloc[train_idx], ecgs[train_idx])
test_ds  = StressDataset(df.iloc[test_idx],  ecgs[test_idx])

breakpoint()
