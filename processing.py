from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from dataset import StressDataset


QOL_DATA_PATH = Path('qol-1.1.0/data')

stai_df = (
    pd.read_csv(QOL_DATA_PATH / 'stai.csv', index_col=0)
    .query("incomplete_form == 0")
    .loc[:, ['phase', 'score']]
)

partipants_df = (
    pd.read_csv(QOL_DATA_PATH / 'participants.csv', index_col=0)
    .assign(is_male = (pd.col('sex') == "Male").astype(int))
    .loc[:, ['is_male', 'age']]
)

all_but_ecg_df = stai_df.join(partipants_df, how='inner')

ecg_df = (
    pd.read_csv(QOL_DATA_PATH / 'ecg.csv', index_col='username')
    .loc[:, ['phase', 'waveform_samples']]
    .assign(waveform_samples=pd.col('waveform_samples').str.split(" "))
)
smallest_ecg_length = ecg_df['waveform_samples'].str.len().min()
ecg_df['waveform_samples'] = ecg_df['waveform_samples'].str[:smallest_ecg_length]

everything_df = pd.merge(
    ecg_df, all_but_ecg_df,
    on=['username', 'phase'],
    how='inner'
).reset_index()

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=5526)
train_idx, test_idx = next(gss.split(everything_df, groups=everything_df['username']))

train_ds = StressDataset(everything_df.iloc[train_idx])
test_ds  = StressDataset(everything_df.iloc[test_idx])
breakpoint()
