import torch
from torch.utils.data import Dataset
import pandas as pd


class StressDataset(Dataset):
    def __init__(self, df: pd.DataFrame, ecgs) -> None:
        assert df.shape[0] == ecgs.shape[0], (
            "Demographics DataFrame and ECGs should have the same number of examples"
        )
        self.age = torch.tensor(df['age'].to_numpy(), dtype=torch.float32)
        self.sex = torch.tensor(df['sex'].to_numpy(), dtype=torch.float32)
        self.stress_scores = torch.tensor(df['score'].to_numpy(), dtype=torch.float32)
        self.ecgs = ecgs

    def __len__(self) -> int:
        return self.age.shape[0]

    def __getitem__(self, index):
        self.demographics = {
            "age": self.age[index],
            "sex": self.sex[index]
        }

        return self.demographics, self.ecgs[index], self.stress_scores[index]
