import numpy as np
import torch
from torch.utils.data import Dataset


class StressDataset(Dataset):
    def __init__(self, df) -> None:
        """
        Args:
            df (pd.DataFrame): DataFrame containing the following columns:
            - 'score' - the participant's stress score
            - 'age' - the participant's age
            - 'is_male' - sex that is one hot encoded where 1 is Male, 0 is Female
            - 'waveform_samples' - each entry should be list of numbers representing
                the numbers in the ECG
        """
        self.stress_scores = torch.tensor(df['score'].to_numpy(), dtype=torch.float32)
        self.age = torch.tensor(df['age'].to_numpy(), dtype=torch.float32)
        self.is_male = torch.tensor(df['is_male'].to_numpy(), dtype=torch.float32)
        self.ecgs = torch.tensor(
            np.vstack(df['waveform_samples']).astype('float32')
        )
        assert self.stress_scores.shape[0] == self.age.shape[0] == self.ecgs.shape[0]

    def __len__(self) -> int:
        return len(self.stress_scores)

    def __getitem__(self, i) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor
    ]:
        """
        Returns:
            Tuple of:
            - dict containing scalar tensor for 'age' and for 'is_male' (0 or 1)
            - tensor for the ECG
            - scalar tensor for the stress score
        """
        demographics = {
            'age': self.age[i],
            'is_male': self.is_male[i]
        }
        return demographics, self.ecgs[i], self.stress_scores[i]
