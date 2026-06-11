import torch
from torch.utils.data import Dataset


class SyntheticECGDataset(Dataset):

    def __init__(self, num_samples=2000, seq_len=256, num_classes=2, seed=42):
        torch.manual_seed(seed)

        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_classes = num_classes

        self.data, self.labels = self._generate()

    def _generate(self):
        x = torch.randn(self.num_samples, 1, self.seq_len)
        y = torch.randint(0, self.num_classes, (self.num_samples,))

        t = torch.linspace(0, 8, self.seq_len)

        for i in range(self.num_samples):
            if y[i] == 1:
                x[i] += torch.sin(t).unsqueeze(0)

        return x, y

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]