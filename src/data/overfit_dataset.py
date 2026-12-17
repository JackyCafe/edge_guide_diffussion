import copy

import torch
from torch.utils.data import Dataset


class OverfitDataset(Dataset):
    def __init__(self, dataset, num_samples=8, seed=42):
        super().__init__()

        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.channels = dataset.channels
        generator = torch.Generator()
        generator.manual_seed(seed)

        indices = torch.randperm(
            len(dataset),
            generator=generator,
        )

        self.indices = indices[:num_samples].tolist()

        self.samples = []

        for index in self.indices:
            sample = dataset[index]
            self.samples.append(copy.deepcopy(sample))

        print(f"Overfit samples: {self.indices}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return copy.deepcopy(self.samples[index])

    def set_epoch(self, epoch):
        """快取樣本與遮罩不隨 epoch 改變。"""
        pass
