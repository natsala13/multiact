"""Motion normalizers — forward/backward standardisation for different datasets."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


class Base_Normalizer(torch.nn.Module):
    def __init__(self, mean: Tensor, std: Tensor) -> None:
        self.motion_mean = torch.from_numpy(mean).float()
        self.motion_std = torch.from_numpy(std).float()

    def cuda(self):
        self.motion_mean = self.motion_mean.cuda()
        self.motion_std = self.motion_std.cuda()
        return self

    def forward(self, x):
        x = (x - self.motion_mean) / self.motion_std
        return x

    def backward(self, x):
        x = x * self.motion_std + self.motion_mean
        return x


class HumanMlNormalizer(Base_Normalizer):
    def __init__(self):
        mean = np.load('dataset/HumanML3D/Mean.npy')
        std = np.load('dataset/HumanML3D/Std.npy')
        super().__init__(mean, std)

