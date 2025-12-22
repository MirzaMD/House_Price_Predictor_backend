import torch
from torch import nn

class HousePriceModel(nn.Module):
  def __init__(self, in_vals: int):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(in_vals, 128),
      nn.BatchNorm1d(128),
      nn.ReLU(),
      nn.Dropout(0.1),

      nn.Linear(128, 64),
      nn.BatchNorm1d(64),
      nn.ReLU(),
      nn.Dropout(0.1),

      nn.Linear(64, 1)
      )
  def forward(self, x:torch.Tensor)->torch.Tensor:
    return self.net(x)