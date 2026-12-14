import torch
from torch import nn
from torch.nn import BatchNorm1d
from torch.nn.modules import Dropout
from torch.nn.parameter import Parameter


class ResidualNorm(nn.Module):

    def __init__(self, emb_size, dropout, batchnorm):
        super().__init__()
        self.batchnorm = batchnorm
        self.norm = (
            BatchNorm1d(emb_size, track_running_stats=False) if batchnorm else None
        )
        self.alpha = 1.0 if self.batchnorm else Parameter(torch.tensor(0.0))
        self.dropout = Dropout(dropout)

    def forward(self, state_before, modified_after):
        state_before = state_before + self.alpha * self.dropout(modified_after)
        if self.batchnorm:
            state_before = state_before.transpose(2, 1)
            state_before = self.norm(state_before)
            return state_before.transpose(2, 1)
        else:
            return state_before
