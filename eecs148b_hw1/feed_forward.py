import torch
import torch.nn as nn
from eecs148b_hw1.Linear import Linear

class FeedForward(torch.nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        self.d_model = int(d_model)
        self.dff = 4 * self.d_model if d_ff is None else int(d_ff)

        self.w1 = Linear(self.d_model, self.dff, device=device, dtype=dtype)
        self.w2 = Linear(self.dff, self.d_model, device=device, dtype=dtype)

    def forward(self, x):
        x = self.w1(x)
        x = torch.maximum(x, torch.zeros_like(x))
        x = self.w2(x)
        return x