import torch
import torch.nn as nn
import math

class LayerNorm(torch.nn.Module):
    def __init__(self, d_model, eps=float(1e-5), device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.layer_norm_g = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.layer_norm_b = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))

    

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        layer_norm = (x - mean) / torch.sqrt(var + self.eps)
        output = layer_norm * self.layer_norm_g + self.layer_norm_b 

        return output.to(in_dtype)