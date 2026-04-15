import torch
import torch.nn as nn
import math

class SinusoidalPositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, max_seq_len, device=None, dtype=None):
        super().__init__()
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)

        base_dtype = dtype if dtype is not None else torch.float32

        positions = torch.arange(self.max_seq_len, device=device, dtype=base_dtype).unsqueeze(1)
        even_indices = torch.arange(0, self.d_model, 2, device=device, dtype=base_dtype)

        div_term = torch.exp(-math.log(10000.0) * even_indices / self.d_model)

        pe = torch.empty(self.max_seq_len, self.d_model, device=device, dtype=base_dtype)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)

        self.register_buffer("positional_encoding", pe, persistent=False)

    def forward(self, token_positions):
        return self.positional_encoding[token_positions]