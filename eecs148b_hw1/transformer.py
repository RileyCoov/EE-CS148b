import torch
import torch.nn as nn
from eecs148b_hw1.LayerNorm import LayerNorm
from eecs148b_hw1.multihead_self_attention import MultiHeadSelfAttention
from eecs148b_hw1.feed_forward import FeedForward
from eecs148b_hw1.Embedding import Embedding
from eecs148b_hw1.SinusoidalEncoding import SinusoidalPositionalEncoding
from eecs148b_hw1.Linear import Linear

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, device=None, dtype=None):
        super().__init__()

        self.ln1 = LayerNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, device=device, dtype=dtype)

        self.ln2 = LayerNorm(d_model, device=device, dtype=dtype)
        self.ffn = FeedForward(d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))

        x = x + self.ffn(self.ln2(x))

        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length,
        d_model,
        num_heads,
        num_layers,
        d_ff=None,
        device=None,
        dtype=None,
    ):
        super().__init__()

        if d_ff is None:
            d_ff = 4 * d_model

        self.token_embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_seq_len=context_length,
            device=device,
            dtype=dtype if dtype is not None else torch.float32,
        )

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, device=device, dtype=dtype)
            for _ in range(num_layers)
        ])

        self.final_ln = LayerNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids):
        batch_size, seq_len = token_ids.shape
        device = token_ids.device

        x = self.token_embedding(token_ids)

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)

        x = x + self.positional_encoding(positions)


        for layer in self.layers:
            x = layer(x)


        x = self.final_ln(x)


        logits = self.lm_head(x)  # (B, S, vocab_size)

        return logits