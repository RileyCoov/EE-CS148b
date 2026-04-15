import torch
import torch.nn as nn
import math

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)

        self.weights = nn.Parameter(torch.empty(self.num_embeddings, self.embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weights, mean=0.0, std = 1.0, a=-3, b=3)

    def forward(self, token_ids):
        return self.weights[token_ids]
