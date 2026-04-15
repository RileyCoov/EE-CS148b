import torch
import math
from eecs148b_hw1.activation import softmax

def scaled_dot_product_attention(queries, keys, values, mask=None):
    """
    queries: (batch, ..., seq_len, d_k)
    keys:    (batch, ..., seq_len, d_k)
    values:  (batch, ..., seq_len, d_v)
    mask:    broadcastable boolean mask, True = keep, False = mask out
    """
    d_k = queries.shape[-1]
    scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    attn_probs = softmax(scores, dim_i=-1)
    return attn_probs @ values