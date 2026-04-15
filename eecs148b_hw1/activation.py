import torch
import torch.nn as nn


def softmax(tensor_input, dim_i):
    softmax_num = tensor_input - torch.max(tensor_input, dim=dim_i, keepdim=True).values
    exp_num = torch.exp(softmax_num)

    softmax_denom = torch.sum(exp_num, dim=dim_i, keepdim=True)

    return exp_num / softmax_denom


