import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, C = x.size()
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:,:,0], qkv[:,:,1], qkv[:,:,2]

        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if mask is not None:
            att = att.masked_fill(mask == 0, -1e10)

        att = torch.softmax(att, dim=-1)
        y = att @ v

        y = y.reshape(B, T, C)
        return self.out(y)
