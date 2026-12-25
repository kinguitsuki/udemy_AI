"""RMSNorm (Zhang & Sennrich, 2019, arXiv:1910.07467)

LayerNorm は「平均を引いて、標準偏差で割る」。RMSNorm は平均を引かず、
二乗平均平方根(RMS)だけで割る。計算が少なく、LLaMA などで採用されている。

    y = x / sqrt(mean(x^2) + eps) * g      (g は学習するスケール)

【この実装の範囲】論文の式どおりの層のみ。論文の pRMSNorm(一部だけで RMS を推定する版)は含まない。
"""
import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight
