"""LoRA: Low-Rank Adaptation (Hu et al., 2021, arXiv:2106.09685)

【考え方】
元の重み W (d_out × d_in) は固定。更新量を低ランク行列の積 B·A で表し、A と B だけ学習する。
    y = W x + (alpha / r) · B A x        A: r × d_in,  B: d_out × r
B をゼロで初期化するので、学習前の出力は元のモデルと完全に同じになる。
学習するパラメータは r·(d_in + d_out) 個。r が小さければ、元の d_in·d_out よりずっと少ない。

【この実装の範囲】線形層への LoRA と、学習後に W へ足し込む merge()。
量子化(QLoRA)や、層ごとのランク配分は含まない。
"""
import math

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False           # 元の重みは固定
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # ゼロ初期化
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # buffer にして state_dict に含める。含めないと、merge 後に保存 → 再読込したとき
        # 「未 merge」に戻り、足し込み済みの重みへ更新量をもう一度足してしまう
        self.register_buffer("merged", torch.tensor(False))

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + (x @ self.A.T @ self.B.T) * self.scale

    @torch.no_grad()
    def merge(self) -> None:
        """学習後、更新量を元の重みに足し込む(推論時に余計な計算をしなくて済む)。"""
        if not self.merged:
            self.base.weight += (self.B @ self.A) * self.scale
            self.merged.fill_(True)

    def trainable_parameters(self) -> int:
        return self.A.numel() + self.B.numel()
