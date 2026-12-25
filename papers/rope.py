"""RoPE: Rotary Position Embedding (RoFormer, Su et al., 2021, arXiv:2104.09864)

【考え方】
Attention の Q と K を、位置 m に応じた角度だけ「回転」させてから内積を取る。
すると内積 (R_m q)·(R_n k) は、位置の「差」(m-n) だけで決まる。
= 絶対位置を足す(サイン・コサイン位置符号化)代わりに、相対位置が自然に効く。

【実装】
ベクトルを 2 次元ずつのペアに分け、ペア i を角度 m·θ_i だけ回す。 θ_i = base^(-2i/d)。
(x1, x2) → (x1·cos − x2·sin, x1·sin + x2·cos)

【この実装の範囲】論文の中心(回転による相対位置)のみ。長文への拡張(位置補間など)は含まない。
"""
import torch
from torch import Tensor


def rope_angles(seq_len: int, dim: int, base: float = 10000.0,
                device: torch.device | str | None = None) -> tuple[Tensor, Tensor]:
    """位置 0..seq_len-1 ごと、ペアごとの cos / sin を返す。形は (seq_len, dim/2)。"""
    assert dim % 2 == 0, "dim は偶数にしてください"
    theta = base ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)   # (dim/2,)
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)          # (seq_len,)
    angles = torch.outer(pos, theta)                                         # (seq_len, dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, positions: Tensor | None = None, base: float = 10000.0) -> Tensor:
    """x: (..., seq_len, dim) に RoPE を適用する。positions を渡すと、その位置番号で回す。"""
    seq_len, dim = x.shape[-2], x.shape[-1]
    cos, sin = rope_angles(int(positions.max()) + 1 if positions is not None else seq_len, dim, base,
                           device=x.device)   # x と同じデバイスで作る(GPU の x でも動くように)
    if positions is not None:
        cos, sin = cos[positions], sin[positions]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
