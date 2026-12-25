"""論文実装(papers/)の、論文が主張する性質を確かめるテスト。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from papers.lora import LoRALinear
from papers.rmsnorm import RMSNorm
from papers.rope import apply_rope


def test_rope_dot_product_depends_only_on_relative_position():
    """RoPE の核心: 位置 (m, n) の内積は、差 m-n だけで決まる。"""
    torch.manual_seed(0)
    q, k = torch.randn(16), torch.randn(16)

    def score(m: int, n: int) -> float:
        qm = apply_rope(q.view(1, 16), positions=torch.tensor([m]))
        kn = apply_rope(k.view(1, 16), positions=torch.tensor([n]))
        return float((qm * kn).sum())

    assert abs(score(3, 1) - score(10, 8)) < 1e-4       # 差はどちらも 2
    assert abs(score(0, 5) - score(20, 25)) < 1e-4      # 差はどちらも -5
    assert abs(score(3, 1) - score(3, 2)) > 1e-3        # 差が違えば値も違う


def test_rope_preserves_vector_norm():
    x = torch.randn(2, 6, 16)
    assert torch.allclose(apply_rope(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)   # 回転なので長さは不変


def test_rmsnorm_matches_formula_and_unit_rms():
    x = torch.randn(4, 32) * 5
    y = RMSNorm(32)(x)
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    assert torch.allclose(y, expected, atol=1e-5)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(4), atol=1e-3)   # RMS が 1 になる


def test_lora_starts_identical_to_base_and_trains_few_params():
    torch.manual_seed(0)
    base = torch.nn.Linear(64, 32)
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 64)
    assert torch.allclose(lora(x), base(x), atol=1e-6)                 # B=0 なので学習前は同じ出力
    assert lora.trainable_parameters() == 4 * (64 + 32)                # r·(d_in + d_out) = 384
    assert lora.trainable_parameters() < 64 * 32 * 0.2                 # 元の 2048 個の 2 割未満
    assert not base.weight.requires_grad                               # 元の重みは固定


def test_lora_merge_gives_same_output():
    torch.manual_seed(0)
    lora = LoRALinear(torch.nn.Linear(16, 8), r=2, alpha=4)
    torch.nn.init.normal_(lora.B)                                      # 学習後の状態を模擬
    x = torch.randn(3, 16)
    before = lora(x)
    lora.merge()
    assert torch.allclose(lora(x), before, atol=1e-5)
