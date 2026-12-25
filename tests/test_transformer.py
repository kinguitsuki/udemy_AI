"""自作 Transformer の基本性質を確かめるテスト(乱数の初期値でも成り立つ性質)。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gpt import GPT
from transformer.attention import MultiHeadAttention, ScaledDotProductAttention
from transformer.positional_encoding import PositionalEncoding


def test_attention_weights_sum_to_one_and_respect_mask():
    torch.manual_seed(0)
    attn = ScaledDotProductAttention(dropout=0.0)
    q = k = v = torch.randn(2, 4, 5, 8)
    causal = torch.tril(torch.ones(5, 5)).view(1, 1, 5, 5)
    out, w = attn(q, k, v, causal)
    assert out.shape == (2, 4, 5, 8)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 5), atol=1e-5)   # 各行の重みの和は 1
    assert torch.all(w.masked_select(causal.expand_as(w) == 0) == 0)   # 未来への重みは 0


def test_multihead_attention_shape():
    mha = MultiHeadAttention(d_model=32, num_heads=4, dropout=0.0)
    x = torch.randn(3, 7, 32)
    out, w = mha(x, x, x)
    assert out.shape == (3, 7, 32) and w.shape == (3, 4, 7, 7)


def test_positional_encoding_is_deterministic_and_position_dependent():
    pe = PositionalEncoding(d_model=16, max_len=50, dropout=0.0).eval()
    z = torch.zeros(1, 10, 16)
    out = pe(z)
    assert torch.equal(out, pe(z))                       # 同じ入力 → 同じ出力
    assert not torch.allclose(out[0, 0], out[0, 1])      # 位置が違えば違うベクトル


def test_gpt_is_causal_future_tokens_do_not_leak():
    """GPT の肝: 後ろのトークンを変えても、前の位置の出力は変わらない。"""
    torch.manual_seed(0)
    model = GPT(vocab_size=50, d_model=32, num_heads=4, num_layers=2, dropout=0.0).eval()
    a = torch.randint(0, 50, (1, 8))
    b = a.clone()
    b[0, 5:] = (b[0, 5:] + 1) % 50                       # 位置 5 以降だけ書き換える
    with torch.no_grad():
        la, lb = model(a), model(b)
    assert torch.allclose(la[0, :5], lb[0, :5], atol=1e-5)    # 位置 0〜4 は同じ
    assert not torch.allclose(la[0, 5:], lb[0, 5:], atol=1e-5)  # 位置 5〜 は変わる


def test_gpt_can_overfit_a_tiny_sequence():
    """学習の配線が正しいか: 1 本の系列を丸暗記できるはず(損失が大きく下がる)。"""
    torch.manual_seed(0)
    model = GPT(vocab_size=20, d_model=32, num_heads=4, num_layers=2, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    seq = torch.tensor([[1, 5, 3, 7, 2, 9, 4, 8]])
    first = last = None
    for step in range(150):
        logits = model(seq[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 20), seq[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if step == 0 else first
        last = loss.item()
    assert last < first * 0.1


def test_attention_matches_pytorch_reference():
    """√d_k で割る式どおりか、PyTorch 付属の実装と比べる。"""
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8)
    mask = torch.rand(2, 1, 5, 6) > 0.3
    mask[..., 0] = True                                                # 全マスク行は別のテストで見る
    out, _ = ScaledDotProductAttention(dropout=0.0)(q, k, v, mask)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, expected, atol=1e-5)


def test_fully_masked_row_gives_zero_and_finite_gradients():
    """見てよい位置が 1 つも無い行は重み 0。NaN を出さず、勾配にも NaN を流さない。"""
    torch.manual_seed(0)
    x = torch.randn(2, 1, 3, 4, requires_grad=True)
    mask = torch.ones(2, 1, 1, 3, dtype=torch.bool)
    mask[1] = False                                                    # 2 行目のサンプルは全部 PAD
    out, w = ScaledDotProductAttention(dropout=0.0)(x, x, x, mask)
    assert torch.allclose(w[0].sum(-1), torch.ones(1, 3), atol=1e-5)   # 普通の行は従来どおり
    assert torch.all(w[1] == 0) and torch.all(out[1] == 0)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_gpt_weight_tying_survives_an_optimizer_step():
    torch.manual_seed(0)
    model = GPT(vocab_size=30, d_model=16, num_heads=2, num_layers=1, d_ff=32)
    assert model.output_head.weight is model.token_embedding.weight
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.tensor([[1, 5, 6]])).sum().backward()
    opt.step()
    assert torch.equal(model.output_head.weight, model.token_embedding.weight)
