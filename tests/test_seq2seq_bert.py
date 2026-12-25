"""Seq2Seq と BERT のテスト(マスクの効き方、終了処理、空入力)。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.bert import BERTClassifier
from models.seq2seq import Seq2SeqSummarizer

CONFIG = dict(d_model=16, num_heads=2, num_layers=2, d_ff=32, max_len=16, dropout=0.0)
SRC = torch.tensor([[5, 6, 7, 8]])
TGT = torch.tensor([[1, 9, 10, 11]])


@pytest.fixture
def seq2seq() -> Seq2SeqSummarizer:
    torch.manual_seed(0)
    return Seq2SeqSummarizer(vocab_size=20, **CONFIG).eval()


@pytest.fixture
def bert() -> BERTClassifier:
    torch.manual_seed(0)
    return BERTClassifier(vocab_size=20, num_classes=3, **CONFIG).eval()


def pad_right(x: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, n), value=0)


# --- Seq2Seq のマスク ---

def test_seq2seq_output_shape(seq2seq):
    assert seq2seq(SRC, TGT).shape == (1, 4, 20)


def test_seq2seq_ignores_source_padding(seq2seq):
    assert torch.allclose(seq2seq(SRC, TGT), seq2seq(pad_right(SRC, 5), TGT), atol=1e-5)


def test_seq2seq_decoder_is_causal(seq2seq):
    changed = TGT.clone()
    changed[0, 2:] = torch.tensor([12, 13])
    a, b = seq2seq(SRC, TGT), seq2seq(SRC, changed)
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-5)
    assert not torch.allclose(a[0, 2:], b[0, 2:], atol=1e-3)


def test_seq2seq_decoder_does_not_attend_to_target_padding(seq2seq):
    """右側の PAD は因果マスクでも隠れるので、途中に PAD を置いて PAD マスク自体を確かめる。"""
    weights = []
    for layer in seq2seq.transformer.decoder.layers:
        layer.self_attn.register_forward_hook(lambda m, i, out: weights.append(out[1]))
    seq2seq(SRC, torch.tensor([[1, 0, 9, 10]]))
    for w in weights:
        assert torch.all(w[..., 1] == 0)                               # PAD(位置 1)は誰も見ない
        assert torch.all(w[0, :, 3, [0, 2, 3]] > 0)                    # 有効な位置は見ている


def test_generate_summary_ignores_source_padding(seq2seq):
    """推論側のマスクも効いているか。出力トークンは偶然一致しうるので、logit で比べる。"""
    def last_logits(src):
        seen = []
        hook = seq2seq.transformer.output_proj.register_forward_hook(lambda m, i, out: seen.append(out))
        seq2seq.generate_summary(src, max_length=3)
        hook.remove()
        return seen[-1]
    assert torch.allclose(last_logits(SRC), last_logits(pad_right(SRC, 5)), atol=1e-5)


# --- Seq2Seq の終了処理・空入力 ---

def test_generate_summary_pads_rows_that_finished_early(seq2seq):
    # 1 行目は長さ 2 で、2 行目は長さ 4 で EOS(2) を出す。それ以外は 7
    def fake_proj(dec):
        want = [2 if dec.size(1) == n else 7 for n in (2, 4)]
        return torch.nn.functional.one_hot(torch.tensor(want), 20).float().unsqueeze(1)
    seq2seq.transformer.output_proj.forward = fake_proj
    out = seq2seq.generate_summary(SRC.repeat(2, 1), max_length=10)
    assert out.tolist() == [[1, 7, 2, 0, 0], [1, 7, 7, 7, 2]]


@pytest.mark.parametrize("src", [torch.zeros(1, 4, dtype=torch.long), torch.tensor([[5, 6], [0, 0]]),
                                 torch.empty(1, 0, dtype=torch.long)])
def test_generate_summary_rejects_empty_source(seq2seq, src):
    with pytest.raises(ValueError, match="空"):
        seq2seq.generate_summary(src)


def test_all_pad_source_in_a_batch_does_not_poison_training(seq2seq):
    """空の原文が 1 件混ざっても、勾配が NaN にならない(以前は全パラメータが NaN になった)。"""
    seq2seq.train()
    logits = seq2seq(torch.tensor([[5, 6, 7], [0, 0, 0]]), TGT.repeat(2, 1))
    logits.pow(2).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in seq2seq.parameters() if p.grad is not None)


# --- BERT ---

def test_bert_ignores_padding(bert):
    ids = torch.tensor([[4, 5, 6]])
    a = bert(ids, torch.ones_like(ids))
    b = bert(pad_right(ids, 4), pad_right(torch.ones_like(ids), 4))
    assert a.shape == (1, 3) and torch.allclose(a, b, atol=1e-5)


def test_bert_is_bidirectional(bert):
    """[CLS](先頭)の表現が、後ろのトークンに左右される = 右側も見ている。"""
    assert not torch.allclose(bert(torch.tensor([[4, 5, 6]])), bert(torch.tensor([[4, 5, 9]])), atol=1e-4)
