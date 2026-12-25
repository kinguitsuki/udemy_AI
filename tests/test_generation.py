"""GPT.generate() と generate.py(チェックポイントの読み込み・推論)のテスト。"""
import pickle
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import generate
from data.tokenizer import SimpleTokenizer
from models.bert import BERTClassifier
from models.gpt import GPT
from models.seq2seq import Seq2SeqSummarizer

CPU = torch.device("cpu")


def small_gpt(vocab_size: int = 10, max_len: int = 8) -> GPT:
    torch.manual_seed(0)
    return GPT(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, d_ff=32, max_len=max_len)


def fix_logits(model: GPT, logits_fn) -> None:
    """forward を差し替え、最後の位置の logit を logits_fn(input_ids) → (batch, vocab) に固定する。"""
    model.forward = lambda ids: logits_fn(ids).unsqueeze(1)


# --- 文脈長・EOS・温度 ---

def test_generate_beyond_max_len_uses_the_last_tokens():
    model = small_gpt(max_len=8)
    prompt = torch.tensor([[1, 5, 6, 7, 8, 9]])
    out = model.generate(prompt, max_new_tokens=10, temperature=0, eos_idx=None)
    assert out.shape == (1, 16) and torch.equal(out[:, :6], prompt)
    with torch.no_grad():
        expected = model(out[:, 7:15])[0, -1].argmax()                 # 直近 8 トークンから予測した値
    assert out[0, 15] == expected


def test_generate_stops_at_eos_and_pads_finished_rows():
    model = small_gpt()
    # 1 行目は長さ 3 で、2 行目は長さ 5 で EOS(2) を出す。それ以外は 7
    def logits(ids):
        want = [2 if ids.size(1) == n else 7 for n in (3, 5)]
        return torch.nn.functional.one_hot(torch.tensor(want), 10).float() * 10
    fix_logits(model, logits)
    prompt = torch.tensor([[1, 5], [1, 5]])
    out = model.generate(prompt, max_new_tokens=20, temperature=0)
    assert out.tolist() == [[1, 5, 7, 2, 0, 0], [1, 5, 7, 7, 7, 2]]
    out = model.generate(prompt, max_new_tokens=5, temperature=0, eos_idx=None)
    assert out.shape == (2, 7)                                         # eos_idx=None なら止まらない


def test_temperature_zero_is_argmax():
    model = small_gpt()
    fix_logits(model, lambda ids: torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.1, 0.9, 0.0, 0.0, 0.0, 0.0]]))
    out = model.generate(torch.tensor([[1]]), max_new_tokens=20, temperature=0)
    assert out[0, 1:].tolist() == [4] * 20


@pytest.mark.parametrize("kwargs", [
    {"temperature": -1.0}, {"temperature": float("nan")}, {"temperature": float("inf")},
    {"top_k": -1}, {"top_p": -0.1}, {"top_p": 1.5},
])
def test_generate_rejects_out_of_range_sampling_arguments(kwargs):
    with pytest.raises(ValueError):
        small_gpt().generate(torch.tensor([[1, 5]]), max_new_tokens=1, **kwargs)


def test_generate_rejects_empty_input():
    with pytest.raises(ValueError):
        small_gpt().generate(torch.empty(1, 0, dtype=torch.long), max_new_tokens=1)


# --- top-k / top-p ---

def sampled_tokens(**kwargs) -> set[int]:
    """確率 [0.5, 0.3, 0.15, 0.05](トークン 3,4,5,6)から 300 回引いて、出たトークンの集合を返す。"""
    model = small_gpt(vocab_size=7)
    probs = torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.3, 0.15, 0.05]])
    fix_logits(model, lambda ids: probs.log().expand(ids.size(0), -1))
    torch.manual_seed(0)
    out = model.generate(torch.ones(300, 1, dtype=torch.long), max_new_tokens=1, **kwargs)
    return set(out[:, 1].tolist())


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    assert sampled_tokens(top_k=0, top_p=1.0) == {3, 4, 5, 6}
    assert sampled_tokens(top_k=0, top_p=0.7) == {3, 4}                # 0.5 では足りず、0.8 で 0.7 を超える
    assert sampled_tokens(top_k=0, top_p=0.4) == {3}                   # 1 位だけで超えても、1 位は残る


def test_top_k_keeps_only_k_tokens():
    assert sampled_tokens(top_k=2, top_p=1.0) == {3, 4}


# --- チェックポイント ---

@pytest.fixture
def tokenizer() -> SimpleTokenizer:
    tok = SimpleTokenizer()
    tok.build_vocab(["the quick brown fox", "café déjà vu"])
    return tok


ARGS = {"task": "generation", "d_model": 16, "num_heads": 2, "num_layers": 1, "max_length": 8}


def test_checkpoint_round_trip(tmp_path, tokenizer):
    model = generate.build_model_from_args("generation", tokenizer, ARGS)
    path = tmp_path / "ok.pt"
    torch.save({"model_state": model.state_dict(), "tokenizer": tokenizer.to_dict(), "args": ARGS}, path)
    state, restored, args = generate.load_checkpoint(str(path), CPU)
    assert restored.token2id == tokenizer.token2id and restored.id2token == tokenizer.id2token
    assert restored.vocab_size == tokenizer.vocab_size and args == ARGS
    generate.build_model_from_args("generation", restored, args).load_state_dict(state)


class Malicious:
    """読み込むだけでコードが動く pickle の例(ここでは印のファイルを作るだけ)。"""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


@pytest.mark.parametrize("wrap", [pickle.dumps, lambda obj: obj], ids=["旧形式のバイト列", "直接埋め込み"])
def test_loading_never_executes_code_from_the_checkpoint(tmp_path, wrap):
    marker, path = tmp_path / "executed", tmp_path / "bad.pt"
    torch.save({"model_state": {}, "tokenizer": wrap(Malicious(marker)), "args": {}}, path)
    with pytest.raises(ValueError):
        generate.load_checkpoint(str(path), CPU)
    assert not marker.exists()


def test_old_pickle_checkpoint_is_rejected_with_a_clear_message(tmp_path, tokenizer):
    path = tmp_path / "old.pt"
    torch.save({"model_state": {}, "tokenizer": pickle.dumps(tokenizer), "args": ARGS}, path)
    with pytest.raises(ValueError, match="古い形式"):
        generate.load_checkpoint(str(path), CPU)


# --- 推論関数 ---

def test_run_generation_handles_prompts_longer_than_the_context(tokenizer):
    model = small_gpt(vocab_size=tokenizer.vocab_size, max_len=8)
    text = generate.run_generation(model, tokenizer, "the quick brown fox " * 4, CPU, max_new_tokens=5)
    assert text.startswith("the quick brown fox the quick")


def test_run_sentiment_returns_a_label_and_confidence(tokenizer):
    torch.manual_seed(0)
    model = BERTClassifier(tokenizer.vocab_size, 3, d_model=16, num_heads=2, num_layers=1, d_ff=32, max_len=8)
    label, rest = generate.run_sentiment(model, tokenizer, "the fox", CPU, max_length=8).split(" ", 1)
    assert label in generate.SENTIMENT_LABELS.values() and rest.startswith("(confidence: ")


def test_run_summarization_rejects_empty_text(tokenizer):
    model = Seq2SeqSummarizer(tokenizer.vocab_size, d_model=16, num_heads=2, num_layers=1, d_ff=32, max_len=8)
    assert isinstance(generate.run_summarization(model, tokenizer, "the fox", CPU, max_length=8), str)
    with pytest.raises(ValueError, match="空"):
        generate.run_summarization(model, tokenizer, "   ", CPU, max_length=8)
