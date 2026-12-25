"""トークナイザと Dataset のテスト。"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import SentimentDataset, SummarizationDataset, TextGenerationDataset
from data.tokenizer import SimpleTokenizer

TEXT = "the quick brown fox"


@pytest.fixture
def tok() -> SimpleTokenizer:
    t = SimpleTokenizer()
    t.build_vocab([TEXT])
    return t


@pytest.mark.parametrize("text, expected", [
    ("Hello, world!", ["hello", ",", "world", "!"]),
    ("It's great.", ["it", "'", "s", "great", "."]),
    ("abc123", ["abc", "123"]),
    ("Café_1", ["café", "_", "1"]),
    ("cafe\u0301", ["café"]),                                          # e + 結合アクセント → é に揃える
    ("日本語 テスト", ["日本語", "テスト"]),
])
def test_tokenize(tok, text, expected):
    assert tok._tokenize(text) == expected


def test_tokenize_drops_only_whitespace(tok):
    text = "naïve snake_case x² 50% Ünï — 終わり\t😀"
    assert "".join(tok._tokenize(text)) == "".join(text.lower().split())


def test_encode_decode_round_trip_and_unknown_words(tok):
    ids = tok.encode(TEXT, add_bos=True, add_eos=True)
    assert ids[0] == 1 and ids[-1] == 2 and tok.decode(ids) == TEXT
    assert tok.encode("the zebra") == [tok.token2id["the"], 3]         # 語彙に無い単語は UNK


def test_pad_extends_or_truncates(tok):
    assert tok.pad([5, 6], 4) == ([5, 6, 0, 0], [1, 1, 0, 0])
    assert tok.pad([5, 6, 7], 2) == ([5, 6], [1, 1])


def test_vocab_survives_json(tok):
    restored = SimpleTokenizer.from_dict(json.loads(json.dumps(tok.to_dict())))
    assert restored.encode(TEXT) == tok.encode(TEXT)
    assert restored.decode(tok.encode(TEXT)) == TEXT and restored.vocab_size == tok.vocab_size


def test_broken_vocab_is_rejected(tok):
    with pytest.raises(ValueError):
        SimpleTokenizer.from_dict({"token2id": {**tok.token2id, "<PAD>": 1}})   # 特殊トークンの ID が違う
    with pytest.raises(ValueError):
        SimpleTokenizer.from_dict({"token2id": {**tok.token2id, "extra": 999}})  # 連番でない


def test_text_generation_dataset_shifts_target_by_one(tok):
    words = tok.encode(TEXT)
    x, y = TextGenerationDataset([TEXT], tok, max_length=7)[0]
    assert x.tolist() == [1, *words, 0, 0]
    assert y.tolist() == [*words, 2, 0, 0]


def test_summarization_dataset_shifts_target_by_one(tok):
    src, tgt_in, tgt_out = SummarizationDataset([TEXT], ["quick fox"], tok, 6, 4)[0]
    summary = tok.encode("quick fox")
    assert src.tolist() == [*tok.encode(TEXT), 0, 0]
    assert tgt_in.tolist() == [1, *summary, 0]
    assert tgt_out.tolist() == [*summary, 2, 0]


def test_summarization_dataset_rejects_empty_source(tok):
    with pytest.raises(ValueError, match="サンプル 1"):
        SummarizationDataset([TEXT, "  "], ["fox", "fox"], tok)


def test_sentiment_dataset_adds_cls_and_mask(tok):
    ids, mask, label = SentimentDataset(["the fox"], [2], tok, max_length=5)[0]
    assert ids.tolist() == [4, *tok.encode("the fox"), 0, 0]
    assert mask.tolist() == [1, 1, 1, 0, 0] and label.item() == 2
