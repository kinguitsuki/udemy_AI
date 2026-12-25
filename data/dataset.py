"""
data/dataset.py — 各タスク向け PyTorch Dataset の実装

【Dataset クラスの役割】
PyTorch の `torch.utils.data.Dataset` を継承して:
    __len__()      : データセットのサンプル数を返す
    __getitem__()  : インデックスを受け取り、1 サンプル分のテンソルを返す
の 2 メソッドを実装する。
DataLoader がこれを使ってバッチ処理・シャッフル・並列ロードを行う。

【各タスクの入出力の形式】
TextGenerationDataset (GPT):
    input:  [BOS, t1, t2, ..., t_{n-1}]  ← 1 ステップ前のトークン
    target: [t1,  t2, ..., t_{n-1}, EOS] ← 各位置の「正解の次トークン」

SentimentDataset (BERT):
    input:  [CLS, t1, t2, ..., t_n, PAD, PAD, ...]  ← max_length に揃える
    mask:   [1,   1,  1,  ..., 1,   0,   0,   ...]  ← PAD の位置は 0
    label:  スカラー（0/1/2）

SummarizationDataset (Seq2Seq):
    src:       [t1, t2, ..., t_n]                 ← ソース原文
    tgt_input: [BOS, s1, s2, ..., s_{m-1}]        ← デコーダ入力（正解を 1 つ前に）
    tgt_target:[s1, s2, ..., s_{m-1}, EOS]        ← 各ステップの正解
"""

import torch
from torch import Tensor
from torch.utils.data import Dataset
from .tokenizer import SimpleTokenizer


class TextGenerationDataset(Dataset):
    """
    GPT の学習用データセット（次トークン予測 / 言語モデリング）。

    【1 ステップずらし（オフセット）の仕組み】
    エンコード結果: [BOS, t1, t2, t3, EOS]
    ↓ 分割
    input:  [BOS, t1, t2, t3]   ← ids[:-1]（最後を除く）
    target: [t1,  t2, t3, EOS]  ← ids[1:]（最初を除く）

    これにより「各位置で 1 つ先のトークンを予測する」タスクになる:
        入力 BOS → 正解 t1（文の最初の単語を予測）
        入力 t1  → 正解 t2（次の単語を予測）
        入力 t3  → 正解 EOS（文末を予測）
    """

    def __init__(self, texts: list[str], tokenizer: SimpleTokenizer, max_length: int = 128):
        """
        Args:
            texts      : 学習テキストのリスト
            tokenizer  : トークン化・パディングに使用する SimpleTokenizer
            max_length : 入力・ターゲットの最大系列長
                         実際には max_length+1 トークンで取得してから分割する
        """
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = []

        for text in texts:
            # max_length+1 で取得する理由: 分割後に両方が max_length になるため
            #   ids[:-1] の長さ = max_length
            #   ids[1:]  の長さ = max_length
            ids = tokenizer.encode(text, add_bos=True, add_eos=True, max_length=max_length + 1)
            # 最低 2 トークン（BOS + 1 単語）必要（でないとペアが作れない）
            if len(ids) >= 2:
                self.samples.append(ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """
        1 サンプルの (input_ids, target_ids) ペアを返す。

        Returns:
            input_ids  : (max_length,) — [BOS, t1, t2, ..., t_{n-1}]
            target_ids : (max_length,) — [t1, t2, ..., t_{n-1}, EOS]
        """
        ids = self.samples[idx]

        # [:-1] = 最後を除く（"入力"）
        # [1:]  = 最初を除く（"正解"）
        input_ids  = ids[:-1]   # [BOS, t1, t2, ..., t_{n-1}]
        target_ids = ids[1:]    # [t1,  t2, ..., t_{n-1}, EOS]

        # max_length に揃えるためパディング
        # GPT では Attention Mask を使わないため _ で捨てる
        # （因果マスクで PAD 位置への注意は別途制御する）
        padded_input,  _ = self.tokenizer.pad(input_ids,  self.max_length)
        padded_target, _ = self.tokenizer.pad(target_ids, self.max_length)

        return (
            torch.tensor(padded_input,  dtype=torch.long),
            torch.tensor(padded_target, dtype=torch.long),
        )


class SentimentDataset(Dataset):
    """
    BERT 分類器の学習用データセット（感情分析）。

    【[CLS] トークンの付加】
    BERT では先頭に [CLS] トークンを付加する慣習がある。
    Encoder の Self-Attention により [CLS] は全トークンの情報を集約するため、
    その最終表現を分類に使用する。

    例:
        入力テキスト: "this movie was wonderful"
        エンコード後: [CLS, "this", "movie", "was", "wonderful", PAD, PAD, ...]
        ラベル: 1 (Positive)
    """

    def __init__(self, texts: list[str], labels: list[int], tokenizer: SimpleTokenizer, max_length: int = 128):
        """
        Args:
            texts      : 入力テキストのリスト
            labels     : 各テキストの感情ラベルのリスト
                         0=Negative, 1=Positive, 2=Neutral
                         texts と同じ順序・同じ長さ
            tokenizer  : トークン化・パディングに使用する SimpleTokenizer
            max_length : 最大系列長（[CLS] トークンを含む）
        """
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = []

        for text, label in zip(texts, labels):
            # add_cls=True で先頭に [CLS] トークンを付加
            ids = tokenizer.encode(text, add_cls=True, max_length=max_length)
            # pad() で max_length に揃え、Attention Mask も取得
            padded_ids, attention_mask = tokenizer.pad(ids, max_length)
            self.samples.append((padded_ids, attention_mask, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """
        1 サンプルの (input_ids, attention_mask, label) を返す。

        Returns:
            input_ids      : (max_length,) — [CLS, t1, t2, ..., PAD, ...]
            attention_mask : (max_length,) — [1, 1, 1, ..., 0, ...]
            label          : スカラー（0/1/2 の感情ラベル）
        """
        input_ids, attention_mask, label = self.samples[idx]
        return (
            torch.tensor(input_ids,      dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(label,          dtype=torch.long),
        )


class SummarizationDataset(Dataset):
    """
    Seq2Seq 要約モデルの学習用データセット。

    【Teacher Forcing 用のデータ配置】
    tgt_ids_full = [BOS, s1, s2, s3, EOS]  （要約文 + 特殊トークン）
    ↓ 分割
    tgt_input  = [BOS, s1, s2, s3]   ← ids[:-1]  デコーダへの入力
    tgt_target = [s1, s2, s3, EOS]   ← ids[1:]   各ステップの正解

    デコーダは tgt_input を見ながら tgt_target を予測するよう学習する。
    つまり「BOS を入力して s1 を予測」「s1 を入力して s2 を予測」...
    という教師あり学習を全位置で同時に行う（バッチ効率が高い）。

    ソーステキストには特殊トークン（BOS/CLS等）を付加しない理由:
    エンコーダは文全体を入力として受け取るだけなので、
    文頭・文末の特殊トークンは必須ではない（学習データ次第）。
    """

    def __init__(self, src_texts: list[str], tgt_texts: list[str], tokenizer: SimpleTokenizer,
                 src_max_length: int = 256, tgt_max_length: int = 128):
        """
        Args:
            src_texts      : 原文（要約対象）のリスト
            tgt_texts      : 要約文のリスト（src_texts と同じ順序）
            tokenizer      : トークン化・パディングに使用する SimpleTokenizer
            src_max_length : ソース系列の最大長（原文は長いため大きめに設定）
            tgt_max_length : ターゲット系列の最大長（要約は短いため小さめ）
        """
        self.tokenizer      = tokenizer
        self.src_max_length = src_max_length
        self.tgt_max_length = tgt_max_length
        self.samples        = []

        for i, (src_text, tgt_text) in enumerate(zip(src_texts, tgt_texts)):
            # ソース: 特殊トークンなし（エンコーダは素のテキストを処理するだけ）
            src_ids = tokenizer.encode(src_text, max_length=src_max_length)
            if not src_ids:
                raise ValueError(f"原文が空です(サンプル {i}): {src_text!r}")

            # ターゲット: BOS と EOS を両端に付加
            # tgt_max_length+1 で取得して分割後に tgt_max_length になるようにする
            tgt_ids_full = tokenizer.encode(tgt_text, add_bos=True, add_eos=True,
                                            max_length=tgt_max_length + 1)

            # BOS + 最低 1 トークンないとペアを作れないのでスキップ
            if len(tgt_ids_full) < 2:
                continue

            # 1 ステップずらしてデコーダの入力と正解を作成
            tgt_input  = tgt_ids_full[:-1]   # [BOS, s1, s2, ..., s_{m-1}]
            tgt_target = tgt_ids_full[1:]    # [s1, s2, ..., s_{m-1}, EOS]

            # パディング（Attention Mask は Seq2Seq では明示的に使わないため _ で捨てる）
            # Seq2Seq では Transformer.make_padding_mask() が src から自動生成する
            src_padded,        _ = tokenizer.pad(src_ids,    src_max_length)
            tgt_input_padded,  _ = tokenizer.pad(tgt_input,  tgt_max_length)
            tgt_target_padded, _ = tokenizer.pad(tgt_target, tgt_max_length)

            self.samples.append((src_padded, tgt_input_padded, tgt_target_padded))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """
        1 サンプルの (src, tgt_input, tgt_target) を返す。

        Returns:
            src        : (src_max_length,) ソーストークン ID（エンコーダ入力）
            tgt_input  : (tgt_max_length,) デコーダ入力 [BOS〜EOS 除く]
            tgt_target : (tgt_max_length,) デコーダ正解 [BOS 除く〜EOS]
        """
        src, tgt_input, tgt_target = self.samples[idx]
        return (
            torch.tensor(src,        dtype=torch.long),
            torch.tensor(tgt_input,  dtype=torch.long),
            torch.tensor(tgt_target, dtype=torch.long),
        )
