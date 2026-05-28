"""
models/bert.py — BERT スタイルの双方向エンコーダを用いたテキスト分類モデル

【BERT とは?】
Bidirectional Encoder Representations from Transformers の略。
原論文: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
       (Devlin et al., 2019)

【GPT との違い】
GPT (Decoder-only):  左から右への一方向 Attention（因果マスクで未来を遮断）
BERT (Encoder-only): 全方向の双方向 Attention（左右両方のトークンを参照可能）

→ GPT は「生成」に向く（未来が見えないので次トークンを予測できる）
→ BERT は「理解」に向く（文脈全体を参照できるので分類・抽出に適する）

【[CLS] トークンの役割】
BERT では先頭に [CLS]（Classification）トークンを追加する。
このトークンは他の全トークンと Attention を行うため、
最終的に「系列全体の意味を集約した表現」になる（と期待されている）。
→ この [CLS] 表現を分類ヘッドに渡すことで、テキスト全体の分類を行う。
"""

import torch.nn as nn
from torch import Tensor
from transformer.encoder import Encoder


class BERTClassifier(nn.Module):
    """
    BERT ベースのテキスト分類器。

    【双方向 Attention のイメージ】
    GPT:  "The bank [MASK]" → "bank" は左の "The" だけを参照
    BERT: "The bank [MASK]" → "bank" は左の "The" も右の "[MASK]" も参照

    双方向なので "The bank by the river" と "The bank declined the loan" で
    "bank" の表現が異なるベクトルになる（文脈に応じた埋め込み）。

    【このクラスの設計】
    Encoder-only なので Decoder は使わない。
    入力テキスト → Encoder → [CLS] 表現 → 分類ヘッド → クラス確率
    """

    def __init__(self, vocab_size: int, num_classes: int, d_model: int = 256, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 1024, max_len: int = 512, dropout: float = 0.1):
        """
        Args:
            vocab_size  : 語彙サイズ
            num_classes : 出力クラス数
                          このプロジェクトでは 3 クラス: 0=Negative / 1=Positive / 2=Neutral
            d_model     : 埋め込み次元
            num_heads   : Attention ヘッド数
            num_layers  : Encoder の積み重ね数
                          BERT-Base は 12 層、BERT-Large は 24 層だが、
                          このプロジェクトではデフォルト 2〜6 層を使用。
            d_ff        : FFN 中間次元
            max_len     : 位置符号化の最大系列長
            dropout     : Dropout 率
        """
        super().__init__()
        # Encoder をそのまま使う（BERT のエンコーダ部分に相当）
        # 双方向 Attention は「因果マスクを使わない」だけで Encoder と同じ構成
        self.encoder = Encoder(vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout)

        # 分類ヘッド: [CLS] トークンの表現 (d_model) → クラス確率 (num_classes)
        # 【Tanh を使う理由】
        # 原論文の BERT では "pooler layer" として Linear(d_model, d_model) + Tanh を使う。
        # Tanh は [-1, 1] の範囲に出力を収め、後続の分類器に適した表現を作る。
        # ReLU と異なり負の値も表現でき、中間層として情報損失が少ない。
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),   # BERT の pooler 層に相当
            nn.Tanh(),                      # [-1, 1] に収める活性化関数
            nn.Dropout(dropout),            # 過学習防止
            nn.Linear(d_model, num_classes),  # 最終的なクラス予測
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor = None) -> Tensor:
        """
        BERT 分類器のフォワードパス。

        処理フロー:
            1. input_ids を Encoder に通して各トークンの文脈表現を取得
            2. [CLS] トークン（先頭位置）の表現だけを取り出す
            3. 分類ヘッドに通してクラスロジットを得る

        Args:
            input_ids      : (batch, seq_len) のトークン ID
                             先頭が [CLS] トークン（ID=4）である必要がある
                             → data/dataset.py の SentimentDataset で自動的に付加される
            attention_mask : (batch, seq_len) の Attention マスク
                             有効トークンが 1、PAD が 0
                             None の場合はマスクなし（全トークンを参照する）

        Returns:
            (batch, num_classes) の logit テンソル（softmax 前の生スコア）
            → CrossEntropyLoss に渡して学習する
            → softmax を取ると各クラスの確率になる（generate.py で使用）
        """
        # attention_mask を (batch, 1, 1, seq_len) の形にして Encoder に渡す
        # MultiHeadAttention は (batch, 1, seq_q, seq_k) 形式のマスクを期待するため
        src_mask = None
        if attention_mask is not None:
            # (batch, seq_len) → (batch, 1, 1, seq_len)
            # 1, 1 はそれぞれ num_heads と seq_q のブロードキャスト用ダミー次元
            src_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # Encoder を通して全トークンの文脈表現を取得
        # encoder_output: (batch, seq_len, d_model)
        encoder_output = self.encoder(input_ids, src_mask)

        # [CLS] トークンの表現を取り出す（先頭位置 = インデックス 0）
        # 【なぜ [CLS] が系列全体の意味を持つか?】
        # Self-Attention により [CLS] は全トークンを参照できる。
        # 学習を通じて「系列全体の分類に必要な情報」を集約するように最適化される。
        # （ファインチューニングでこの性質が強化される）
        cls_output = encoder_output[:, 0, :]   # (batch, d_model)

        # 分類ヘッドを通してクラスロジットを計算
        logits = self.classifier(cls_output)   # (batch, num_classes)
        return logits
