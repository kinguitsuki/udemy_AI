"""
transformer/positional_encoding.py — 位置符号化（Positional Encoding）の実装

【なぜ位置符号化が必要か?】
Transformer は RNN と異なり、トークンを「順番に」処理しない。
全トークンを並列で処理するため、「このトークンが何番目か」という情報が
Attention だけでは得られない。
→ 位置情報を埋め込みベクトルに明示的に「加算」することで補完する。

【サイン・コサイン関数を選ぶ理由】
1. 学習パラメータなしに任意長の位置を表現できる（= 学習データより長い系列にも対応可能）
2. PE(pos + k) を PE(pos) の線形変換で表せるため、相対位置関係が内積から計算できる
   （三角関数の加法定理: sin(a+b) = sin(a)cos(b) + cos(a)sin(b) を利用）
3. 絶対位置の大小が滑らかに表現される
"""

import math
import torch
import torch.nn as nn
from torch import Tensor


class PositionalEncoding(nn.Module):
    """
    固定（学習不要）のサイン・コサイン位置符号化。

    【計算式】
        PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
        PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )

    偶数インデックスに sin、奇数インデックスに cos を使うことで
    各位置が一意なベクトルで表現される。

    【周波数について】
    - i=0 のとき: 波長 = 2π（非常に速い変化、近接位置を区別）
    - i=d_model/2 のとき: 波長 = 2π × 10000（非常に遅い変化、遠距離の位置関係）
    → 異なる周波数の組み合わせで「各位置に固有の指紋」を作る（バイナリ数字に似た考え方）
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model : 埋め込み次元。埋め込みベクトルと同じ次元でないと加算できない。
            max_len : 事前計算する位置の最大数。
                      モデルが扱える最大系列長に合わせて設定する。
                      必要な分だけスライスして使うため、大きく設定しても無駄は少ない。
            dropout : 位置符号化加算後の Dropout 率。
                      過学習防止と正則化のために適用する。
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # (max_len, d_model) のゼロ行列を用意し、位置符号化の値で埋める
        pe = torch.zeros(max_len, d_model)

        # position: (max_len, 1) — 各行が位置インデックス 0, 1, 2, ..., max_len-1
        # unsqueeze(1) でブロードキャスト用に列方向に次元を追加
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: 10000^(2i/d_model) の逆数（周波数）を各次元について計算
        # 【なぜ exp(log(...)) の形を使うのか?】
        # 直接 10000^(2i/d_model) を計算すると d_model が大きい場合に数値が巨大になるが、
        # exp(-log(10000) × 2i/d_model) = 10000^(-2i/d_model) と変形することで数値安定性が上がる
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )

        # 偶数インデックスに sin、奇数インデックスに cos を適用
        # 0::2 = 0, 2, 4, ... (偶数インデックス)
        # 1::2 = 1, 3, 5, ... (奇数インデックス)
        pe[:, 0::2] = torch.sin(position * div_term)   # 偶数次元
        pe[:, 1::2] = torch.cos(position * div_term)   # 奇数次元

        # バッチ次元を追加: (max_len, d_model) → (1, max_len, d_model)
        # これにより (batch, seq_len, d_model) の埋め込みにブロードキャストで加算できる
        pe = pe.unsqueeze(0)

        # register_buffer の利点:
        #   1. model.parameters() には含まれない（学習されない）
        #   2. model.state_dict() には含まれる（保存・読み込み可能）
        #   3. model.to(device) で自動的にデバイス転送される
        # ← これら3つが揃うのが nn.Parameter と通常テンソルの中間的な位置づけ
        self.register_buffer('pe', pe)

    def forward(self, x: Tensor) -> Tensor:
        """
        入力埋め込みに位置符号化を加算する。

        【スケールについて】
        PE の値は [-1, 1]（RMS は 1/√2 ≈ 0.71）で、ここでは大きさを調整しない。
        埋め込み側は、Encoder/Decoder/GPT の forward で √d_model 倍してから渡される。
        その結果が PE と同じくらいの大きさになるかは、Embedding の初期化による
        （encoder.py のコメントを参照）。

        Args:
            x: (batch, seq_len, d_model) の埋め込みテンソル

        Returns:
            位置情報を加算した (batch, seq_len, d_model) のテンソル
        """
        # x.size(1) = 現在の系列長。これで事前計算済みの PE から必要な分だけスライスする。
        # これにより学習時より長い系列にも（max_len の範囲で）対応できる。
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
