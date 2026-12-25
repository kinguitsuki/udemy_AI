"""
transformer/encoder.py — Transformer エンコーダの実装

【エンコーダの役割】
入力トークン列を受け取り、各トークンの「文脈を加味した表現」に変換する。
例: "bank" という単語は「銀行」にも「川岸」にも使われるが、
    周辺の単語（文脈）を参照することで、どちらの意味かをベクトル表現に反映する。

構成:
  FeedForward  : Position-wise Feed-Forward ネットワーク（2 層の線形変換 + GELU）
  EncoderLayer : Self-Attention + FeedForward に残差接続・Layer Norm を加えた 1 ブロック
  Encoder      : 埋め込み + 位置符号化 + EncoderLayer × N の積み重ね
"""

import torch.nn as nn
from torch import Tensor
from .attention import MultiHeadAttention
from .positional_encoding import PositionalEncoding


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (FFN)。

    【Attention との役割分担】
    - Self-Attention : 「どのトークンとどのトークンが関係するか」（トークン間の関係）
    - FeedForward   : 「そのトークンの表現をどう変換するか」（各トークンの非線形変換）
    Attention が「情報の集め方」なら、FFN は「集めた情報の処理方法」。

    【なぜ中間層を d_model の 4 倍にするのか?】
    原論文（Vaswani et al., 2017）での設定（d_model=512 → d_ff=2048）。
    中間次元を大きくすることで「より複雑な変換」を学習できる。
    実験的に 4 倍が良いとされているが、3 倍や 8 倍なども使われる。
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model : 入出力次元（埋め込み次元と同じ）
            d_ff    : 中間層の次元（慣例的に d_model の 4 倍）
            dropout : 中間層後の Dropout 率
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            # GELU 活性化関数を選ぶ理由:
            #   ReLU は x<0 で勾配=0（死んだニューロン問題）
            #   GELU は x<0 でも小さな勾配があり、情報が完全に遮断されない。
            #   また、正規分布への確率的ゲーティングという解釈もある。
            #   BERT や GPT-2 以降で広く採用されている。
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            # 注: ここには Dropout も Layer Norm もない。
            # 後続の EncoderLayer で残差接続 + Layer Norm が適用される。
        )

    def forward(self, x: Tensor) -> Tensor:
        # 入力 (batch, seq_len, d_model) → 出力 (batch, seq_len, d_model)
        # 各トークンに対して同じ重みで独立に変換（"position-wise"の意味）
        return self.net(x)


class EncoderLayer(nn.Module):
    """
    Transformer エンコーダの 1 ブロック。

    処理順序（Post-norm スタイル = 原論文に忠実）:
        Self-Attention → Add & Norm → FeedForward → Add & Norm

    【残差接続（Add = skip connection）の意義】
    入力 x をそのまま出力に加算することで:
    1. 勾配が直接流れる経路ができる（深いネットワークでも勾配消失しにくい）
    2. 各層が「変換の差分」だけを学習すれば良くなる（恒等関数が学習しやすい）
    → ResNet（CNN）でも同様のテクニックが用いられている。

    【Post-norm vs Pre-norm】
    Post-norm (本クラス): LayerNorm(x + sublayer(x))
        → 原論文の設定。層が浅い場合は安定。
    Pre-norm (GPT が採用): x + sublayer(LayerNorm(x))
        → Warmup なしでも学習が安定しやすい。深いモデルで有利。
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model    : 埋め込み次元
            num_heads  : Multi-Head Attention のヘッド数
            d_ff       : FFN 中間次元
            dropout    : Dropout 率（Attention 重みと残差接続後の両方に適用）
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn       = FeedForward(d_model, d_ff, dropout)
        # Layer Normalization: 各サンプルの特徴量次元に沿って正規化する
        # バッチ正規化（BatchNorm）と異なり、バッチサイズに依存しない
        self.norm1     = nn.LayerNorm(d_model)   # Self-Attention の後
        self.norm2     = nn.LayerNorm(d_model)   # FFN の後
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        """
        Args:
            x    : (batch, seq_len, d_model)
            mask : パディングマスク (batch, 1, 1, seq_len)
                   PAD トークンへの Attention を禁止するために使用

        Returns:
            (batch, seq_len, d_model) — 同じ形状で文脈情報が更新されたテンソル
        """
        # サブレイヤ1: Self-Attention（各トークンが全トークンを参照する）
        # Encoder は双方向なので因果マスクは使わない（PAD マスクのみ）
        attn_output, _ = self.self_attn(x, x, x, mask)
        # Post-norm: 残差接続 → Dropout → Layer Normalization
        # Dropout は残差への「ノイズ」として正則化効果を持つ
        x = self.norm1(x + self.dropout(attn_output))

        # サブレイヤ2: Position-wise FFN（各トークンを独立に変換）
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class Encoder(nn.Module):
    """
    Transformer エンコーダ全体。

    【全体の処理フロー】
    token IDs (整数列)
      → Embedding (整数→ベクトル)
      → スケーリング (× √d_model)
      → Positional Encoding (+位置ベクトル)
      → EncoderLayer × num_layers
      → (batch, seq_len, d_model) の隠れ表現（memory）

    この出力は:
    - Decoder の Cross-Attention に渡される（Seq2Seq タスク）
    - 分類ヘッドに渡される（BERT/分類タスク）
    """

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers: int, d_ff: int,
                 max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            vocab_size : 語彙サイズ（Embedding の行数 = 扱えるトークンの種類数）
            d_model    : 埋め込み次元（各トークンを何次元のベクトルで表すか）
            num_heads  : Attention ヘッド数（d_model の約数である必要がある）
            num_layers : EncoderLayer の積み重ね数（深さ）。
                         層が多いほど抽象的な特徴を学習できるが、計算コストも増える。
            d_ff       : FFN 中間次元（通常 d_model × 4）
            max_len    : 位置符号化の最大系列長
            dropout    : Dropout 率
        """
        super().__init__()
        # Embedding: トークン ID (整数) を d_model 次元のベクトルに変換する
        # vocab_size × d_model の重み行列で、ID をインデックスとして該当行を取り出す
        self.embedding    = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        # ModuleList: サブモジュールのリストを PyTorch に認識させる
        # 通常の Python リストでは parameters() に含まれない
        self.layers       = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        # 埋め込みスケーリング係数: √d_model
        # 原論文 Section 3.4 に合わせて掛けている（論文は理由を書いていない）。
        # 【PE との大きさの関係は、Embedding の初期化で変わる】
        # Positional Encoding の RMS は 1/√2 ≈ 0.71。d_model=128 (√d_model ≈ 11.3) のとき:
        #   - nn.Embedding の既定 N(0, 1)（BERTClassifier はこれ）
        #       → 掛けると標準偏差 ≈ 11.3。PE よりずっと大きく、「揃う」わけではない
        #   - Xavier 一様分布（Transformer = Seq2Seq はこれで上書き）
        #       → 標準偏差 √(2/(vocab+d_model)) が小さいので、掛けると PE に近い大きさになる
        #         （vocab=128 なら 0.088 → 1.0）
        self.scale = d_model ** 0.5

    def forward(self, src: Tensor, mask: Tensor = None) -> Tensor:
        """
        Args:
            src  : (batch, seq_len) のトークン ID テンソル
            mask : パディングマスク (batch, 1, 1, seq_len)
                   Transformer.make_padding_mask() で生成する

        Returns:
            (batch, seq_len, d_model) のエンコーダ出力（文脈を加味した各トークンの表現）
        """
        # ステップ1: トークン ID → 埋め込みベクトル → スケーリング
        x = self.embedding(src) * self.scale

        # ステップ2: 位置情報の加算
        x = self.pos_encoding(x)

        # ステップ3: num_layers 個の EncoderLayer を順に通して表現を精緻化
        # 各層で Self-Attention + FFN を繰り返すことで
        # 徐々に深い（抽象的な）文脈表現が得られる
        for layer in self.layers:
            x = layer(x, mask)
        return x
