"""
transformer/decoder.py — Transformer デコーダの実装

【デコーダの役割】
エンコーダの出力（memory）を参照しながら、
出力トークンを 1 つずつ自己回帰的に生成する。
例: 要約タスクでは「原文の表現 (memory)」を見ながら「要約文のトークン」を順番に生成する。

【自己回帰（Autoregressive）とは?】
「過去に自分が生成したトークンを入力にして次のトークンを予測する」という手法。
  ステップ1: [BOS] → 「neural」を生成
  ステップ2: [BOS, neural] → 「network」を生成
  ステップ3: [BOS, neural, network] → 「achieves」を生成
  ...
  EOS が出るまで繰り返す。

構成:
  DecoderLayer : Masked Self-Attention + Cross-Attention + FeedForward の 1 ブロック
  Decoder      : 埋め込み + 位置符号化 + DecoderLayer × N の積み重ね
"""

import torch.nn as nn
from torch import Tensor
from .attention import MultiHeadAttention
from .encoder import FeedForward
from .positional_encoding import PositionalEncoding


class DecoderLayer(nn.Module):
    """
    Transformer デコーダの 1 ブロック。

    3 つのサブレイヤで構成される:
      1. Masked Self-Attention  : 出力トークン間の依存関係を学習（ただし未来は見えない）
      2. Cross-Attention        : エンコーダ出力（memory）をキー・バリューとして参照
      3. FeedForward            : 位置ごとの非線形変換

    各サブレイヤの後に残差接続と Layer Normalization を適用する（Post-norm スタイル）。

    【Masked Self-Attention とは?】
    Decoder が学習時に「カンニング」をしないための仕組み。
    学習時は正解系列を一度に渡すが、各位置が未来の正解トークンを見てしまうと
    「答えを見て解く」ことになり、推論時に使えなくなる。
    → 因果マスク（下三角行列）で上三角部分を -inf にして未来を遮断する。

    【Cross-Attention とは?】
    Decoder がエンコーダの情報を参照するためのメカニズム。
    Query はデコーダの現在の状態（「今どんな単語を生成しようとしているか」）
    Key・Value はエンコーダ出力（「原文のどの部分が関連するか」）
    → Decoder の各位置が原文全体を参照して「どこを翻訳/要約するか」を決める。
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model   : 埋め込み次元
            num_heads : Attention ヘッド数
            d_ff      : FFN 中間次元
            dropout   : Dropout 率（各 Add&Norm の前に適用）
        """
        super().__init__()
        # (1) Masked Self-Attention: Decoder 内の自己注意（因果マスク付き）
        self.self_attn  = MultiHeadAttention(d_model, num_heads, dropout)
        # (2) Cross-Attention: エンコーダ出力を参照する注意機構
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # (3) Position-wise FFN: 各トークンの非線形変換
        self.ffn        = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)   # Masked Self-Attn の後
        self.norm2      = nn.LayerNorm(d_model)   # Cross-Attn の後
        self.norm3      = nn.LayerNorm(d_model)   # FFN の後
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x: Tensor, memory: Tensor, tgt_mask: Tensor = None, src_mask: Tensor = None) -> Tensor:
        """
        Args:
            x        : デコーダへの入力 (batch, tgt_len, d_model)
                       学習時: Teacher Forcing で 1 ずらした正解トークン列
                       推論時: 今まで生成したトークン列
            memory   : エンコーダの出力 (batch, src_len, d_model)
                       これがエンコーダからデコーダへ「情報を渡す橋」となる
            tgt_mask : デコーダ用マスク（因果マスク & パディングマスクの AND）
                       形状: (batch, 1, tgt_len, tgt_len) または None
            src_mask : エンコーダ側のパディングマスク（Cross-Attention で使用）
                       形状: (batch, 1, 1, src_len) または None

        Returns:
            (batch, tgt_len, d_model)
        """
        # (1) Masked Self-Attention
        # Query=x, Key=x, Value=x で自己参照（ただし未来は見えない）
        # 学習時: 「この位置の単語を生成するとき、過去の正解トークンをどう参照するか」を学ぶ
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # (2) Cross-Attention
        # Query=Decoder の現在の状態, Key=memory, Value=memory
        # 「今生成しようとしているトークン（Q）は、原文のどの部分（K/V）に対応するか?」を学ぶ
        # これが翻訳・要約の核心: Decoder が Encoder の情報を選択的に取り込む
        cross_output, _ = self.cross_attn(x, memory, memory, src_mask)
        x = self.norm2(x + self.dropout(cross_output))

        # (3) FFN: 取り込んだ情報を非線形変換して最終表現を整える
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


class Decoder(nn.Module):
    """
    Transformer デコーダ全体。

    ターゲット系列を受け取り、エンコーダの出力 (memory) を参照しながら
    各ステップの隠れ表現を生成する。最終的に出力ヘッドで語彙分布に変換される。

    【学習時と推論時の違い】
    学習時:
        全トークンを一度に入力し、Teacher Forcing で効率的に学習する。
        因果マスクで「各位置が未来を見ない」ことを保証する。
    推論時（generate_summary など）:
        BOS から始めて 1 トークンずつ生成し、生成済み系列を次の入力に追加していく。
        Encoder は 1 回だけ実行し、memory を使い回すことで効率化する。
    """

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers: int, d_ff: int,
                 max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            vocab_size : ターゲット語彙サイズ
            d_model    : 埋め込み次元
            num_heads  : Attention ヘッド数
            num_layers : DecoderLayer の積み重ね数
            d_ff       : FFN 中間次元
            max_len    : 位置符号化の最大系列長
            dropout    : Dropout 率
        """
        super().__init__()
        self.embedding    = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers       = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        # Encoder と同じく √d_model を掛ける（大きさの関係は encoder.py のコメントを参照）
        self.scale = d_model ** 0.5

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor = None, src_mask: Tensor = None) -> Tensor:
        """
        Args:
            tgt      : ターゲットトークン ID (batch, tgt_len)
                       学習時: [BOS, t1, t2, ...] （EOS を除いた入力）
                       推論時: 現在までの生成済みトークン列
            memory   : エンコーダ出力 (batch, src_len, d_model)
            tgt_mask : デコーダ用マスク（因果 & パディング）
            src_mask : エンコーダ側パディングマスク

        Returns:
            (batch, tgt_len, d_model) のデコーダ出力
            → この後に output_proj (Linear) で (batch, tgt_len, vocab_size) に変換される
        """
        x = self.embedding(tgt) * self.scale
        x = self.pos_encoding(x)

        # 各 DecoderLayer を順に通して表現を洗練させる
        # memory は全層で同じエンコーダ出力を参照する（各層の Cross-Attention が異なる側面を参照）
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, src_mask)
        return x
