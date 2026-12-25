"""
transformer/attention.py — Attention 機構の実装

Attention は「どのトークンにどれだけ注目するか」を動的に計算する仕組み。
辞書検索に例えると：
  Query (Q) = 「何を探しているか」（検索クエリ）
  Key   (K) = 「何について書かれているか」（索引）
  Value (V) = 「実際の内容」（辞書の本文）
  → Q と K の類似度で「どの V を取り出すか」の重みを決める。

クラス一覧:
  ScaledDotProductAttention : Q・K・V からスコアを計算し文脈ベクトルを返す基礎モジュール
  MultiHeadAttention         : 複数ヘッドで並列 Attention を行い情報を統合するモジュール
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ScaledDotProductAttention(nn.Module):
    """
    スケールドドット積アテンション。

    計算式:
        Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) ) * V

    【なぜ sqrt(d_k) で割るのか?】
    d_k 次元の内積は、次元数が増えると値が大きくなりやすい。
    例: d_k=64 の場合、内積の標準偏差は sqrt(64)=8 になる。
    この状態で softmax を取ると、最大値付近だけが 1 に飽和し
    勾配が消えてしまう（Vanishing Gradient）。
    sqrt(d_k) で割って分散を 1 に正規化することでこれを防ぐ。

    【マスクの役割】
    Decoder の Self-Attention では「未来のトークンを見てはいけない」。
    マスク位置に -inf を代入 → softmax で exp(-inf)=0 になり、確率≒0 に。
    """

    def __init__(self, dropout: float = 0.1):
        """
        Args:
            dropout: アテンション重みに適用する Dropout 率。
                     訓練時にランダムにいくつかの接続を切ることで
                     特定のパターンへの過剰な依存を防ぐ（正則化効果）。
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor = None) -> tuple[Tensor, Tensor]:
        """
        Args:
            query : (batch, heads, seq_q, d_k)  ← 「何を探しているか」
            key   : (batch, heads, seq_k, d_k)  ← 「何について書かれているか」
            value : (batch, heads, seq_k, d_k)  ← 「実際の内容」
            mask  : (batch, 1, seq_q, seq_k)
                    0 の位置 = Attention を禁止する位置（-inf で塗りつぶす）

        Returns:
            output      : (batch, heads, seq_q, d_k)
                          各クエリ位置に対する「文脈を加味した表現」（コンテキストベクトル）
            attn_weights: (batch, heads, seq_q, seq_k)
                          「各クエリが各キーにどれだけ注目しているか」の重み行列
                          この重みを可視化すると「どの単語に注目しているか」がわかる
        """
        d_k = query.size(-1)

        # ステップ1: Q と K の類似度（内積）を計算し、sqrt(d_k) でスケール
        # (batch, heads, seq_q, d_k) × (batch, heads, d_k, seq_k)
        # → (batch, heads, seq_q, seq_k) の類似度行列
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # ステップ2: マスク処理（Attention を禁止する位置を -inf にする）
        if mask is not None:
            # mask==0 の位置（PAD やデコーダの未来トークン）を -inf で塗りつぶす
            # softmax 後: exp(-inf) = 0 となり、その位置への注目率が 0 になる
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # ステップ3: softmax で確率分布に変換（各行の合計が 1 になる）
        # dim=-1 は「最後の軸（seq_k 方向）に沿って正規化」することを意味する
        attn_weights = F.softmax(scores, dim=-1)
        if mask is not None:
            # 【見てよい位置が 1 つも無い行の扱い】
            # 行の全部が -inf だと softmax が 0/0 = NaN になり、放っておくと全パラメータへ広がる。
            # マスクした位置の重みを 0 と明示し、その行は「何も見ない」（合計も 0）にする。
            # ほかの行では、マスクした位置はもともと 0 なので、値は変わらない。
            attn_weights = attn_weights.masked_fill(mask == 0, 0.0)

        # ステップ4: Dropout（訓練時のみ有効。eval モードでは何もしない）
        # Attention の重みにランダムにゼロを入れることで過学習を防ぐ
        attn_weights = self.dropout(attn_weights)

        # ステップ5: Value を重み付けして集約
        # (batch, heads, seq_q, seq_k) × (batch, heads, seq_k, d_k)
        # → (batch, heads, seq_q, d_k)
        # 各クエリ位置が「どの Value をどれだけ混ぜるか」を決めて合成する
        output = torch.matmul(attn_weights, value)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    マルチヘッドアテンション。

    【なぜ複数ヘッドが必要か?】
    単一の Attention では 1 つの注目パターンしか学習できない。
    例: 「is」は文法的には動詞として「she」と結びつくが、
        意味的には「sad」と結びつく。
    複数のヘッドを使うことで、異なる観点（文法・意味・位置など）の
    関係を並列して学習できる。

    実装のポイント:
        d_model = num_heads × d_k
        各ヘッドは d_k 次元の部分空間で独立に Attention を計算する。
        全ヘッドの出力を結合してから W_o で元の d_model 次元に戻す。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model   : 埋め込み次元（= num_heads × d_k でなければならない）
            num_heads : Attention ヘッド数。
                        多いほど多様な関係を捉えられるが計算コストも増える。
                        慣例的に 8 や 12 が使われる。
            dropout   : アテンション重みへの Dropout 率
        """
        super().__init__()
        # d_model が num_heads で割り切れることを保証（各ヘッドの次元が整数になるため）
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) は num_heads ({num_heads}) で割り切れる必要があります"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # 1 ヘッドあたりの次元数

        # 線形射影: Q/K/V をそれぞれ d_model → d_model に変換する重み行列
        # 【なぜ射影が必要か?】
        # 生の埋め込みベクトルをそのままではなく、学習された変換を通すことで
        # 「このヘッドで何に注目すべきか」をタスクに合わせて調整できる。
        self.W_q = nn.Linear(d_model, d_model)   # Query 射影
        self.W_k = nn.Linear(d_model, d_model)   # Key 射影
        self.W_v = nn.Linear(d_model, d_model)   # Value 射影
        self.W_o = nn.Linear(d_model, d_model)   # 全ヘッド結合後の出力射影

        self.attention = ScaledDotProductAttention(dropout)

    def split_heads(self, x: Tensor) -> Tensor:
        """
        テンソルをヘッド数に分割して転置する。

        変換:
            (batch, seq_len, d_model)
            → (batch, seq_len, num_heads, d_k)  ← view で分割
            → (batch, num_heads, seq_len, d_k)  ← transpose で heads を前に

        「ヘッドを前に持ってくる」のは、後の ScaledDotProductAttention が
        (batch, heads, seq, d_k) の形を期待しているため。

        【contiguous について】
        transpose 後は内部メモリレイアウトが連続でなくなる場合がある。
        その後の view() のために contiguous() が必要になることがあるが、
        ここでは先に view するため問題なし。
        """
        batch_size, seq_len, d_model = x.size()
        # d_model 次元を num_heads と d_k に分割
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        # (batch, seq_len, num_heads, d_k) → (batch, num_heads, seq_len, d_k)
        return x.transpose(1, 2)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor = None) -> tuple[Tensor, Tensor]:
        """
        Multi-Head Attention のフォワードパス。

        処理の流れ:
            1. Q/K/V をそれぞれ線形射影
            2. ヘッド数に分割
            3. 各ヘッドで並列に Scaled Dot-Product Attention を計算
            4. ヘッドを結合して元の形状に戻す
            5. 出力射影 W_o で最終変換

        Args:
            query : (batch, seq_q, d_model)  ← Self-Attn では src=tgt=x
            key   : (batch, seq_k, d_model)  ← Cross-Attn では encoder output
            value : (batch, seq_k, d_model)  ← Cross-Attn では encoder output
            mask  : (batch, seq_q, seq_k) または (batch, 1, seq_q, seq_k)

        Returns:
            output      : (batch, seq_q, d_model)
            attn_weights: (batch, num_heads, seq_q, seq_k)
        """
        batch_size = query.size(0)

        # ステップ1: 線形射影 → ステップ2: ヘッド分割
        # Q/K/V それぞれを射影してから (batch, num_heads, seq, d_k) 形状に変換
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))

        # ステップ3: マスクの形状を調整して broadcast 可能にする
        if mask is not None:
            # 3D (batch, seq_q, seq_k) の場合、ヘッド次元を追加して
            # (batch, 1, seq_q, seq_k) → 全ヘッドで同じマスクを共有
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        # ステップ4: Scaled Dot-Product Attention（全ヘッド同時に計算）
        # attn_output: (batch, num_heads, seq_q, d_k)
        attn_output, attn_weights = self.attention(Q, K, V, mask)

        # ステップ5: ヘッドを結合して元の形状に戻す
        # (batch, num_heads, seq_q, d_k)
        # → transpose → (batch, seq_q, num_heads, d_k)
        # → contiguous → メモリを連続にする（view の前に必要）
        # → view → (batch, seq_q, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # ステップ6: 出力射影 W_o で全ヘッドの情報を統合・変換
        # 各ヘッドが捉えた異なる側面を混ぜ合わせて最終表現を作る
        output = self.W_o(attn_output)
        return output, attn_weights
