"""
models/gpt.py — GPT スタイルの因果言語モデル

【GPT とは?】
Generative Pre-trained Transformer の略。
「デコーダのみ」の Transformer で、入力の続きを自己回帰的に生成する。
原論文: "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)

【因果言語モデル（Causal LM）の仕組み】
各位置で「それより前のトークン列から次のトークンを予測する」タスクを解く。
    入力: [BOS, "the", "quick"]
    出力: ["the", "quick", "brown"]   ← 各位置で 1 つ先を予測
損失は全位置の平均 CrossEntropy。

構成:
  GPTLayer : Pre-norm スタイルの Transformer ブロック（Self-Attention + FFN）
  GPT      : 埋め込み + GPTLayer × N + 出力ヘッド
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformer.attention import MultiHeadAttention
from transformer.positional_encoding import PositionalEncoding


class GPTLayer(nn.Module):
    """
    GPT スタイルの Transformer ブロック（Pre-norm 方式）。

    【Post-norm (Encoder) vs Pre-norm (GPT) の比較】
    Post-norm: LayerNorm(x + sublayer(x))
        - 原論文 (Vaswani 2017) の設定
        - 浅いネットワークでは安定、深いと不安定になりやすい
    Pre-norm:  x + sublayer(LayerNorm(x))
        - GPT-2 以降で採用
        - 残差パスにそのままの x が流れるため、勾配が直接伝わりやすい
        - Warmup なしでも学習が安定しやすい（深いモデルで特に有効）

    なぜ GPT で Pre-norm を採用するか?
    GPT は多層スタックになりやすく、安定性が重要なためPreーnorm が適している。
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model   : 埋め込み次元
            num_heads : Attention ヘッド数
            d_ff      : FFN 中間次元（通常 d_model × 4）
            dropout   : Dropout 率（Attention 重みと FFN 内の両方に適用）
        """
        super().__init__()
        # Pre-norm では LayerNorm をサブレイヤの「前」に置く
        self.norm1 = nn.LayerNorm(d_model)   # Self-Attention の前に適用
        self.norm2 = nn.LayerNorm(d_model)   # FFN の前に適用
        self.attn  = MultiHeadAttention(d_model, num_heads, dropout)
        # GPT の FFN は Encoder と同じ構成だが、FFN 末尾にも Dropout を追加している
        # これは GPT-2 の実装を参考にした設計
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),          # GPT-2 スタイルでは GELU を使用
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),   # FFN 出力にも Dropout を適用（GPT-2 スタイル）
        )

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        """
        Pre-norm + 残差接続のフォワードパス。

        処理順序:
            residual = x
            x = norm1(x)            ← 正規化してから Attention へ
            x = residual + attn(x)  ← 残差接続
            residual = x
            x = norm2(x)            ← 正規化してから FFN へ
            x = residual + ffn(x)   ← 残差接続

        Args:
            x    : (batch, seq_len, d_model)
            mask : 因果マスク (batch, 1, seq_len, seq_len)
                   上三角が False → 未来トークンへの Attention を禁止

        Returns:
            (batch, seq_len, d_model)
        """
        # --- Self-Attention サブレイヤ ---
        residual = x
        x = self.norm1(x)                     # Pre-norm: 先に正規化
        attn_out, _ = self.attn(x, x, x, mask)
        x = residual + attn_out               # 残差接続（attn_out を「差分」として加算）

        # --- FFN サブレイヤ ---
        residual = x
        x = self.norm2(x)                     # Pre-norm
        x = residual + self.ffn(x)            # 残差接続
        return x


class GPT(nn.Module):
    """
    GPT（Generative Pre-trained Transformer）。

    因果言語モデルとして、与えられたプレフィックスに続くトークンを自己回帰的に生成する。

    【GPT の特徴的な設計選択】
    1. Pre-norm  : 深いスタックで安定した学習（EncoderLayer の Post-norm と対比）
    2. Weight Tying: 埋め込みと出力ヘッドの重みを共有（パラメータ削減 + 汎化向上）
    3. 最終 LayerNorm: Pre-norm の場合、最後の層の出力が正規化されていないため、
       出力ヘッドの前に追加の LayerNorm が必要
    """

    def __init__(self, vocab_size: int, d_model: int = 256, num_heads: int = 8, num_layers: int = 6,
                 d_ff: int = 1024, max_len: int = 512, dropout: float = 0.1):
        """
        Args:
            vocab_size : 語彙サイズ（使用できるトークンの総数）
            d_model    : 埋め込み次元
            num_heads  : Attention ヘッド数
            num_layers : GPTLayer の積み重ね数
            d_ff       : FFN 中間次元
            max_len    : 位置符号化の最大系列長
            dropout    : Dropout 率
        """
        super().__init__()
        self.d_model         = d_model
        self.max_len         = max_len   # 生成時に、入力をこの長さへ切り詰めるために使う
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding    = PositionalEncoding(d_model, max_len, dropout)
        self.layers          = nn.ModuleList([
            GPTLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        # Pre-norm の最終正規化: 最後の GPTLayer を出た後、隠れ状態はまだ正規化されていない
        # 出力ヘッドに渡す前に正規化することで学習が安定する（GPT-2 の実装に準拠）
        self.norm        = nn.LayerNorm(d_model)
        # 出力ヘッド: d_model → vocab_size の線形変換（bias=False は Weight Tying のため）
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight Tying（重み共有）の設定
        # token_embedding.weight と output_head.weight を同じテンソルに紐付ける
        # 【なぜ有効か?】
        # 埋め込み: トークン ID → d_model 次元のベクトル（トークンを「表現に変換」）
        # 出力ヘッド: d_model 次元のベクトル → トークンスコア（「表現からトークンを逆算」）
        # 意味的に「似たトークンは似た表現を持つ」という一貫性が生まれ、汎化性能が上がる。
        # 参考: Press & Wolf (2017) "Using the Output Embedding to Improve Language Models"
        self.output_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        """
        GPT-2 スタイルの重み初期化。

        線形層の重みを N(0, 0.02) で初期化する。
        std=0.02 は GPT-2 の実装に基づいており、モデルの深さに関係なく
        活性化の分散を適度な範囲に保つための経験的な値。
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                # Weight Tying により、token_embedding の初期化が output_head にも反映される
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: Tensor) -> Tensor:
        """
        言語モデルのフォワードパス。

        各位置 i で「位置 0〜i のトークンから、次の位置 i+1 のトークンを予測する」ロジットを返す。
        損失計算: CrossEntropyLoss(logits[i], target[i]) を全位置で平均する。
        （target は入力を 1 つずらした列なので、target[i] = 入力の位置 i+1 のトークン）

        Args:
            input_ids : (batch, seq_len) のトークン ID テンソル

        Returns:
            (batch, seq_len, vocab_size) の logit テンソル
            logits[b][i][v] = 「バッチ b の位置 i で単語 v が次に来る確率の未正規化スコア」
        """
        seq_len = input_ids.size(1)
        device  = input_ids.device

        # 因果マスクの生成: (1, 1, seq_len, seq_len) の下三角 True 行列
        # tril(ones) → 下三角が 1（True）、上三角が 0（False）
        # unsqueeze(0) → batch 次元追加（broadcast のため）
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0)

        # 埋め込み + スケーリング + 位置符号化
        x = self.token_embedding(input_ids) * (self.d_model ** 0.5)
        x = self.pos_encoding(x)

        # 全 GPTLayer を順に通す（各層で Self-Attention + FFN が適用される）
        for layer in self.layers:
            x = layer(x, causal_mask)

        # Pre-norm の最終正規化（GPT-2 スタイルに必要）
        x = self.norm(x)
        # 出力ヘッドで (batch, seq_len, d_model) → (batch, seq_len, vocab_size) に変換
        return self.output_head(x)

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int = 100, temperature: float = 1.0,
                 top_k: int = 50, top_p: float = 0.9,
                 eos_idx: int | None = 2, pad_idx: int = 0) -> Tensor:
        """
        自己回帰的にトークンを生成する（推論専用）。

        【自己回帰生成のループ】
            t=0: [BOS, "the"] → logits → 次トークンをサンプリング → ["quick"]
            t=1: [BOS, "the", "quick"] → logits → 次トークンをサンプリング → ["brown"]
            ...
            EOS が出るか max_new_tokens に達するまで繰り返す。
            バッチでは、先に EOS を出した行の続きは PAD で埋める（全行が終わったら打ち切る）。

        【文脈長の上限】
        位置符号化は max_len 個しか用意していないので、系列が max_len を超えたら
        直近の max_len 個だけをモデルに入れる（返り値には全トークンが残る）。

        【@torch.no_grad() の意味】
        推論時は勾配計算が不要（パラメータを更新しないため）。
        no_grad() で勾配計算グラフの構築をスキップし、メモリと速度を節約する。

        Args:
            input_ids      : プロンプトのトークン ID (batch, seq_len)
            max_new_tokens : 新たに生成するトークンの最大数
            temperature    : サンプリング温度
                             < 1.0 → より確実な（高確率な）トークンを選びやすい
                             > 1.0 → より多様な（低確率な）トークンも選ばれやすい
                             = 1.0 → 確率分布そのままでサンプリング
                             = 0   → サンプリングせず、最大の logit を選ぶ（argmax。毎回同じ出力）
            top_k          : 確率上位 k トークンのみを候補にする
                             k が小さいほどコヒーレントだが多様性が低下する
            top_p          : Nucleus Sampling の累積確率閾値
                             0.9 → 累積確率 90% に入るトークン集合からサンプリング
                             top_k と top_p は組み合わせて使うことが多い
            eos_idx        : 文末トークン ID。None なら EOS で止めない
            pad_idx        : 終了済みの行を埋めるトークン ID

        Raises:
            ValueError: 入力が空、または temperature / top_k / top_p が範囲外のとき

        Returns:
            プロンプト + 生成済みトークンを含む (batch, seq_len + new) テンソル
        """
        if input_ids.size(1) == 0:
            raise ValueError("input_ids が空です。BOS など 1 トークン以上を渡してください")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError(f"temperature は 0 以上の有限の値にしてください: {temperature}")
        if top_k < 0:
            raise ValueError(f"top_k は 0 以上にしてください(0 で無効): {top_k}")
        if not 0.0 <= top_p <= 1.0:
            raise ValueError(f"top_p は 0〜1 にしてください(1 で無効): {top_p}")

        self.eval()   # Dropout を無効化（eval モードに切り替え）
        generated = input_ids.clone()
        # 各行が EOS を生成済みかどうか（プロンプトに含まれる EOS は数えない）
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

        for _ in range(max_new_tokens):
            # 現在の系列でフォワードパス実行 → 最終位置の logit を取得
            # logits: (batch, seq_len, vocab_size)
            logits = self(generated[:, -self.max_len:])
            # 最後の位置（= 次のトークンを予測する部分）だけ使う
            next_token = self._sample(logits[:, -1, :], temperature, top_k, top_p)

            if eos_idx is not None:
                # 終了済みの行には PAD を入れ、今回 EOS を出した行を終了扱いにする
                next_token = next_token.masked_fill(finished.unsqueeze(-1), pad_idx)
                finished = finished | (next_token.squeeze(-1) == eos_idx)

            # 生成済みシーケンスに連結して次のイテレーションの入力にする
            generated = torch.cat([generated, next_token], dim=1)

            if finished.all():
                break

        return generated

    @staticmethod
    def _sample(next_logits: Tensor, temperature: float, top_k: int, top_p: float) -> Tensor:
        """
        最後の位置の logit (batch, vocab_size) から、次のトークン (batch, 1) を選ぶ。
        """
        # temperature=0 は「確率を極限まで尖らせる」= argmax。0 で割れないので別扱いにする
        if temperature == 0:
            return next_logits.argmax(dim=-1, keepdim=True)

        # temperature で除算: logit を小さくすると確率がより均等に（多様性↑）
        next_logits = next_logits / temperature

        # --- Top-k フィルタリング ---
        # 確率上位 k 件以外のトークンを -inf にして候補から除外する
        if top_k > 0:
            # topk の k は vocab_size を超えてはいけないので min() でクリップ
            top_k_values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            # k 番目の値を閾値として、それより小さいものを -inf にする
            threshold = top_k_values[:, -1].unsqueeze(-1)
            next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

        # --- Nucleus Sampling (Top-p) ---
        # 累積確率が top_p を超えるまでのトークン集合からサンプリングする
        # 「よく使われる単語」の集合は文脈によって大きさが変わるため、
        # 固定数の top-k より動的な top-p の方が自然な生成になりやすい
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            # softmax で確率に変換してから累積和を取る
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            # 「累積確率 - 自分の確率 > top_p」= 「自分を加えると top_p を超える」位置
            # → その位置より後のトークンを除外（-inf にする）
            sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[sorted_indices_to_remove] = float('-inf')
            # ソート前の順番に戻す（scatter でインデックスを元に戻す）
            next_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        # --- サンプリング ---
        # softmax で確率分布に変換してから多項分布サンプリング
        # multinomial はランダム性があるため、同じ入力でも毎回異なる出力になる
        probs = F.softmax(next_logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)
