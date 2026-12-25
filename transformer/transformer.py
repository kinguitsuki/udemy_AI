"""
transformer/transformer.py — エンコーダ-デコーダ Transformer の全体構成

"Attention Is All You Need" (Vaswani et al., 2017) の実装。
翻訳・要約などの Seq2Seq タスクに使用する。

【このモジュールの立ち位置】
transformer/ ディレクトリの最上位クラス。
Encoder と Decoder を組み合わせてフルモデルを構成する。

【encode / decode の分離設計について】
推論時は:
    1. encode(src) を 1 回だけ実行して memory を取得
    2. decode(tgt_so_far, memory) を EOS まで繰り返す
これにより Encoder の計算をデコードループごとに繰り返さなくて済む。
学習時は forward(src, tgt) でエンコード・デコードを一度に実行する。
"""

import torch
import torch.nn as nn
from torch import Tensor
from .encoder import Encoder
from .decoder import Decoder


class Transformer(nn.Module):
    """
    標準的なエンコーダ-デコーダ Transformer。

    【パラメータ数（数えた値）】
    d_model=512, num_heads=8, num_layers=6 は原論文の "Base" モデルに相当する。
    論文は約 65M（語彙約 37,000。埋め込み 2 つと出力層で重みを共有）。
    この実装は共有しないので、同じ語彙だと約 101M になる。
    d_model=128, num_heads=4, num_layers=2, d_ff=512 で語彙 115 なら約 0.97M。
    """

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 512, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 2048, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            src_vocab_size : ソース語彙サイズ（翻訳では言語ごとに異なる場合がある）
            tgt_vocab_size : ターゲット語彙サイズ
                             要約など同言語タスクでは src と同じ値にする。
            d_model        : 埋め込み次元
            num_heads      : Attention ヘッド数（d_model の約数であること）
            num_layers     : エンコーダ・デコーダそれぞれの層数
                             エンコーダとデコーダは同じ層数を使うのが標準。
            d_ff           : FFN 中間次元（原論文では d_model × 4）
            max_len        : 最大系列長
            dropout        : Dropout 率（全コンポーネントに共通）
        """
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout)
        # デコーダ出力をターゲット語彙の logit に変換する最終線形層
        # (batch, tgt_len, d_model) → (batch, tgt_len, tgt_vocab_size)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        """
        Xavier 一様分布で 2D 以上のパラメータを初期化する。

        【Xavier 初期化とは?】
        各層の入出力の分散が等しくなるように重みを初期化する手法。
        fan_in を入力数、fan_out を出力数として:
            w ~ Uniform(-√(6/(fan_in+fan_out)), +√(6/(fan_in+fan_out)))

        【なぜ Xavier が有効か?】
        層が深くなると「信号の分散の爆発・消失」が起きやすい。
        Xavier 初期化はフォワードパスとバックプロパゲーションの両方で
        分散を揃えることで、深いネットワークの学習を安定させる。

        【対象になるもの・ならないもの】
        - 対象  : 2D の重み。線形層のほか、埋め込み (vocab_size × d_model) も 2D なので含まれる
                  （nn.Embedding の既定 N(0, 1) を上書きする）
        - 対象外: 1D のパラメータ（線形層のバイアス、LayerNorm の γ・β）。PyTorch の既定のまま
        """
        for p in self.parameters():
            if p.dim() > 1:   # 2D 以上 = 重み行列と埋め込みが対象（バイアスは 1D なので除外）
                nn.init.xavier_uniform_(p)

    def encode(self, src: Tensor, src_mask: Tensor = None) -> Tensor:
        """
        ソース系列をエンコードして memory（隠れ表現）を返す。

        推論時に 1 回だけ呼ぶことで、デコードループで再利用できる。
        """
        return self.encoder(src, src_mask)

    def decode(self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor = None, src_mask: Tensor = None) -> Tensor:
        """
        memory を参照しながらターゲット系列をデコードする。

        推論時: 生成済みトークン列を渡すことで次トークンの確率分布を得る。
        """
        return self.decoder(tgt, memory, tgt_mask, src_mask)

    def forward(self, src: Tensor, tgt: Tensor, src_mask: Tensor = None, tgt_mask: Tensor = None) -> Tensor:
        """
        学習時のフルフォワードパス。

        【Teacher Forcing について】
        学習効率のため、正解系列を 1 ステップずらして入力する手法。
            src  = [t1, t2, t3, t4]     ← ソース（エンコーダ入力）
            tgt  = [BOS, t1, t2, t3]   ← ターゲット入力（正解を 1 つ前に）
            正解 = [t1, t2, t3, EOS]   ← モデルが予測すべきもの
        各位置で「前の正解トークン → 次のトークン」を予測する。
        推論時には正解トークンがないため、代わりにモデルの出力を次の入力にする。

        Args:
            src      : ソーストークン ID (batch, src_len)
            tgt      : ターゲットトークン ID (batch, tgt_len)  ← Teacher Forcing 済み
            src_mask : ソース側パディングマスク
            tgt_mask : ターゲット側因果マスク + パディングマスク

        Returns:
            (batch, tgt_len, tgt_vocab_size) の logit テンソル
            → CrossEntropyLoss に渡して損失を計算する
        """
        memory = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, memory, tgt_mask, src_mask)
        return self.output_proj(decoder_output)

    @staticmethod
    def make_causal_mask(size: int, device: torch.device) -> Tensor:
        """
        因果マスク（下三角行列）を生成する。

        【視覚的なイメージ（size=4 の例）】
        True  False False False   ← 位置0: 自分だけ参照可
        True  True  False False   ← 位置1: 0と1を参照可
        True  True  True  False   ← 位置2: 0,1,2を参照可
        True  True  True  True    ← 位置3: 全て参照可（未来がないため）

        False の位置 → Attention スコアを -inf に → softmax 後 0 に

        返り値の形状 (1, 1, size, size) について:
        - 先頭の 2 つの 1 はバッチ次元とヘッド次元のダミー
        - これにより (batch, heads, seq, seq) との broadcast が可能になる
        """
        mask = torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))
        return mask.unsqueeze(0).unsqueeze(0)   # (1, 1, size, size)

    @staticmethod
    def make_padding_mask(seq: Tensor, pad_idx: int) -> Tensor:
        """
        パディングマスクを生成する。

        PAD トークン（ID=0）の位置を False にして Attention を遮断する。
        これにより、モデルが PAD の内容を参照しなくなる（= パディングを無視する）。

        返り値の形状 (batch, 1, 1, seq_len) について:
        - (batch, 1, 1, seq_len) は (batch, heads, seq_q, seq_k) と broadcast 可能
        - seq_k 方向のマスク: 「Key がパディングの位置への Attention を禁止」
        """
        # seq != pad_idx → True（有効トークン）/ False（PAD トークン）
        return (seq != pad_idx).unsqueeze(1).unsqueeze(2)   # (batch, 1, 1, seq_len)
