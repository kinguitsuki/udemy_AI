"""
models/seq2seq.py — Transformer ベースの Seq2Seq 要約モデル

【Seq2Seq とは?】
Sequence to Sequence の略。入力系列から出力系列を生成する構造。
原論文: "Attention Is All You Need" (Vaswani et al., 2017) の Encoder-Decoder 構成。

【要約タスクへの適用】
エンコーダ: 原文（長い文章）を読み込んで "memory" に圧縮
デコーダ:  memory を参照しながら要約文を 1 トークンずつ生成する

例:
  入力: "the neural network was trained on a large dataset and achieved state of the art performance"
  出力: "neural network achieves top performance after training"

【Teacher Forcing（学習時）】
各ステップで「正解の前のトークン」を入力として与える高速な学習手法。
  入力 tgt: [BOS, "neural", "network", "achieves"]
  正解    : ["neural", "network", "achieves", EOS]
各位置で「前の正解トークン → 次のトークン」を予測する問題として学習する。

問題点: 推論時は正解トークンがないため、生成した（間違いうる）トークンを使う。
       この訓練・推論のギャップを "Exposure Bias" と呼ぶ。
       解決策として Scheduled Sampling や Curriculum Learning がある。

【Greedy Decoding（推論時）】
各ステップで最も確率の高いトークンを選ぶ単純な手法。
高速だが最適解とは限らない（局所最適に陥ることがある）。
改善策: Beam Search（上位 k 候補を並行追跡）や Sampling 手法。
"""

import torch
import torch.nn as nn
from torch import Tensor
from transformer.transformer import Transformer


class Seq2SeqSummarizer(nn.Module):
    """
    Seq2Seq テキスト要約モデル。

    Transformer クラス（Encoder-Decoder）をラップして要約タスク専用のインターフェースを提供する。
    マスク生成・BOS/EOS 処理・greedy decoding などを内部に隠蔽している。
    """

    def __init__(self, vocab_size: int, d_model: int = 256, num_heads: int = 8, num_layers: int = 6,
                 d_ff: int = 1024, max_len: int = 512, dropout: float = 0.1,
                 pad_idx: int = 0, bos_idx: int = 1, eos_idx: int = 2):
        """
        Args:
            vocab_size : ソース・ターゲット共通の語彙サイズ
                         要約は同言語タスクのため、エンコーダとデコーダで語彙を共有する。
            d_model    : 埋め込み次元
            num_heads  : Attention ヘッド数
            num_layers : エンコーダ・デコーダの層数
            d_ff       : FFN 中間次元
            max_len    : 最大系列長
            dropout    : Dropout 率
            pad_idx    : PAD トークンの ID（マスク生成に使用）。デフォルト=0
            bos_idx    : 文頭トークン ID（デコード開始トークン）。デフォルト=1
            eos_idx    : 文末トークン ID（生成終了の検出に使用）。デフォルト=2
        """
        super().__init__()
        # ソースとターゲットで同じ語彙を共有するため、src/tgt の vocab_size は同じ値
        self.transformer = Transformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
        )
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        """
        学習時のフォワードパス（Teacher Forcing）。

        【Teacher Forcing の実装】
        dataset.py の SummarizationDataset が以下の形で返す:
            src        = エンコーダへの入力（原文）
            tgt_input  = [BOS, t1, t2, ..., t_{n-1}]  ← デコーダへの入力（正解をずらしたもの）
            tgt_target = [t1, t2, ..., t_{n-1}, EOS]  ← 各ステップの正解

        このメソッドは tgt_input を受け取り、各位置で tgt_target を予測する logit を返す。

        Args:
            src : ソース（原文）トークン ID (batch, src_len)
            tgt : ターゲット（要約）入力 [BOS〜EOS 除く] (batch, tgt_len)

        Returns:
            (batch, tgt_len, vocab_size) の logit テンソル
        """
        # ソース側のパディングマスク: PAD 位置への Attention を禁止
        src_mask = Transformer.make_padding_mask(src, self.pad_idx)

        tgt_len = tgt.size(1)
        device  = tgt.device

        # ターゲット側のマスク: 因果マスク AND パディングマスク
        # 因果マスク: 未来のトークンを参照しない（自己回帰性の保証）
        # パディングマスク: PAD トークンを参照しない
        # 両方の条件を満たす位置のみ Attention を許可する（& は要素積）
        tgt_causal_mask = Transformer.make_causal_mask(tgt_len, device)   # (1, 1, tgt_len, tgt_len)
        tgt_pad_mask    = Transformer.make_padding_mask(tgt, self.pad_idx)  # (batch, 1, 1, tgt_len)
        tgt_mask        = tgt_causal_mask & tgt_pad_mask

        return self.transformer(src, tgt, src_mask, tgt_mask)

    @torch.no_grad()
    def generate_summary(self, src: Tensor, max_length: int = 128) -> Tensor:
        """
        推論時の要約生成（貪欲デコード / Greedy Decoding）。

        【推論ループの仕組み】
        t=0: generated=[BOS]
             decode([BOS], memory) → "neural" を生成
        t=1: generated=[BOS, "neural"]
             decode([BOS, "neural"], memory) → "network" を生成
        t=2: generated=[BOS, "neural", "network"]
             ...続く...
        EOS が出るか max_length に達したら終了。

        【効率化: Encoder を 1 回だけ実行】
        推論時は src が変わらないため、Encoder（memory の計算）は 1 回だけでよい。
        Decoder だけをループ内で繰り返すことで計算量を削減できる。
        （学習時の forward() は Encoder + Decoder を毎回フルで実行するため非効率）

        【Greedy vs Beam Search】
        Greedy: 各ステップで argmax → 高速だが局所最適に陥ることがある
        Beam Search: 上位 k 候補を並行追跡 → より良い系列が見つかりやすいが計算量増

        Args:
            src        : ソーストークン ID (batch, src_len)
            max_length : 生成する要約の最大トークン数

        Returns:
            (batch, generated_len) の生成済みトークン ID テンソル（BOS を含む）
            先に EOS を出した行の続きは PAD で埋まる。

        Raises:
            ValueError: src に、有効なトークンが 1 つも無い（空、または全部 PAD の）行があるとき
        """
        if not (src != self.pad_idx).any(dim=1).all():
            raise ValueError("要約する入力が空です(有効なトークンが 1 つも無い行があります)")

        self.eval()   # Dropout を無効化
        device     = src.device
        batch_size = src.size(0)

        # エンコーダを 1 度だけ実行して memory を取得し、デコードループで使い回す
        src_mask = Transformer.make_padding_mask(src, self.pad_idx)
        memory   = self.transformer.encode(src, src_mask)
        # memory: (batch, src_len, d_model) — デコードループ全体でこれを参照する

        # BOS トークンでデコードを開始
        # full: (batch_size, 1) の全要素が bos_idx のテンソルを作成
        generated = torch.full((batch_size, 1), self.bos_idx, dtype=torch.long, device=device)

        # 各バッチ要素が EOS を生成済みかどうかを追跡するフラグ
        # これにより、全サンプルが終了したら早期ループ終了できる
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_length):
            tgt_len = generated.size(1)

            # 現在の生成済み系列長に合わせた因果マスクを生成
            # （推論時はパディングマスク不要: PAD が入るのは終了済みの行だけで、その行の出力は使わない）
            tgt_mask = Transformer.make_causal_mask(tgt_len, device)

            # Decoder を実行: (batch, tgt_len, d_model)
            decoder_output = self.transformer.decode(generated, memory, tgt_mask, src_mask)

            # 出力射影で最終位置（次の 1 トークン分）の logit を取得
            logits = self.transformer.output_proj(decoder_output)
            # logits[:, -1, :] = 最後の位置だけ使う（次に来るトークンの予測）
            # argmax で最も確率の高いトークン ID を選択（Greedy Decoding）
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (batch, 1)

            # すでに終わったサンプルは、続きを PAD で埋める
            # （しないと、他の行を待つ間に EOS の後ろへ余計なトークンが足される）
            next_token = next_token.masked_fill(finished.unsqueeze(-1), self.pad_idx)

            # EOS を生成したサンプルに finished フラグを立てる
            # squeeze(-1) で (batch, 1) → (batch,) にしてから比較
            finished = finished | (next_token.squeeze(-1) == self.eos_idx)

            # 生成済みトークン列に今のステップの結果を追加
            generated = torch.cat([generated, next_token], dim=1)

            # 全サンプルが EOS を生成したら早期終了（無駄な計算を避ける）
            if finished.all():
                break

        return generated
