"""PHOTON の小規模な再現実装(Ichikawa et al., ACL 2026)と、比較用の 2 モデル。

論文: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai,
"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient
Language Generation", ACL 2026 (Long Papers), pp.38365-38383.
https://aclanthology.org/2026.acl-long.1778/

【考え方】
通常の Transformer は 1 トークン生成するたびに、過去の全トークンの KV キャッシュを読む(横方向の走査)。
PHOTON は文脈を「粗い層の状態」として持つ(縦方向の走査)。
  - 下から上(エンコーダ): トークンを C1 個ずつまとめて層 1 の単位に、層 1 を C2 個ずつまとめて層 2 の単位にする。
    各層では、まとめた単位の列を因果 Transformer(文脈エンコーダ F^(l))で文脈化する。
  - 上から下(デコーダ): 1 つ上の層の状態を、変換器 U^(l) で R_l 個の条件ベクトルに広げ、
    チャンク内だけを見る因果デコーダ G^(l) で、1 つ下の層の列を復元する(注意の範囲は R_l + C_l で頭打ち)。
  - 再帰生成(RecGen): 生成中は最上位層(F^(L))の KV キャッシュだけを伸ばす。
    新しいトークンを下から上へ再エンコードせず、デコーダ側の復元 X̂^(L-1) を同じチャンカーでまとめて最上位層を更新する。

このファイルのクラス:
  VanillaLM         : 通常の decoder-only Transformer(KV キャッシュあり)。比較基準 (a)
  BlockTransformerLM: Block Transformer(Ho et al., 2024)の簡略版。1 階層の大域・局所モデル。比較基準 (b)
  PhotonLM          : PHOTON の簡略版(L=2)。HierGen と RecGen の 2 つの生成手順を持つ。(c)

3 モデルとも「位置 i の出力 = 位置 i より前のトークンから、トークン i を予測するロジット」に揃えている
(通常の Transformer は先頭に学習する BOS ベクトルを置いて 1 つずらす)。損失は CE(logits, idx)。

【論文の構成との対応】(論文の式番号・節 ↔ コード)
  §2.1.1 Context Chunker C^(l)      : 層 1 = 埋め込みの連結(論文どおり)、層 2 = 連結 + 線形(論文 Table 16 の "linear")
  §2.1.1 Context Encoder F^(l)      : _Stack(因果 Transformer)。encoder1 / encoder2
  §2.1.2 Context Converter U^(l)    : nn.Linear(D, R·D)。1 本のベクトルを R 本に広げる(論文は 1 次元畳み込み)
  §2.1.2 Context Decoder G^(l)      : _Stack を [U; 前の状態] に因果マスクで適用。decoder2 / decoder1
  学習した開始潜在 X_0^(l)           : start2(層 2 の最初のチャンクの条件)
  §2.2 L_PHOTON = L_token + α L_rec  : PhotonLM.loss()。L_rec は 1 − cos 類似度(位置ごとに平均)
  §2.3.2 HierGen / 付録 B.2 定義 B.2 : PhotonLM.decode(mode="hier")
  §2.3.3 RecGen / 付録 B.2 定義 B.3  : PhotonLM.decode(mode="rec")
  §2.3.2 KV Cache Size              : kv_elements_formula()

【論文と違う簡略化】(すべて docs/photon_reproduction.md にも列挙)
  1. 規模: 論文は 6億〜12億パラメータ・Llama トークナイザ(語彙 32,000)・Pile。ここは数百万パラメータ・文字単位・小コーパス。
  2. ブロック: LLaMA 系(RMSNorm + RoPE + SwiGLU)を自前の小さな _Block で書いた(KV キャッシュのため)。
     RMSNorm は papers/rmsnorm.py、RoPE の角度は papers/rope.py の rope_angles を再利用。GQA・YaRN は使わない。
  3. 再構成損失 L_rec は、最上位とその下の境界(論文の「bottleneck」、層 2 → 層 1)だけで計算する。
     論文の式 (1) は全層の和。層 1 → 層 0 は、エンコーダ側の X^(0)(埋め込み、次元 D/C1)と
     デコーダ側の出力(次元 D)の次元が違い、論文本文からその対応の取り方を読み取れなかったため省いた。
     目標側(エンコーダ側)の勾配は、既定では止めない(論文に記述が見つからない)。rec_stop_grad=True で止められる。
     止めない場合、α>0 でエンコーダ側の状態が定数に潰れて L_rec ≈ 0 になる現象が、比較実験で起きた(docs を参照)。
  4. R_l(変換器が作る条件ベクトルの数): 論文本文に値の記載を見つけられなかった。既定値 R=2 は当方の選択。
     (論文 Table 13/16 の 600M の Ctx Converter のパラメータ数 5,541,120 は、1664→2×1664 の線形写像(バイアス付き)
     と一致する。これは当方の推算で、論文がそう書いているわけではない。)
  5. 層 2 のデコーダ G^(2) が自己回帰で使う「直前までの復元状態」は、デコーダ自身の出力 X̂^(1) を入力に戻す(学習時も推論時も)。
     論文の付録 B.2 では、HierGen も RecGen もメタ文脈(C1·C2 トークン)の中では同じトップダウンのデコーダを動かし、
     再エンコードはメタ文脈ごとに行う、と書かれている。これを、メタ文脈の中では実トークンを層 2 のデコーダに戻さない、と解釈した。
     論文の図 1・図 2 は画像のため本文抽出で読めず、図との照合はできていない。
     別の解釈(1 つ前の層 1 チャンクのエンコーダ側の状態 X^(1) を戻す)は ModelConfig(dec2_input="enc") で試せる
     (GPU 版の比較で品質が大きく変わった。docs/photon_gpu_reproduction.md)。"enc" の生成は 3 通り:
       hier    : HierGen。生成した層 1 チャンクを層 1 のエンコーダで再エンコードし、その X^(1) を G^(2) に戻す。
                 教師強制と厳密に一致する(テストで確認)。層 1 のエンコーダの KV は全文脈ぶん伸びる。
       rec     : RecGen(論文の定義 B.3 どおり、prefill 後は層 1 のエンコーダの KV を捨てる)。X^(1) が無いので、
                 G^(2) には自分の出力 X̂^(1) を戻す(再帰的一貫性 X̂^(1) = X^(1) を仮定した置き換え。学習時とは入力が違う)。
       rec_win : 当方の追加(論文には無い)。層 1 のエンコーダを、今のメタ文脈の中だけ(最大 C2−1 チャンク)で動かし、
                 その X^(1) を G^(2) に戻す。KV は有界だが、学習時(全文脈を見る X^(1))とは入力が違う。最上位の更新は X̂^(1)。
     論文の付録 B は「HierGen と RecGen は同じトップダウンのデコーダを動かし、違うのは次の最上位入力の作り方だけ」と書く。
     "enc" の HierGen はデコーダがエンコーダ側の X^(1) に依存するので、この記述とはそのままでは両立しないように見える。
     "enc" の RecGen が学習時と食い違う問題を減らすための、当方の修正案(どれも論文には無い。当方の推測):
       "enc_hat"    : 学習時に G^(2) を 2 回通す。1 回目は X^(1) を入力にして X̂^(1) を作り、2 回目はその X̂^(1) を入力にする
                      (RecGen が X̂^(1) を戻すのに合わせる)。α>0 の再構成損失と組み合わせて使う想定。
       "enc_hat_sg" : 同上。2 回目の入力にする X̂^(1) の勾配を止める(stop-grad)。
       "enc_local"  : 層 1 のエンコーダを、各メタ文脈の中だけで動かす(位置はメタ文脈ごとに 0 から)。G^(2) の入力と
                      最上位への要約の両方に、この局所の X^(1) を使う。生成(mode="hier")は層 1 のエンコーダの KV を
                      メタ文脈の中だけ(最大 C2 チャンク)持てばよく、大域 KV は層 2 だけ(RecGen と同じ大きさ)のまま、
                      教師強制と厳密に一致する。層 1 のエンコーダが長い文脈を見なくなる代わりに、学習と生成の食い違いが無い。
  6. 層 1 のデコーダ G^(1) は、自分のチャンクの条件に X̂^(1)_h(同じ位置の層 2 デコーダ出力)を使う。
     ずらし(因果性のための「1 つ前」)は最上位層の X^(2)_{g-1}(と学習する開始潜在)で 1 回だけ入れる。
     論文の U_{g-1} という添字の、層ごとの具体的な扱いは本文から一意に読めなかったため、因果性を保つ最小の解釈を採った。
  7. Block Transformer は Ho et al. (2024) の論文そのものは読んでいない。PHOTON 論文の記述(付録 D.2・Table 13 の構成:
     埋め込み D/C → ブロック連結 → BlockDecoder → Ctx Converter → TokenDecoder)から組んだ簡略版。
  8. 生成は貪欲法(argmax)か、torch.Generator による多項サンプリングだけ。バッチの各行は同じ長さのプロンプトとする。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from papers.rmsnorm import RMSNorm
from papers.rope import rope_angles

# ---------------------------------------------------------------------------
# 部品: KV キャッシュ付きの LLaMA 風ブロック
# ---------------------------------------------------------------------------


class KVCache:
    """層ごとの key / value を保持する。numel() で保持している要素数を数える(メモリ実測に使う)。"""

    def __init__(self, n_layers: int):
        self.k: list[Tensor | None] = [None] * n_layers
        self.v: list[Tensor | None] = [None] * n_layers

    def numel(self) -> int:
        return sum(t.numel() for t in self.k + self.v if t is not None)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)

    def length(self) -> int:
        """キャッシュに入っている位置の数(系列長)。"""
        return 0 if self.k[0] is None else self.k[0].size(2)


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: (B, H, T, hd)。papers/rope.py の apply_rope と同じ規約(偶数・奇数次元のペアを回す)。"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class _Block(nn.Module):
    """Pre-norm の Transformer ブロック(RMSNorm + RoPE 付き自己注意 + SwiGLU)。"""

    def __init__(self, d: int, n_heads: int, d_ff: int):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.hd = n_heads, d // n_heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None, layer: int) -> Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        if cache is not None:
            if cache.k[layer] is not None:
                # 過去の位置を足してから注意を取る。複数位置を一度に足すのは、キャッシュが空のときだけに限る
                if T != 1:
                    raise ValueError("キャッシュがあるときは 1 位置ずつ入力してください")
                k = torch.cat([cache.k[layer], k], dim=2)
                v = torch.cat([cache.v[layer], v], dim=2)
            cache.k[layer], cache.v[layer] = k, v
        # T>1 のときは因果マスク(このとき過去のキャッシュは無いので、q と k の長さは同じ)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        h = self.norm2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class _Stack(nn.Module):
    """_Block を n 層重ねた因果 Transformer。位置番号 start から RoPE を当てる。"""

    def __init__(self, d: int, n_layers: int, n_heads: int, d_ff: int, max_pos: int):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        cos, sin = rope_angles(max_pos, d // n_heads)
        # 学習しない表なので、state_dict にもパラメータ数にも入れない
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def new_cache(self) -> KVCache:
        return KVCache(len(self.blocks))

    def forward(self, x: Tensor, cache: KVCache | None = None, start: int = 0) -> Tensor:
        T = x.size(1)
        if start + T > self.cos.size(0):
            raise ValueError(f"位置 {start + T} が RoPE の表の長さ {self.cos.size(0)} を超えます(max_pos を増やす)")
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, cache, i)
        return self.norm(x)


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256
    max_pos: int = 16384         # 大域スタックの RoPE の表の長さ(推論時の最大文脈長に合わせる)
    # VanillaLM
    n_layers: int = 8
    # BlockTransformerLM
    block_len: int = 4
    n_block_layers: int = 4
    n_token_layers: int = 4
    # PhotonLM(L=2)
    c1: int = 4
    c2: int = 4
    n_enc1_layers: int = 2
    n_enc2_layers: int = 2
    n_dec2_layers: int = 2
    n_dec1_layers: int = 2
    r: int = 2                   # 変換器が作る条件ベクトルの数 R(論文に値の記載なし。簡略化 4)
    alpha: float = 0.0           # 再構成損失の重み(論文の本実験は 0.0、付録 C.1 で 0.3 付近が下流精度最良)
    rec_stop_grad: bool = False  # True: 再構成損失の目標(エンコーダ側 X^(1))へ勾配を流さない(論文に記述なし。比較用)
    # 層 2 のデコーダ G^(2) の自己回帰の入力(簡略化 5 の解釈を振るための切り替え。論文の図と照合できていない)
    #   "self": 自分の出力 X̂^(1) を戻す(既定。メタ文脈の中では実トークンが層 2 のデコーダに入らない)
    #   "enc" : 1 つ前の層 1 チャンクのエンコーダ側の状態 X^(1) を戻す(教師強制。メタ文脈の中の前のチャンクの
    #           実トークンが、層 1 のエンコーダ経由で次のチャンクに届く)。生成は hier / rec / rec_win(簡略化 5 を参照)
    #   "enc_hat" / "enc_hat_sg" / "enc_local": "enc" の RecGen の食い違いを減らす当方の修正案(簡略化 5 を参照)
    dec2_input: str = "self"


DEC2_INPUTS = ("self", "enc", "enc_hat", "enc_hat_sg", "enc_local")
ENC_INPUTS = DEC2_INPUTS[1:]          # G^(2) にエンコーダ側(または再構成)の状態を戻す版


def _init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _now(x: Tensor) -> float:
    """時刻(秒)。GPU のテンソルなら、先に CUDA の非同期実行を待つ(待たないと、カーネルの投入時刻しか測れない)。"""
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return time.perf_counter()


def _record(timings: dict | None, t0: float, t1: float, x: Tensor | None = None) -> None:
    """prefill(プロンプトの一括処理)と、1 トークンずつの生成にかかった秒数を記録する。"""
    if timings is not None:
        t2 = _now(x) if x is not None else time.perf_counter()
        timings["prefill_s"], timings["decode_s"] = t1 - t0, t2 - t1


def _choose(logits: Tensor, greedy: bool, generator: torch.Generator | None) -> Tensor:
    """logits (B, V) → 次のトークン (B,)。"""
    if greedy:
        return logits.argmax(-1)
    return torch.multinomial(F.softmax(logits, -1), 1, generator=generator).squeeze(-1)


class _LMBase(nn.Module):
    """3 モデル共通: 損失と、生成の入口。"""

    def loss(self, idx: Tensor) -> tuple[Tensor, dict]:
        logits = self(idx)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), idx.reshape(-1))
        return ce, {"token": ce.detach()}

    @torch.no_grad()
    def generate(self, prompt: Tensor, n_new: int, greedy: bool = True,
                 generator: torch.Generator | None = None, **kw) -> Tensor:
        tokens, _, _ = self.decode(prompt, n_new, greedy=greedy, generator=generator, **kw)
        return torch.cat([prompt, tokens], dim=1)


# ---------------------------------------------------------------------------
# (a) 通常の decoder-only Transformer
# ---------------------------------------------------------------------------


class VanillaLM(_LMBase):
    """通常の Transformer。生成時は全トークン分の KV キャッシュを持つ(T に比例して増える)。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.emb = nn.Embedding(cfg.vocab_size, D)
        self.bos = nn.Parameter(torch.zeros(D))
        self.stack = _Stack(D, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.max_pos + 1)
        self.head = nn.Linear(D, cfg.vocab_size, bias=False)
        _init_weights(self)
        nn.init.normal_(self.bos, std=0.02)                    # 埋め込みと同じ大きさ

    def forward(self, idx: Tensor) -> Tensor:
        B = idx.size(0)
        x = torch.cat([self.bos.expand(B, 1, -1), self.emb(idx[:, :-1])], dim=1)
        return self.head(self.stack(x))

    @torch.no_grad()
    def decode(self, prompt: Tensor, n_new: int, forced: Tensor | None = None, greedy: bool = True,
               generator: torch.Generator | None = None, timings: dict | None = None) -> tuple[Tensor, Tensor, dict]:
        """プロンプトを一括で読み(prefill)、1 トークンずつ生成する。

        forced を渡すと、そのトークンを強制する(ロジットの整合テスト・尤度評価用)。
        返り値: (生成トークン (B, n_new), 各生成位置のロジット (B, n_new, V), キャッシュの統計)
        """
        t0 = _now(prompt)
        B = prompt.size(0)
        cache = self.stack.new_cache()
        x = torch.cat([self.bos.expand(B, 1, -1), self.emb(prompt)], dim=1)
        h = self.stack(x, cache, 0)[:, -1]
        pos = x.size(1)
        t1 = _now(h)
        out, logits_all = [], []
        for i in range(n_new):
            logits = self.head(h)
            tok = forced[:, i] if forced is not None else _choose(logits, greedy, generator)
            out.append(tok)
            logits_all.append(logits)
            if i < n_new - 1:   # 最後のトークンは、次を予測しないので入力しない
                h = self.stack(self.emb(tok).unsqueeze(1), cache, pos)[:, -1]
                pos += 1
        _record(timings, t0, t1, prompt)
        stats = {"global_kv": cache.numel(), "local_kv_peak": 0, "global_kv_bytes": cache.nbytes()}
        return torch.stack(out, 1), torch.stack(logits_all, 1), stats


# ---------------------------------------------------------------------------
# (b) Block Transformer(簡略版)
# ---------------------------------------------------------------------------


class BlockTransformerLM(_LMBase):
    """Block Transformer の簡略版(1 階層)。

    トークンを block_len 個ずつまとめ(埋め込み D/C の連結)、ブロック列を大域の因果 Transformer で文脈化する。
    ブロック h のトークンは、「1 つ前のブロックまでの文脈 X_{h-1}」を変換器で R 本に広げた接頭辞と、
    同じブロック内の前のトークンだけを見る局所デコーダで生成する。
    生成時は、ブロックを生成し終えるたびに、そのブロックを埋め込み直して大域 Transformer を 1 歩進める(再エンコード)。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, C = cfg.d_model, cfg.block_len
        assert D % C == 0, "d_model は block_len で割り切れる必要があります(埋め込み D/C を C 個連結して D にする)"
        self.emb_blk = nn.Embedding(cfg.vocab_size, D // C)
        self.block_dec = _Stack(D, cfg.n_block_layers, cfg.n_heads, cfg.d_ff, cfg.max_pos // C + 1)
        self.start = nn.Parameter(torch.zeros(D))
        self.converter = nn.Linear(D, cfg.r * D)
        self.emb_tok = nn.Embedding(cfg.vocab_size, D)
        self.token_dec = _Stack(D, cfg.n_token_layers, cfg.n_heads, cfg.d_ff, cfg.r + C)
        self.head = nn.Linear(D, cfg.vocab_size, bias=False)
        _init_weights(self)
        # 開始潜在は、正規化済みの大域状態 X(RMS ≈ 1)の代わりなので、同じ大きさで初期化する。
        # ゼロで初期化すると、全ゼロのベクトルが RMSNorm を通り、勾配が無限大になって学習が止まった(実際に起きた)。
        nn.init.normal_(self.start, std=1.0)

    def _prefix(self, ctx: Tensor) -> Tensor:
        """ctx (..., D) → R 本の条件ベクトル (..., R, D)。"""
        return self.converter(ctx).unflatten(-1, (self.cfg.r, self.cfg.d_model))

    def forward(self, idx: Tensor) -> Tensor:
        B, T = idx.shape
        C, R, D = self.cfg.block_len, self.cfg.r, self.cfg.d_model
        pad = (-T) % C   # 割り切れない長さは右に詰め物をする。因果なので、前の位置の出力は変わらない
        if pad:
            idx = F.pad(idx, (0, pad))
        M = idx.size(1) // C
        X = self.block_dec(self.emb_blk(idx).reshape(B, M, D))                      # (B, M, D)
        ctx = torch.cat([self.start.expand(B, 1, D), X[:, :-1]], dim=1)            # ブロック h の条件 = X_{h-1}
        tok_in = self.emb_tok(idx).view(B, M, C, D)[:, :, :C - 1]                  # ブロック内の前のトークン
        seq = torch.cat([self._prefix(ctx), tok_in], dim=2).view(B * M, R + C - 1, D)
        h = self.token_dec(seq)[:, R - 1:]                                         # 位置 j の出力がトークン j を予測
        return self.head(h).view(B, M * C, -1)[:, :T]

    @torch.no_grad()
    def decode(self, prompt: Tensor, n_new: int, forced: Tensor | None = None, greedy: bool = True,
               generator: torch.Generator | None = None, timings: dict | None = None) -> tuple[Tensor, Tensor, dict]:
        t0 = _now(prompt)
        B, P = prompt.shape
        C, D = self.cfg.block_len, self.cfg.d_model
        gcache = self.block_dec.new_cache()
        n_full = P // C
        if n_full:
            X = self.block_dec(self.emb_blk(prompt[:, :n_full * C]).reshape(B, n_full, D), gcache, 0)
            ctx = X[:, -1]
        else:
            ctx = self.start.expand(B, D)
        t1 = _now(ctx)
        t, out, logits_all, local_peak = n_full * C, [], [], 0
        while len(out) < n_new:
            lcache = self.token_dec.new_cache()
            h = self.token_dec(self._prefix(ctx), lcache, 0)[:, -1]
            blk = []
            for j in range(C):
                logits = self.head(h)
                if t < P:
                    tok = prompt[:, t]                       # プロンプトの端数のブロックは強制
                else:
                    i = len(out)
                    tok = forced[:, i] if forced is not None else _choose(logits, greedy, generator)
                    out.append(tok)
                    logits_all.append(logits)
                blk.append(tok)
                t += 1
                if len(out) == n_new:
                    break
                if j < C - 1:
                    h = self.token_dec(self.emb_tok(tok).unsqueeze(1), lcache, self.cfg.r + j)[:, -1]
            local_peak = max(local_peak, lcache.numel())
            if len(blk) == C:                                # ブロックを生成し終えたら再エンコードして 1 歩進める
                emb = self.emb_blk(torch.stack(blk, 1)).reshape(B, 1, D)
                ctx = self.block_dec(emb, gcache, gcache.length())[:, -1]
        _record(timings, t0, t1, prompt)
        stats = {"global_kv": gcache.numel(), "local_kv_peak": local_peak, "global_kv_bytes": gcache.nbytes()}
        return torch.stack(out, 1), torch.stack(logits_all, 1), stats


# ---------------------------------------------------------------------------
# (c) PHOTON(簡略版、L=2)
# ---------------------------------------------------------------------------


class PhotonLM(_LMBase):
    """PHOTON の簡略版(2 階層)。構成と論文との違いは、このファイル冒頭の docstring を参照。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, C1, C2, R = cfg.d_model, cfg.c1, cfg.c2, cfg.r
        assert D % C1 == 0, "d_model は c1 で割り切れる必要があります(埋め込み D/C1 を C1 個連結して D にする)"
        if cfg.dec2_input not in DEC2_INPUTS:
            raise ValueError(f"dec2_input は {DEC2_INPUTS} のどれか: {cfg.dec2_input}")
        # --- 下から上(エンコーダ) ---
        self.emb_enc = nn.Embedding(cfg.vocab_size, D // C1)          # Embedder(d = D/C1)
        self.encoder1 = _Stack(D, cfg.n_enc1_layers, cfg.n_heads, cfg.d_ff, cfg.max_pos // C1 + 1)
        self.chunker2 = nn.Linear(C2 * D, D)                           # Ctx Chunker(block=C2, 連結 + linear)
        self.encoder2 = _Stack(D, cfg.n_enc2_layers, cfg.n_heads, cfg.d_ff, cfg.max_pos // (C1 * C2) + 1)
        # --- 上から下(デコーダ) ---
        self.start2 = nn.Parameter(torch.zeros(D))                    # 学習する開始潜在 X_0^(2)
        self.converter2 = nn.Linear(D, R * D)                          # U^(2)
        self.decoder2 = _Stack(D, cfg.n_dec2_layers, cfg.n_heads, cfg.d_ff, R + C2)
        self.converter1 = nn.Linear(D, R * D)                          # U^(1)
        self.emb_dec = nn.Embedding(cfg.vocab_size, D)                 # デコーダ側の Embedder(d = D)
        self.decoder1 = _Stack(D, cfg.n_dec1_layers, cfg.n_heads, cfg.d_ff, R + C1)
        self.head = nn.Linear(D, cfg.vocab_size, bias=False)
        _init_weights(self)
        # 開始潜在は、正規化済みの大域状態 X(RMS ≈ 1)の代わりなので、同じ大きさで初期化する。
        # ゼロで初期化すると、全ゼロのベクトルが RMSNorm を通り、勾配が無限大になって学習が止まった(実際に起きた)。
        nn.init.normal_(self.start2, std=1.0)

    @property
    def meta_len(self) -> int:
        """メタ文脈(最上位の 1 チャンク)のトークン数 = C1·C2。"""
        return self.cfg.c1 * self.cfg.c2

    # --- 部品 ---
    def _expand(self, conv: nn.Linear, x: Tensor) -> Tensor:
        return conv(x).unflatten(-1, (self.cfg.r, self.cfg.d_model))

    def encode_units(self, tokens: Tensor) -> Tensor:
        """トークン (B, M1·C1) → 層 1 のチャンク要約 A^(1) (B, M1, D)。連結のチャンカー。"""
        B = tokens.size(0)
        return self.emb_enc(tokens).reshape(B, -1, self.cfg.d_model)

    def encode1_local(self, units: Tensor) -> Tensor:
        """dec2_input="enc_local": 層 1 のエンコーダを、メタ文脈(C2 チャンク)ごとに独立に動かす。

        units (B, M1, D)、M1 は C2 の倍数。位置番号はメタ文脈ごとに 0 から(生成時の窓のキャッシュと同じ)。
        """
        B, M1, D = units.shape
        C2 = self.cfg.c2
        return self.encoder1(units.reshape(B * (M1 // C2), C2, D)).reshape(B, M1, D)

    def summarize2(self, x1: Tensor) -> Tensor:
        """層 1 の状態 (B, M2·C2, D) → 層 2 のチャンク要約 A^(2) (B, M2, D)。"""
        B = x1.size(0)
        return self.chunker2(x1.reshape(B, -1, self.cfg.c2 * self.cfg.d_model))

    def reconstruct1(self, ctx2: Tensor, cache_stats: list | None = None) -> Tensor:
        """層 2 のデコーダ G^(2): 条件 ctx2 (N, D) → 層 1 の復元 X̂^(1) (N, C2, D)。

        自分の出力を次の入力に戻す自己回帰(簡略化 5)。KV キャッシュで C2 歩進める。
        """
        R, C2 = self.cfg.r, self.cfg.c2
        cache = self.decoder2.new_cache()
        y = self.decoder2(self._expand(self.converter2, ctx2), cache, 0)[:, -1]
        outs = [y]
        for j in range(1, C2):
            y = self.decoder2(y.unsqueeze(1), cache, R + j - 1)[:, -1]
            outs.append(y)
        if cache_stats is not None:
            cache_stats.append(cache.numel())
        return torch.stack(outs, 1)

    def _reconstruct1_train(self, ctx2: Tensor, x1_prev: Tensor | None = None) -> Tensor:
        """学習用(勾配を流す)。reconstruct1 と同じ計算を、キャッシュなしで C2 回の全体計算で行う。

        x1_prev (N, C2, D) を渡すと(dec2_input="enc")、自分の出力の代わりにエンコーダ側の X^(1) を入力に使う。
        1 回の因果マスク付きの計算で、C2 個の出力が同時に出る(位置 R-1+j の出力が X̂^(1)_j)。
        """
        seq = self._expand(self.converter2, ctx2)
        if x1_prev is not None:
            full = torch.cat([seq, x1_prev[:, :-1]], dim=1)                     # (N, R + C2 - 1, D)
            return self.decoder2(full)[:, self.cfg.r - 1:]
        outs = []
        for _ in range(self.cfg.c2):
            y = self.decoder2(seq)[:, -1]
            outs.append(y)
            seq = torch.cat([seq, y.unsqueeze(1)], dim=1)
        return torch.stack(outs, 1)

    # --- 教師強制(学習・評価) ---
    def forward_with_states(self, idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """返り値: (ロジット (B, T, V), エンコーダ側 X^(1), デコーダ側 X̂^(1))。後の 2 つは詰め物込みの長さ。"""
        B, T = idx.shape
        C1, C2, R, D = self.cfg.c1, self.cfg.c2, self.cfg.r, self.cfg.d_model
        pad = (-T) % self.meta_len
        if pad:
            idx = F.pad(idx, (0, pad))
        M1 = idx.size(1) // C1
        M2 = M1 // C2
        dec2 = self.cfg.dec2_input
        units = self.encode_units(idx)
        X1 = self.encode1_local(units) if dec2 == "enc_local" else self.encoder1(units)   # (B, M1, D)
        X2 = self.encoder2(self.summarize2(X1))                                     # (B, M2, D)
        ctx2 = torch.cat([self.start2.expand(B, 1, D), X2[:, :-1]], dim=1)          # チャンク g の条件 = X^(2)_{g-1}
        ctx2 = ctx2.reshape(B * M2, D)
        x1_prev = X1.reshape(B * M2, C2, D) if dec2 in ENC_INPUTS else None
        Xhat1 = self._reconstruct1_train(ctx2, x1_prev)                             # (B·M2, C2, D)
        if dec2 in ("enc_hat", "enc_hat_sg"):
            # 修正案 (a): 1 回目の X̂^(1) を 2 回目の入力にする(RecGen が X̂^(1) を戻すのに合わせる。当方の推測)
            first = Xhat1.detach() if dec2 == "enc_hat_sg" else Xhat1
            Xhat1 = self._reconstruct1_train(ctx2, first)
        Xhat1 = Xhat1.reshape(B, M1, D)
        tok_in = self.emb_dec(idx).view(B, M1, C1, D)[:, :, :C1 - 1]
        seq = torch.cat([self._expand(self.converter1, Xhat1), tok_in], dim=2).view(B * M1, R + C1 - 1, D)
        h = self.decoder1(seq)[:, R - 1:]
        logits = self.head(h).view(B, M1 * C1, -1)[:, :T]
        return logits, X1, Xhat1

    def forward(self, idx: Tensor) -> Tensor:
        return self.forward_with_states(idx)[0]

    def loss(self, idx: Tensor) -> tuple[Tensor, dict]:
        """L_PHOTON = L_token + α L_rec(簡略化 3: L_rec は層 2→1 の境界だけ)。"""
        logits, X1, Xhat1 = self.forward_with_states(idx)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), idx.reshape(-1))
        target = X1.detach() if self.cfg.rec_stop_grad else X1
        rec = (1 - F.cosine_similarity(Xhat1, target, dim=-1)).mean()
        total = ce + self.cfg.alpha * rec if self.cfg.alpha else ce
        return total, {"token": ce.detach(), "rec": rec.detach()}

    # --- 生成(HierGen / RecGen) ---
    @torch.no_grad()
    def decode(self, prompt: Tensor, n_new: int, forced: Tensor | None = None, greedy: bool = True,
               generator: torch.Generator | None = None, mode: str = "rec",
               timings: dict | None = None) -> tuple[Tensor, Tensor, dict]:
        """mode="hier": HierGen(生成した単位を下から上へ再エンコードし、層 1・層 2 の両方の KV を伸ばす)
        mode="rec" : RecGen(prefill 後は層 1 の KV を捨て、層 2 だけを、デコーダ側の復元 X̂^(1) の要約で更新する)
        mode="rec_win": dec2_input="enc" のときだけ。RecGen + メタ文脈の中だけの層 1 エンコーダ(簡略化 5、論文には無い)
        dec2_input="enc_local" の mode="hier" は、層 1 のエンコーダをメタ文脈の中だけで動かす(学習時と同じ)ので、
        層 1 のエンコーダの KV は大域には残らない。"enc_hat(_sg)" の mode="hier" は G^(2) を 2 本のキャッシュで進める。
        """
        dec2 = self.cfg.dec2_input
        enc = dec2 in ENC_INPUTS
        local1 = dec2 == "enc_local"
        hat = dec2 in ("enc_hat", "enc_hat_sg")
        if mode not in ("hier", "rec", "rec_win"):
            raise ValueError(f"mode は 'hier' / 'rec' / 'rec_win': {mode}")
        if mode == "rec_win" and dec2 != "enc":
            raise ValueError("mode='rec_win' は dec2_input='enc' のときだけ使えます")
        # G^(2) を 1 チャンクずつ進める(入力にエンコーダ側の X^(1) を戻す)か、先に C2 個まとめて復元するか
        incremental = enc and mode in ("hier", "rec_win")
        use_win = mode == "rec_win" or (local1 and mode == "hier")   # メタ文脈の中だけの層 1 エンコーダを使うか
        t0 = _now(prompt)
        B, P = prompt.shape
        C1, C2, R, D = self.cfg.c1, self.cfg.c2, self.cfg.r, self.cfg.d_model
        Bm = self.meta_len
        cache1, cache2 = self.encoder1.new_cache(), self.encoder2.new_cache()
        n_meta = P // Bm
        # 1 回だけの階層 prefill(プロンプトの完全なメタ文脈ぶん)
        if n_meta:
            units = self.encode_units(prompt[:, :n_meta * Bm])
            X1 = self.encode1_local(units) if local1 else self.encoder1(units, cache1, 0)
            ctx2 = self.encoder2(self.summarize2(X1), cache2, 0)[:, -1]
        else:
            ctx2 = self.start2.expand(B, D)
        if mode != "hier" or local1:
            cache1 = None                                    # RecGen(と enc_local): 層 1 のエンコーダ側キャッシュを持たない
        t1 = _now(ctx2)
        t, out, logits_all, local_sizes = n_meta * Bm, [], [], []
        while len(out) < n_new:
            if incremental:
                dcache = self.decoder2.new_cache()           # G^(2) の局所キャッシュ(メタ文脈の間だけ保持)
                wcache = self.encoder1.new_cache() if use_win else None
                first = self._expand(self.converter2, ctx2)
                xh = [self.decoder2(first, dcache, 0)[:, -1]]
                if hat:                                      # 1 回目(入力 = X^(1))の G^(2) を別のキャッシュで進める
                    acache = self.decoder2.new_cache()
                    xa = [self.decoder2(first, acache, 0)[:, -1]]
            else:
                Xhat1 = self.reconstruct1(ctx2, local_sizes)  # (B, C2, D): 実トークンに依らない
            x1_units = []
            for u in range(C2):
                cond = xh[u] if incremental else Xhat1[:, u]
                lcache = self.decoder1.new_cache()
                h = self.decoder1(self._expand(self.converter1, cond), lcache, 0)[:, -1]
                unit = []
                for j in range(C1):
                    logits = self.head(h)
                    if t < P:
                        tok = prompt[:, t]
                    else:
                        i = len(out)
                        tok = forced[:, i] if forced is not None else _choose(logits, greedy, generator)
                        out.append(tok)
                        logits_all.append(logits)
                    unit.append(tok)
                    t += 1
                    if len(out) == n_new:
                        break
                    if j < C1 - 1:
                        h = self.decoder1(self.emb_dec(tok).unsqueeze(1), lcache, R + j)[:, -1]
                # 同時に保持している局所キャッシュの合計(incremental では G^(2)・窓エンコーダの分も同時に持つ)
                held = lcache.numel()
                if incremental:
                    held += dcache.numel() + (wcache.numel() if wcache is not None else 0)
                    held += acache.numel() if hat else 0
                local_sizes.append(held)
                if len(out) == n_new and len(unit) < C1:
                    break
                done = len(out) == n_new
                x1 = None
                if mode == "hier" and not local1:            # HierGen: 単位を下から上へ再エンコード
                    x1 = self.encoder1(self.encode_units(torch.stack(unit, 1)), cache1, cache1.length())
                elif use_win and (local1 or (u < C2 - 1 and not done)):
                    # メタ文脈の中だけの層 1 エンコーダ(enc_local は学習時と同じ。rec_win は学習時とは違う)
                    x1 = self.encoder1(self.encode_units(torch.stack(unit, 1)), wcache, wcache.length())
                    local_sizes.append(dcache.numel() + wcache.numel())   # G^(1) の局所キャッシュはもう要らない
                if mode == "hier":
                    x1_units.append(x1)
                if incremental and u < C2 - 1 and not done:  # 次の層 1 チャンクの条件を G^(2) で 1 歩作る
                    if hat:                                  # 2 回目の入力 = 1 回目の出力 X̂^(1)_u(学習時と同じ)
                        xa.append(self.decoder2(x1, acache, R + u)[:, -1])
                        x1 = xa[u].unsqueeze(1)
                    xh.append(self.decoder2(x1, dcache, R + u)[:, -1])
                if done and u < C2 - 1:
                    break
            else:
                # メタ文脈を生成し終えた: 最上位層を 1 歩進める
                if mode == "hier":
                    src = torch.cat(x1_units, 1)
                else:
                    src = torch.stack(xh, 1) if incremental else Xhat1
                ctx2 = self.encoder2(self.summarize2(src), cache2, cache2.length())[:, -1]
                continue
            break
        _record(timings, t0, t1, prompt)
        g = cache2.numel() + (cache1.numel() if cache1 is not None else 0)
        gb = cache2.nbytes() + (cache1.nbytes() if cache1 is not None else 0)
        stats = {"global_kv": g, "local_kv_peak": max(local_sizes), "global_kv_bytes": gb,
                 "enc1_kv": cache1.numel() if cache1 is not None else 0, "enc2_kv": cache2.numel()}
        return torch.stack(out, 1), torch.stack(logits_all, 1), stats


# ---------------------------------------------------------------------------
# KV キャッシュの理論式(この実装で、生成後に保持している要素数を厳密に数える式)
# ---------------------------------------------------------------------------


def kv_elements_formula(kind: str, cfg: ModelConfig, total_len: int, batch: int = 1,
                        mode: str = "rec") -> dict:
    """プロンプト + 生成の合計 total_len トークンを処理し終えた時点の KV 要素数(K と V の両方)。

    論文 §2.3.2 の KV Cache Size の考え方:
      通常   : O(T)
      Block  : O(T/C) の大域 + O(R+C) の局所
      HierGen: Σ_l O(T/C̄_l) の大域 + 局所(論文の表: HierGen のサイズ Σ_l O(T/C_l))
      RecGen : O(T/C̄_L) の大域 + 局所
    ここでは定数まで含めて、この実装が実際に保持する数に合わせる。
    dec2_input="enc" の hier / rec_win は G^(2) を 1 チャンクずつ進めるので、G^(2) と G^(1)(rec_win は窓エンコーダも)の
    局所キャッシュを同時に持つ。局所の最大はその和になる(既定と "enc" の rec は、先に G^(2) を済ませるので最大値)。
      - 通常: 先頭の BOS を含め、最後に生成したトークンは入力しないので、位置数は total_len。
      - 大域スタックは、完成したチャンクの数だけ位置を持つ(floor)。
      - 局所デコーダは、R 本の条件 + C−1 個のトークンまで(最後のトークンは入力しない)。
    """
    D = cfg.d_model
    per_pos = 2 * D * batch      # K と V、各 D 要素
    if kind == "vanilla":
        g, local = cfg.n_layers * per_pos * total_len, 0
    elif kind == "block":
        g = cfg.n_block_layers * per_pos * (total_len // cfg.block_len)
        local = cfg.n_token_layers * per_pos * (cfg.r + cfg.block_len - 1)
    elif kind == "photon":
        Bm = cfg.c1 * cfg.c2
        g2 = cfg.n_enc2_layers * per_pos * (total_len // Bm)
        dec2 = cfg.dec2_input
        g1 = cfg.n_enc1_layers * per_pos * (total_len // cfg.c1) if mode == "hier" and dec2 != "enc_local" else 0
        g = g1 + g2
        d2 = cfg.n_dec2_layers * per_pos * (cfg.r + cfg.c2 - 1)
        d1 = cfg.n_dec1_layers * per_pos * (cfg.r + cfg.c1 - 1)
        w = cfg.n_enc1_layers * per_pos               # メタ文脈の中だけの層 1 エンコーダ: 1 チャンクあたり
        if dec2 == "enc" and mode in ("hier", "rec_win"):
            local = d2 + d1 + (w * (cfg.c2 - 1) if mode == "rec_win" else 0)
        elif dec2 == "enc_local" and mode == "hier":
            # 最後のチャンクを窓に入れる時点(G^(1) の局所キャッシュは不要)も含めた最大
            local = max(d2 + d1 + w * (cfg.c2 - 1), d2 + w * cfg.c2)
        elif dec2 in ("enc_hat", "enc_hat_sg") and mode == "hier":
            local = 2 * d2 + d1                       # G^(2) の 1 回目・2 回目のキャッシュ + G^(1)
        else:
            local = max(d2, d1)
    else:
        raise ValueError(kind)
    return {"global_kv": g, "local_kv_peak": local, "total": g + local}


def build_model(kind: str, cfg: ModelConfig) -> _LMBase:
    return {"vanilla": VanillaLM, "block": BlockTransformerLM, "photon": PhotonLM}[kind](cfg)
