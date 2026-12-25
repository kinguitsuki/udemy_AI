"""
data/tokenizer.py — シンプルな単語レベルトークナイザ

【トークナイザとは?】
テキスト（文字列）をモデルが扱える整数列（トークン ID）に変換するモジュール。
NLP パイプラインの最初のステップ。

【トークン化の粒度の選択肢】
1. 文字レベル: "hello" → ['h','e','l','l','o']
   - 語彙サイズが小さい（英語なら約 70 文字）
   - 系列長が長くなる / 単語の意味が捉えにくい

2. 単語レベル（本実装）: "hello world" → ["hello", "world"]
   - 直感的で理解しやすい
   - 未知語（語彙外の単語）に弱い / 語彙サイズが大きくなりやすい

3. サブワード（BPE, SentencePiece）: "unhappy" → ["un", "happy"]
   - 実際の大規模モデル（GPT, BERT等）で使われる
   - 未知語に強い / 語彙サイズのバランスが良い

本実装は教育用のためシンプルな単語レベルを採用している。
実際のプロジェクトでは HuggingFace tokenizers ライブラリへの置き換えを推奨。

特殊トークン（PAD / BOS / EOS / UNK / CLS / SEP / MASK）を事前定義する。
"""

import re
import unicodedata
from collections import Counter


class SimpleTokenizer:
    """
    英語テキスト向けの単語レベルトークナイザ。

    英語以外の文字も落とさないが、日本語のように空白で区切らない言語は、
    ひと続きの文字列が 1 トークンになる(単語には分かれない)。

    パイプライン:
        テキスト
         ↓ build_vocab()    語彙を構築（学習データで事前実行）
         ↓ encode()         テキスト → トークン ID リスト
         ↓ pad()            バッチ処理のためにゼロパディング
         ↓ decode()         トークン ID リスト → テキスト（結果確認用）
    """

    # 特殊トークンとその固定 ID
    # 【ID を固定する理由】
    # 語彙を保存・復元したり、チェックポイントをまたいで使う場合に
    # 特殊トークンの ID が変わると学習済みの重みが正しく機能しなくなる。
    # 特殊トークンを固定 ID として予約することで互換性を保つ。
    SPECIAL_TOKENS = {
        '<PAD>':  0,   # パディング: バッチ内で系列長を揃えるための「埋め草」トークン
        '<BOS>':  1,   # 文頭 (Begin Of Sequence): 生成開始を示すトークン（GPT用）
        '<EOS>':  2,   # 文末 (End Of Sequence): 生成終了を示すトークン
        '<UNK>':  3,   # 未知語 (Unknown): 語彙に含まれないトークンの代替
        '<CLS>':  4,   # 分類 (Classification): BERT の先頭に置く特殊トークン
        '<SEP>':  5,   # 区切り (Separator): 文章の境界を示す（BERT の QA タスクで使用）
        '<MASK>': 6,   # マスク (Mask): BERT の Masked Language Model で使用
    }

    def __init__(self):
        """
        特殊トークンを初期状態の語彙として登録する。
        build_vocab() を呼ぶことで通常のトークンが追加されていく。
        """
        # token → ID の辞書（エンコード用）
        self.token2id = dict(self.SPECIAL_TOKENS)
        # ID → token の辞書（デコード用）。逆引きのために自動生成。
        self.id2token = {v: k for k, v in self.token2id.items()}
        self.vocab_size = len(self.token2id)

    def _tokenize(self, text: str) -> list[str]:
        r"""
        テキストをトークンのリストに変換する（語彙化の前処理）。

        処理内容:
            1. 小文字化: "Hello" と "hello" を同じトークンとして扱う
               （語彙サイズを削減し、大文字・小文字の違いを無視する）
            2. Unicode 正規化（NFC）: 「e + 結合アクセント」と「é」を同じ文字に揃える
            3. 正規表現で分割:
               [^\W\d_]+  文字の連続（é や日本語も含む） → 単語として認識
               \d+        数字の連続 → 数字トークン
               [^\w\s]|_ 単語文字でも空白でもない文字、または _ → 句読点・記号
            空白以外の文字は、どれも捨てない。

        例:
            "Hello, world!" → ["hello", ",", "world", "!"]
            "It's great."   → ["it", "'", "s", "great", "."]
            "café_1"        → ["café", "_", "1"]

        Args:
            text: 入力テキスト文字列

        Returns:
            トークンのリスト（特殊トークン含まず）
        """
        text = unicodedata.normalize('NFC', text.lower())
        # 文字列 / 数字列 / 非単語非空白文字（記号・句読点）と _ のいずれかにマッチ
        tokens = re.findall(r"[^\W\d_]+|\d+|[^\w\s]|_", text)
        return tokens

    def build_vocab(self, texts: list[str], min_freq: int = 1) -> None:
        """
        テキストリストから語彙を構築する。

        【処理の流れ】
        1. 全テキストをトークン化して出現頻度をカウント
        2. min_freq 以上の頻度を持つトークンを語彙に追加
        3. アルファベット順でソートして ID を割り当て

        【アルファベット順ソートの理由】
        ランダムな順序だと、同じテキストで build_vocab() を呼んでも
        毎回 ID が変わってしまう。ソートにより決定論的（再現可能）な
        語彙 ID 割り当てを保証する。

        Args:
            texts    : 語彙構築に使うテキストのリスト
            min_freq : 語彙に追加する最小出現頻度
                       低頻度語（タイポやレアな固有名詞）を UNK で代替することで
                       語彙サイズを抑制し、モデルの一般化を促す
        """
        counter = Counter()
        for text in texts:
            counter.update(self._tokenize(text))

        # sorted() でアルファベット順に決定論的な ID を割り当てる
        for token, freq in sorted(counter.items()):
            if freq >= min_freq and token not in self.token2id:
                idx = len(self.token2id)   # 現在の語彙サイズが次の ID になる
                self.token2id[token] = idx
                self.id2token[idx] = token

        self.vocab_size = len(self.token2id)

    def to_dict(self) -> dict:
        """
        保存用に、語彙を普通の辞書にして返す（JSON にもできる）。

        トークナイザを pickle すると、読み込み時に任意のコードを実行できてしまう。
        文字列と整数だけの辞書なら、torch.load(weights_only=True) で安全に読める。
        """
        return {'token2id': dict(self.token2id)}

    @classmethod
    def from_dict(cls, state: dict) -> 'SimpleTokenizer':
        """
        to_dict() の辞書からトークナイザを復元する。

        Raises:
            ValueError: 特殊トークンの ID が違う、または ID が 0 からの連番でないとき
        """
        token2id = dict(state['token2id'])
        if any(token2id.get(t) != i for t, i in cls.SPECIAL_TOKENS.items()):
            raise ValueError("語彙の特殊トークンの ID が、この版と一致しません")
        if sorted(token2id.values()) != list(range(len(token2id))):
            raise ValueError("語彙の ID が 0 からの連番になっていません")
        tokenizer = cls()
        tokenizer.token2id = token2id
        tokenizer.id2token = {i: t for t, i in token2id.items()}
        tokenizer.vocab_size = len(token2id)
        return tokenizer

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False,
               add_cls: bool = False, max_length: int = None) -> list[int]:
        """
        テキストをトークン ID のリストに変換する。

        【特殊トークン付加のガイドライン】
        add_bos=True  : GPT（生成タスク）で使用。モデルに「生成の開始」を知らせる。
        add_eos=True  : 生成の終了位置を学習させるために使用。
        add_cls=True  : BERT（分類タスク）で使用。先頭の [CLS] 表現を分類に使う。
        ※ add_cls と add_bos を同時に True にしてはいけない（両方先頭に付くと混乱する）

        Args:
            text       : エンコードするテキスト
            add_bos    : 先頭に BOS トークンを追加するか
            add_eos    : 末尾に EOS トークンを追加するか
            add_cls    : 先頭に CLS トークンを追加するか
            max_length : 指定した場合、特殊トークン付加後にこの長さで切り捨て

        Returns:
            トークン ID のリスト
        """
        tokens = self._tokenize(text)
        # 語彙にないトークンは UNK（ID=3）に置換
        # .get() のデフォルト値に SPECIAL_TOKENS['<UNK>'] を使用
        ids = [self.token2id.get(t, self.SPECIAL_TOKENS['<UNK>']) for t in tokens]

        # 特殊トークンの付加（CLS は BERT 用、BOS は GPT 用で排他的に使う）
        if add_cls:
            ids = [self.SPECIAL_TOKENS['<CLS>']] + ids
        if add_bos:
            ids = [self.SPECIAL_TOKENS['<BOS>']] + ids
        if add_eos:
            ids = ids + [self.SPECIAL_TOKENS['<EOS>']]

        # max_length による切り捨て（特殊トークン付加後に適用して長さを保証）
        if max_length is not None:
            ids = ids[:max_length]

        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        トークン ID のリストをテキストに復元する。

        Args:
            ids          : トークン ID のリスト
            skip_special : True の場合、PAD/BOS/EOS/CLS などの特殊トークンを出力から除外
                           False にすると特殊トークンも出力に含まれる（デバッグ用途）

        Returns:
            スペース区切りのテキスト文字列
            注: 元のテキストと完全には一致しない（記号間のスペースなど）
        """
        special_ids = set(self.SPECIAL_TOKENS.values())
        tokens = []
        for idx in ids:
            # skip_special=True かつ特殊トークン ID の場合はスキップ
            if skip_special and idx in special_ids:
                continue
            # 未知の ID の場合は '<UNK>' 文字列を出力
            tokens.append(self.id2token.get(idx, '<UNK>'))
        # スペース区切りで結合（英語テキストなのでスペース区切りが自然）
        return ' '.join(tokens)

    def pad(self, ids: list[int], max_length: int) -> tuple[list[int], list[int]]:
        """
        ID リストを max_length になるようにパディングする。

        【パディングの必要性】
        PyTorch の DataLoader はバッチ内の全サンプルを同じ形状のテンソルに揃える必要がある。
        各テキストは長さが異なるため、PAD トークンで埋めて統一する。

        【Attention Mask との関係】
        PAD トークンは意味のないダミーなので、モデルに参照させたくない。
        attention_mask=0 の位置にパディングマスクをかけることで
        Self-Attention が PAD を無視するようにする。

        Args:
            ids        : パディング前のトークン ID リスト
            max_length : 揃える系列長

        Returns:
            (padded_ids, attention_mask) のタプル
              padded_ids     : PAD で埋めた長さ max_length のリスト
              attention_mask : 有効トークン=1、PAD=0 のリスト
                               BERTClassifier の forward() に渡す
        """
        pad_id = self.SPECIAL_TOKENS['<PAD>']
        length = len(ids)
        padding_len = max(0, max_length - length)   # 追加するパディングの数

        # attention_mask: 有効トークン部分が 1、パディング部分が 0
        attention_mask = [1] * min(length, max_length) + [0] * padding_len

        # 長さが max_length を超えている場合は切り捨て、足りない場合は PAD で埋める
        padded_ids = ids[:max_length] + [pad_id] * padding_len

        return padded_ids, attention_mask
