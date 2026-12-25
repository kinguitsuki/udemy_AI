🌐 [English](en/onboarding.md) | **日本語**

# 新人向け オンボーディングガイド
## Transformer NLP 実装プロジェクトへようこそ

> このドキュメントは「機械学習をほとんど知らない」人でも読めるように書かれています。  
> 数式よりも「例え話」と「実際に動かしてみること」を重視しています。

---

## もくじ

1. [このプロジェクトは何をするもの?](#1-このプロジェクトは何をするもの)
2. [Transformer を超わかりやすく説明する](#2-transformer-を超わかりやすく説明する)
3. [プロジェクトの地図（ファイル構成）](#3-プロジェクトの地図ファイル構成)
4. [まず動かしてみよう（ハンズオン）](#4-まず動かしてみようハンズオン)
5. [コードを読む順番とポイント](#5-コードを読む順番とポイント)
6. [3 つのモデルの違いを理解する](#6-3-つのモデルの違いを理解する)
7. [学習の仕組みを理解する](#7-学習の仕組みを理解する)
8. [よくある質問 Q&A](#8-よくある質問-qa)
9. [理解度チェック（演習問題）](#9-理解度チェック演習問題)
10. [次のステップ](#10-次のステップ)

---

## 1. このプロジェクトは何をするもの?

このプロジェクトは、**Transformer（トランスフォーマー）** という技術を使って  
3 種類の文章処理タスクを実行する AI モデルを実装したものです。

### 3 つのタスク

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  タスク1: テキスト生成（GPT）                               │
│  入力: "Once upon a time"                                   │
│  出力: "Once upon a time there was a little girl..."        │
│                                                             │
│  タスク2: 感情分析（BERT）                                  │
│  入力: "this movie was absolutely wonderful"                │
│  出力: Positive (信頼度 87%)                                │
│                                                             │
│  タスク3: 要約（Seq2Seq）                                   │
│  入力: "The neural network was trained on a large           │
│         dataset and achieved state of the art..."           │
│  出力: "Neural network achieves top performance"            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### これは何の役に立つの?

ChatGPT・Google 翻訳・記事の要約機能など、  
現代の AI サービスの多くがこの「Transformer」という仕組みを使っています。  
このプロジェクトは、その仕組みをゼロから手で実装して学ぶためのものです。

---

## 2. Transformer を超わかりやすく説明する

### 2-1. そもそも「モデルが文章を理解する」とはどういうこと?

コンピュータは文字をそのまま処理できません。  
まず文字を「数字のリスト」に変換する必要があります。

```
"hello world"
    ↓ トークン化
["hello", "world"]
    ↓ 数字に変換（ID化）
[42, 156]
    ↓ ベクトルに変換（埋め込み）
[0.2, -0.5, 0.8, ...] （256次元のベクトル）
[0.7,  0.1, -0.3, ...]
```

各単語が「256次元のベクトル」（256個の数字の組み合わせ）で表される。  
**意味が似た単語は、ベクトルも似た値になる**ように学習される。

### 2-2. Attention（アテンション）って何?

Transformer の核心は「Attention（注目）」という仕組みです。

**例え話: 「銀行」という単語の意味を決める**

```
文A: "I went to the bank to deposit money."
文B: "We sat by the bank of the river."
```

人間なら「bank」が「銀行」か「川岸」かを周りの単語から判断できます。  
Attention は、各単語が「他のどの単語に注目するか」を学習する仕組みです。

```
文A の "bank" は...
  "deposit"(0.8) に強く注目  → 「銀行」と判断
  "money"(0.6)  にも注目
  "river"(0.01) はほぼ無視

文B の "bank" は...
  "river"(0.9) に強く注目   → 「川岸」と判断
  "deposit"(0.02) はほぼ無視
```

この「どこに注目するか」の重みを自動的に学習するのが Attention です。

### 2-3. Q・K・V って何? 辞書で例えると...

Attention には Q（Query）・K（Key）・V（Value）という 3 つの要素があります。

**図書館の司書に例えると:**

```
Q (Query)  = 「あなたが探している本のテーマ」
             例: "機械学習の入門書を探しています"

K (Key)    = 「各本の背表紙に書かれたキーワード」
             例: "機械学習", "プログラミング", "小説", ...

V (Value)  = 「各本の実際の内容」
             例: 本1の内容, 本2の内容, 本3の内容, ...

Attention  = Q と K を照合して「関係が深い本」を見つけ、
             その V（内容）を重み付けして返す
```

コードでは `transformer/attention.py` がこれを実装しています。

### 2-4. なぜ「Multi-Head（マルチヘッド）」が必要?

1 つの Attention だけでは、1 つの観点からしか単語の関係を見られません。

```
ヘッド1: 文法的な関係を学習  ("I" と "went" の主語-動詞関係)
ヘッド2: 意味的な関係を学習  ("bank" と "money" のお金に関する関係)
ヘッド3: 位置的な関係を学習  (近い単語同士の関係)
ヘッド4: 参照関係を学習      ("it" がどの名詞を指しているか)
```

**例え話**: 料理を評価するとき、  
「味」「見た目」「コスパ」「サービス」を別々の人が評価して総合判断するようなもの。

### 2-5. Encoder と Decoder の違いは?

```
Encoder（エンコーダ）:
  入力を「読んで理解する」部分
  全ての単語が互いに参照し合える（双方向）
  例: 「原文を理解する」「感情を判断する」

Decoder（デコーダ）:
  出力を「書き出す」部分  
  過去の出力だけを参照できる（左から右への一方向）
  ← 未来を見てしまうと「カンニング」になるため
  例: 「翻訳文を生成する」「要約文を生成する」
```

```
Encoder だけ使うモデル → BERT（感情分析・分類）
Decoder だけ使うモデル → GPT（テキスト生成）
両方使うモデル         → Seq2Seq（要約・翻訳）
```

---

## 3. プロジェクトの地図（ファイル構成）

### 全体マップ

```
udemy_AI/
│
├── 🏗️ transformer/          ← Transformer の「部品工場」
│   ├── attention.py          Q・K・V のAttention計算
│   ├── positional_encoding.py 位置情報の付加
│   ├── encoder.py            Encoderブロック
│   ├── decoder.py            Decoderブロック
│   └── transformer.py        EncoderとDecoderを組み合わせた完成品
│
├── 🤖 models/               ← 完成したAIモデル（部品を組み合わせて作る）
│   ├── gpt.py               テキスト生成モデル
│   ├── bert.py              感情分析モデル
│   └── seq2seq.py           要約モデル
│
├── 📦 data/                 ← データの前処理
│   ├── tokenizer.py         テキスト → 数字リスト への変換
│   └── dataset.py           モデルが学習できる形式に整形
│
├── 🎓 train.py              ← 学習スクリプト（「勉強させる」プログラム）
├── 🔮 generate.py           ← 推論スクリプト（「使う」プログラム）
│
└── 📚 docs/                 ← ドキュメント（いまここ）
    ├── onboarding.md        このファイル
    ├── architecture.md      詳細なアーキテクチャ解説
    └── tutorial.md          実行方法ガイド
```

### ファイル間の依存関係（どのファイルがどのファイルを使っているか）

```
train.py・generate.py
    ↓ 使う
  models/ の各モデル (GPT, BERT, Seq2Seq)
    ↓ 使う
  transformer/ の部品 (Encoder, Decoder, Attention, ...)
    ↓ 使う
  data/ のトークナイザ・データセット
```

つまり `transformer/` が一番低いレベルの部品で、  
`train.py` / `generate.py` が一番高いレベルの「使う」側のコードです。

---

## 4. まず動かしてみよう（ハンズオン）

### Step 1: 環境準備

```bash
# プロジェクトのディレクトリに移動
cd c:\project\practice\udemy_AI

# パッケージをインストール
pip install -r requirements.txt
```

インストールされるもの:
- **torch**: PyTorch（機械学習ライブラリ）
- **numpy**: 数値計算ライブラリ

### Step 2: テキスト生成モデルを学習させてみる

```bash
python train.py --task generation --epochs 20 --save_path checkpoints/gpt.pt
```

**何が起きているか:**

```
1. サンプルテキスト 15 文を用意する
2. 各単語に ID を割り当てる（語彙を作る）
3. GPT モデルを作る（最初は完全にランダムな予測）
4. 20 回繰り返して「次の単語を予測する」練習をさせる
5. 練習のたびに予測が上手くなっていく（Loss が下がる）
6. 完成したモデルをファイルに保存
```

**出力の見方:**

```
Using device: cpu                    ← CPU を使っている（GPU なし）
Task: generation                     ← テキスト生成タスク
Vocab size: 115                      ← 115 種類の単語・記号を知っている
Dataset size: 15 (train: 12, val: 3) ← 12 文で学習し、3 文は確認用に取っておく
Total parameters: 411,520            ← モデルの「調整できる数字」の数
Epoch 1/20 | Loss: 4.7375 | Val Loss: 4.7834 | LR: ...   ← 1回目の練習結果
Epoch 2/20 | Loss: 4.6809 | Val Loss: 4.7739 | LR: ...   ← 2回目（Loss が下がっている）
...
Epoch 20/20 | Loss: 4.3712 | Val Loss: 4.7255 | LR: ...  ← 20回目
Checkpoint saved to: checkpoints/gpt.pt  ← 保存完了
```

実測値（CPU, PyTorch 2.16, `--seed 42`）。環境やバージョンが違うと、値は少し変わります。  
この設定（学習率は既定の 1e-4）では、20 回では Loss はまだ少ししか下がりません。`--lr 1e-3` にすると速く下がります。

> **Loss（損失）とは?**  
> 「どれだけ間違えたか」を表す数字。**小さいほど良い**。  
> 完璧に予測できれば 0 になる。ランダムな予測だと `log(語彙数) = log(115) ≈ 4.7` になる。  
> **Val Loss** は、学習に使っていない文での Loss。Loss だけが下がって Val Loss が上がるときは、丸暗記（過学習）している。

### Step 3: 学習したモデルで文章を生成してみる

```bash
python generate.py \
  --task generation \
  --checkpoint checkpoints/gpt.pt \
  --text "the quick brown fox"
```

**出力例（説明用の例示。実測ではありません）:**

```
Input: the quick brown fox
--------------------------------------------------
Generated: the quick brown fox jumps over the lazy dog
```

付属データは 15 文だけなので、実際には意味の通らない文や、すぐ終わる文になることが多いです。

### Step 4: 感情分析も試してみる

```bash
# 学習（30 エポック）
python train.py --task sentiment --epochs 30 --save_path checkpoints/bert.pt

# 推論
python generate.py --task sentiment --checkpoint checkpoints/bert.pt \
  --text "this movie was absolutely wonderful"
```

**出力例（説明用の例示。実測ではありません）:**

```
Sentiment: Positive (confidence: 87.32%)
```

---

## 5. コードを読む順番とポイント

### 🔰 初心者向け: 5 ファイルだけ読む

初めてコードを読むときは、以下の 5 ファイルだけで全体が掴めます。

---

#### ① `data/tokenizer.py` — テキストを数字に変換する

```python
# このファイルが解決する問題:
# コンピュータは文字を直接扱えないので、全ての単語に番号をつける

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world"])  # 語彙を作る

# "hello world" → [1, 42, 156, 2]
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
#                                         ↑ BOS=文の始まり記号  ↑ EOS=文の終わり記号

# [1, 42, 156, 2] → "hello world" に戻す
text = tokenizer.decode(ids)
```

**ポイント**: 特殊トークンには固定の番号が割り当てられている

| 記号 | 番号 | 役割 |
|------|------|------|
| `<PAD>` | 0 | 埋め草（長さを揃えるため） |
| `<BOS>` | 1 | 文の始まり |
| `<EOS>` | 2 | 文の終わり |
| `<UNK>` | 3 | 知らない単語 |
| `<CLS>` | 4 | 分類用の先頭記号（BERT） |

---

#### ② `transformer/attention.py` — Attention の計算

```python
# このファイルが解決する問題:
# 各単語が「他のどの単語に注目すべきか」を計算する

# ScaledDotProductAttention: Q・K・V から注目度を計算
# MultiHeadAttention: 複数の観点で並列に注目度を計算
```

コードを読むときの注目ポイント:

```python
# attention.py の核心部分（ScaledDotProductAttention.forward）

# 1. 類似度スコアを計算（Q と K の内積）
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

# 2. マスク: 参照してはいけない位置を -∞ にする
scores = scores.masked_fill(mask == 0, float('-inf'))

# 3. softmax で「注目度（確率）」に変換
attn_weights = F.softmax(scores, dim=-1)

# 4. 注目度で Value を重み付けして返す
output = torch.matmul(attn_weights, value)
```

---

#### ③ `models/bert.py` — 最もシンプルなモデル

モデルの中で一番コードが短く（67行）、構造がシンプルです。

```python
# BERTClassifier の forward メソッドの処理順序:
#
# 入力: ["CLS", "this", "movie", "was", "wonderful", "PAD", "PAD"]
#   ↓ Encoder（Self-Attention を N 回繰り返す）
# 出力: 各単語に「文脈を加味した表現」が付く
#   ↓ [CLS] の表現だけ取り出す（index 0）
# [CLS] 表現: (batch, d_model)
#   ↓ 分類ヘッド（全結合層 2 枚）
# 出力: (batch, 3) ← 3 クラス (Negative/Positive/Neutral)
```

---

#### ④ `train.py` — 学習の全体フロー

```python
# main() 関数を上から読むと全体フローがわかる

# 1. 引数を解析（--task, --epochs, --lr ...）
args = parser.parse_args()

# 2. データを準備
data = get_sample_data(args.task)

# 3. トークナイザ + Dataset を作る
tokenizer, dataset = build_tokenizer_and_dataset(args.task, data, args)

# 4. モデルを作る
model = build_model(args.task, tokenizer, args)

# 5. オプティマイザ（学習の更新方法）を設定
optimizer = AdamW(model.parameters(), lr=args.lr)

# 6. 学習ループを回す
for epoch in range(args.epochs):
    loss = train_epoch(model, dataloader, optimizer, ...)
    print(f"Loss: {loss}")

# 7. 保存
torch.save(checkpoint, args.save_path)
```

---

#### ⑤ `generate.py` — 推論の全体フロー

```python
# main() の処理順序

# 1. チェックポイント（学習済みモデル）を読み込む
model_state, tokenizer, saved_args = load_checkpoint(args.checkpoint, device)

# 2. 学習時と同じ構造のモデルを作り直す
model = build_model_from_args(args.task, tokenizer, saved_args)

# 3. 保存してあった重みを読み込む
model.load_state_dict(model_state)

# 4. 推論モードに切り替え（Dropout を無効化）
model.eval()

# 5. 推論を実行
result = run_generation(model, tokenizer, args.text, device, ...)
```

---

## 6. 3 つのモデルの違いを理解する

### 一番大切な概念: Attention の「向き」

```
GPT (テキスト生成):
  "the quick brown fox"
      ↑    ↑     ↑    ↑
  各単語は「左側の単語」しか見えない

  理由: 右側を見てしまうと「答えを先に知った状態で予測する」
        カンニングになってしまう

──────────────────────────────────────

BERT (感情分析):
  "the quick brown fox"
      ↕    ↕     ↕    ↕
  各単語が「全ての単語」を参照できる

  理由: 文の意味を正しく理解するには
        左右両方の文脈が必要

──────────────────────────────────────

Seq2Seq (要約):
  エンコーダ（原文を読む）:
    全ての単語を双方向で参照（BERT と同じ）

  デコーダ（要約を書く）:
    自分より左の単語だけ参照（GPT と同じ）
    + エンコーダの出力も参照（Cross-Attention）
```

### 3 つのモデルの使い分け

```
                あなたが作りたいのは?
                        │
          ┌─────────────┼──────────────┐
          │             │              │
    テキスト生成    感情/分類       翻訳・要約
   （続きを書く）  （判断する）    （変換する）
          │             │              │
         GPT           BERT         Seq2Seq
    models/gpt.py  models/bert.py  models/seq2seq.py
```

---

## 7. 学習の仕組みを理解する

### 「学習」って何が起きているの?

```
学習の本質: 「予測」→「正解と比較」→「少し修正」→ 繰り返し

例: GPT のテキスト生成の学習

入力文: "the quick brown fox jumps"

ステップ1: モデルが予測する（最初はランダム）
  "the" の次は? → "cat" と予測（間違い、正解は "quick"）

ステップ2: どれだけ間違えたか測る（Loss = 損失）
  "cat" と予測して正解が "quick" → Loss = 大きい値

ステップ3: 間違えた方向と逆に少し修正
  「"the" の次は "quick" に近い予測をしやすくなる」よう
  モデルの中の数字を少し変える

ステップ4: 次のサンプルで同じことを繰り返す

→ 何千回も繰り返すうちに予測が上手くなる
```

### Teacher Forcing（学習効率化の工夫）

```
【普通の生成】（推論時）
  t=0: BOS → "the" を生成
  t=1: "the" → "quick" を生成（"the" は自分が生成したもの）
  t=2: "quick" → "brown" を生成
  ...

【Teacher Forcing】（学習時）
  t=0: BOS → "the" を予測（正解は "the"）
  t=1: "the"（正解）→ "quick" を予測（正解は "quick"）
  t=2: "quick"（正解）→ "brown" を予測
  ...

ポイント: 学習時は「正解の単語」を次の入力として使う
→ 間違えても引きずらず、全位置の予測を一度に学習できる（高速！）
```

これを実装しているのが `data/dataset.py` の「1 ステップずらし」です:

```python
ids        = [BOS, t1, t2, t3, EOS]
input_ids  = ids[:-1]  # [BOS, t1, t2, t3]   ← モデルへの入力
target_ids = ids[1:]   # [t1,  t2, t3, EOS]  ← 予測すべき正解
```

### 勾配降下法（学習の仕組みの本質）

```
山の頂上 = Loss が高い状態（間違えている）
山の麓   = Loss が低い状態（上手く予測できている）

学習 = 山を下りていく作業

勾配（Gradient）= 「どの方向に山が急になっているか」
                = 「どのパラメータをどの方向に変えると Loss が下がるか」

optimizer.step() = 勾配の逆方向に少しだけパラメータを動かす

学習率（lr）= 1 回の歩幅の大きさ
  大きすぎ → 飛びすぎて谷底を通り越す（Loss が NaN になる）
  小さすぎ → 進むのが遅い（収束が遅い）
```

---

## 8. よくある質問 Q&A

**Q: PyTorch って何?**

A: 機械学習のための Python ライブラリです。行列計算や自動微分（勾配計算）を  
   簡単に行えます。TensorFlow と並ぶ 2 大機械学習フレームワークの 1 つです。

---

**Q: `tensor` って何?**

A: PyTorch の「多次元配列」です。Python の NumPy 配列に似ていますが、  
   GPU で高速計算できたり、勾配計算ができたりします。

```python
import torch

# 1次元テンソル（= 普通のリスト）
x = torch.tensor([1.0, 2.0, 3.0])

# 2次元テンソル（= 行列）
matrix = torch.tensor([[1, 2], [3, 4]])

# 形状を確認
print(x.shape)      # torch.Size([3])
print(matrix.shape) # torch.Size([2, 2])
```

---

**Q: `(batch, seq_len, d_model)` という形状はどういう意味?**

A: テンソルの「形」（次元）を表しています。

```
batch    = 一度に処理するサンプル数（例: 4文を同時処理）
seq_len  = 系列長（例: 1文の単語数）
d_model  = 各単語を何次元のベクトルで表すか（例: 128次元）

例: shape が (4, 10, 128) のテンソル
  → 4文が同時処理中
  → 各文は最大10単語
  → 各単語は128次元のベクトル
  → 全部で 4 × 10 × 128 = 5,120 個の数字がある
```

---

**Q: `nn.Module` って何?**

A: PyTorch でモデルを作るときのベースクラスです。  
   継承して `forward()` メソッドを実装することで、独自のモデルが作れます。

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 64)  # 線形層

    def forward(self, x):
        return self.linear(x)  # 処理内容を定義

model = MyModel()
output = model(input_tensor)  # forward() が自動で呼ばれる
```

---

**Q: `model.eval()` と `model.train()` の違いは?**

A:

| モード | Dropout | BatchNorm | 使うタイミング |
|--------|---------|-----------|-------------|
| `train()` | 有効（ランダムにゼロ化） | 学習時の統計を使う | 学習時 |
| `eval()` | 無効（全ニューロン使用） | 推定した統計を使う | 推論・検証時 |

推論時に `eval()` を忘れると、毎回結果が変わったり精度が落ちたりします。

---

**Q: `@torch.no_grad()` って何?**

A: この関数内では「勾配の計算をしない」という宣言です。  
   推論時はパラメータを更新しないので勾配は不要。  
   無効化することでメモリと時間を節約できます。

```python
@torch.no_grad()
def predict(model, x):
    return model(x)  # 勾配なしで実行（速い・省メモリ）
```

---

**Q: チェックポイントの `.pt` ファイルには何が入っている?**

A: `train.py` が保存する内容:

```python
{
    'model_state': {  # モデルの全パラメータ（重みの辞書）
        'encoder.embedding.weight': tensor(...),
        'encoder.layers.0.self_attn.W_q.weight': tensor(...),
        # ... 全パラメータ分
    },
    'tokenizer': {'token2id': {'<PAD>': 0, '<BOS>': 1, ...}},  # 語彙の辞書
    'args': {  # 学習時のハイパーパラメータ
        'task': 'generation',
        'd_model': 128,
        'num_heads': 4,
        # ...
    }
}
```

---

**Q: GPU がないと使えない?**

A: 使えます。CPU だけで動作します。  
   サンプルデータ（15〜20 件）なら CPU でも数分で学習が終わります。

---

## 9. 理解度チェック（演習問題）

以下の問題を解いて、理解を確認しましょう。  
実際に Python を動かしながら確認することをお勧めします。

---

### 問題 1: トークナイザを使ってみる

`data/tokenizer.py` を読んで、以下のコードを完成させてください。

```python
# ※ プロジェクトのルートディレクトリで実行

from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world this is a test"])

# Q1: "hello world" を BOS と EOS 付きでエンコードしてください
ids = ____

# Q2: そのIDリストを長さ10にパディングしてください
padded, mask = ____

print("IDs:", ids)
print("Padded:", padded)
print("Mask:", mask)
print("Vocab size:", tokenizer.vocab_size)
```

<details>
<summary>答えを見る</summary>

```python
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
padded, mask = tokenizer.pad(ids, max_length=10)
```

</details>

---

### 問題 2: Attention の形状を確認する

```python
import torch
from transformer.attention import MultiHeadAttention

attn = MultiHeadAttention(d_model=64, num_heads=4)

x = torch.randn(2, 6, 64)  # batch=2, seq_len=6, d_model=64

output, weights = attn(x, x, x)

# Q1: output の形状は?（予想してから print で確認）
# Q2: weights の形状は?
# Q3: weights の形状の各次元は何を意味する?

print("Output shape:", ____)
print("Weights shape:", ____)
```

<details>
<summary>答えを見る</summary>

```python
print("Output shape:", output.shape)
# → torch.Size([2, 6, 64])  (batch, seq_len, d_model)

print("Weights shape:", weights.shape)
# → torch.Size([2, 4, 6, 6])  (batch, num_heads, seq_q, seq_k)

# 各次元の意味:
# 2 = バッチサイズ（2サンプル同時処理）
# 4 = ヘッド数（4つの観点で Attention を計算）
# 6 = クエリの長さ（6単語それぞれが）
# 6 = キーの長さ（6単語のうちどれに注目するか）
```

</details>

---

### 問題 3: 因果マスクを確認する

```python
import torch
from transformer.transformer import Transformer

mask = Transformer.make_causal_mask(size=4, device=torch.device('cpu'))

# Q1: mask の形状は?
# Q2: mask[0, 0] を表示すると何が見える? その意味は?
# Q3: なぜ Decoder の Self-Attention にはこのマスクが必要か?

print("Mask shape:", ____)
print("Mask[0, 0]:\n", ____)
```

<details>
<summary>答えを見る</summary>

```python
print("Mask shape:", mask.shape)
# → torch.Size([1, 1, 4, 4])

print("Mask[0, 0]:\n", mask[0, 0])
# → tensor([[True,  False, False, False],
#            [True,  True,  False, False],
#            [True,  True,  True,  False],
#            [True,  True,  True,  True]])

# 意味: 各行が「その位置の単語が参照できる位置」
# 行0の単語: 自分（位置0）だけ参照できる
# 行1の単語: 位置0と1を参照できる（位置2,3は未来なので見えない）
# 行3の単語: 全て参照できる（左側に全単語がある）

# なぜ必要か:
# 学習時に「正解の未来トークン」を見てしまうと、
# 推論時（正解がない状態）と条件が違ってしまうため
```

</details>

---

### 問題 4: 損失計算の流れを追う

```python
import torch
import torch.nn as nn
from models.gpt import GPT
from data.tokenizer import SimpleTokenizer

# セットアップ
tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["the quick brown fox jumps"])

model = GPT(
    vocab_size=tokenizer.vocab_size,
    d_model=64,
    num_heads=4,
    num_layers=2,
    d_ff=256
)

# データ（1文のサンプル）
sentence = "the quick brown fox"
ids = tokenizer.encode(sentence, add_bos=True, add_eos=True)
input_ids  = torch.tensor([ids[:-1]])  # [BOS, "the", "quick", "brown"]
target_ids = torch.tensor([ids[1:]])   # ["the", "quick", "brown", EOS]

# Q1: model(input_ids) の出力の形状は?
logits = model(input_ids)
print("Logits shape:", logits.shape)

# Q2: 損失を計算してください（ignore_index=0 で PAD を無視）
criterion = nn.CrossEntropyLoss(ignore_index=0)
loss = ____
print("Loss:", loss.item())
```

<details>
<summary>答えを見る</summary>

```python
# Q1: (1, 4, vocab_size) ← (batch=1, seq_len=4, 各位置の次単語スコア)
print("Logits shape:", logits.shape)

# Q2: CrossEntropyLoss は (N, C) と (N,) の形を期待する
# → view(-1, ...) で平坦化してから渡す
loss = criterion(
    logits.view(-1, logits.size(-1)),  # (4, vocab_size)
    target_ids.view(-1)                 # (4,)
)
print("Loss:", loss.item())
# → 学習前なのでランダム予測に近い値（log(vocab_size) = log(12) ≈ 2.5 前後）が出る
```

</details>

---

### 問題 5: コードを追って理解する

`train.py` の `train_epoch()` 関数を読んで、以下の空欄を埋めてください。

```
学習の 1 ステップ（1 バッチ）の流れ:

1. optimizer.____()   → 前バッチの勾配をリセット
2. logits = model(___) → フォワードパス
3. loss = criterion(logits, target) → 損失計算
4. loss.____()        → バックプロパゲーション（勾配計算）
5. clip_grad_norm_()  → 勾配クリッピング
6. optimizer.____()   → パラメータ更新
```

<details>
<summary>答えを見る</summary>

```
1. optimizer.zero_grad()   → 前バッチの勾配をリセット
2. logits = model(input)   → フォワードパス
3. loss = criterion(...)   → 損失計算
4. loss.backward()         → バックプロパゲーション
5. clip_grad_norm_(...)     → 勾配クリッピング
6. optimizer.step()        → パラメータ更新
```

</details>

---

## 10. 次のステップ

### 基礎を固めた後にやること

**ステップA: コードを読む**
1. `transformer/attention.py` — Attention の全コードを追う
2. `models/gpt.py` — GPT の generate() を追って生成の仕組みを理解する
3. `models/seq2seq.py` — generate_summary() のループを追う

**ステップB: 実験する**
1. `--temperature` の値を変えて生成結果の変化を観察する
2. `--d_model` や `--num_layers` を変えて Loss の変化を観察する
3. 自分でサンプルデータを追加して学習させてみる

**ステップC: 改造する**
1. `get_sample_data()` に自分のテキストデータを追加する
2. `BERTClassifier` のクラス数を変えて別の分類タスクに使う
3. `generate.py` の `run_sentiment()` を改造して全クラスの確率を表示する

### 参照すべきドキュメント

| ドキュメント | 対象 | 内容 |
|------------|------|------|
| このファイル（onboarding.md） | 新人 | 概念・ハンズオン・演習問題 |
| [architecture.md](architecture.md) | 中級者 | 数式・設計判断の詳細 |
| [tutorial.md](tutorial.md) | 全員 | 実行方法・トラブルシューティング |
| [README.md](../README.md) | 全員 | プロジェクト概要・クイックスタート |

### 疑問が出たときは

1. **コードのコメントを読む** — 各ファイルに詳細な日本語コメントがあります
2. **docs/ を読む** — architecture.md に詳細な理論解説があります
3. **実際に動かして確認する** — `print()` デバッグが一番確実です

---

> このドキュメントについてわかりにくい箇所があれば、遠慮なく質問してください。  
> 「わからない」は恥ずかしいことではなく、ドキュメントが不足しているサインです。
