🌐 [English](en/ml_fundamentals.md) | **日本語**

# 機械学習・LLM 基礎大全

> 対象読者: 機械学習・深層学習の経験がほぼゼロの初心者  
> ゴール: このドキュメントを読み終えると、本リポジトリの全コードが「なぜ、何をしているのか」まで理解できる

---

## 目次

| パート | テーマ |
|--------|--------|
| [Part 1](#part-1-テンソルと線形代数の基礎) | テンソルと線形代数の基礎 |
| [Part 2](#part-2-ニューラルネットワークの基礎部品) | ニューラルネットワークの基礎部品 |
| [Part 3](#part-3-transformer-の構成要素) | Transformer の構成要素 |
| [Part 4](#part-4-タスク別モデル) | タスク別モデル（GPT / BERT / Seq2Seq） |
| [Part 5](#part-5-学習と推論のパイプライン) | 学習と推論のパイプライン |
| [用語集](#用語集) | 本書で登場する専門用語一覧 |

---

# Part 1: テンソルと線形代数の基礎

## 1-1. テンソル（Tensor）とは何か

### 概念

**テンソル**とは、数値を格納する多次元配列です。

| 次元 | 名前 | 例 |
|------|------|-----|
| 0次元 | スカラー | 3.14 |
| 1次元 | ベクトル | [1, 2, 3] |
| 2次元 | 行列（マトリクス） | [[1,2],[3,4]] |
| 3次元以上 | テンソル（広義） | 画像 (H×W×C)、バッチ (B×L×D) |

### 深層学習でのテンソル形状の読み方

本プロジェクトで最もよく登場する形状：

```
(B, L, D)
 ↑  ↑  ↑
 |  |  +-- D: d_model（特徴ベクトルの次元数、例: 128）
 |  +-- L: seq_len（シーケンス長、例: 32 トークン）
 +-- B: batch_size（一度に処理するサンプル数、例: 16）
```

### コード例

```python
import torch

# スカラー
s = torch.tensor(3.14)
print(s.shape)   # torch.Size([])

# ベクトル（1次元）
v = torch.tensor([1.0, 2.0, 3.0])
print(v.shape)   # torch.Size([3])

# 行列（2次元）
m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(m.shape)   # torch.Size([2, 2])

# バッチ付きシーケンス（3次元）
x = torch.zeros(16, 32, 128)   # B=16, L=32, D=128
print(x.shape)   # torch.Size([16, 32, 128])
```

---

## 1-2. 行列積（Matrix Multiplication）

### なぜ必要か

深層学習の「変換」の本質は行列積です。  
たとえば「128次元ベクトルを64次元に圧縮する」= 128×64の行列を掛けるだけ。

### ルール

```
A: (m, n) × B: (n, p) → C: (m, p)
内側の次元（n）が一致していれば掛けられる
```

### 数値例

```
A = [[1, 2],     B = [[5, 6],      C = A @ B
     [3, 4]]          [7, 8]]

C[0,0] = 1×5 + 2×7 = 19
C[0,1] = 1×6 + 2×8 = 22
C[1,0] = 3×5 + 4×7 = 43
C[1,1] = 3×6 + 4×8 = 50

C = [[19, 22],
     [43, 50]]
```

### PyTorch コード

```python
import torch

A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # (2, 2)
B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])  # (2, 2)

C = torch.matmul(A, B)   # または A @ B
# 入力: A(2,2), B(2,2)
# 出力: C(2,2)
print(C)
# tensor([[19., 22.],
#         [43., 50.]])

# 3次元バッチでも同じ記法が使える（バッチ次元は自動でブロードキャスト）
A3 = torch.randn(16, 32, 128)   # (B, L, D)
W  = torch.randn(128, 64)        # (D, D_out)
out = A3 @ W                     # (16, 32, 64)  ← 各トークンに同じWを適用
```

---

## 1-3. ソフトマックス（Softmax）

### 概念

任意の実数ベクトルを「確率分布」（全要素の合計が1.0）に変換する関数。

```
softmax(z_i) = exp(z_i) / Σ exp(z_j)
```

### なぜ Attention に使うのか

Attention の重みは「どのトークンにどれだけ注目するか」の割合です。  
割合なので全部足すと 1.0 でないといけない → Softmax を使う。

### 数値例

```
入力スコア: z = [2.0, 1.0, 0.5]

exp(2.0) = 7.389
exp(1.0) = 2.718
exp(0.5) = 1.649
合計     = 11.756

softmax = [7.389/11.756, 2.718/11.756, 1.649/11.756]
        = [0.629,        0.231,        0.140]
合計    = 1.0  ✓
```

### 直感

スコアが大きいほど割合が大きくなる（exp で差が拡大）。  
「最大スコアのトークンにほぼ全注意を向ける」という Winner-takes-most の性質がある。

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.5])
w = F.softmax(z, dim=-1)
# 入力: (3,)  → 出力: (3,)  合計=1.0
print(w)   # tensor([0.6291, 0.2312, 0.1397])
```

---

## 1-4. ブロードキャスト（Broadcasting）

### 概念

形状が異なるテンソル同士を演算するとき、PyTorch が自動的に形状を合わせてくれる仕組み。

```python
x = torch.randn(16, 32, 128)   # (B, L, D)
b = torch.randn(128)            # (D,)

out = x + b   # PyTorch が b を (1, 1, 128) → (16, 32, 128) に自動拡張
# 各トークン位置に同じバイアスが加算される
```

### Attention での具体例

```python
mask = torch.zeros(1, 1, 32, 32)   # (1, 1, L, L)  ← head次元なし
# num_heads=4 の attention スコア: (16, 4, 32, 32)
scores = scores + mask             # ブロードキャスト：maskが (16,4,32,32) に自動拡張
```

---

# Part 2: ニューラルネットワークの基礎部品

## 2-1. 線形層（Linear Layer）

### 概念

入力ベクトルに行列積とバイアス加算を適用する最もシンプルな層。

```
y = x @ W^T + b
x: (*, in_features)
W: (out_features, in_features)  ← 学習パラメータ
b: (out_features,)              ← 学習パラメータ
y: (*, out_features)
```

### なぜ使うか

「特徴の組み合わせを学習する」のが線形層の役割。  
たとえば「速い」「赤い」という 2 つの特徴から「スポーツカー」概念を作れる。

```python
import torch.nn as nn

# 128次元 → 256次元に変換
layer = nn.Linear(128, 256)

x = torch.randn(16, 32, 128)   # (B, L, 128)
y = layer(x)                    # (B, L, 256)
```

---

## 2-2. 活性化関数（Activation Function）

### なぜ必要か

線形層を何層重ねても、数学的には 1 層の線形変換と等価になってしまう（線形の合成は線形）。  
活性化関数という**非線形変換**を挟むことで、「複雑なパターン」を表現できるようになる。

### 主な活性化関数

| 関数 | 式 | 特徴 | 用途 |
|------|-----|------|------|
| ReLU | max(0, x) | 負を0に、正はそのまま | 古典的な標準 |
| GELU | x × Φ(x) | ReLUを滑らかにした版 | Transformer FFN（本プロジェクト） |
| Tanh | (e^x - e^-x)/(e^x + e^-x) | -1〜1 に収める | BERT Pooler |
| Sigmoid | 1/(1+e^-x) | 0〜1 に収める | 二値分類出力 |

### GELU を使う理由

GELU（Gaussian Error Linear Unit）は ReLU より滑らかで 0 付近にも勾配がある。  
GPT-2/BERT など多くの LLM で採用されている。

```python
import torch.nn.functional as F

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(F.relu(x))   # tensor([0., 0., 0., 1., 2.])
print(F.gelu(x))   # tensor([-0.0455, -0.1587, 0.0000, 0.8413, 1.9545])
#                              ↑ 負でも少し残る                ↑ 正方向は ReLU に近い
```

---

## 2-3. 損失関数（Loss Function）

### 概念

モデルの予測が「正解からどれだけ外れているか」を数値化する関数。  
学習はこの値を最小化するようにパラメータを更新する。

### クロスエントロピー損失（CrossEntropyLoss）

分類タスクの標準。正解クラスの確率を最大化するよう学習する。

```
L = -log(正解クラスの予測確率)
```

#### 数値例

```
クラス数 = 3  （ポジティブ/ネガティブ/ニュートラル）
正解クラス = 0 （ポジティブ）
モデル出力 = [0.7, 0.2, 0.1]  ← softmax後の確率

Loss = -log(0.7) = 0.357  ← 確率が高いほど Loss は小さい
```

```python
import torch.nn as nn
import torch

criterion = nn.CrossEntropyLoss(ignore_index=0)  # PAD（index=0）は無視

# 入力: logits (B*L, vocab_size) と targets (B*L,)
logits = torch.randn(32 * 16, 1000)   # (B×L, vocab)
targets = torch.randint(0, 1000, (32 * 16,))   # (B×L,)
loss = criterion(logits, targets)
```

**`ignore_index=0` の意味**:  
PAD トークン（index=0）の位置は損失計算から除外する。  
PAD は「意味のない詰め物」なので、それを正確に予測できても学習に意味がないから。

---

## 2-4. 逆伝播（Backpropagation）と勾配（Gradient）

### 概念

「損失を下げるためにパラメータをどの方向に変えればよいか」を計算するアルゴリズム。

```
勾配 = ∂Loss / ∂パラメータ
     = 「このパラメータを少し増やすと Loss がどう変わるか」の傾き
```

正の勾配 → パラメータを少し減らすと Loss が下がる  
負の勾配 → パラメータを少し増やすと Loss が下がる

### チェーンルール（連鎖律）

複数の層を通る勾配は「掛け合わせて」逆向きに伝播する。

```
Loss ← output ← hidden ← input

∂Loss/∂hidden = (∂Loss/∂output) × (∂output/∂hidden)
```

PyTorch は `.backward()` を呼ぶだけで自動微分が走る。

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 3 * x + 1   # y = x^2 + 3x + 1

y.backward()   # 自動微分
print(x.grad)  # dy/dx = 2x + 3 = 2×2 + 3 = 7.0
```

---

## 2-5. ドロップアウト（Dropout）

### 概念

学習時にランダムに一部のニューロンを「0 にする（切る）」正則化手法。

### なぜ使うか

モデルが「特定の特徴だけに頼りすぎる」過学習（Overfitting）を防ぐため。  
複数のニューロンが協調して学習する（アンサンブル効果）。

### 推論時の振る舞い

学習時: p=0.1 なら 10% のニューロンを 0 にする、残りを 1/(1-p) でスケーリング  
推論時: `model.eval()` を呼ぶと Dropout は何もしなくなる（全ニューロンを使う）

```python
dropout = nn.Dropout(p=0.1)

x = torch.ones(4)
# 学習時（model.train()）
print(dropout(x))  # tensor([1.1111, 0.0000, 1.1111, 1.1111])  ← 1つがゼロに

dropout.eval()
# 推論時
print(dropout(x))  # tensor([1., 1., 1., 1.])  ← 全て通過
```

---

## 2-6. 層正規化（Layer Normalization）

### 概念

各トークンの特徴ベクトルを「平均0・分散1」に正規化する手法。

```
入力 x: (B, L, D)
各トークン位置（D次元ベクトル）ごとに正規化する

mean = x.mean(dim=-1, keepdim=True)   # (B, L, 1)
std  = x.std(dim=-1, keepdim=True)    # (B, L, 1)
y = (x - mean) / (std + ε) × γ + β   # (B, L, D)
   γ, β: 学習可能なスケール・シフトパラメータ
```

### なぜ使うか

学習中に各層の入力分布が変わり続ける（内部共変量シフト）を防ぎ、学習を安定させる。

### Batch Norm との違い

| | Layer Norm | Batch Norm |
|--|-----------|-----------|
| 正規化軸 | 特徴次元 (D) | バッチ次元 (B) |
| 系列長依存 | なし | なし |
| バッチサイズ依存 | なし | あり |
| Transformer で使う理由 | バッチサイズが小さくても安定 | バッチサイズが大きいと有利 |

```python
layer_norm = nn.LayerNorm(128)   # D=128

x = torch.randn(16, 32, 128)    # (B, L, D)
y = layer_norm(x)               # (B, L, D)  ← 形状は変わらない
# 各トークンの128次元ベクトルが平均0・分散1になっている
```

---

# Part 3: Transformer の構成要素

## 3-1. 単語埋め込み（Word Embedding）

### 概念

単語（整数インデックス）を密なベクトルに変換する「辞書引き」。

```
Vocabulary: {"the":5, "fox":42, "quick":100, ...}
Embedding Table: (vocab_size, d_model) の行列

"fox" → index 42 → Embedding[42] → [0.12, -0.34, ..., 0.87]  (d_model次元)
```

### なぜベクトルにするのか

単語の「意味」を数値空間で表現し、意味が近い単語は距離が近くなるように学習される。  
例: "king" - "man" + "woman" ≈ "queen"（Word2Vec の有名な例）

### コード例

```python
import torch.nn as nn

vocab_size = 10000
d_model = 128

embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
# padding_idx=0: PADトークン(0番)の埋め込みベクトルは0に固定

# 入力: トークンID (B, L)
token_ids = torch.tensor([[5, 42, 100, 0, 0],    # バッチ1: "the fox quick PAD PAD"
                           [200, 300, 0, 0, 0]])  # バッチ2
# 入力形状: (2, 5)

out = embedding(token_ids)
# 出力形状: (2, 5, 128)  ← 各トークンが128次元ベクトルに
```

**スケーリング（√d_model 倍）の理由**:  
原論文（Section 3.4）に合わせて √128 ≈ 11.3 倍する（論文は理由を書いていない）。  
Positional Encoding（RMS は 1/√2 ≈ 0.71）と大きさが揃うかは、埋め込みの初期値で変わる（d_model=128, 語彙 128 での実測）:

| 初期化 | 使っているモデル | 掛ける前の標準偏差 | 掛けた後 |
|---|---|---|---|
| `nn.Embedding` の既定 N(0, 1) | BERTClassifier | 1.00 | 11.4（PE よりずっと大きい） |
| Xavier 一様分布 | Seq2SeqSummarizer | 0.088 | 1.00（PE に近い） |
| N(0, 0.02²) | GPT | 0.020 | 0.23（PE より小さい） |

---

## 3-2. 位置符号化（Positional Encoding）

### なぜ必要か

Transformer の自己注意機構は「並列処理」のため、そのままでは位置情報（何番目のトークンか）がわからない。  
→ 位置情報を埋め込みベクトルに加算して教える。

### サイン・コサイン PE の式

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

pos: トークンの位置 (0, 1, 2, ...)
i:   次元インデックス (0, 1, 2, ..., d_model/2 - 1)
```

### 直感

偶数次元にサイン、奇数次元にコサインを使う。  
次元インデックス i が小さいほど周期が短い（細かい位置の区別）、大きいほど周期が長い（粗い位置の区別）。

```
i=0: 周期 = 2π       ← 隣接トークンを区別
i=1: 周期 = 2π×100   ← 離れたトークンを区別
```

### 数値例（小さな例）

```
d_model = 4, pos = 0, 1, 2

PE[0] = [sin(0/1),   cos(0/1),   sin(0/100),   cos(0/100)]
      = [0.000,      1.000,      0.000,         1.000]

PE[1] = [sin(1/1),   cos(1/1),   sin(1/100),   cos(1/100)]
      = [0.841,      0.540,      0.010,         1.000]

PE[2] = [sin(2/1),   cos(2/1),   sin(2/100),   cos(2/100)]
      = [0.909,     -0.416,      0.020,         1.000]
```

```python
# コード（transformer/positional_encoding.py より）
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # PE テーブルを事前計算: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        
        # 分母の計算（数値安定性のため exp(log) を使用）
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)
        
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数次元
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数次元
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model) ← バッチ次元を追加
        self.register_buffer('pe', pe)  # 学習しないがモデルの一部として保存
    
    def forward(self, x):
        # x: (B, L, D)
        # self.pe[:, :L]: (1, L, D)  → ブロードキャストで (B, L, D) に
        x = x + self.pe[:, :x.size(1)]  # 位置情報を加算
        return self.dropout(x)  # 出力: (B, L, D)
```

---

## 3-3. スケール済みドット積注意（Scaled Dot-Product Attention）

### これが Transformer の心臓部

**Q（Query）**: 「私は何を探しているか」  
**K（Key）**: 「私はどんな情報を持っているか」  
**V（Value）**: 「実際に渡す情報の内容」

図書館の例えで考えると:
- 利用者（Q）が「AIに関する本」と検索
- 書棚の各本（K）が「私はAI本です」「私は料理本です」とラベルを持つ
- Q×K^T でマッチ度を計算し、マッチした本の中身（V）を受け取る

### 計算ステップ

```
Step 1: スコア計算
  scores = Q @ K^T / sqrt(d_k)
  入力: Q(B, L, d_k), K(B, L, d_k)
  出力: scores(B, L, L)  ← 各トークンペアの注目度スコア

Step 2: マスク適用（必要な場合）
  scores[mask == 0] = -∞   ← exp(-∞) = 0 → 注目しないトークンを無効化
  （mask は True / 1 = 見てよい、False / 0 = 見ない）

Step 3: 注意重みの正規化
  weights = softmax(scores, dim=-1)
  出力: weights(B, L, L)  ← 各行の合計 = 1.0

Step 4: Value との加重和
  output = weights @ V
  入力: weights(B, L, L), V(B, L, d_k)
  出力: output(B, L, d_k)
```

### なぜ √d_k で割るのか

d_k が大きいと Q×K^T の値が大きくなり過ぎる（各要素の積が d_k 個足し合わされるため）。  
値が大きすぎると softmax が一点に集中し（=0に近くなった要素の勾配が消える）、学習が停滞する。  
√d_k で割ることで分散を 1 に正規化する。

```python
import math
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (B, num_heads, L, d_k)
    d_k = Q.size(-1)

    # Step1: スコア計算
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # 出力: (B, num_heads, L, L)

    # Step2: マスク（True = 見てよい、False = 見ない）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step3: 確率化
    weights = F.softmax(scores, dim=-1)  # (B, num_heads, L, L)

    # Step4: 加重和
    output = torch.matmul(weights, V)    # (B, num_heads, L, d_k)

    return output, weights
```

### 数値例（seq=3, d_k=2 の場合）

```
Q = [[1, 0],   K = [[1, 0],   V = [[10, 0],
     [0, 1],        [0, 1],        [0, 10],
     [1, 1]]        [1, 1]]        [5,  5]]

Q @ K^T = [[1*1+0*0, 1*0+0*1, 1*1+0*1],   [[1, 0, 1],
           [0*1+1*0, 0*0+1*1, 0*1+1*1], =   [0, 1, 1],
           [1*1+1*0, 1*0+1*1, 1*1+1*1]]     [1, 1, 2]]

÷√2 = [[0.71, 0.00, 0.71],
       [0.00, 0.71, 0.71],
       [0.71, 0.71, 1.41]]

softmax(行ごと) = [[0.40, 0.20, 0.40],
                  [0.20, 0.40, 0.40],
                  [0.25, 0.25, 0.50]]

出力 = weights @ V
行0: 0.40×[10,0] + 0.20×[0,10] + 0.40×[5,5] = [6.0, 4.0]
行1: 0.20×[10,0] + 0.40×[0,10] + 0.40×[5,5] = [4.0, 6.0]
行2: 0.25×[10,0] + 0.25×[0,10] + 0.50×[5,5] = [5.0, 5.0]
```

---

## 3-4. マルチヘッド注意（Multi-Head Attention）

### 概念

Attention を複数の「視点（ヘッド）」から並列に計算し、結果を結合する。

```
d_model = 128,  num_heads = 4
→ d_k = d_model / num_heads = 32

各ヘッドが 32次元空間で独立した Attention を計算
→ 文法的関係、意味的関係、位置関係... を別々のヘッドが学習
→ 4つの結果を結合して128次元に戻す
```

### 計算フロー

```
入力 x: (B, L, D=128)

[Q線形変換] x @ Wq → Q: (B, L, 128)
[K線形変換] x @ Wk → K: (B, L, 128)
[V線形変換] x @ Wv → V: (B, L, 128)

[ヘッド分割]  (B, L, 128) → (B, 4, L, 32)
             ↑ num_heads ↑d_k

[各ヘッドで Attention]
  head_i: (B, 1, L, 32) → Scaled Dot-Product Attention → (B, 1, L, 32)

[ヘッド結合] (B, 4, L, 32) → (B, L, 128)

[出力線形変換] (B, L, 128) @ Wo → (B, L, 128)
```

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        # 4つの線形変換: Q, K, V, 出力
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (B, L, d_model) → (B, num_heads, L, d_k)
        B, L, D = x.shape
        x = x.view(B, L, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (B, num_heads, L, d_k)

    def forward(self, query, key, value, mask=None):
        # query, key, value: (B, L, d_model)
        Q = self.split_heads(self.W_q(query))  # (B, h, L, d_k)
        K = self.split_heads(self.W_k(key))    # (B, h, L, d_k)
        V = self.split_heads(self.W_v(value))  # (B, h, L, d_k)

        out, _ = scaled_dot_product_attention(Q, K, V, mask)  # (B, h, L, d_k)

        # ヘッドを結合
        B, h, L, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, L, h * d_k)  # (B, L, D)

        return self.W_o(out)  # (B, L, D)
```

---

## 3-5. フィードフォワードネットワーク（FFN）

### 概念

Attention 後に各トークン独立して適用される 2 層 MLP（多層パーセプトロン）。

```
入力 x: (B, L, D)
  ↓ Linear(D → 4D)  ← 情報を4倍に展開（情報の混合）
  ↓ GELU            ← 非線形変換
  ↓ Dropout
  ↓ Linear(4D → D)  ← 元の次元に圧縮
出力: (B, L, D)     ← 形状変わらず
```

### Attention との役割分担

- **Attention**: トークン間の関係を計算（「どのトークンを参照するか」）
- **FFN**: 各トークンの特徴を変換（「参照後の情報をどう処理するか」）

### なぜ 4D に拡張するのか

計算コストより表現力を優先。「狭い部屋より広い作業場で作業した方が良いアイデアが生まれる」イメージ。  
d_ff = 4 × d_model は GPT/BERT の原論文から来ている経験則。

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),   # 128 → 512
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),   # 512 → 128
        )

    def forward(self, x):
        # 入力: (B, L, D)  → 出力: (B, L, D)
        return self.net(x)
```

---

## 3-6. 残差接続（Residual Connection）と Layer Norm

### 残差接続の概念

層の入力をそのまま出力に足す「ショートカット経路」。

```
output = LayerNorm(x + sublayer(x))   ← Post-norm（原論文・BERT/Seq2Seq）
output = x + sublayer(LayerNorm(x))   ← Pre-norm （GPT-2 スタイル・本プロジェクトのGPT）
```

### なぜ必要か

深いネットワークでは勾配が層を遡るうちに消えてしまう（勾配消失問題）。  
残差経路があれば勾配が直接伝わる「高速道路」ができる（ResNet の発想）。

```
勾配の流れ:
後ろの層 ─── ∂Loss/∂output ──→ 前の層
                    ↓
  残差ありの場合: ∂Loss/∂output が直接前の層に届く（消えない）
  残差なしの場合: 各層で×0.x されて消えていく
```

### Pre-norm vs Post-norm

```python
# Post-norm（BERT/Seq2Seq）
def encoder_layer_post_norm(x, attn, ffn, norm1, norm2):
    x = norm1(x + attn(x))   # Attention → 残差 → LayerNorm
    x = norm2(x + ffn(x))    # FFN → 残差 → LayerNorm
    return x

# Pre-norm（GPT）
def encoder_layer_pre_norm(x, attn, ffn, norm1, norm2):
    x = x + attn(norm1(x))   # LayerNorm → Attention → 残差
    x = x + ffn(norm2(x))    # LayerNorm → FFN → 残差
    return x
```

Pre-norm の利点: 学習初期から安定。深いモデル（12層以上）では Pre-norm が有利。

---

## 3-7. マスク（Mask）の種類

Transformer には 2 種類のマスクがある。  
向きは、このリポジトリのコード（`transformer/transformer.py`）と同じく **True = 見てよい、False = 見ない** で統一する。
（PyTorch の `nn.MultiheadAttention` は逆で、True = 見ない。ほかのコードを読むときは注意）

### パディングマスク（Padding Mask）

短い文章を同じバッチで処理するため、短い文章は PAD トークンで埋める。  
この PAD 位置には Attention を向けないようにする。

```
文1: "I love dogs" → [1, 2, 3]
文2: "Hi"          → [4, 0, 0]  ← PAD(0) で埋めた

Padding Mask（True=見てよい）:
  文1: [True, True,  True]
  文2: [True, False, False]   ← PAD位置は見ない
```

```python
def make_pad_mask(seq, pad_idx=0):
    # seq: (B, L)
    # 出力: (B, 1, 1, L)  ← ブロードキャスト用に次元を追加
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)
```

### 因果マスク（Causal Mask / Look-Ahead Mask）

GPT やデコーダで使用。未来のトークンを参照できないようにする。

```
位置0は位置0だけ参照できる
位置1は位置0,1を参照できる
位置2は位置0,1,2を参照できる（位置3以降はマスク）

マスク行列（True=見てよい, seq_len=4）= 下三角が True:
     [True,  False, False, False]   ← 位置0: 自分だけ見える
     [True,  True,  False, False]   ← 位置1: 0,1が見える
     [True,  True,  True,  False]   ← 位置2: 0,1,2が見える
     [True,  True,  True,  True ]   ← 位置3: 全部見える
```

```python
def make_causal_mask(seq_len, device):
    # 下三角（対角線を含む）が True の行列を作る
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    # 出力: (1, 1, seq_len, seq_len)  ← ブロードキャスト用
    return mask.unsqueeze(0).unsqueeze(0)
```

---

## 3-8. エンコーダ（Encoder）

### 概念

入力トークン列を「意味の詰まった文脈ベクトル列」に変換する。  
双方向注意（全トークン同士が参照可能）を使うため、文全体の文脈を捉えられる。

### 一層の構成

```
入力: (B, L, D)
  │
  ├── Self-Attention（双方向）── 残差・LayerNorm
  │
  └── FeedForward ── 残差・LayerNorm
  │
出力: (B, L, D)   ← 形状は変わらないが各ベクトルに文脈情報が含まれる
```

### N 層重ねる理由

1 層 = 「隣のトークンの情報を参照」程度の粗い文脈  
N 層 = 文全体を何度も読み返して深い文脈を形成

---

## 3-9. デコーダ（Decoder）

### 概念

エンコーダの出力（文脈）を参照しながら、出力トークンを一つずつ生成する。  
デコーダは 3 種類の注意機構を持つ。

### デコーダ一層の構成

```
入力: (B, L_tgt, D)
  │
  ├── Masked Self-Attention  ← 未来のトークンを見ない（因果マスク）
  │   ├── Q: デコーダ入力
  │   ├── K: デコーダ入力
  │   └── V: デコーダ入力
  │   └── 残差・LayerNorm
  │
  ├── Cross-Attention  ← エンコーダの文脈を参照
  │   ├── Q: デコーダの現状態  ← 「私は何を知りたいか」
  │   ├── K: エンコーダ出力    ← 「ソース文の各トークンは何を持つか」
  │   └── V: エンコーダ出力    ← 「実際に渡すソース情報」
  │   └── 残差・LayerNorm
  │
  └── FeedForward
      └── 残差・LayerNorm

出力: (B, L_tgt, D)
```

### Teacher Forcing（学習時の高速化）

**問題**: 推論時はトークンを 1 つずつ生成するため遅い。  
**解決**: 学習時は正解トークン列を全部デコーダに入力して並列計算する。

```
正解: "The cat sat"
教師強制の入力:  [BOS, The, cat]     ← 正解の1つ前まで
教師強制の正解: [The,  cat, sat]     ← 正解の1つ後から
```

学習後は「正解」がなくなるため推論時に少し性能が落ちる（Exposure Bias）。  
実用上は許容範囲内なので広く使われる。

---

# Part 4: タスク別モデル

## 4-1. GPT（テキスト生成）

### アーキテクチャ: Decoder-only

エンコーダを持たず、デコーダのみで構成される。  
**因果言語モデル**: 前のトークン列から次のトークンを予測する訓練をする。

```
入力:  ["the", "quick", "brown"]
出力:  ["quick", "brown", "fox"]   ← 1つずらした予測
```

### 主な特徴

| 特徴 | 詳細 |
|------|------|
| Pre-norm | LayerNorm を Attention/FFN の前に置く（学習安定化） |
| Weight Tying | 埋め込み行列と出力行列の重みを共有（パラメータ削減） |
| 因果マスク | 全層で使用（未来トークンを参照しない） |

### Weight Tying の理由

埋め込みベクトルと出力予測ベクトルは「同じ意味空間」を共有すべき。  
パラメータ数を削減しつつ汎化性能が向上する（Press & Wolf, 2017）。

```python
# 埋め込み層と出力層の重みを共有
self.token_embedding = nn.Embedding(vocab_size, d_model)
self.head = nn.Linear(d_model, vocab_size, bias=False)
self.head.weight = self.token_embedding.weight  # ← 同じオブジェクトを指す
```

### テキスト生成の方法

```python
@torch.no_grad()
def generate(model, input_ids, max_new_tokens=50, top_k=50, top_p=0.9, temperature=1.0):
    for _ in range(max_new_tokens):
        # 1. 現在のシーケンスで次トークンの確率を計算
        logits = model(input_ids)          # (1, L, vocab)
        next_logits = logits[:, -1, :]     # (1, vocab) ← 最後の位置の予測

        # 2. Temperature スケーリング
        next_logits = next_logits / temperature
        # temperature < 1.0: 確率が集中する（保守的な生成）
        # temperature > 1.0: 確率が平坦化する（多様な生成）

        # 3. Top-k: 上位 k 個以外を除外
        if top_k > 0:
            topk_values, _ = torch.topk(next_logits, top_k)
            threshold = topk_values[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = float('-inf')

        # 4. Top-p (Nucleus Sampling): 累積確率 p 以内のトークンのみ残す
        probs = F.softmax(next_logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs - sorted_probs > top_p
        # ... （詳細は models/gpt.py 参照）

        # 5. サンプリングで次トークンを選択
        next_token = torch.multinomial(probs, num_samples=1)

        # 6. シーケンスに追加して繰り返す
        input_ids = torch.cat([input_ids, next_token], dim=1)

    return input_ids
```

---

## 4-2. BERT（感情分析・分類）

### アーキテクチャ: Encoder-only

エンコーダのみ（デコーダなし）。双方向注意で文全体の意味を圧縮する。

### [CLS] トークン

BERT は文頭に特殊トークン [CLS]（Classification Token）を挿入する。  
全層の双方向 Attention を経て、[CLS] の最終ベクトルが「文全体の意味」を集約する。

```
入力: ["[CLS]", "I",  "love", "dogs"]
      ↓双方向Attention（全トークン相互参照）
出力: [v_CLS,  v_I,  v_love, v_dogs]

v_CLS を取り出して分類器に入力 → ポジティブ/ネガティブ/ニュートラル
```

```python
class BERTClassifier(nn.Module):
    def forward(self, src, attention_mask=None):
        # src: (B, L)  ← [CLS] + トークン列

        # パディングマスクの構築
        src_mask = None
        if attention_mask is not None:
            # attention_mask=1: 注意する, 0: 無視する
            # この向き（1 = 見てよい）のまま、形だけ (B, 1, 1, L) にする
            src_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # エンコーダで文脈化
        x = self.embedding(src) * math.sqrt(self.d_model)  # (B, L, D)
        x = self.pos_encoding(x)                            # (B, L, D)
        x = self.encoder(x, mask=src_mask)                  # (B, L, D)

        # [CLS] トークン（位置0）を抽出
        cls_output = x[:, 0, :]   # (B, D)

        # Pooler（Tanh + 線形変換）
        pooled = self.pooler(cls_output)  # (B, D)

        # 分類器
        return self.classifier(pooled)    # (B, num_classes)
```

---

## 4-3. Seq2Seq（要約）

### アーキテクチャ: Encoder-Decoder

エンコーダで入力文を文脈ベクトルに変換し、デコーダが要約文を生成する。

```
入力文（長い）: "The neural network was trained on a large dataset..."
                    ↓ エンコーダ
         文脈ベクトル列: memory (B, L_src, D)
                    ↓ デコーダ（Cross-Attention で memory を参照）
要約文（短い）: "A neural network achieved SOTA..."
```

### 推論時のエンコーダ再利用

```python
def encode(self, src):
    # エンコーダを一度だけ実行（コスト大）
    x = self.embedding(src) * math.sqrt(self.d_model)
    x = self.pos_encoding(x)
    return self.encoder(x)   # memory: (B, L_src, D)

def decode_step(self, tgt, memory):
    # デコーダを 1 ステップずつ実行（token 生成ループ）
    # memory は毎回 encode() の結果を使いまわす（効率的）
    x = self.embedding(tgt) * math.sqrt(self.d_model)
    x = self.pos_encoding(x)
    return self.decoder(x, memory)   # (B, L_tgt, D)
```

### Greedy Decoding（推論）

各ステップで最も確率が高いトークン（argmax）を選択し続ける。  
単純だが、局所的に最良の選択が全体で最良とは限らない（Beam Search の方が品質が高い）。

```python
@torch.no_grad()
def generate(self, src, max_len=50):
    memory = self.encode(src)   # エンコード（1回だけ）

    # デコードループ
    tgt = torch.tensor([[BOS_ID]])  # (1, 1)  ← [BOS] から始める
    for _ in range(max_len):
        out = self.decode_step(tgt, memory)   # (1, L_tgt, D)
        logits = self.head(out[:, -1, :])     # (1, vocab)
        next_token = logits.argmax(-1).unsqueeze(0)  # (1, 1)

        tgt = torch.cat([tgt, next_token], dim=1)

        if next_token.item() == EOS_ID:
            break

    return tgt
```

---

# Part 5: 学習と推論のパイプライン

## 5-1. 最適化アルゴリズム：AdamW

### Adam とは

SGD（確率的勾配降下法）の改良版。

| アルゴリズム | 特徴 |
|-------------|------|
| SGD | 全パラメータに同じ学習率。シンプルだが遅い |
| Adam | 各パラメータごとに適応的な学習率。速い |
| AdamW | Adam + 正しい Weight Decay（L2 正則化）|

### Adam の仕組み

```
m_t = β1 × m_{t-1} + (1-β1) × gradient      ← 1次モーメント（勾配の移動平均）
v_t = β2 × v_{t-1} + (1-β2) × gradient²     ← 2次モーメント（勾配二乗の移動平均）
θ_t = θ_{t-1} - lr × m̂_t / (√v̂_t + ε)     ← パラメータ更新

β1=0.9, β2=0.999: ほぼデフォルトで使う
ε=1e-8: ゼロ除算防止
```

### Adam vs AdamW の違い

通常の Adam は L2 正則化（Weight Decay）を適応的学習率で割り込んでしまい、本来の意図と異なる。  
AdamW は Weight Decay をそれと独立して直接パラメータに適用する（Loshchilov & Hutter, 2019）。

```python
# Adam（不正確な Weight Decay）
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.01)

# AdamW（正確な Weight Decay） ← こちらが正しい
optimizer_adamw = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
```

---

## 5-2. 学習率スケジューリング

### 学習率（Learning Rate）の重要性

学習率が大きすぎる → 最適解を飛び越えて発散  
学習率が小さすぎる → 収束が遅く局所解に陥りやすい

解決策: 学習の進行に応じて学習率を変える。

### Cosine Annealing（コサインアニーリング）

学習率をコサイン曲線に沿って T_max エポックかけて最小値 eta_min まで減衰させる。

```
lr(t) = eta_min + 0.5 × (lr_max - eta_min) × (1 + cos(π × t / T_max))

t: 現在のステップ数
T_max: 周期（エポック数に設定することが多い）
```

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs,   # エポック数を周期に設定
    eta_min=1e-6        # 最小学習率
)

for epoch in range(num_epochs):
    train(model, optimizer)
    scheduler.step()   # エポックごとに学習率を更新
```

---

## 5-3. 勾配クリッピング（Gradient Clipping）

### 問題: 勾配爆発（Gradient Explosion）

深いネットワークでは逆伝播中に勾配が指数的に大きくなることがある。  
→ パラメータが一気に大きく変わって学習が壊れる。

### 解決策

勾配ベクトルの L2 ノルムが閾値を超えたら、それを超えないようにスケーリング。

```
全パラメータの勾配を1つのベクトルに並べた時の長さ（L2ノルム） = ||g||₂

||g||₂ > max_norm の場合:
  g ← g × (max_norm / ||g||₂)
```

```python
# backward() の後、optimizer.step() の前に実行
loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0   # ノルムの上限を1.0に設定（Transformerの標準的な値）
)

optimizer.step()
```

---

## 5-4. 学習ループ全体

```python
def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    model.train()   # train モード: Dropout が有効

    total_loss = 0
    for batch in dataloader:
        src = batch['input_ids'].to(device)
        tgt = batch['labels'].to(device)

        # Step1: 勾配をゼロにリセット
        optimizer.zero_grad()
        # ← これをしないと勾配が蓄積されてしまう

        # Step2: 前向き計算（Forward Pass）
        logits = model(src)   # (B, L, vocab)

        # Step3: 損失計算
        # logits: (B*L, vocab),  tgt: (B*L,)
        loss = criterion(
            logits.view(-1, logits.size(-1)),
            tgt.view(-1)
        )

        # Step4: 後ろ向き計算（Backward Pass）= 勾配計算
        loss.backward()

        # Step5: 勾配クリッピング
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Step6: パラメータ更新
        optimizer.step()

        total_loss += loss.item()

    # Step7: 学習率更新
    scheduler.step()

    return total_loss / len(dataloader)
```

---

## 5-5. 評価（Evaluation）モード

```python
model.eval()           # eval モード: Dropout が無効になる
with torch.no_grad():  # 勾配計算を無効化（メモリ節約・高速化）
    output = model(x)
```

### train() と eval() の違い

| 挙動 | model.train() | model.eval() |
|------|--------------|--------------|
| Dropout | ランダムにニューロンをオフ | 全ニューロンを使用 |
| Batch Norm | バッチ統計を使用 | 保存済み統計を使用 |
| 目的 | 学習時（毎エポック） | 検証/推論時 |

---

## 5-6. チェックポイント（モデルの保存と読み込み）

### 保存

```python
checkpoint = {
    'model_state': model.state_dict(),   # 全パラメータの値
    'tokenizer': tokenizer.to_dict(),    # 語彙（文字列と整数だけの辞書）
    'args': vars(args),                  # ハイパーパラメータ
}
torch.save(checkpoint, 'checkpoints/gpt.pt')
```

### 読み込み

```python
checkpoint = torch.load('checkpoints/gpt.pt', map_location='cpu', weights_only=True)
# map_location='cpu': GPU で保存したモデルを CPU で読み込む場合に必要
# weights_only=True: テンソルと基本型だけを読む。pickle は読み込むだけで任意のコードを
#                    実行できるので、語彙も pickle ではなく辞書で保存している

# モデルを同じ設定で再構築
args = checkpoint['args']
tokenizer = SimpleTokenizer.from_dict(checkpoint['tokenizer'])
model = GPT(vocab_size=tokenizer.vocab_size, d_model=args['d_model'], ...)

# パラメータを復元
model.load_state_dict(checkpoint['model_state'])
# strict=True（デフォルト）: 保存時と同じ構造でないとエラー
```

---

## 5-7. 生成品質のコントロール

| パラメータ | 効果 | 推奨値 |
|------------|------|--------|
| `temperature` | 高い→多様性UP、低い→保守的 | 0.8〜1.2 |
| `top_k` | 上位k個のみから選択 | 20〜100 |
| `top_p` | 累積確率p以内から選択 | 0.85〜0.95 |

### それぞれの使い所

- **Temperature のみ**: シンプルで効果的。まず試す
- **Top-k**: 語彙が大きい場合（確率の低い珍しい単語を排除）
- **Top-p (Nucleus)**: テキストの多様性を保ちつつ意味不明な出力を防ぐ

---

# 用語集

| 用語 | 読み方 | 意味 |
|------|--------|------|
| Tensor | テンソル | 多次元配列。PyTorch の基本データ構造 |
| Embedding | エンベディング | 単語を密なベクトルに変換する層 |
| Attention | アテンション | 関連するトークンに重点を置いて情報を集約する仕組み |
| Q/K/V | クエリ/キー/バリュー | Attention の 3 つの役割（問い合わせ/索引/値） |
| d_model | ディーモデル | 埋め込みベクトルの次元数 |
| d_k | ディーケー | 各ヘッドの Q/K/V の次元数（= d_model / num_heads） |
| num_heads | ヘッド数 | Multi-Head Attention の並列数 |
| Positional Encoding | 位置符号化 | トークンの順序情報を埋め込みに加える仕組み |
| LayerNorm | レイヤーノーム | 各トークンの特徴を正規化する処理 |
| Residual Connection | 残差接続 | 層の入力を出力に足すショートカット（勾配消失対策） |
| FFN | フィードフォワードネット | Attention 後の 2 層 MLP |
| Encoder | エンコーダ | 入力列を文脈ベクトルに変換するブロック群 |
| Decoder | デコーダ | 文脈ベクトルを参照しながら出力列を生成するブロック群 |
| Causal Mask | 因果マスク | 未来トークンを参照できないようにするマスク |
| Padding Mask | パディングマスク | PAD トークンを無視するマスク |
| Teacher Forcing | 教師強制 | 学習時に正解トークンをデコーダ入力に使う手法 |
| Autoregressive | 自己回帰 | 自分の出力を次の入力として使って系列を生成する方式 |
| Top-k Sampling | トップケーサンプリング | 確率上位 k 個のトークンからランダム選択 |
| Nucleus Sampling | ニュークレアスサンプリング | 累積確率 p 以内のトークンからランダム選択 |
| Weight Tying | ウェイトタイイング | 埋め込み行列と出力行列の重みを共有する手法 |
| Pre-norm | プリノーム | LayerNorm を Attention/FFN の前に置くスタイル |
| Post-norm | ポストノーム | LayerNorm を残差接続の後に置くスタイル（原論文） |
| AdamW | アダムダブリュー | 正確な Weight Decay を持つ Adam 最適化器 |
| Gradient Clipping | 勾配クリッピング | 勾配のノルムに上限を設けて爆発を防ぐ手法 |
| CosineAnnealingLR | コサインアニーリング | 学習率をコサイン曲線で減衰させるスケジューラ |
| CrossEntropyLoss | クロスエントロピー損失 | 分類タスクの損失関数。正解クラスの確率を最大化 |
| ignore_index | イグノアインデックス | 損失計算時に無視するインデックス（PAD トークン用）|
| Checkpoint | チェックポイント | モデルのパラメータ・設定を保存したファイル |
| state_dict | ステートディクト | PyTorch モデルの全パラメータを含む辞書 |
| register_buffer | レジスタバッファ | 学習しないが保存したいテンソルを登録する PyTorch API |
| Exposure Bias | エクスポージャーバイアス | 学習時と推論時の入力分布のずれによる誤差累積 |
| Greedy Decoding | グリーディーデコーディング | 各ステップで最も確率の高いトークンを選択し続ける方法 |
| Beam Search | ビームサーチ | 上位 B 個の候補を保持しながら探索するデコード法 |
| Backpropagation | バックプロパゲーション | 損失から各パラメータへの勾配を計算するアルゴリズム |
| Softmax | ソフトマックス | 実数ベクトルを確率分布に変換する関数 |
| GELU | ジェル | GPT/BERT で使われる滑らかな活性化関数 |
| Dropout | ドロップアウト | 学習時にランダムにニューロンを無効化する正則化手法 |
| Overfitting | 過学習 | 学習データには強いが未知データに弱い状態 |
| BOS/EOS | ビーオーエス/イーオーエス | 文の始まり/終わりを表す特殊トークン |
| PAD | パッド | バッチ内の長さを揃えるための詰め物トークン |
| vocab_size | ボキャブサイズ | 語彙の総数 |
| seq_len | シーケンスレン | トークン列の長さ |
| batch_size | バッチサイズ | 1 回の更新で使うサンプル数 |

---

> このドキュメントで登場した全ての概念は `examples/step_by_step_demo.py` を実行することで  
> 実際のテンソル形状・数値とともに確認できます。
>
> ```bash
> python examples/step_by_step_demo.py
> ```
