🌐 [English](en/architecture.md) | **日本語**

# Transformer NLP 実装 アーキテクチャ解説

## 1. プロジェクト概要

本プロジェクトは、PyTorch を使って Transformer アーキテクチャをゼロから実装し、  
3 種類の NLP タスク（テキスト生成・感情分析・要約）に対応したモデルを構築したものです。

原論文「Attention Is All You Need」（Vaswani et al., 2017）に基づいており、  
GPT・BERT・Seq2Seq という現代 NLP の主要な 3 系統のアーキテクチャを網羅しています。

---

## 2. ファイル構成図

```
udemy_AI/
├── transformer/               # 基礎コンポーネント（全モデルが依存）
│   ├── attention.py           # ScaledDotProductAttention, MultiHeadAttention
│   ├── positional_encoding.py # PositionalEncoding（正弦波・学習不要）
│   ├── encoder.py             # FeedForward, EncoderLayer, Encoder
│   ├── decoder.py             # DecoderLayer, Decoder
│   └── transformer.py         # Transformer（Encoder+Decoder+マスク生成）
│
├── models/                    # タスク別モデル（transformer/ を組み合わせて構築）
│   ├── gpt.py                 # GPT (Decoder-only, テキスト生成)
│   ├── bert.py                # BERTClassifier (Encoder-only, 分類)
│   └── seq2seq.py             # Seq2SeqSummarizer (Encoder-Decoder, 要約)
│
├── data/                      # データパイプライン
│   ├── tokenizer.py           # SimpleTokenizer（単語レベル）
│   └── dataset.py             # Task 別 PyTorch Dataset
│
├── train.py                   # 学習スクリプト
└── generate.py                # 推論スクリプト
```

### モジュール依存関係

```
train.py / generate.py
       ↓
  models/ (GPT / BERTClassifier / Seq2SeqSummarizer)
       ↓
  transformer/ (Encoder / Decoder / Transformer)
       ↓
  transformer/attention.py + positional_encoding.py
```

---

## 3. Transformer アーキテクチャ全体図

```
                入力文                           出力文（Decoder-only は不要）
                   |                                   |
                   v                                   v
          [Token Embedding]                   [Token Embedding]
                   +                                   +
          [Positional Encoding]               [Positional Encoding]
                   |                                   |
                   v                                   v
     +--------------------------+      +-------------------------------+
     |      Encoder Layer × N  |      |        Decoder Layer × N     |
     |                         |      |                               |
     |  +-----------------+    |      |  +------------------------+  |
     |  | Self-Attention  |    |      |  | Masked Self-Attention  |  |
     |  | (双方向: PAD    |    |      |  | (因果マスク: 未来×)    |  |
     |  |  マスクのみ)    |    |      |  +------------------------+  |
     |  +-----------------+    |      |  | Add & LayerNorm        |  |
     |  | Add & LayerNorm |    |      |  +------------------------+  |
     |  +-----------------+    |  →  |  | Cross-Attention        |  |
     |  | FeedForward     |    |      |  | (Q=Dec, K/V=Encoder)   |  |
     |  +-----------------+    |      |  +------------------------+  |
     |  | Add & LayerNorm |    |      |  | Add & LayerNorm        |  |
     +--------------------------+      |  +------------------------+  |
                                       |  | FeedForward            |  |
                                       |  +------------------------+  |
                                       |  | Add & LayerNorm        |  |
                                       +-------------------------------+
                                                     |
                                           [Linear 出力射影]
                                                     |
                                            (batch, tgt_len, vocab_size)
                                                     |
                                           softmax → 次トークン確率
```

---

## 4. Scaled Dot-Product Attention

### 計算式

```
Attention(Q, K, V) = softmax( Q * K^T / √d_k ) * V
```

- **Q（Query）**: 「何を探しているか」を表すベクトル
- **K（Key）** : 「何について書かれているか」のキーベクトル
- **V（Value）**: 実際に取り出す情報
- **d_k**      : Key の次元数（スケーリング係数の分母）

### なぜ √d_k で割るのか?

d_k 次元のベクトルの内積は、次元数が増えると値の分散が増加する。  
具体的に Q, K の各成分が N(0,1) に従う場合、内積の分散は d_k になる。

**対策**: √d_k で割って分散を 1 に正規化する。

```
スケールなし: scores が大きい → softmax の勾配が消える（飽和）
スケールあり: scores が適度 → softmax が滑らかに学習できる
```

### マスク処理

```
mask == 0 の位置 → scores を -inf に → softmax 後に確率 ≈ 0 になる
見てよい位置が 1 つも無い行 → 重みをすべて 0 にする（softmax の NaN を広げない）
```

マスクには 2 種類ある:

| マスクの種類 | 目的 | 形状 | 適用箇所 |
|------------|------|------|---------|
| Padding Mask | PAD トークンを無視 | (batch, 1, 1, seq_len) | Encoder Self-Attn, Cross-Attn |
| Causal Mask | 未来のトークンを遮断 | (1, 1, tgt_len, tgt_len) | Decoder Masked Self-Attn, GPT |

---

## 5. Multi-Head Attention

### なぜ複数のヘッドが必要か?

単一の Attention では 1 つの注目パターンしか学習できない。

例: 文章「The bank by the river declined」の「bank」は:
- ヘッド1: 文法的に「declined」と結びつく（動詞との主語関係）
- ヘッド2: 意味的に「river」と結びつく（川岸の意味）

複数のヘッドを使うことで、異なる観点（文法・意味・位置など）を並列に学習できる。

### 計算式

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O

head_i = Attention(Q * W_Q^i, K * W_K^i, V * W_V^i)
```

各ヘッドの次元: `d_k = d_model / num_heads`

### 実装の流れ

```python
# (1) 線形射影: (batch, seq, d_model) → (batch, seq, d_model)
Q = W_q(query)

# (2) ヘッド分割: (batch, seq, d_model) → (batch, num_heads, seq, d_k)
Q = split_heads(Q)

# (3) Scaled Dot-Product Attention（全ヘッド同時）
attn_output = attention(Q, K, V, mask)

# (4) ヘッド結合: (batch, num_heads, seq, d_k) → (batch, seq, d_model)
output = W_o(concat(attn_output))
```

---

## 6. Positional Encoding

### 計算式

```
PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )
```

| 変数 | 意味 |
|------|------|
| pos  | 系列内のトークンの位置（0, 1, 2, ...） |
| i    | 埋め込み次元のインデックス（0, 1, 2, ..., d_model/2） |

### 周波数の変化

- **低い i（i ≈ 0）**: 波長が短い（2π）→ 隣接位置を細かく区別
- **高い i（i ≈ d_model/2）**: 波長が長い（2π × 10000）→ 遠く離れた位置関係

これにより「二進数のカウンター」に似た形で各位置に固有のパターンを作る。

### 設計上の利点

1. **学習パラメータなし**: 任意長の位置を表現できる（学習データより長い系列にも対応）
2. **相対位置の計算**: 三角関数の加法定理より PE(pos+k) が PE(pos) の線形変換で表せる
3. **register_buffer**: state_dict に含まれ、model.to(device) で自動転送される

---

## 7. Encoder / Decoder の構造

### Encoder（Post-norm スタイル）

```
x = LayerNorm(x + SelfAttention(x))   ← Self-Attn + 残差接続 + LayerNorm
x = LayerNorm(x + FeedForward(x))     ← FFN + 残差接続 + LayerNorm
```

- 全トークンが互いに参照可能（双方向）
- PAD マスクのみを使用

### Decoder（Post-norm スタイル）

```
x = LayerNorm(x + MaskedSelfAttn(x))         ← 未来を遮断した自己参照
x = LayerNorm(x + CrossAttn(x, memory))       ← Encoder 出力を参照
x = LayerNorm(x + FeedForward(x))             ← 非線形変換
```

**Cross-Attention の詳細:**

```
Q ← Decoder の現在の表現（「今何を生成しようとしているか」）
K ← Encoder の memory（「原文のどのトークンか」）
V ← Encoder の memory（「原文のトークンの実際の内容」）
```

→ Decoder の各位置が Encoder 全体を参照して「どの情報を使うか」を学習する

### 残差接続（Residual Connection）の意義

```
普通の層: output = layer(x)
残差接続: output = x + layer(x)  ← x を「差分」として加算
```

利点:
1. 勾配が x の経路で直接流れる（深いネットワークでの勾配消失を防ぐ）
2. 各層が「恒等変換」（何もしない）から学習を始められる
3. ResNet（画像認識）でも同様の効果が実証されている

---

## 8. 各モデルの比較

### アーキテクチャの違い

| モデル | アーキテクチャ | Attention の方向 | 用途 |
|--------|---------------|----------------|------|
| GPT | Decoder-only | 左→右（因果） | テキスト生成・補完 |
| BERT | Encoder-only | 双方向 | 分類・NER・QA |
| Seq2Seq | Encoder-Decoder | 双方向 + 左→右 | 翻訳・要約 |

### GPT の特徴（`models/gpt.py`）

```
入力: [BOS, t1, t2, ..., t_{n-1}]
出力: [t1,  t2, ..., t_{n-1}, EOS]  ← 各位置で次トークンを予測

特徴:
  - Pre-norm（GPT-2 スタイル）で深いモデルでも安定
  - Weight Tying: embedding と output_head の重みを共有
  - 生成時: top-k + Nucleus Sampling でランダム性を制御（temperature=0 なら argmax）
  - 生成時: EOS で停止。max_len を超えたら、直近の max_len トークンだけを入力にする
```

### BERTClassifier の特徴（`models/bert.py`）

```
入力: [CLS, t1, t2, ..., t_n, PAD, ...]
        ↓ Encoder（双方向 Self-Attention）
出力: [CLS 表現, t1 表現, ..., t_n 表現, ...]
         ↓ [:, 0, :] で [CLS] だけ取り出す
   (batch, d_model) → 分類ヘッド → (batch, num_classes)

特徴:
  - 双方向なので文脈全体を参照できる
  - [CLS] が「系列全体の意味」を集約する役割を担う
```

### Seq2SeqSummarizer の特徴（`models/seq2seq.py`）

```
学習時（Teacher Forcing）:
  src = [t1, t2, t3, t4]               ← エンコーダ入力（原文）
  tgt_input  = [BOS, s1, s2, s3]       ← デコーダ入力（要約の 1 ステップ前）
  tgt_target = [s1, s2, s3, EOS]       ← 各ステップの正解

推論時（Greedy Decoding）:
  generated = [BOS]
  t=0: decode([BOS], memory) → s1
  t=1: decode([BOS, s1], memory) → s2
  ...
  EOS が出るまで繰り返す（先に終わった行の続きは PAD で埋める）
```

---

## 9. 実装上の重要な判断

### Pre-norm vs Post-norm

| 方式 | 計算式 | 特徴 | 採用箇所 |
|------|--------|------|---------|
| Post-norm | `LayerNorm(x + sublayer(x))` | 原論文に忠実、浅いモデル向き | Encoder, Decoder |
| Pre-norm | `x + sublayer(LayerNorm(x))` | 深いモデルで安定、Warmup 不要 | GPT |

**Pre-norm が深いモデルで安定する理由:**  
残差パス上の x が Layer Norm を通らずにそのまま加算されるため、  
勾配が経路 x を通じて直接流れ、消失しにくくなる。

### Weight Tying（重み共有）

```python
# GPT の実装
self.output_head.weight = self.token_embedding.weight
```

**効果:**
- パラメータ数を `vocab_size × d_model` 分削減
- 「似た単語は似た埋め込みを持つ」という一貫性が生まれる
- 汎化性能の向上が論文で実証されている（Press & Wolf, 2017）

### Embedding スケーリング

```python
x = self.embedding(src) * math.sqrt(d_model)
```

**理由:** 原論文（Section 3.4）に合わせている（論文は理由を書いていない）。  
Positional Encoding（RMS は 1/√2 ≈ 0.71）と大きさが揃うかは、Embedding の初期値で変わる。d_model=128 なら:

- BERTClassifier: `nn.Embedding` の既定 N(0, 1) のまま → 掛けた後の標準偏差は約 11.3 で、PE よりずっと大きい
- Seq2SeqSummarizer: Xavier 一様分布で上書き → 語彙 128 なら約 1.0 で、PE に近い
- GPT: N(0, 0.02²) で上書き → 約 0.23 で、PE より小さい

### 因果マスク（Causal Mask）の生成

```python
# size=4 の例
mask = torch.tril(torch.ones(4, 4))
# [[1, 0, 0, 0],
#  [1, 1, 0, 0],
#  [1, 1, 1, 0],
#  [1, 1, 1, 1]]
```

各位置 i は、自分より前（≤ i）のトークンのみを参照可能。  
これにより Decoder の自己回帰的な生成が学習・推論で一貫する。

---

## 10. 学習の仕組み

### 損失関数

**CrossEntropyLoss** をすべてのタスクで使用。

```
生成・要約タスク:
  CrossEntropyLoss(ignore_index=PAD_ID)
  → PAD トークンの位置は損失に含めない

分類タスク:
  CrossEntropyLoss()
  → バッチ内の各サンプルの 1 ラベルに対して損失を計算
```

### 最適化

**AdamW + CosineAnnealingLR + 勾配クリッピング**

```python
optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

# 学習ループ内
loss.backward()
clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
scheduler.step()
```

| 手法 | 役割 |
|------|------|
| AdamW | 適応学習率 + 正しい L2 正則化 |
| CosineAnnealingLR | 学習終盤に細かく最適化 |
| 勾配クリッピング | 勾配爆発の防止（Transformer で必須） |

---

## 11. チェックポイントの構造

```python
checkpoint = {
    'model_state': model.state_dict(),   # パラメータ名 → テンソルの辞書
    'tokenizer':   tokenizer.to_dict(),  # 語彙の辞書（文字列と整数だけ）
    'args':        vars(args),           # 学習時のハイパーパラメータ
}
```

**推論時の復元手順:**
1. `torch.load(weights_only=True)` でチェックポイントを読み込む（任意のコードを実行しない）
2. `saved_args` から学習時と同じアーキテクチャのモデルを構築
3. `model.load_state_dict(model_state)` で重みを復元
4. `model.eval()` で推論モードに切り替え

語彙を pickle で保存していた旧形式のファイルは、安全に読めないためエラーにする（学習し直しが必要）。
