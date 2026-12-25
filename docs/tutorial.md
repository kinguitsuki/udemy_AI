🌐 [English](en/tutorial.md) | **日本語**

# Transformer NLP 実装 チュートリアル・学習ガイド

## 1. 環境セットアップ

### 必要な環境

- Python 3.10 以上
- PyTorch 2.0 以上
- CUDA（GPU 使用時、オプション）

### インストール手順

```bash
# 仮想環境の作成（推奨: プロジェクトごとに環境を分けることで依存関係の衝突を防ぐ）
python -m venv venv

# Windows の場合
venv\Scripts\activate

# macOS / Linux の場合
source venv/bin/activate

# 依存パッケージのインストール（requirements.txt に記載）
pip install -r requirements.txt
```

### GPU の確認

```python
import torch

# GPU が使えるか確認（True なら CUDA GPU が利用可能）
print(torch.cuda.is_available())

# GPU 名の確認（複数 GPU がある場合は index を変える）
print(torch.cuda.get_device_name(0))

# GPU のメモリ確認
print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

GPU がなくても CPU で動作します。  
サンプルデータ（15〜20 件）なら CPU でも数分で学習が完了します。

---

## 2. コードの読み方ガイド

コードを読む際は以下の順序がおすすめです：

### 初心者向け（ボトムアップ）

1. `transformer/attention.py` — Attention の核心部分（最小の基本単位）
2. `transformer/positional_encoding.py` — 位置情報の付加
3. `transformer/encoder.py` — Encoder ブロックの構成
4. `transformer/decoder.py` — Decoder ブロックの構成
5. `data/tokenizer.py` — テキストの前処理
6. `data/dataset.py` — PyTorch への入力形式
7. `models/bert.py` — シンプルな Encoder-only モデル
8. `models/gpt.py` — GPT モデル（生成機能付き）
9. `models/seq2seq.py` — フル Encoder-Decoder
10. `train.py` → `generate.py` — 学習・推論の全体フロー

### 概要優先（トップダウン）

1. `train.py` の `main()` で全体フローを把握
2. `build_model()` で各モデルの引数を確認
3. 使いたいモデルファイル（`models/` 以下）に移動
4. 内部で使っている `transformer/` のコンポーネントを確認

---

## 3. テキスト生成モデルの学習と推論

### 学習

```bash
python train.py \
  --task generation \
  --epochs 20 \
  --batch_size 4 \
  --lr 1e-3 \
  --d_model 128 \
  --num_heads 4 \
  --num_layers 2 \
  --max_length 64 \
  --save_path checkpoints/gpt.pt
```

学習が進むと以下のようなログが出力されます：

```
Using device: cpu
Task: generation
Vocab size: 115
Dataset size: 15 (train: 12, val: 3)
Total parameters: 411,520
Epoch 1/20 | Loss: 4.7134 | Val Loss: 4.7517 | LR: 0.000994
Epoch 2/20 | Loss: 4.3834 | Val Loss: 4.7333 | LR: 0.000976
...
Epoch 20/20 | Loss: 2.9395 | Val Loss: 4.9096 | LR: 0.000000
Checkpoint saved to: checkpoints/gpt.pt
```

実測値（CPU, PyTorch 2.16, `--seed 42`）。環境やバージョンが違うと、値は少し変わります。

**Loss の見方:**
- 初期: `log(vocab_size)` 付近が自然（ランダムと同じ。ここでは log(115) ≈ 4.74）
- `Loss`（学習に使った文）が下がる: 学習の配線は動いている。「いくつまで下がれば良い」という決まった値は無い
- `Val Loss`（学習に使っていない文）が上がり始める: 過学習。上の例では 2 エポック目が最小で、その後は上がっている
  （付属データが 15 文しかないため。使える文章を作るには、データが足りない）

**再現性と検証用データ:**
- `--seed`（既定 42）: 初期値・分割・シャッフル・Dropout の乱数を固定する。同じ条件なら同じ Loss になる
  （CPU で確認。GPU では未確認）
- `--val_ratio`（既定 0.2）: 検証用に取り分ける割合。`0` にすると全データで学習し、Val Loss は出ない

### 推論（テキスト生成）

```bash
python generate.py \
  --task generation \
  --checkpoint checkpoints/gpt.pt \
  --text "the quick brown fox" \
  --max_new_tokens 30 \
  --temperature 0.8 \
  --top_k 50 \
  --top_p 0.9
```

出力例（説明用の例示。実測ではありません。付属データだけでは、意味の通らない文になることが多いです）：

```
Input: the quick brown fox
--------------------------------------------------
Generated: the quick brown fox jumps over the lazy dog in the forest
```

### サンプリングパラメータの意味と効果

| パラメータ | 説明 | 低い値 | 高い値 | 推奨値 |
|-----------|------|--------|--------|--------|
| `temperature` | 確率分布のシャープさ（0 は常に最大確率のトークン） | 確実・単調 | 多様・無秩序 | 0.7〜1.2 |
| `top_k` | 候補数の上限 | 保守的 | 多様 | 20〜100 |
| `top_p` | 累積確率の閾値 | 少ない候補 | 多くの候補 | 0.85〜0.95 |

推奨値は一般的な目安で、このリポジトリでは検証していません。

**実験してみよう:**

```bash
# 決定論的な生成（temperature=0 で毎回同じ出力。0.1 ならほぼ同じ出力）
python generate.py --task generation --checkpoint checkpoints/gpt.pt \
  --text "the quick" --temperature 0

# 多様な生成（temperature=1.5 で毎回異なる出力）
python generate.py --task generation --checkpoint checkpoints/gpt.pt \
  --text "the quick" --temperature 1.5 --top_k 100
```

---

## 4. 感情分析モデルの学習と推論

### 学習

```bash
python train.py \
  --task sentiment \
  --epochs 30 \
  --batch_size 4 \
  --lr 5e-4 \
  --d_model 128 \
  --num_heads 4 \
  --num_layers 2 \
  --max_length 64 \
  --save_path checkpoints/bert.pt
```

### 推論（感情分析）

```bash
python generate.py \
  --task sentiment \
  --checkpoint checkpoints/bert.pt \
  --text "this product is absolutely amazing"
```

出力例（説明用の例示。実測ではありません）：

```
Input: this product is absolutely amazing
--------------------------------------------------
Sentiment: Positive (confidence: 87.32%)
```

### ラベルの意味

| ラベル ID | ラベル名 | 意味 | サンプルデータの例 |
|-----------|---------|------|--------------------|
| 0 | Negative | 否定的 | "terrible experience", "waste of time" |
| 1 | Positive | 肯定的 | "absolutely wonderful", "brilliant masterpiece" |
| 2 | Neutral | 中立 | "it was okay", "pretty average" |

**信頼度について:**  
confidence は softmax 後の確率なので、3 クラスの合計は 1 になります。  
50% 以下の場合はモデルが迷っており、判断が難しいテキストである可能性があります。

---

## 5. 要約モデルの学習と推論

### 学習

```bash
python train.py \
  --task summarization \
  --epochs 30 \
  --batch_size 4 \
  --lr 5e-4 \
  --d_model 128 \
  --num_heads 4 \
  --num_layers 2 \
  --max_length 128 \
  --save_path checkpoints/seq2seq.pt
```

### 推論（要約生成）

```bash
python generate.py \
  --task summarization \
  --checkpoint checkpoints/seq2seq.pt \
  --text "the neural network was trained on a large dataset of text and achieved state of the art performance on several natural language processing benchmarks"
```

出力例（説明用の例示。実測ではありません）：

```
Input: the neural network was trained on a large dataset...
--------------------------------------------------
Summary: neural network achieves top performance on benchmarks
```

---

## 6. ハイパーパラメータのチューニングガイド

### モデルサイズの選択

| 設定 | d_model | num_heads | num_layers | GPT | BERT | Seq2Seq | 用途（目安・未検証） |
|------|---------|-----------|------------|-----|------|---------|------|
| 極小 | 64  | 2 | 1 | 57K   | 62K   | 139K  | 動作確認・高速デバッグ |
| 小   | 128 | 4 | 2 | 412K  | 428K  | 970K  | サンプルデータでの実験 |
| 中   | 256 | 8 | 4 | 3.2M  | 3.3M  | 7.5M  | 実用的な小規模データ |
| 大   | 512 | 8 | 6 | 19.0M | 19.2M | 44.3M | 中規模データ（GPU 推奨） |

GPT / BERT / Seq2Seq の列は総パラメータ数で、語彙 115（付属の生成データ）・`d_ff = d_model × 4` のモデルを作って数えた値です。
語彙が 1 語増えるごとに、GPT と BERT は `d_model` 個、Seq2Seq は `d_model × 3 + 1` 個増えます
（例: 「大」の Seq2Seq は、語彙 10,000 で 59.5M）。

**制約:** `d_model % num_heads == 0` であること（Multi-Head Attention の実装上の制約）

正しい組み合わせ例:
```bash
--d_model 128 --num_heads 4    # 128 / 4 = 32 (OK)
--d_model 256 --num_heads 8    # 256 / 8 = 32 (OK)
--d_model 512 --num_heads 8    # 512 / 8 = 64 (OK)
--d_model 512 --num_heads 6    # 512 / 6 = 85.3... (エラー!)
```

### 学習率の選択

以下の学習率・バッチサイズ・エポック数は一般的な目安で、このリポジトリでは検証していません。

- AdamW の典型的な学習率: `1e-4` 〜 `1e-3`
- モデルが大きいほど小さな学習率が安定しやすい
- Loss が NaN になる → 学習率を 10 分の 1 にして再実験

| モデルサイズ | 推奨学習率 |
|------------|----------|
| 極小・小 | 1e-3 〜 5e-4 |
| 中 | 5e-4 〜 1e-4 |
| 大 | 1e-4 〜 5e-5 |

### バッチサイズ

- GPU メモリが限られる場合: `batch_size=2` または `4`
- CPU 環境: `batch_size=4` 〜 `8`（メモリは多くても学習が遅い）
- バッチサイズを変えたら学習率も比例して調整するのが良い習慣

### エポック数の目安

- `Loss` は下がるのに `Val Loss` が上がり始めたら **過学習**（そこで止める）
- `Val Loss` も下がり続けるなら **エポック数を増やすと改善の余地あり**
- サンプルデータ（〜20 件）: 20〜50 エポック（動作確認用。目安・未検証）
- 大規模データ（〜10 万件）: 3〜10 エポック（目安・未検証）

---

## 7. よくある問題とトラブルシューティング

### Loss が NaN になる

**原因:** 学習率が大きすぎる、または数値不安定

```bash
# 学習率を 10 分の 1 にする
--lr 1e-4  # または 1e-5

# d_model と num_heads の整合性を確認
# d_model % num_heads == 0 であること
python -c "print(128 % 4 == 0)"  # True なら OK
```

**その他の原因と対処:**
- 埋め込み次元が小さすぎる → `--d_model 64` 以上にする
- マスクの設定ミス → コードを見直す

### CUDA out of memory エラー

**原因:** GPU メモリ不足

```bash
# バッチサイズを小さくする
--batch_size 2

# シーケンス長を短くする
--max_length 32

# モデルを小さくする
--d_model 64 --num_layers 1
```

**確認コマンド:**
```bash
python -c "import torch; print(torch.cuda.memory_summary())"
```

### 生成されるテキストが繰り返しになる

**原因:** temperature が低すぎる、または top_k が小さすぎる

```bash
# temperature を上げて多様性を確保
--temperature 1.2

# top_k を増やす
--top_k 100

# top_p を調整
--top_p 0.95
```

### 感情分析の精度が低い（全部 Neutral になるなど）

**原因:** サンプルデータが少ない、またはエポック数が少ない

```bash
# エポック数を増やす
--epochs 50

# 学習率を下げて慎重に学習させる
--lr 1e-4

# モデルを小さくして過学習しにくくする
--d_model 64 --num_layers 1
```

### チェックポイントの読み込みエラー

**原因:** 学習時と推論時でモデル設定が異なる

`generate.py` は `saved_args` から学習時と同じアーキテクチャを自動再構築するため、
チェックポイントファイルを正しいタスクで読み込んでいるか確認してください。

```bash
# タスクが一致していることを確認（gpt.pt は generation で読む）
python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "..."
# ↑ --task sentiment と間違えないように
```

**「古い形式のチェックポイントです」と出る場合:**
以前の `train.py` は語彙を pickle で保存していました。pickle は読み込むだけで任意のコードを実行できるため、
今の `generate.py` は読み込みません（変換もしません）。今の `train.py` で学習し直してください。

### `AssertionError: d_model (128) は num_heads (6) で割り切れる必要があります`

Multi-Head Attention の実装上、`d_model` は `num_heads` の倍数である必要があります。

```bash
# エラーになる組み合わせ
--d_model 128 --num_heads 6   # 128 / 6 = 21.3... (NG)

# 正しい組み合わせ
--d_model 128 --num_heads 4   # 128 / 4 = 32 (OK)
--d_model 128 --num_heads 8   # 128 / 8 = 16 (OK)
```

---

## 8. コード解読演習

実際にコードを動かして理解を深めるための演習問題です。

### 演習1: Attention の可視化

```python
import torch
from transformer.attention import MultiHeadAttention

# シンプルな Multi-Head Attention を作成
attn = MultiHeadAttention(d_model=64, num_heads=4)

# ダミーデータ: batch=1, seq_len=5, d_model=64
x = torch.randn(1, 5, 64)

# Self-Attention を実行（Q=K=V=x）
output, weights = attn(x, x, x)

print("入力形状:", x.shape)           # (1, 5, 64)
print("出力形状:", output.shape)      # (1, 5, 64)
print("Attention 重みの形状:", weights.shape)  # (1, 4, 5, 5)

# ヘッド0の Attention 重みを表示（各位置が他の位置にどれだけ注目しているか）
print("ヘッド0の Attention 重み:")
print(weights[0, 0].detach())  # (5, 5)
```

### 演習2: 因果マスクの確認

```python
import torch
from transformer.transformer import Transformer

# size=5 の因果マスクを生成
mask = Transformer.make_causal_mask(size=5, device=torch.device('cpu'))
print("因果マスク（True=参照可, False=参照不可）:")
print(mask[0, 0])  # (5, 5) の下三角行列が表示される
```

### 演習3: トークナイザの動作確認

```python
from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
texts = ["hello world", "this is a test"]
tokenizer.build_vocab(texts)

# エンコード
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
print("エンコード結果:", ids)

# パディング
padded, mask = tokenizer.pad(ids, max_length=10)
print("パディング後:", padded)
print("Attention Mask:", mask)

# デコード
text = tokenizer.decode(ids)
print("デコード結果:", text)
```

### 演習4: 学習ステップの単体実行

```python
import torch
import torch.nn as nn
from models.gpt import GPT
from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world this is a test"])

model = GPT(vocab_size=tokenizer.vocab_size, d_model=64, num_heads=4, num_layers=2, d_ff=256)

# ダミーバッチ
input_ids  = torch.tensor([[1, 5, 6, 7]])   # [BOS, "hello", "world", "this"]
target_ids = torch.tensor([[5, 6, 7, 2]])   # ["hello", "world", "this", EOS]

# フォワードパス
logits = model(input_ids)  # (1, 4, vocab_size)
print("logits 形状:", logits.shape)

# 損失計算
criterion = nn.CrossEntropyLoss(ignore_index=0)
loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
print("損失:", loss.item())

# バックプロパゲーション
loss.backward()
print("勾配計算完了")
```

---

## 9. 発展的な改造アイデア

### モデルの改善

#### BPE / SentencePiece トークナイザの導入

`data/tokenizer.py` の `SimpleTokenizer` を HuggingFace の `tokenizers` ライブラリで置き換える。

```python
# 例: HuggingFace tokenizers で GPT-2 の BPE を使う
from tokenizers import ByteLevelBPETokenizer

tokenizer = ByteLevelBPETokenizer()
tokenizer.train(["corpus.txt"], vocab_size=10000)
```

**効果:** 未知語問題が解消され、日本語など非英語言語にも対応可能。

#### Flash Attention への最適化

```python
# transformer/attention.py の ScaledDotProductAttention を置き換える
# PyTorch 2.0+ で利用可能（メモリ効率が大幅改善）
output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
```

#### Relative Positional Encoding

`transformer/positional_encoding.py` を相対位置符号化（T5 方式や RoPE）に変更する。  
長い系列への汎化性能が向上し、学習データより長い入力への対応が改善される。

### 学習の改善

#### 混合精度学習（AMP）

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    logits = model(input_ids)
    loss = criterion(logits.view(-1, vocab_size), target.view(-1))
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**効果:** GPU メモリを約 半分に削減、速度が 1.5〜2 倍向上。

#### Warmup スケジューラ

```python
# 原論文のスケジューラ（学習初期に徐々に学習率を上げてから下げる）
def get_lr(step, d_model, warmup_steps=4000):
    return d_model ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))

# PyTorch での実装
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lr_lambda=lambda step: get_lr(max(1, step), d_model=args.d_model)
)
```

#### 勾配累積

```python
# バッチサイズを仮想的に増やしてメモリ節約
accumulation_steps = 4
optimizer.zero_grad()
for i, batch in enumerate(dataloader):
    loss = compute_loss(batch) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
```

### タスクの拡張

#### 機械翻訳

`data/dataset.py` の `SummarizationDataset` を流用。  
翻訳ペアデータセット（WMT, OPUS 等）で `Seq2SeqSummarizer` を学習する。  
ただし、言語が異なる場合はトークナイザをソース・ターゲットで別々に作る必要がある。

#### 固有表現認識（NER）

```python
# models/bert.py を改造: [CLS] だけでなく全トークンにラベルを予測
class BERTForNER(nn.Module):
    def __init__(self, vocab_size, num_classes, ...):
        self.encoder = Encoder(...)
        self.classifier = nn.Linear(d_model, num_classes)  # 全トークン用

    def forward(self, input_ids, attention_mask=None):
        encoder_output = self.encoder(input_ids, ...)
        logits = self.classifier(encoder_output)  # 全トークンにクラスを予測
        return logits  # (batch, seq_len, num_classes)
```

#### Beam Search の実装

```python
# models/seq2seq.py の generate_summary() を Beam Search に改良
def generate_summary_beam(self, src, max_length=128, beam_size=4):
    # 複数の候補を並行して追跡し、より良い系列を見つける
    # 実装は複雑だが、Greedy より BLEU スコアが向上することが多い
    ...
```

### 実際のデータセットでの学習

HuggingFace `datasets` ライブラリを使うと大規模データを簡単に扱えます：

```python
from datasets import load_dataset

# 感情分析: SST-2 データセット（Stanford Sentiment Treebank）
dataset = load_dataset("sst2")
texts  = [d['sentence'] for d in dataset['train']]
labels = [d['label']   for d in dataset['train']]
# labels: 0=Negative, 1=Positive（二値分類）

# 要約: CNN/DailyMail データセット
dataset = load_dataset("cnn_dailymail", "3.0.0")
src_texts = [d['article']    for d in dataset['train']]
tgt_texts = [d['highlights'] for d in dataset['train']]
```

`data/tokenizer.py` の `build_vocab()` と `data/dataset.py` の各クラスはそのまま使えます。  
ただし大規模データでは語彙サイズが大きくなるため、BPE への置き換えを推奨します。

---

## 10. 学習の確認チェックリスト

モデルが正しく学習しているかを確認する指標：

### 学習時

- [ ] Loss が最初のエポックで下がり始めているか？
- [ ] Loss が NaN / Inf になっていないか？
- [ ] 学習率が適切に減衰しているか（CosineAnnealing）？
- [ ] 勾配クリッピングが頻繁に発動していないか？

### 推論時（テキスト生成）

- [ ] 語彙内の単語が出力されているか（UNK ばかりではないか）？
- [ ] 入力プロンプトの単語と関連した単語が生成されているか？
- [ ] 繰り返しが少ないか（temperature / top_k / top_p で調整）？

### 推論時（感情分析）

- [ ] Positive なテキストで Positive が返るか？
- [ ] Negative なテキストで Negative が返るか？
- [ ] 信頼度が 33% 以上（3 クラスのランダムより上）か？

### 推論時（要約）

- [ ] 出力が入力より短くなっているか？
- [ ] 入力の主要な単語が要約に含まれているか？
- [ ] UNK や PAD ばかりではないか？
