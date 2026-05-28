# Transformer ベース NLP 実装

PyTorch を使って Transformer アーキテクチャをゼロから実装した NLP 学習プロジェクトです。  
GPT・BERT・Seq2Seq という NLP の主要 3 系統を 1 つのリポジトリで学べます。

## 対応タスク

| タスク | モデル | アーキテクチャ | 説明 |
|--------|--------|--------------|------|
| テキスト生成 | GPT | Decoder-only | 入力文の続きを生成（top-k / top-p サンプリング対応） |
| 感情分析 | BERTClassifier | Encoder-only | Positive / Negative / Neutral の 3 クラス分類 |
| 要約 | Seq2SeqSummarizer | Encoder-Decoder | 長文から要約文を生成（Greedy Decoding） |

## クイックスタート

```bash
# 依存パッケージのインストール
pip install -r requirements.txt

# テキスト生成の学習（約 20 エポック）
python train.py --task generation --epochs 20 --save_path checkpoints/gpt.pt

# テキスト生成の推論
python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "the quick brown fox"

# 感情分析の学習
python train.py --task sentiment --epochs 30 --save_path checkpoints/bert.pt

# 感情分析の推論
python generate.py --task sentiment --checkpoint checkpoints/bert.pt --text "this is amazing"

# 要約の学習
python train.py --task summarization --epochs 30 --save_path checkpoints/seq2seq.pt

# 要約の推論
python generate.py --task summarization --checkpoint checkpoints/seq2seq.pt \
    --text "the neural network was trained on a large dataset and achieved state of the art performance"
```

## プロジェクト構成

```
udemy_AI/
├── transformer/               # Transformer の基本コンポーネント
│   ├── attention.py           # ScaledDotProductAttention, MultiHeadAttention
│   ├── positional_encoding.py # サイン・コサイン位置符号化
│   ├── encoder.py             # FeedForward, EncoderLayer, Encoder
│   ├── decoder.py             # DecoderLayer, Decoder
│   └── transformer.py         # Transformer（Encoder-Decoder 統合 + マスク生成）
│
├── models/                    # タスク別モデル
│   ├── gpt.py                 # GPT（Decoder-only、テキスト生成）
│   ├── bert.py                # BERTClassifier（Encoder-only、分類）
│   └── seq2seq.py             # Seq2SeqSummarizer（Encoder-Decoder、要約）
│
├── data/                      # データ処理
│   ├── tokenizer.py           # SimpleTokenizer（単語レベル）
│   └── dataset.py             # 各タスク用 Dataset クラス
│
├── train.py                   # 学習スクリプト（argparse 対応）
├── generate.py                # 推論スクリプト（argparse 対応）
├── requirements.txt
└── docs/
    ├── architecture.md        # アーキテクチャの詳細解説
    └── tutorial.md            # セットアップ・学習・推論ガイド
```

## 学習ポイント（このコードで理解できること）

### Transformer の基礎
- **Scaled Dot-Product Attention**: Q/K/V の内積から文脈ベクトルを計算する仕組み
- **Multi-Head Attention**: 複数の観点（文法・意味・位置）を並列で学習
- **Positional Encoding**: サイン・コサインで位置情報を埋め込みに加算
- **残差接続と Layer Norm**: 深いネットワークでの勾配安定化

### 3 種類のアーキテクチャの違い
| | GPT | BERT | Seq2Seq |
|--|-----|------|---------|
| **Attention の方向** | 左→右（因果） | 双方向 | エンコーダ双方向 + デコーダ左→右 |
| **マスク** | 因果マスク | PAD マスクのみ | 因果マスク + PAD マスク |
| **出力** | 次トークン予測 | [CLS] で分類 | 系列生成 |
| **Norm の位置** | Pre-norm（GPT-2 スタイル） | Post-norm（原論文） | Post-norm |

### 実装上の重要な選択
- **Pre-norm vs Post-norm**: GPT は Pre-norm で安定した深い学習を実現
- **Weight Tying**: GPT で埋め込み行列と出力層の重みを共有
- **Teacher Forcing**: 学習時の高速化手法（推論時との Exposure Bias を生む）
- **Greedy Decoding vs Sampling**: 要約は確定的、生成は確率的

### 学習の最適化
- **AdamW**: Adam + 正しい Weight Decay（L2 正則化）
- **Cosine Annealing**: 学習率をコサイン曲線に沿って減衰
- **勾配クリッピング**: `max_norm=1.0` で勾配爆発を防止
- **ignore_index**: PAD トークンの損失を無視

## 主なハイパーパラメータ

| 引数 | 説明 | デフォルト | 推奨範囲 |
|------|------|----------|----------|
| `--d_model` | 埋め込み次元 | 128 | 64〜512（num_heads の倍数） |
| `--num_heads` | Attention ヘッド数 | 4 | 2〜8 |
| `--num_layers` | Transformer 層数 | 2 | 1〜6 |
| `--epochs` | 学習エポック数 | 10 | 10〜50 |
| `--lr` | 学習率 | 1e-4 | 1e-5〜1e-3 |

## ドキュメント

| ドキュメント | 対象 | 内容 |
|------------|------|------|
| [新人向けオンボーディングガイド](docs/onboarding.md) | **初心者・新メンバー** | 概念の例え話・ハンズオン・演習問題付き |
| [機械学習・LLM 基礎大全](docs/ml_fundamentals.md) | **ML 完全初心者** | テンソル〜学習ループまで全基礎を数値例付きで解説 |
| [アーキテクチャ解説](docs/architecture.md) | 中級者以上 | 数式・設計判断の詳細・図解 |
| [チュートリアル](docs/tutorial.md) | 全員 | セットアップ・実行例・トラブルシューティング |
