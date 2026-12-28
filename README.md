# PHOTON の再現と比較検証(Transformer ベース NLP の実装つき)

🌐 [English](README.en.md) | **日本語**

階層的な自己回帰モデル **PHOTON**(Ichikawa et al., ACL 2026)を論文から PyTorch で再現し、通常の Transformer・Block Transformer と比べた**再現・比較の研究リポジトリ**です。土台として、Transformer(GPT・BERT・Seq2Seq)もゼロから実装しています。

- **作ったもの**: PHOTON を論文から実装(CPU 版・GPU 簡易版)し、同じデータ・同じステップ数で 通常の Transformer・Block Transformer と比較(学習の計算量はそろえていません)
- **結果**: 生成時の KV キャッシュの実測は理論式と一致(文脈長 8,256 で通常の 1/12.8〜1/63.4)。一方、**品質は通常の Transformer より大きく下がった**
- **限界**: 約 140 万〜1,000 万パラメータの簡易版で、論文の規模(6 億〜12 億)でも論文の数値の再現でもありません。品質差の大部分は、私が解釈で実装した 1 か所(層 2 のデコーダの入力)と関係していました(解釈の説明は [docs/photon_interpretation.md](docs/photon_interpretation.md)、英語)

| モデル(GPU 簡易版・3 シード・4,000 ステップ) | テスト損失(bits / バイト、小さいほど良い) |
|---|---|
| 通常の Transformer | 1.565 ± 0.048 |
| Block Transformer(簡略版) | 1.734 ± 0.011 |
| PHOTON(層 2 の入力: 既定の解釈) | 3.216 ± 0.007 |
| PHOTON(層 2 の入力: 別の解釈) | 1.827 ± 0.002 |

## 見どころ: PHOTON の小規模再現(CPU 版 + GPU 版)

<details>
<summary>経緯の詳細(CPU 版 → GPU 1〜3 回目)</summary>

階層的な自己回帰モデル **PHOTON**(Ichikawa et al., ACL 2026)を論文から PyTorch で実装し、通常の Transformer・Block Transformer(簡略版)と、同じデータ・同じステップ数で比べました(学習の計算量はそろえていません)。
生成時の KV キャッシュは、文脈長 8,256 で通常の Transformer の 1/12.8(HierGen)と 1/63.4(RecGen)になり、実測値は理論式と一致しました。一方、**品質は通常の Transformer より大きく下がりました**(最良の検証損失 1.640 → 2.549 nats / 文字)。
論文の主張と合った点・合わなかった点、簡略化した点の一覧は **[PHOTON の小規模な再現と比較検証](docs/photon_reproduction.md)** にあります。
続けて GPU で、WikiText-103(バイト単位)・約 1,000 万パラメータ・文脈長 1,024 の**簡易版**を動かしました(1 回目: 7 本 × 1 シード × 3,000 ステップ、2 回目: 主要 4 モデル × 3 シード × 4,000 ステップ)。KV の実測 = 理論式は全点で成り立ち、品質の差は規模を上げても残りました(2 回目のテスト: 通常 1.565 ± 0.048、PHOTON 既定 3.216 ± 0.007 bits / バイト)。差の大部分は、自分の解釈で実装した箇所(層 2 のデコーダの入力)と関係していました(解釈を変えると 1.827 ± 0.002、Block は 1.734 ± 0.011)。その版は HierGen なら KV・速度の利点が残りますが、RecGen では品質が崩れました。3 回目(1 シード)では、RecGen の修正案を 4 つ試し、論文型の RecGen は直せませんでした。代わりに、層 1 のエンコーダをメタ文脈の中だけで動かす版(論文には無い当方の案)は、大域 KV が RecGen と同じ(通常の 62 分の 1)まま、生成が教師強制と一致しました。早期停止の基準つきで約 2 億バイトまで学習しても基準は満たさず(まだ改善中)、順位も変わりませんでした(テスト: 通常 1.357、Block 1.538、修正版 1.634)。詳細は **[PHOTON の GPU 版・簡易再現](docs/photon_gpu_reproduction.md)**。


</details>

![生成時の KV キャッシュ(線 = 理論式、点 = 実測)](docs/img/photon_kv_memory.png)

> **規模と、確かめていないこと**
> - CPU 版: 文字単位・約 140 万パラメータ(138 万〜152 万)の小さなモデルです。主な実験は 3 シード、チャンク長の比較は 2 シードです。学習データは、このリポジトリの英語の文書 約 11 万文字だけです
> - GPU 版(簡易版): バイト単位・約 1,000 万パラメータ(1,008 万〜1,092 万)。1 回目は WikiText-103 の 9%(約 4,900 万バイト)・**1 シード**、2 回目は主要 4 モデルを 12%(約 6,550 万バイト)・**3 シード**で、どちらも 1 周未満。学習曲線はまだ下がり続けています。ノート PC の GPU(RTX 4060 Laptop、8 GB)です
> - **論文の規模(6 億〜12 億パラメータ、Pile、GPU)ではなく、論文の数値を再現したものではありません。** 見たのは傾向だけです
> - 合わなかった点もあります。Block Transformer に対する優位は確認できず(メモリと速度は PHOTON、品質は Block が上)、この設定では上位の階層の文脈が予測にほとんど効いていません
> - 層 2 のデコーダの入力という、私が解釈で実装した 1 か所を変えると品質が大きく改善した(テスト 3.216 ± 0.007 → 1.827 ± 0.002、Block は 1.734 ± 0.011、GPU 版・3 シード)ので、品質の劣位の大部分は、論文の手法そのものではなく、この解釈による可能性があります。ただしその版でも Block が上で、RecGen(KV が最小の生成法)では品質が崩れました
> - GPU での速度は測りましたが、B = 1 の 1 トークンずつの生成は Python からの起動待ちが律速です。1 回目は測り直すと値が最大 3 倍変わりました(順位は同じ。2 回目の別プロセス 3 回では平均から最大 17%)。論文と同じ品質評価(HellaSwag など)は未検証です。論文の図と照合できず、自分の解釈で実装した部分があります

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

# テキスト生成の学習（100 エポック。小さな学習データを覚えさせて、生成が自然に見えるようにする。既定の学習率で 20 エポックだと「the the the」の繰り返しになる）
python train.py --task generation --epochs 100 --lr 1e-3 --val_ratio 0 --save_path checkpoints/gpt.pt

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

## 図で見る

| | |
|---|---|
| ![丸暗記](docs/img/loss_overfit.png) | ![因果マスク](docs/img/attention_causal.png) |
| 小さな GPT が 1 本の系列を丸暗記する。損失は 2.95 → 0.011(当てずっぽうは ln 20 ≒ 3.0)。学習の配線が正しいことの確認 | 注意の重み。右は因果マスク付き(GPT 型)で、未来の位置(右上)には注意しない |
| ![RoPE](docs/img/rope_relative.png) | ![LoRA](docs/img/lora_params.png) |
| RoPE の Q·K。斜めの縞は「値が位置の差だけで決まる」ことを表す | LoRA のランクごとの学習パラメータ数。r=8 なら 12,288 個(全部学習の 589,824 個の約 2.1%) |

`python scripts/make_figures.py` で再生成できます(CPU で数十秒)。

### 実装まとめ(実測つき)

| | |
|---|---|
| ![学習曲線](docs/img/impl_learning_curves.png) | ![ハイパーパラメータ](docs/img/impl_hparam_sweep.png) |
| `train.py` の学習曲線。学習損失は下がるが、検証損失はほとんど下がらないか上がる(十数文しか無いための過学習) | ハイパーパラメータを 1 つずつ変えた結果。学習率が一番効く |

入出力の形、パラメータ数の内訳、注意の重み、RoPE の回転、温度ごとの確率、論文との違いは **[実装まとめ](docs/implementation_summary.md)** にあります。

## 論文実装(`papers/`)

Transformer 本体に加えて、論文 4 本を小さく実装し、論文が主張する性質をテストで確かめています。詳細と対応表は [docs/papers.md](docs/papers.md)。

| 実装 | 論文 | 確かめた性質 |
|---|---|---|
| `papers/rope.py` | RoFormer(RoPE) | 内積が相対位置だけで決まる |
| `papers/photon.py` | PHOTON(Ichikawa et al., ACL 2026)の小規模な再現 + Block Transformer・通常の Transformer との比較 | 因果性、生成と教師強制の一致(HierGen)、KV の実測 = 理論式(GPU でも)。比較結果は [docs/photon_reproduction.md](docs/photon_reproduction.md)(CPU 版)、[docs/photon_gpu_reproduction.md](docs/photon_gpu_reproduction.md)(GPU 版・簡易版) |
| `papers/rmsnorm.py` | RMSNorm | 出力の RMS が 1 |
| `papers/lora.py` | LoRA | 学習前は元と同じ出力。学習するのは少数のパラメータだけ |

## テスト

```bash
pip install -r requirements.txt pytest matplotlib
pytest        # 149 件(数十秒)
```

確認の範囲: 乱数の初期値でも成り立つ性質(形、因果性、マスク、丸暗記できること、論文の性質)と、生成の停止・文脈長、データの前処理、チェックポイントの読み書き、`train.py` とデモが最後まで動くことです。
**実データでの精度は未評価**です。付属の学習データは十数文の例で、`train.py` の結果は「動作確認用」です(3 エポックでは損失は 4.7 付近で、ほとんど下がりません)。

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
    ├── implementation_summary.md # 実装まとめ（実測の表と図）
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
| `--seed` | 乱数シード（同じ条件なら同じ損失になる） | 42 | — |
| `--val_ratio` | 検証用に取り分ける割合（0 で検証なし） | 0.2 | — |

## ドキュメント

| ドキュメント | 対象 | 内容 |
|------------|------|------|
| [新人向けオンボーディングガイド](docs/onboarding.md) | **初心者・新メンバー** | 概念の例え話・ハンズオン・演習問題付き |
| [機械学習・LLM 基礎大全](docs/ml_fundamentals.md) | **ML 完全初心者** | テンソル〜学習ループまで全基礎を数値例付きで解説 |
| [PHOTON の小規模な再現と比較検証](docs/photon_reproduction.md) | 中級者以上 | 論文とコードの対応・簡略化の一覧・実測・論文の主張と合った点と合わなかった点 |
| [PHOTON の GPU 版・簡易再現](docs/photon_gpu_reproduction.md) | 中級者以上 | WikiText-103・約 1,000 万パラメータでの比較(主要 4 モデルは 3 シード)。CPU 版の不一致が規模で変わるか、推測箇所の振り、層 2 入力の別解釈での生成、RecGen の修正案、収束までの学習と FLOPs をそろえた比較、GPU の速度と KV |
| [実装まとめ](docs/implementation_summary.md) | 全員 | 構成・入出力の形・ハイパーパラメータ・実測の表と図・論文との違い・制限 |
| [アーキテクチャ解説](docs/architecture.md) | 中級者以上 | 数式・設計判断の詳細・図解 |
| [チュートリアル](docs/tutorial.md) | 全員 | セットアップ・実行例・トラブルシューティング |
