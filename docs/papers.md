🌐 [English](en/papers.md) | **日本語**

# 論文と実装の対応

タイトル・著者・投稿年月は、arXiv の abstract ページで確認しました(2026-12-25)。
論文との違い(していないこと)は[実装まとめの 8 章](implementation_summary.md#8-論文との対応)にあります。

**実装は小さな学習用で、論文の実験結果を再現したものではありません。** 論文が主張する「性質」を、テストで確かめています。

## このリポジトリの主実装

| 論文 | arXiv | 実装 | 確かめていること |
|---|---|---|---|
| Vaswani et al., *Attention Is All You Need* (2017-06) | [1706.03762](https://arxiv.org/abs/1706.03762) | `transformer/`、`models/seq2seq.py` | 注意の重みの和が 1、マスクした位置の重みが 0(`tests/test_transformer.py`) |
| Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018-10) | [1810.04805](https://arxiv.org/abs/1810.04805) | `models/bert.py`(Encoder のみ・分類) | 事前学習(MLM)は含まない。分類器の構造のみ |
| Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) | arXiv 版は無い(OpenAI のレポート) | `models/gpt.py` | 因果性: 後ろのトークンを変えても前の出力が変わらない。1 本の系列を丸暗記できる |

## 論文実装(`papers/`)

| 論文 | arXiv | 実装 | 論文の主張を確かめたテスト |
|---|---|---|---|
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021-04) | [2104.09864](https://arxiv.org/abs/2104.09864) | `papers/rope.py` | Q·K の内積が、位置の「差」だけで決まる。回転なのでベクトルの長さは変わらない |
| Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* (ACL 2026) | arXiv 版は未確認([ACL Anthology](https://aclanthology.org/2026.acl-long.1778/)) | `papers/photon.py` | 因果性・チャンク境界・HierGen の生成が教師強制と一致・RecGen は最上位層の入力が一致すれば HierGen と一致・KV の実測 = 理論式(`tests/test_photon.py`)。小規模の比較は [photon_reproduction.md](photon_reproduction.md)(CPU 版)、[photon_gpu_reproduction.md](photon_gpu_reproduction.md)(GPU 版・簡易版。GPU でも因果性・KV の実測 = 理論式を `tests/test_photon_gpu.py` で確認) |
| Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019-10) | [1910.07467](https://arxiv.org/abs/1910.07467) | `papers/rmsnorm.py` | 式どおりの出力。出力の RMS が 1 になる |
| Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021-06) | [2106.09685](https://arxiv.org/abs/2106.09685) | `papers/lora.py` | 学習前の出力が元と一致(B=0)。学習するのは r·(d_in+d_out) 個。`merge()` 後も出力が同じ |

## 次に実装したい論文(未実装)

| 論文 | arXiv | 内容 |
|---|---|---|
| Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023-05) | [2305.13245](https://arxiv.org/abs/2305.13245) | key/value のヘッドを共有して KV キャッシュを小さくする |
| Shazeer, *GLU Variants Improve Transformer* (2020-02) | [2002.05202](https://arxiv.org/abs/2002.05202) | FFN のゲート付き変種(SwiGLU など) |
