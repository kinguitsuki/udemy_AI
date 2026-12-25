# Transformers from scratch in PyTorch — GPT, BERT-style classifier, Seq2Seq, and three paper re-implementations

> Japanese documentation is primary: [README.md](README.md). This page is an English summary.

A learning project that implements the Transformer **from scratch** (no `nn.Transformer`) and builds three task models on top of it, then re-implements three recent-paper components and checks the properties each paper claims.

| Task | Model | Architecture |
|---|---|---|
| Text generation | GPT | decoder-only, pre-norm, weight tying, top-k / top-p sampling |
| Sentiment (3 classes) | BERTClassifier | encoder-only, post-norm, `[CLS]` head |
| Summarization | Seq2SeqSummarizer | encoder–decoder, greedy decoding |

## Visual results

| | |
|---|---|
| ![overfit](docs/img/loss_overfit.png) | ![causal](docs/img/attention_causal.png) |
| Sanity check: a tiny GPT memorizes one sequence — loss 2.95 → 0.011 (chance = ln 20 ≈ 3.0), so the training loop is wired correctly | Attention weights without / with the causal mask (GPT-style) |
| ![rope](docs/img/rope_relative.png) | ![lora](docs/img/lora_params.png) |
| RoPE: the Q·K score depends only on relative offset (diagonal stripes) | LoRA trainable parameters by rank: r=8 → 12,288 vs 589,824 for full fine-tuning (≈2.1%) |

Regenerate with `python scripts/make_figures.py` (tens of seconds on CPU).

## Paper re-implementations (`papers/`)

| Code | Paper | Property verified by a test |
|---|---|---|
| `papers/rope.py` | Su et al., *RoFormer* (arXiv:2104.09864) | attention score depends only on relative position |
| `papers/rmsnorm.py` | Zhang & Sennrich, *Root Mean Square Layer Normalization* (arXiv:1910.07467) | output RMS = 1 |
| `papers/lora.py` | Hu et al., *LoRA* (arXiv:2106.09685) | identical output before training; only the low-rank factors are trainable |

Bibliography (IDs verified on arXiv) and the mapping to code: [docs/papers.md](docs/papers.md).

## Tests

```bash
pip install -r requirements.txt pytest matplotlib
pytest     # 10 tests: 5 basic Transformer properties, 5 paper properties
```

**What this does and does not show.** Tests cover properties that hold for random initialization (shapes, causality, memorization, the papers' claims).
**Accuracy on real data is not evaluated**: the bundled dataset is ~15 sentences and `train.py` is a smoke test (3 epochs → loss ≈ 4.7).
