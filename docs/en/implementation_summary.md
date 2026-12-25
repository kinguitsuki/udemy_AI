🌐 **English** | [日本語](../implementation_summary.md)

# Implementation Summary

One page on what this repository implements and what numbers you get when you run it.

- **Every number was obtained by running the code.** The raw data is in [`data/implementation_summary.json`](../data/implementation_summary.json), produced by [`scripts/make_summary_figures.py`](../../scripts/make_summary_figures.py).
- Environment: Python 3.14.11, PyTorch 2.16.0 (CPU). Two runs on the same PC gave identical digits for the one-at-a-time sweep and the temperature results below. Other PyTorch versions or CPUs may change the last digits.
- **The training data is 10 to 15 example sentences.** The numbers are for observing the mechanisms, not for judging model quality.

Contents: [1. Overview](#1-overview) / [2. Input and output shapes](#2-input-and-output-shapes) / [3. Parameter counts](#3-parameter-counts) / [4. Hyperparameters](#4-hyperparameters) / [5. Training results](#5-training-results) / [6. Looking inside](#6-looking-inside) / [7. Design decisions](#7-design-decisions) / [8. Mapping to the papers](#8-mapping-to-the-papers) / [9. Known limitations](#9-known-limitations) / [10. Commands to reproduce](#10-commands-to-reproduce)

## 1. Overview

```
text → SimpleTokenizer → Dataset → model → loss → AdamW update → checkpoint → generate.py
                                    ├ GPT                 (Decoder-only, predicts the next word)
                                    ├ BERTClassifier      (Encoder-only, 3-class classification)
                                    └ Seq2SeqSummarizer   (Encoder + Decoder, summarization)
```

| File | Main classes / functions | Role |
|---|---|---|
| `transformer/attention.py` | `ScaledDotProductAttention`, `MultiHeadAttention` | softmax(QKᵀ/√d_k)·V and its multi-head version |
| `transformer/positional_encoding.py` | `PositionalEncoding` | Sinusoidal positional encoding (not learned) |
| `transformer/encoder.py` | `FeedForward`, `EncoderLayer`, `Encoder` | Bidirectional layers (Post-norm, GELU) |
| `transformer/decoder.py` | `DecoderLayer`, `Decoder` | Causal self-attention + cross-attention + FFN |
| `transformer/transformer.py` | `Transformer` | Joins Encoder and Decoder, builds masks, Xavier initialization |
| `models/gpt.py` | `GPTLayer`, `GPT` | Pre-norm, weight tying, temperature / top-k / top-p sampling |
| `models/bert.py` | `BERTClassifier` | Classifies from the output at the `[CLS]` position |
| `models/seq2seq.py` | `Seq2SeqSummarizer` | Mask assembly and greedy decoding |
| `papers/` | `apply_rope`, `RMSNorm`, `LoRALinear` | Standalone parts from papers. **Not wired into the three models above** |
| `data/` | `SimpleTokenizer`, the `Dataset` classes | Word-level splitting, shifted targets, PAD filling |
| `train.py` / `generate.py` | `main` | Training / inference |

## 2. Input and output shapes

B = batch, T = sequence length, S = source length, V = vocabulary size, d = `d_model`, h = number of heads.

| Module | Input | Output |
|---|---|---|
| `ScaledDotProductAttention` | Q (B, h, T, d/h); K, V (B, h, S, d/h); mask (0 = do not look) | context (B, h, T, d/h), weights (B, h, T, S) |
| `MultiHeadAttention` | query (B, T, d); key, value (B, S, d) | (B, T, d), weights (B, h, T, S) |
| `PositionalEncoding` / `FeedForward` / each layer | (B, T, d) | (B, T, d) |
| `Encoder` | token IDs (B, S) | (B, S, d) |
| `Decoder` | token IDs (B, T), memory (B, S, d) | (B, T, d) |
| `GPT` | token IDs (B, T) | logits (B, T, V) |
| `BERTClassifier` | token IDs (B, T), attention_mask (B, T) | logits (B, classes) |
| `Seq2SeqSummarizer` | src (B, S), tgt (B, T) | logits (B, T, V) |
| `apply_rope` | (..., T, even dimension) | same shape |
| `RMSNorm` / `LoRALinear` | (..., d) / (..., d_in) | (..., d) / (..., d_out) |

## 3. Parameter counts

Counted with the defaults of `train.py` (d = 128, 4 heads, 2 layers, FFN = 4d).

![Parameters per layer](../img/en/impl_param_breakdown.png)

| Part (per layer) | Count | Breakdown |
|---|---|---|
| Attention | 66,048 | 4 × (128×128 + 128): W_q, W_k, W_v, W_o |
| FFN | 131,712 | (128×512 + 512) + (512×128 + 128) |
| LayerNorm × 2 | 512 | 2 × (128 + 128) |

- **About two thirds of a layer is the FFN**, not attention.
- Decoder layers have twice the attention parameters (132,096) because of cross-attention.
- GPT has no output-head row because the head shares its weights with the embedding.

## 4. Hyperparameters

These are the defaults of `train.py`. Using the classes directly gives different defaults (for example, `GPT` has d = 256, 8 heads, 6 layers, max_len = 512).

| Argument | Default | Reason (from the code comments) | What happens when you change it (measured, figure below) |
|---|---|---|---|
| `--lr` | 1e-4 | Too large can give NaN | **The biggest effect.** At 1e-4 the training loss is still 4.13 after 50 epochs. 3e-3 gives 0.28; 1e-2 is worse at 0.89 |
| `--d_model` | 128 | Must be a multiple of the number of heads | 32 → 256 takes the training loss from 3.82 to 0.27, and parameters from 29,152 to 1,609,472 |
| `--num_heads` | 4 | — | No difference from 1 to 8 (1.26 to 1.28). The parameter count is also the same |
| `--num_layers` | 2 | — | 1 → 4 takes the training loss from 1.49 to 1.04 |
| `--batch_size` | 4 | Adjust to memory | Smaller means more updates in the same number of epochs, so a lower training loss (0.61 at 2, 2.49 at 12) |
| `--epochs` | 10 | — | See the learning curves in section 5 |
| `--max_length` | 64 | — | Not measured. The output side of summarization uses half of it |
| `--seed` / `--val_ratio` | 42 / 0.2 | Reproducibility / watching overfitting | Changing the seed changes both the initial weights and the train/validation split |
| FFN width (no argument) | 4d | The 512 : 2048 ratio of the original paper | Not measured |
| dropout (no argument) | 0.1 | Prevents overfitting | Not measured |
| weight decay, gradient clip (no argument) | 0.01, 1.0 | AdamW regularization, prevents exploding gradients | Not measured |

![Changing one hyperparameter at a time](../img/en/impl_hparam_sweep.png)

Setup: generation task, 50 epochs. The baseline is lr = 1e-3 (with the default 1e-4 the loss barely moves, which makes comparison hard), d = 128, 4 heads, 2 layers, batch 4. Three seeds.

<details>
<summary>Table of values (mean of 3 seeds, min–max in parentheses)</summary>

| Setting | Parameters | Training loss | Validation loss |
|---|---|---|---|
| **Baseline** | 411,520 | 1.26 (1.22–1.31) | 5.38 (4.74–5.74) |
| lr = 1e-4 | 411,520 | 4.13 (4.10–4.16) | 4.68 (4.60–4.74) |
| lr = 3e-4 | 411,520 | 3.25 (3.19–3.28) | 4.74 (4.59–4.82) |
| lr = 3e-3 | 411,520 | 0.28 (0.27–0.29) | 7.31 (6.34–7.89) |
| lr = 1e-2 | 411,520 | 0.89 (0.79–0.99) | 8.85 (7.69–9.56) |
| d_model = 32 | 29,152 | 3.82 (3.81–3.83) | 4.89 (4.86–4.94) |
| d_model = 64 | 107,456 | 2.92 (2.87–2.96) | 4.85 (4.63–5.02) |
| d_model = 256 | 1,609,472 | 0.27 (0.27–0.28) | 6.58 (6.02–6.98) |
| num_heads = 1 | 411,520 | 1.28 (1.25–1.31) | 5.34 (4.70–5.76) |
| num_heads = 2 | 411,520 | 1.27 (1.22–1.30) | 5.47 (4.78–5.83) |
| num_heads = 8 | 411,520 | 1.27 (1.24–1.29) | 5.38 (4.80–5.68) |
| num_layers = 1 | 213,248 | 1.49 (1.48–1.52) | 4.96 (4.68–5.19) |
| num_layers = 4 | 808,064 | 1.04 (1.02–1.06) | 5.33 (4.64–5.82) |
| batch_size = 2 | 411,520 | 0.61 (0.60–0.64) | 6.21 (5.37–6.66) |
| batch_size = 8 | 411,520 | 1.75 (1.69–1.79) | 5.01 (4.47–5.32) |
| batch_size = 12 | 411,520 | 2.49 (2.42–2.52) | 4.76 (4.44–5.00) |

</details>

**How to read this**: a lower training loss is not a "better" setting. It only shows how fast the model memorizes, and the settings whose training loss fell a lot have a higher validation loss. Validation is only 3 sentences with a wide spread, so small differences in validation loss do not rank the settings.

## 5. Training results

`train.py` run for 100 epochs (seed 42, 6 to 10 seconds per run on CPU).

![Learning curves](../img/en/impl_learning_curves.png)

| Task | N | ln N | Learning rate | Training loss 1 → 20 → 100 | Validation loss 1 → 20 → 100 |
|---|---|---|---|---|---|
| Generation | 115 words | 4.745 | 1e-4 (default) | 4.738 → 4.204 → 3.602 | 4.783 → 4.733 → 4.763 |
| | | | 1e-3 | 4.713 → 1.916 → 0.355 | 4.752 → 5.069 → 7.165 |
| Sentiment | 3 classes | 1.099 | 1e-4 (default) | 1.161 → 0.649 → 0.031 | 1.169 → 1.351 → 2.232 |
| | | | 1e-3 | 1.301 → 0.002 → 0.001 | 0.933 → 3.497 → 4.250 |
| Summarization | 146 words | 4.984 | 1e-4 (default) | 5.276 → 3.288 → 1.442 | 5.386 → 5.446 → 5.364 |
| | | | 1e-3 | 5.234 → 0.172 → 0.008 | 5.550 → 6.143 → 6.432 |

ln N is the loss when every candidate gets the same probability (the uniform-guess baseline).

- **In all three tasks the training loss falls while the validation loss barely falls or rises.** This is typical overfitting, and expected with a dozen or so sentences. Words that appear only in validation are never trained.
- **With the default learning rate, the generation task has learned almost nothing after 20 epochs.** The output shows it (temperature 0 = always pick the most probable word).

| Training setup | Input | Output |
|---|---|---|
| `--epochs 20` (the README example) | `the quick brown fox` | the quick brown fox **the the the the the the the the the the the the** |
| `--epochs 100 --lr 1e-3 --val_ratio 0` | `the quick brown fox` | the quick brown fox **jumps over the lazy dog** |
| Same as above | `machine learning` | machine learning **allows computers to learn from data without being explicitly programmed** |

The last two are memorized training sentences. They do not mean the model can write new ones.

## 6. Looking inside

The GPT in this section was trained with `--epochs 100 --lr 1e-3 --val_ratio 0`, the BERT with `--epochs 30 --lr 1e-3 --val_ratio 0`.

### 6.1 What the causal mask hides

![Attention weights with and without the causal mask](../img/en/impl_attention_mask.png)

- Left: normal GPT. The weights in the upper right (the future) are exactly 0.
- Middle: the **same weights** with only the mask removed. On average 37.7% of the attention flows to future words. Allowing this during training would mean guessing the answer while looking at it.
- Right: BERT. It never has a causal mask, and 39.4% of its attention goes to later words.
- The BERT panel looks quantized in steps of 0.25 because each of its 4 heads looks at almost a single word. [Section 7](#size-of-the-embedding-and-the-positional-encoding) explains why.

### 6.2 Differences between heads

![Attention weights per head](../img/en/impl_attention_heads.png)

Heads in the same layer look at different places. This figure alone does not justify labels such as "this head handles grammar". As section 4 shows, changing the number of heads did not change the loss on this data.

### 6.3 Positional encoding (sinusoidal)

![Positional encoding](../img/en/impl_positional_encoding.png)

On the left, rows are positions and columns are dimensions. Dimensions on the left change quickly, those on the right slowly. On the right is the dot product of two positions. For the same offset k it was the same wherever you start (largest deviation 6.0e-7).

### 6.4 RoPE rotation

![RoPE rotation](../img/en/impl_rope_rotation.png)

RoPE does not "add" the position; it "rotates" by it. Dimensions are split into pairs, and each pair rotates at its own speed.

| Property checked | Largest deviation measured |
|---|---|
| Shifting Q and K by the same amount leaves the dot product unchanged | 1.3e-6 |
| Rotation leaves the vector length unchanged | 9.5e-7 |

Both are the size of float32 rounding error. For a picture of the whole dot-product matrix, see [`rope_relative.png`](../img/rope_relative.png).

### 6.5 LoRA rank and parameter count

![LoRA rank and parameter count](../img/en/impl_lora_rank.png)

W_q and W_v in every layer of this GPT (4 matrices in total) were replaced with `LoRALinear`, everything else was frozen, and the trainable parameters were counted.

- With r = 8 there are 8,192, about 2.0% of the whole model.
- **At r = 64 the count (65,536) equals training the original matrices directly.** For a 128×128 matrix this is where r·(128+128) = 128·128. LoRA pays off only when r is much smaller than the original dimension.
- The output before training matched the original exactly (difference 0). The difference before and after `merge()` was at most 2.4e-6.
- Only the counts were measured. The quality of an actual LoRA fine-tune was not.

### 6.6 RMSNorm and LayerNorm

Results for random numbers with mean 2 and standard deviation 3 (1000 × 128).

| | Parameters | Output mean | Output std | Output RMS |
|---|---|---|---|---|
| LayerNorm | 256 | 0.00 | 1.00 | 1.00 |
| RMSNorm | 128 | 0.55 | 0.83 | 1.00 |

RMSNorm does not subtract the mean, so the mean does not become 0. In exchange it has half the parameters.

### 6.7 Temperature and next-word probabilities

![Next-word probabilities by temperature](../img/en/impl_temperature.png)

Three training sentences start with "the" (the **quick**…, the **sky**…, the **old**…), and the model gives these three words nearly equal probability.

| Temperature | Top 3 combined | Entropy | Distinct words actually drawn with top-k = 50, top-p = 0.9 (defaults) |
|---|---|---|---|
| 0.5 | 99.8% | 1.11 | 3 |
| 1.0 | 88.8% | 1.76 | 3 |
| 2.0 | 36.5% | 3.92 | 36 |

- Raising the temperature keeps the ranking and only narrows the gaps.
- The dots are the shares from 20,000 actual draws with `GPT._sample()`. They differ from the computed probabilities by at most 0.7 percentage points, so the implementation samples according to the formula.
- At T = 1.0 only 3 words ever appear. Top-k first narrows the candidates to 50 words and renormalizes, so the top 3 exceed 90% and top-p drops the rest.

## 7. Design decisions

| Decision | This implementation | Reason / effect |
|---|---|---|
| Where to normalize | GPT is Pre-norm, Encoder / Decoder are Post-norm | To compare the two. Pre-norm needs one extra LayerNorm at the end |
| Weight tying | Only GPT shares the embedding and output head | Saves 14,720 parameters at vocabulary 115. Seq2Seq does not share |
| Rows with nothing visible | Weights are set to 0 | Prevents softmax from producing NaN that spreads everywhere |
| Context length in generation | GPT crops to the latest `max_len` words | No error when the text outgrows the positional encoding |
| Finished rows | Filled with PAD after EOS | No extra words are added while waiting for other rows in the batch |
| Checkpoints | Vocabulary saved as a plain dict, loaded with `weights_only=True` | Just loading a pickle can run arbitrary code |
| Validation loss | Averaged with word-count weights | The value does not depend on how batches are cut |

### Size of the embedding and the positional encoding

All three models compute "embedding × √d + positional encoding", but their embeddings are initialized differently, so the ratio of sizes differs greatly (measured before training, d = 128).

| Model | Embedding initialization | RMS after × √d | Positional encoding RMS | Ratio |
|---|---|---|---|---|
| GPT | N(0, 0.02²) | 0.227 | 0.707 | 0.3× |
| Seq2Seq | Xavier uniform | 0.969 | 0.707 | 1.4× |
| BERT | PyTorch default N(0, 1) | 11.369 | 0.707 | **16×** |

In BERT, positional information is very small next to the embedding. Large inputs also make large dot products, so softmax concentrates on one place **even before training**. With 10 words as input, the average of "the largest weight in each row" was 0.96 for BERT and 0.10 for GPT (without its mask, for a fair comparison). Uniform attention would be 0.10. Two other differences also contribute: BERT is Post-norm and feeds attention without normalizing first, while GPT applies LayerNorm first; and GPT initializes W_q and W_k with small values, N(0, 0.02²).

## 8. Mapping to the papers

The list of papers with arXiv links is in [papers.md](papers.md). This table covers what is the same and what differs.

| Paper | Implemented | Different from the paper / not done |
|---|---|---|
| Attention Is All You Need | Scaled dot-product attention, multi-head, sinusoidal positional encoding, Encoder-Decoder, Post-norm, FFN = 4d | GELU instead of ReLU. Embedding and output weights are not shared. Cosine decay instead of a warm-up schedule. No label smoothing or beam search |
| BERT | Bidirectional Encoder, classification from `[CLS]`, Linear + Tanh pooler | No pre-training (MLM, NSP). Sinusoidal instead of learned positions. No segment embeddings |
| GPT-2 | Pre-norm, final LayerNorm, weight tying, N(0, 0.02²) initialization | Sinusoidal instead of learned positions. No depth-dependent scaling of residual initialization. Word-level instead of subword tokens |
| RoPE | Rotation in 2-D pairs, θ_i = 10000^(−2i/d) | A standalone function only; not wired into the models' attention |
| RMSNorm | x / RMS(x) · g | No pRMSNorm. Not wired into the models |
| LoRA | W x + (α/r)·BAx, starts from B = 0, `merge()` | No fine-tuning experiment |

**None of the papers' experimental results (such as translation BLEU) are reproduced.**

## 9. Known limitations

| Limitation | How it was checked |
|---|---|
| Generalization is unknown. On the bundled data the validation loss barely falls or rises | Measured in section 5 |
| The README's `--task generation --epochs 20` does not give a meaningful continuation | Measured in section 5 |
| An odd `d_model` raises an error (the numbers of sin and cos do not match in the positional encoding) | Ran with d = 9, 3 heads |
| Passing more than `max_len` words to `forward()` raises an error (GPT's `generate()` crops, so it works) | Ran 9 words with max_len = 8 |
| `Seq2SeqSummarizer.generate_summary()` does not crop, so it raises an error when generation passes `max_len`. `generate.py` limits it to `max_length // 2`, so this does not normally happen | Ran with max_len = 8, limit 12 |
| Every word is recomputed at each generation step (no KV cache) | Code |
| `<UNK>` is never trained (every word in the training data is in the vocabulary), so output for unknown words is unreliable | Code |
| Weight decay applies to all parameters, including biases and LayerNorm | Code |
| The vocabulary is built from all data, including validation | Code (also noted in `split_dataset`) |

Not measured: running on a GPU; the effect of `--max_length`, dropout, and FFN width; the effect of changing top-k and top-p individually.

## 10. Commands to reproduce

```bash
pip install -r requirements.txt matplotlib pytest

# Rebuild every number and figure in this document (3 to 4 minutes on CPU)
python scripts/make_summary_figures.py

# Redraw only the figures from the saved numbers (tens of seconds)
python scripts/make_summary_figures.py --plot-only

# Watch one learning curve from section 5 in the terminal
python train.py --task generation --epochs 100 --lr 1e-3 --save_path checkpoints/gpt.pt

# The "memorized" output in section 5
python train.py --task generation --epochs 100 --lr 1e-3 --val_ratio 0 --save_path checkpoints/gpt.pt
python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "the quick brown fox" --temperature 0

# Tests (they fail if the model structure changes and the table in section 3 goes stale)
pytest
```

On Windows, if `python` is not found, use `py` instead.
