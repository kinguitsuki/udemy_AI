🌐 **English** | [日本語](../architecture.md)

# Transformer NLP Implementation: Architecture Guide

## 1. Project Overview

This project implements the Transformer architecture from scratch in PyTorch
and builds models for three NLP tasks (text generation, sentiment analysis, and summarization).

It is based on the original paper "Attention Is All You Need" (Vaswani et al., 2017),
and covers the three main families of modern NLP architectures: GPT, BERT, and Seq2Seq.

---

## 2. File Layout

```
udemy_AI/
├── transformer/               # Core components (every model depends on these)
│   ├── attention.py           # ScaledDotProductAttention, MultiHeadAttention
│   ├── positional_encoding.py # PositionalEncoding (sinusoidal, no learned parameters)
│   ├── encoder.py             # FeedForward, EncoderLayer, Encoder
│   ├── decoder.py             # DecoderLayer, Decoder
│   └── transformer.py         # Transformer (Encoder + Decoder + mask generation)
│
├── models/                    # Task-specific models (built by combining transformer/)
│   ├── gpt.py                 # GPT (Decoder-only, text generation)
│   ├── bert.py                # BERTClassifier (Encoder-only, classification)
│   └── seq2seq.py             # Seq2SeqSummarizer (Encoder-Decoder, summarization)
│
├── data/                      # Data pipeline
│   ├── tokenizer.py           # SimpleTokenizer (word-level)
│   └── dataset.py             # Per-task PyTorch Datasets
│
├── train.py                   # Training script
└── generate.py                # Inference script
```

### Module Dependencies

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

## 3. Overall Transformer Architecture

```
            Input sentence                   Output sentence (not needed for Decoder-only)
                   |                                   |
                   v                                   v
          [Token Embedding]                   [Token Embedding]
                   +                                   +
          [Positional Encoding]               [Positional Encoding]
                   |                                   |
                   v                                   v
     +--------------------------+      +-------------------------------+
     |      Encoder Layer × N   |      |        Decoder Layer × N      |
     |                          |      |                               |
     |  +-----------------+     |      |  +------------------------+   |
     |  | Self-Attention  |     |      |  | Masked Self-Attention  |   |
     |  | (bidirectional: |     |      |  | (causal mask: future ×)|   |
     |  |  PAD mask only) |     |      |  +------------------------+   |
     |  +-----------------+     |      |  | Add & LayerNorm        |   |
     |  | Add & LayerNorm |     |      |  +------------------------+   |
     |  +-----------------+     |  →   |  | Cross-Attention        |   |
     |  | FeedForward     |     |      |  | (Q=Dec, K/V=Encoder)   |   |
     |  +-----------------+     |      |  +------------------------+   |
     |  | Add & LayerNorm |     |      |  | Add & LayerNorm        |   |
     +--------------------------+      |  +------------------------+   |
                                       |  | FeedForward            |   |
                                       |  +------------------------+   |
                                       |  | Add & LayerNorm        |   |
                                       +-------------------------------+
                                                     |
                                           [Linear output projection]
                                                     |
                                            (batch, tgt_len, vocab_size)
                                                     |
                                           softmax → next-token probabilities
```

---

## 4. Scaled Dot-Product Attention

### Formula

```
Attention(Q, K, V) = softmax( Q * K^T / √d_k ) * V
```

- **Q (Query)**: a vector representing "what am I looking for?"
- **K (Key)**: a key vector describing "what is this position about?"
- **V (Value)**: the information that is actually retrieved
- **d_k**: the dimension of the keys (the denominator of the scaling factor)

### Why divide by √d_k?

The variance of the dot product of d_k-dimensional vectors grows with the dimension.  
Specifically, if every component of Q and K follows N(0,1), the variance of the dot product is d_k.

**Remedy**: divide by √d_k to normalize the variance to 1.

```
Without scaling: scores are large → softmax gradients vanish (saturation)
With scaling:    scores are moderate → softmax can be trained smoothly
```

### Masking

```
Positions where mask == 0 → scores set to -inf → probability ≈ 0 after softmax
Rows with no position that may be attended to → all weights set to 0 (so the softmax NaN does not spread)
```

There are two kinds of masks:

| Mask type | Purpose | Shape | Where applied |
|-----------|---------|-------|---------------|
| Padding Mask | Ignore PAD tokens | (batch, 1, 1, seq_len) | Encoder Self-Attn, Cross-Attn |
| Causal Mask | Block future tokens | (1, 1, tgt_len, tgt_len) | Decoder Masked Self-Attn, GPT |

---

## 5. Multi-Head Attention

### Why do we need multiple heads?

A single attention head can learn only one attention pattern.

Example: in the sentence "The bank by the river declined", the word "bank":
- Head 1: is linked grammatically to "declined" (subject–verb relation)
- Head 2: is linked semantically to "river" (the riverbank sense)

Using multiple heads lets the model learn different aspects (syntax, semantics, position, etc.) in parallel.

### Formula

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O

head_i = Attention(Q * W_Q^i, K * W_K^i, V * W_V^i)
```

Dimension of each head: `d_k = d_model / num_heads`

### Implementation flow

```python
# (1) Linear projection: (batch, seq, d_model) → (batch, seq, d_model)
Q = W_q(query)

# (2) Split heads: (batch, seq, d_model) → (batch, num_heads, seq, d_k)
Q = split_heads(Q)

# (3) Scaled Dot-Product Attention (all heads at once)
attn_output = attention(Q, K, V, mask)

# (4) Merge heads: (batch, num_heads, seq, d_k) → (batch, seq, d_model)
output = W_o(concat(attn_output))
```

---

## 6. Positional Encoding

### Formula

```
PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )
```

| Variable | Meaning |
|----------|---------|
| pos | Position of the token in the sequence (0, 1, 2, ...) |
| i | Index of the embedding dimension (0, 1, 2, ..., d_model/2) |

### How the frequency varies

- **Low i (i ≈ 0)**: short wavelength (2π) → finely distinguishes adjacent positions
- **High i (i ≈ d_model/2)**: long wavelength (2π × 10000) → captures relations between distant positions

This gives each position a unique pattern, much like a binary counter.

### Design advantages

1. **No learned parameters**: positions of arbitrary length can be represented (this also covers sequences longer than the training data)
2. **Relative positions**: by the angle-addition identities of trigonometric functions, PE(pos+k) can be written as a linear transformation of PE(pos)
3. **register_buffer**: it is included in the state_dict and is moved automatically by model.to(device)

---

## 7. Encoder / Decoder Structure

### Encoder (Post-norm style)

```
x = LayerNorm(x + SelfAttention(x))   ← Self-Attn + residual connection + LayerNorm
x = LayerNorm(x + FeedForward(x))     ← FFN + residual connection + LayerNorm
```

- Every token can attend to every other token (bidirectional)
- Only the PAD mask is used

### Decoder (Post-norm style)

```
x = LayerNorm(x + MaskedSelfAttn(x))         ← self-attention with the future blocked
x = LayerNorm(x + CrossAttn(x, memory))       ← attends to the Encoder output
x = LayerNorm(x + FeedForward(x))             ← non-linear transformation
```

**Cross-Attention in detail:**

```
Q ← the Decoder's current representation ("what am I trying to generate now?")
K ← the Encoder's memory ("which token of the source is this?")
V ← the Encoder's memory ("the actual content of the source token")
```

→ Each Decoder position attends over the whole Encoder output and learns "which information to use".

### Why residual connections matter

```
Plain layer:         output = layer(x)
Residual connection: output = x + layer(x)  ← x is added as a "difference"
```

Benefits:
1. Gradients flow directly along the x path (preventing vanishing gradients in deep networks)
2. Each layer can start learning from the "identity transform" (doing nothing)
3. The same effect has been demonstrated in ResNet (image recognition)

---

## 8. Comparison of the Models

### Architectural differences

| Model | Architecture | Attention direction | Use cases |
|-------|--------------|---------------------|-----------|
| GPT | Decoder-only | Left→right (causal) | Text generation / completion |
| BERT | Encoder-only | Bidirectional | Classification, NER, QA |
| Seq2Seq | Encoder-Decoder | Bidirectional + left→right | Translation, summarization |

### Characteristics of GPT (`models/gpt.py`)

```
Input:  [BOS, t1, t2, ..., t_{n-1}]
Output: [t1,  t2, ..., t_{n-1}, EOS]  ← predicts the next token at each position

Characteristics:
  - Pre-norm (GPT-2 style), stable even for deep models
  - Weight Tying: the embedding and output_head weights are shared
  - At generation time: top-k + nucleus sampling controls randomness (argmax if temperature=0)
  - At generation time: stops at EOS. Beyond max_len, only the most recent max_len tokens are used as input
```

### Characteristics of BERTClassifier (`models/bert.py`)

```
Input:  [CLS, t1, t2, ..., t_n, PAD, ...]
        ↓ Encoder (bidirectional Self-Attention)
Output: [CLS repr., t1 repr., ..., t_n repr., ...]
         ↓ take only [CLS] with [:, 0, :]
   (batch, d_model) → classification head → (batch, num_classes)

Characteristics:
  - Bidirectional, so it can see the whole context
  - [CLS] plays the role of aggregating the "meaning of the whole sequence"
```

### Characteristics of Seq2SeqSummarizer (`models/seq2seq.py`)

```
Training (Teacher Forcing):
  src = [t1, t2, t3, t4]               ← encoder input (source text)
  tgt_input  = [BOS, s1, s2, s3]       ← decoder input (the summary shifted one step)
  tgt_target = [s1, s2, s3, EOS]       ← the correct answer at each step

Inference (Greedy Decoding):
  generated = [BOS]
  t=0: decode([BOS], memory) → s1
  t=1: decode([BOS, s1], memory) → s2
  ...
  repeat until EOS is produced (rows that finish earlier are filled with PAD)
```

---

## 9. Key Implementation Decisions

### Pre-norm vs Post-norm

| Style | Formula | Characteristics | Used in |
|-------|---------|-----------------|---------|
| Post-norm | `LayerNorm(x + sublayer(x))` | Faithful to the original paper; suited to shallow models | Encoder, Decoder |
| Pre-norm | `x + sublayer(LayerNorm(x))` | Stable for deep models; no warmup needed | GPT |

**Why Pre-norm is stable for deep models:**  
Because x on the residual path is added without passing through Layer Norm,  
gradients flow directly along the x path and are less likely to vanish.

### Weight Tying

```python
# GPT implementation
self.output_head.weight = self.token_embedding.weight
```

**Effects:**
- Reduces the parameter count by `vocab_size × d_model`
- Gives consistency: "similar words have similar embeddings"
- Improved generalization has been demonstrated in the literature (Press & Wolf, 2017)

### Embedding scaling

```python
x = self.embedding(src) * math.sqrt(d_model)
```

**Reason:** This follows the original paper (Section 3.4), which does not state the reason.  
Whether the result matches the magnitude of the Positional Encoding (RMS 1/√2 ≈ 0.71) depends on how the embedding is initialized. With d_model=128:

- BERTClassifier: keeps the `nn.Embedding` default N(0, 1) → standard deviation after scaling is about 11.3, much larger than the PE
- Seq2SeqSummarizer: overwritten with Xavier uniform → about 1.0 with a vocabulary of 128, close to the PE
- GPT: overwritten with N(0, 0.02²) → about 0.23, smaller than the PE

### Generating the causal mask

```python
# Example with size=4
mask = torch.tril(torch.ones(4, 4))
# [[1, 0, 0, 0],
#  [1, 1, 0, 0],
#  [1, 1, 1, 0],
#  [1, 1, 1, 1]]
```

Each position i can attend only to tokens before it (≤ i).  
This keeps the Decoder's autoregressive generation consistent between training and inference.

---

## 10. How Training Works

### Loss function

**CrossEntropyLoss** is used for all tasks.

```
Generation / summarization tasks:
  CrossEntropyLoss(ignore_index=PAD_ID)
  → PAD token positions are excluded from the loss

Classification task:
  CrossEntropyLoss()
  → computes the loss against the single label of each sample in the batch
```

### Optimization

**AdamW + CosineAnnealingLR + gradient clipping**

```python
optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

# Inside the training loop
loss.backward()
clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
scheduler.step()
```

| Technique | Role |
|-----------|------|
| AdamW | Adaptive learning rate + correct L2 regularization |
| CosineAnnealingLR | Fine-grained optimization late in training |
| Gradient clipping | Prevents exploding gradients (essential for Transformers) |

---

## 11. Checkpoint Structure

```python
checkpoint = {
    'model_state': model.state_dict(),   # dict mapping parameter names → tensors
    'tokenizer':   tokenizer.to_dict(),  # vocabulary dict (only strings and integers)
    'args':        vars(args),           # hyperparameters used for training
}
```

**Restoration steps at inference time:**
1. Load the checkpoint with `torch.load(weights_only=True)` (does not execute arbitrary code)
2. Build a model with the same architecture as in training from `saved_args`
3. Restore the weights with `model.load_state_dict(model_state)`
4. Switch to inference mode with `model.eval()`

Old-format files that saved the vocabulary with pickle cannot be loaded safely, so they raise an error (you need to train again).
