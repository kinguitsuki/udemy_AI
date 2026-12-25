🌐 **English** | [日本語](../tutorial.md)

# Transformer NLP Implementation: Tutorial and Study Guide

## 1. Environment Setup

### Requirements

- Python 3.10 or later
- PyTorch 2.0 or later
- CUDA (optional, when using a GPU)

### Installation

```bash
# Create a virtual environment (recommended: separate environments per project avoid dependency conflicts)
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS / Linux
source venv/bin/activate

# Install dependencies (listed in requirements.txt)
pip install -r requirements.txt
```

### Checking the GPU

```python
import torch

# Check whether a GPU is available (True means a CUDA GPU can be used)
print(torch.cuda.is_available())

# Check the GPU name (change the index if you have several GPUs)
print(torch.cuda.get_device_name(0))

# Check GPU memory
print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

It also runs on CPU without a GPU.  
With the sample data (15–20 examples), training finishes in a few minutes even on CPU.

---

## 2. Guide to Reading the Code

We recommend reading the code in the following order:

### For beginners (bottom-up)

1. `transformer/attention.py` — the core of Attention (the smallest basic unit)
2. `transformer/positional_encoding.py` — adding positional information
3. `transformer/encoder.py` — structure of the Encoder block
4. `transformer/decoder.py` — structure of the Decoder block
5. `data/tokenizer.py` — text preprocessing
6. `data/dataset.py` — the input format for PyTorch
7. `models/bert.py` — a simple Encoder-only model
8. `models/gpt.py` — the GPT model (with generation)
9. `models/seq2seq.py` — the full Encoder-Decoder
10. `train.py` → `generate.py` — the overall training and inference flow

### Overview first (top-down)

1. Understand the overall flow from `main()` in `train.py`
2. Check each model's arguments in `build_model()`
3. Move to the model file you want to use (under `models/`)
4. Look at the `transformer/` components it uses internally

---

## 3. Training and Inference for the Text Generation Model

### Training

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

As training progresses, a log like the following is printed:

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

These are measured values (CPU, PyTorch 2.16, `--seed 42`). They will differ slightly in other environments or versions.

**How to read the loss:**
- At the start: a value near `log(vocab_size)` is natural (the same as random guessing; here log(115) ≈ 4.74)
- `Loss` (on the sentences used for training) goes down: the training wiring works. There is no fixed value that it "should" reach
- `Val Loss` (on sentences not used for training) starts to rise: overfitting. In the example above, epoch 2 is the minimum and it rises after that
  (because the bundled data has only 15 sentences; that is not enough data to produce usable text)

**Reproducibility and validation data:**
- `--seed` (default 42): fixes the randomness of initialization, the split, shuffling, and Dropout. The same conditions give the same loss
  (confirmed on CPU; not checked on GPU)
- `--val_ratio` (default 0.2): the fraction set aside for validation. With `0`, all data is used for training and no Val Loss is printed

### Inference (text generation)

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

Example output (illustrative only, not a measured result; with the bundled data alone, the output is often meaningless):

```
Input: the quick brown fox
--------------------------------------------------
Generated: the quick brown fox jumps over the lazy dog in the forest
```

### Meaning and effect of the sampling parameters

| Parameter | Description | Low value | High value | Recommended |
|-----------|-------------|-----------|------------|-------------|
| `temperature` | Sharpness of the probability distribution (0 always picks the most probable token) | Reliable, monotonous | Diverse, chaotic | 0.7–1.2 |
| `top_k` | Upper limit on the number of candidates | Conservative | Diverse | 20–100 |
| `top_p` | Cumulative probability threshold | Few candidates | Many candidates | 0.85–0.95 |

The recommended values are general guidelines and have not been verified in this repository.

**Try it yourself:**

```bash
# Deterministic generation (temperature=0 gives the same output every time; 0.1 gives almost the same output)
python generate.py --task generation --checkpoint checkpoints/gpt.pt \
  --text "the quick" --temperature 0

# Diverse generation (temperature=1.5 gives a different output every time)
python generate.py --task generation --checkpoint checkpoints/gpt.pt \
  --text "the quick" --temperature 1.5 --top_k 100
```

---

## 4. Training and Inference for the Sentiment Analysis Model

### Training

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

### Inference (sentiment analysis)

```bash
python generate.py \
  --task sentiment \
  --checkpoint checkpoints/bert.pt \
  --text "this product is absolutely amazing"
```

Example output (illustrative only, not a measured result):

```
Input: this product is absolutely amazing
--------------------------------------------------
Sentiment: Positive (confidence: 87.32%)
```

### Meaning of the labels

| Label ID | Label name | Meaning | Examples from the sample data |
|----------|------------|---------|-------------------------------|
| 0 | Negative | Negative | "terrible experience", "waste of time" |
| 1 | Positive | Positive | "absolutely wonderful", "brilliant masterpiece" |
| 2 | Neutral | Neutral | "it was okay", "pretty average" |

**About confidence:**  
Confidence is the probability after softmax, so the three classes sum to 1.  
At 50% or below, the model is uncertain, and the text may be hard to judge.

---

## 5. Training and Inference for the Summarization Model

### Training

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

### Inference (summary generation)

```bash
python generate.py \
  --task summarization \
  --checkpoint checkpoints/seq2seq.pt \
  --text "the neural network was trained on a large dataset of text and achieved state of the art performance on several natural language processing benchmarks"
```

Example output (illustrative only, not a measured result):

```
Input: the neural network was trained on a large dataset...
--------------------------------------------------
Summary: neural network achieves top performance on benchmarks
```

---

## 6. Hyperparameter Tuning Guide

### Choosing the model size

| Setting | d_model | num_heads | num_layers | GPT | BERT | Seq2Seq | Use (guideline, not verified) |
|---------|---------|-----------|------------|-----|------|---------|-------------------------------|
| Tiny | 64 | 2 | 1 | 57K | 62K | 139K | Smoke tests, fast debugging |
| Small | 128 | 4 | 2 | 412K | 428K | 970K | Experiments on the sample data |
| Medium | 256 | 8 | 4 | 3.2M | 3.3M | 7.5M | Practical small datasets |
| Large | 512 | 8 | 6 | 19.0M | 19.2M | 44.3M | Medium-sized datasets (GPU recommended) |

The GPT / BERT / Seq2Seq columns are total parameter counts, obtained by building models with a vocabulary of 115 (the bundled generation data) and `d_ff = d_model × 4` and counting.
Each additional vocabulary word adds `d_model` parameters for GPT and BERT, and `d_model × 3 + 1` for Seq2Seq
(e.g., the "Large" Seq2Seq has 59.5M with a vocabulary of 10,000).

**Constraint:** `d_model % num_heads == 0` must hold (a constraint of the Multi-Head Attention implementation)

Examples of valid combinations:
```bash
--d_model 128 --num_heads 4    # 128 / 4 = 32 (OK)
--d_model 256 --num_heads 8    # 256 / 8 = 32 (OK)
--d_model 512 --num_heads 8    # 512 / 8 = 64 (OK)
--d_model 512 --num_heads 6    # 512 / 6 = 85.3... (error!)
```

### Choosing the learning rate

The learning rates, batch sizes, and epoch counts below are general guidelines and have not been verified in this repository.

- Typical AdamW learning rates: `1e-4` to `1e-3`
- The larger the model, the more stable a smaller learning rate tends to be
- If the loss becomes NaN → cut the learning rate to one tenth and try again

| Model size | Recommended learning rate |
|------------|---------------------------|
| Tiny / Small | 1e-3 to 5e-4 |
| Medium | 5e-4 to 1e-4 |
| Large | 1e-4 to 5e-5 |

### Batch size

- When GPU memory is limited: `batch_size=2` or `4`
- On CPU: `batch_size=4` to `8` (memory is plentiful, but training is slow)
- When you change the batch size, it is good practice to scale the learning rate proportionally

### Guidelines for the number of epochs

- If `Loss` goes down but `Val Loss` starts to rise, the model is **overfitting** (stop there)
- If `Val Loss` also keeps decreasing, **more epochs may improve results**
- Sample data (up to ~20 examples): 20–50 epochs (for smoke tests; guideline, not verified)
- Large datasets (up to ~100,000 examples): 3–10 epochs (guideline, not verified)

---

## 7. Common Problems and Troubleshooting

### The loss becomes NaN

**Cause:** the learning rate is too large, or numerical instability

```bash
# Cut the learning rate to one tenth
--lr 1e-4  # or 1e-5

# Check that d_model and num_heads are consistent
# d_model % num_heads == 0 must hold
python -c "print(128 % 4 == 0)"  # OK if True
```

**Other causes and remedies:**
- The embedding dimension is too small → use `--d_model 64` or more
- A mistake in the mask setup → review the code

### CUDA out of memory error

**Cause:** insufficient GPU memory

```bash
# Reduce the batch size
--batch_size 2

# Shorten the sequence length
--max_length 32

# Make the model smaller
--d_model 64 --num_layers 1
```

**Command to check:**
```bash
python -c "import torch; print(torch.cuda.memory_summary())"
```

### The generated text repeats itself

**Cause:** the temperature is too low, or top_k is too small

```bash
# Raise the temperature to ensure diversity
--temperature 1.2

# Increase top_k
--top_k 100

# Adjust top_p
--top_p 0.95
```

### Low sentiment-analysis accuracy (e.g., everything is Neutral)

**Cause:** the sample data is small, or there are too few epochs

```bash
# Increase the number of epochs
--epochs 50

# Lower the learning rate to train more carefully
--lr 1e-4

# Make the model smaller to make overfitting less likely
--d_model 64 --num_layers 1
```

### Checkpoint loading error

**Cause:** the model configuration differs between training and inference

`generate.py` automatically rebuilds the same architecture as in training from `saved_args`,
so check that you are loading the checkpoint file with the correct task.

```bash
# Make sure the task matches (load gpt.pt with generation)
python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "..."
# ↑ do not mistake it for --task sentiment
```

**If you see "古い形式のチェックポイントです" ("this is an old-format checkpoint"):**
Earlier versions of `train.py` saved the vocabulary with pickle. Merely loading a pickle can execute arbitrary code,
so the current `generate.py` does not load such files (nor does it convert them). Train again with the current `train.py`.

### `AssertionError: d_model (128) は num_heads (6) で割り切れる必要があります`

(The assertion message is in Japanese in the code; it means "d_model (128) must be divisible by num_heads (6)".)

Because of how Multi-Head Attention is implemented, `d_model` must be a multiple of `num_heads`.

```bash
# Combination that causes the error
--d_model 128 --num_heads 6   # 128 / 6 = 21.3... (NG)

# Valid combinations
--d_model 128 --num_heads 4   # 128 / 4 = 32 (OK)
--d_model 128 --num_heads 8   # 128 / 8 = 16 (OK)
```

---

## 8. Code-Reading Exercises

These exercises deepen your understanding by actually running the code.

### Exercise 1: Visualizing Attention

```python
import torch
from transformer.attention import MultiHeadAttention

# Create a simple Multi-Head Attention
attn = MultiHeadAttention(d_model=64, num_heads=4)

# Dummy data: batch=1, seq_len=5, d_model=64
x = torch.randn(1, 5, 64)

# Run Self-Attention (Q=K=V=x)
output, weights = attn(x, x, x)

print("Input shape:", x.shape)           # (1, 5, 64)
print("Output shape:", output.shape)      # (1, 5, 64)
print("Attention weights shape:", weights.shape)  # (1, 4, 5, 5)

# Print head 0's attention weights (how much each position attends to the others)
print("Head 0 attention weights:")
print(weights[0, 0].detach())  # (5, 5)
```

### Exercise 2: Checking the causal mask

```python
import torch
from transformer.transformer import Transformer

# Generate a causal mask of size=5
mask = Transformer.make_causal_mask(size=5, device=torch.device('cpu'))
print("Causal mask (True = can attend, False = cannot attend):")
print(mask[0, 0])  # a (5, 5) lower-triangular matrix is printed
```

### Exercise 3: Trying out the tokenizer

```python
from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
texts = ["hello world", "this is a test"]
tokenizer.build_vocab(texts)

# Encode
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
print("Encoded:", ids)

# Padding
padded, mask = tokenizer.pad(ids, max_length=10)
print("After padding:", padded)
print("Attention Mask:", mask)

# Decode
text = tokenizer.decode(ids)
print("Decoded:", text)
```

### Exercise 4: Running a single training step

```python
import torch
import torch.nn as nn
from models.gpt import GPT
from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world this is a test"])

model = GPT(vocab_size=tokenizer.vocab_size, d_model=64, num_heads=4, num_layers=2, d_ff=256)

# Dummy batch
input_ids  = torch.tensor([[1, 5, 6, 7]])   # [BOS, "hello", "world", "this"]
target_ids = torch.tensor([[5, 6, 7, 2]])   # ["hello", "world", "this", EOS]

# Forward pass
logits = model(input_ids)  # (1, 4, vocab_size)
print("logits shape:", logits.shape)

# Compute the loss
criterion = nn.CrossEntropyLoss(ignore_index=0)
loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
print("Loss:", loss.item())

# Backpropagation
loss.backward()
print("Gradient computation done")
```

---

## 9. Ideas for Further Extensions

### Improving the model

#### Introducing a BPE / SentencePiece tokenizer

Replace `SimpleTokenizer` in `data/tokenizer.py` with the HuggingFace `tokenizers` library.

```python
# Example: use GPT-2-style BPE with HuggingFace tokenizers
from tokenizers import ByteLevelBPETokenizer

tokenizer = ByteLevelBPETokenizer()
tokenizer.train(["corpus.txt"], vocab_size=10000)
```

**Effect:** removes the unknown-word problem and makes it possible to handle non-English languages such as Japanese.

#### Optimizing with Flash Attention

```python
# Replace ScaledDotProductAttention in transformer/attention.py
# Available in PyTorch 2.0+ (memory efficiency improves substantially)
output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
```

#### Relative Positional Encoding

Change `transformer/positional_encoding.py` to a relative positional encoding (the T5 style or RoPE).  
This improves generalization to long sequences and handling of inputs longer than the training data.

### Improving training

#### Mixed-precision training (AMP)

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

**Effect:** cuts GPU memory by about half and speeds training up by 1.5–2×.

#### Warmup scheduler

```python
# The scheduler from the original paper (gradually raise the learning rate early in training, then lower it)
def get_lr(step, d_model, warmup_steps=4000):
    return d_model ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))

# Implementation in PyTorch
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lr_lambda=lambda step: get_lr(max(1, step), d_model=args.d_model)
)
```

#### Gradient accumulation

```python
# Virtually increase the batch size to save memory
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

### Extending the tasks

#### Machine translation

Reuse `SummarizationDataset` from `data/dataset.py`.  
Train `Seq2SeqSummarizer` on a translation-pair dataset (WMT, OPUS, etc.).  
Note that when the languages differ, you need to build separate tokenizers for the source and target.

#### Named entity recognition (NER)

```python
# Modify models/bert.py: predict a label for every token, not just [CLS]
class BERTForNER(nn.Module):
    def __init__(self, vocab_size, num_classes, ...):
        self.encoder = Encoder(...)
        self.classifier = nn.Linear(d_model, num_classes)  # for all tokens

    def forward(self, input_ids, attention_mask=None):
        encoder_output = self.encoder(input_ids, ...)
        logits = self.classifier(encoder_output)  # predict a class for every token
        return logits  # (batch, seq_len, num_classes)
```

#### Implementing Beam Search

```python
# Improve generate_summary() in models/seq2seq.py into Beam Search
def generate_summary_beam(self, src, max_length=128, beam_size=4):
    # Track several candidates in parallel to find a better sequence
    # The implementation is more complex, but it often improves BLEU over Greedy
    ...
```

### Training on real datasets

With the HuggingFace `datasets` library you can handle large datasets easily:

```python
from datasets import load_dataset

# Sentiment analysis: the SST-2 dataset (Stanford Sentiment Treebank)
dataset = load_dataset("sst2")
texts  = [d['sentence'] for d in dataset['train']]
labels = [d['label']   for d in dataset['train']]
# labels: 0=Negative, 1=Positive (binary classification)

# Summarization: the CNN/DailyMail dataset
dataset = load_dataset("cnn_dailymail", "3.0.0")
src_texts = [d['article']    for d in dataset['train']]
tgt_texts = [d['highlights'] for d in dataset['train']]
```

`build_vocab()` in `data/tokenizer.py` and each class in `data/dataset.py` can be used as they are.  
With large datasets, however, the vocabulary becomes large, so we recommend switching to BPE.

---

## 10. Training Verification Checklist

Indicators for checking that the model is training correctly:

### During training

- [ ] Does the loss start to decrease in the first epoch?
- [ ] Is the loss free of NaN / Inf?
- [ ] Is the learning rate decaying properly (CosineAnnealing)?
- [ ] Is gradient clipping not being triggered too often?

### At inference (text generation)

- [ ] Are words from the vocabulary being output (not just UNK)?
- [ ] Are words related to the words in the input prompt being generated?
- [ ] Is repetition low (adjust with temperature / top_k / top_p)?

### At inference (sentiment analysis)

- [ ] Does a Positive text return Positive?
- [ ] Does a Negative text return Negative?
- [ ] Is the confidence at least 33% (above random guessing for 3 classes)?

### At inference (summarization)

- [ ] Is the output shorter than the input?
- [ ] Are the main words of the input included in the summary?
- [ ] Is the output not just UNK or PAD?
