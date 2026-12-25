🌐 **English** | [日本語](../onboarding.md)

# Onboarding Guide for Newcomers
## Welcome to the Transformer NLP Implementation Project

> This document is written so that even people who "know almost nothing about machine learning" can read it.  
> It emphasizes analogies and actually running things over mathematical formulas.

---

## Contents

1. [What Does This Project Do?](#1-what-does-this-project-do)
2. [The Transformer, Explained Super Simply](#2-the-transformer-explained-super-simply)
3. [Project Map (File Structure)](#3-project-map-file-structure)
4. [Let's Run It First (Hands-On)](#4-lets-run-it-first-hands-on)
5. [Reading Order and Key Points of the Code](#5-reading-order-and-key-points-of-the-code)
6. [Understanding the Differences Between the 3 Models](#6-understanding-the-differences-between-the-3-models)
7. [Understanding How Training Works](#7-understanding-how-training-works)
8. [Frequently Asked Questions (Q&A)](#8-frequently-asked-questions-qa)
9. [Comprehension Check (Exercises)](#9-comprehension-check-exercises)
10. [Next Steps](#10-next-steps)

---

## 1. What Does This Project Do?

This project implements AI models that use a technology called the **Transformer**  
to perform 3 kinds of text-processing tasks.

### The 3 tasks

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Task 1: Text generation (GPT)                              │
│  Input:  "Once upon a time"                                 │
│  Output: "Once upon a time there was a little girl..."      │
│                                                             │
│  Task 2: Sentiment analysis (BERT)                          │
│  Input:  "this movie was absolutely wonderful"              │
│  Output: Positive (confidence 87%)                          │
│                                                             │
│  Task 3: Summarization (Seq2Seq)                            │
│  Input:  "The neural network was trained on a large         │
│           dataset and achieved state of the art..."         │
│  Output: "Neural network achieves top performance"          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### What is this useful for?

ChatGPT, Google Translate, article-summarization features, and many other  
modern AI services use this mechanism called the "Transformer."  
This project is for learning that mechanism by implementing it by hand, from scratch.

---

## 2. The Transformer, Explained Super Simply

### 2-1. What does it even mean for a model to "understand text"?

Computers cannot process characters as they are.  
First, text has to be converted into "lists of numbers."

```
"hello world"
    ↓ tokenization
["hello", "world"]
    ↓ convert to numbers (IDs)
[42, 156]
    ↓ convert to vectors (embedding)
[0.2, -0.5, 0.8, ...] (a 256-dimensional vector)
[0.7,  0.1, -0.3, ...]
```

Each word is represented by a "256-dimensional vector" (a combination of 256 numbers).  
Training makes **words with similar meanings get similar vector values**.

### 2-2. What is Attention?

The core of the Transformer is a mechanism called "Attention."

**Analogy: deciding the meaning of the word "bank"**

```
Sentence A: "I went to the bank to deposit money."
Sentence B: "We sat by the bank of the river."
```

A human can tell from the surrounding words whether "bank" means a financial institution or a riverbank.  
Attention is a mechanism that learns which other words each word should pay attention to.

```
In sentence A, "bank"...
  pays strong attention to "deposit"(0.8)  → judged to be a financial institution
  also attends to "money"(0.6)
  almost ignores "river"(0.01)

In sentence B, "bank"...
  pays strong attention to "river"(0.9)    → judged to be a riverbank
  almost ignores "deposit"(0.02)
```

Attention is what learns these "where to pay attention" weights automatically.

### 2-3. What are Q, K and V? Think of a dictionary or a library...

Attention has three elements: Q (Query), K (Key) and V (Value).

**Think of a librarian:**

```
Q (Query)  = "The topic of the book you are looking for"
             e.g. "I'm looking for an introductory book on machine learning"

K (Key)    = "The keywords written on each book's spine"
             e.g. "machine learning", "programming", "novel", ...

V (Value)  = "The actual content of each book"
             e.g. the content of book 1, book 2, book 3, ...

Attention  = Match Q against K to find the "closely related books,"
             then return their V (content), weighted
```

In the code, `transformer/attention.py` implements this.

### 2-4. Why is "Multi-Head" needed?

A single Attention can look at the relationships between words from only one viewpoint.

```
Head 1: learns grammatical relations   (the subject-verb relation between "I" and "went")
Head 2: learns semantic relations      (the money-related relation between "bank" and "money")
Head 3: learns positional relations    (relations between nearby words)
Head 4: learns reference relations     (which noun "it" refers to)
```

**Analogy**: It is like evaluating a dish by having different people rate  
"taste," "appearance," "value for money" and "service," then making an overall judgment.

### 2-5. What is the difference between the Encoder and the Decoder?

```
Encoder:
  The part that "reads and understands" the input
  Every word can refer to every other word (bidirectional)
  e.g. "understand the source text", "judge the sentiment"

Decoder:
  The part that "writes out" the output
  It can refer only to past output (one direction, left to right)
  ← because looking at the future would be "cheating"
  e.g. "generate a translation", "generate a summary"
```

```
Model using only the Encoder → BERT (sentiment analysis / classification)
Model using only the Decoder → GPT (text generation)
Model using both             → Seq2Seq (summarization / translation)
```

---

## 3. Project Map (File Structure)

### Overall map

```
udemy_AI/
│
├── 🏗️ transformer/          ← The Transformer "parts factory"
│   ├── attention.py          Attention computation with Q, K, V
│   ├── positional_encoding.py Adds position information
│   ├── encoder.py            Encoder block
│   ├── decoder.py            Decoder block
│   └── transformer.py        The finished product combining Encoder and Decoder
│
├── 🤖 models/               ← Finished AI models (assembled from the parts)
│   ├── gpt.py               Text-generation model
│   ├── bert.py              Sentiment-analysis model
│   └── seq2seq.py           Summarization model
│
├── 📦 data/                 ← Data preprocessing
│   ├── tokenizer.py         Converts text → a list of numbers
│   └── dataset.py           Shapes data into a form the model can learn from
│
├── 🎓 train.py              ← Training script (the program that "makes it study")
├── 🔮 generate.py           ← Inference script (the program that "uses it")
│
└── 📚 docs/                 ← Documentation (you are here)
    ├── onboarding.md        This file
    ├── architecture.md      Detailed architecture explanation
    └── tutorial.md          Guide to running things
```

### File dependencies (which file uses which)

```
train.py・generate.py
    ↓ uses
  each model in models/ (GPT, BERT, Seq2Seq)
    ↓ uses
  parts in transformer/ (Encoder, Decoder, Attention, ...)
    ↓ uses
  the tokenizer and dataset in data/
```

In other words, `transformer/` holds the lowest-level parts,  
and `train.py` / `generate.py` are the highest-level code, the side that "uses" everything else.

---

## 4. Let's Run It First (Hands-On)

### Step 1: Set up the environment

```bash
# Move to the project directory
cd c:\project\practice\udemy_AI

# Install the packages
pip install -r requirements.txt
```

What gets installed:
- **torch**: PyTorch (a machine-learning library)
- **numpy**: a numerical computing library

### Step 2: Train the text-generation model

```bash
python train.py --task generation --epochs 20 --save_path checkpoints/gpt.pt
```

**What is happening:**

```
1. Prepare 15 sample sentences
2. Assign an ID to each word (build the vocabulary)
3. Create the GPT model (at first, completely random predictions)
4. Repeat 20 times, practicing "predicting the next word"
5. With each round of practice, predictions get better (Loss goes down)
6. Save the finished model to a file
```

**How to read the output:**

```
Using device: cpu                    ← using the CPU (no GPU)
Task: generation                     ← the text-generation task
Vocab size: 115                      ← knows 115 distinct words and symbols
Dataset size: 15 (train: 12, val: 3) ← trains on 12 sentences and sets 3 aside for checking
Total parameters: 411,520            ← the number of "adjustable numbers" in the model
Epoch 1/20 | Loss: 4.7375 | Val Loss: 4.7834 | LR: ...   ← result of the 1st round of practice
Epoch 2/20 | Loss: 4.6809 | Val Loss: 4.7739 | LR: ...   ← 2nd round (Loss went down)
...
Epoch 20/20 | Loss: 4.3712 | Val Loss: 4.7255 | LR: ...  ← 20th round
Checkpoint saved to: checkpoints/gpt.pt  ← saved
```

These are measured values (CPU, PyTorch 2.16, `--seed 42`). They will differ slightly in other environments or versions.  
With these settings (the default learning rate of 1e-4), Loss has only gone down a little after 20 rounds. It goes down faster with `--lr 1e-3`.

> **What is Loss?**  
> A number that expresses "how wrong the model was." **Smaller is better.**  
> It becomes 0 if the model predicts perfectly. For random predictions it is `log(vocabulary size) = log(115) ≈ 4.7`.  
> **Val Loss** is the Loss on sentences not used for training. If only Loss goes down while Val Loss goes up, the model is memorizing (overfitting).

### Step 3: Generate text with the trained model

```bash
python generate.py \
  --task generation \
  --checkpoint checkpoints/gpt.pt \
  --text "the quick brown fox"
```

**Example output (illustrative only, not a measured result):**

```
Input: the quick brown fox
--------------------------------------------------
Generated: the quick brown fox jumps over the lazy dog
```

The bundled data has only 15 sentences, so in practice the output is often meaningless or ends right away.

### Step 4: Try sentiment analysis too

```bash
# Training (30 epochs)
python train.py --task sentiment --epochs 30 --save_path checkpoints/bert.pt

# Inference
python generate.py --task sentiment --checkpoint checkpoints/bert.pt \
  --text "this movie was absolutely wonderful"
```

**Example output (illustrative only, not a measured result):**

```
Sentiment: Positive (confidence: 87.32%)
```

---

## 5. Reading Order and Key Points of the Code

### 🔰 For beginners: read just 5 files

When reading the code for the first time, these 5 files alone are enough to grasp the whole picture.

---

#### ① `data/tokenizer.py` — convert text into numbers

```python
# The problem this file solves:
# Computers cannot handle characters directly, so every word gets a number

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world"])  # build the vocabulary

# "hello world" → [1, 42, 156, 2]
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
#                                         ↑ BOS = start-of-sentence marker  ↑ EOS = end-of-sentence marker

# [1, 42, 156, 2] → back to "hello world"
text = tokenizer.decode(ids)
```

**Key point**: special tokens are assigned fixed numbers

| Symbol | Number | Role |
|------|------|------|
| `<PAD>` | 0 | Filler (to equalize lengths) |
| `<BOS>` | 1 | Start of sentence |
| `<EOS>` | 2 | End of sentence |
| `<UNK>` | 3 | Unknown word |
| `<CLS>` | 4 | Leading marker for classification (BERT) |

---

#### ② `transformer/attention.py` — the Attention computation

```python
# The problem this file solves:
# Computes "which other words each word should pay attention to"

# ScaledDotProductAttention: computes attention from Q, K and V
# MultiHeadAttention: computes attention in parallel from multiple viewpoints
```

What to focus on when reading the code:

```python
# The core of attention.py (ScaledDotProductAttention.forward)

# 1. Compute similarity scores (dot product of Q and K)
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

# 2. Mask: set positions that must not be referenced to -∞
scores = scores.masked_fill(mask == 0, float('-inf'))

# 3. Convert to "attention (probabilities)" with softmax
attn_weights = F.softmax(scores, dim=-1)

# 4. Weight the Value by the attention and return it
output = torch.matmul(attn_weights, value)
```

---

#### ③ `models/bert.py` — the simplest model

It has the shortest code of all the models (67 lines) and the simplest structure.

```python
# Processing order of the forward method of BERTClassifier:
#
# Input: ["CLS", "this", "movie", "was", "wonderful", "PAD", "PAD"]
#   ↓ Encoder (repeats Self-Attention N times)
# Output: each word gets a "representation that takes context into account"
#   ↓ take out only the representation of [CLS] (index 0)
# [CLS] representation: (batch, d_model)
#   ↓ classification head (2 fully connected layers)
# Output: (batch, 3) ← 3 classes (Negative/Positive/Neutral)
```

---

#### ④ `train.py` — the overall training flow

```python
# Reading the main() function from the top gives you the whole flow

# 1. Parse the arguments (--task, --epochs, --lr ...)
args = parser.parse_args()

# 2. Prepare the data
data = get_sample_data(args.task)

# 3. Create the tokenizer + Dataset
tokenizer, dataset = build_tokenizer_and_dataset(args.task, data, args)

# 4. Create the model
model = build_model(args.task, tokenizer, args)

# 5. Set up the optimizer (how the training updates are made)
optimizer = AdamW(model.parameters(), lr=args.lr)

# 6. Run the training loop
for epoch in range(args.epochs):
    loss = train_epoch(model, dataloader, optimizer, ...)
    print(f"Loss: {loss}")

# 7. Save
torch.save(checkpoint, args.save_path)
```

---

#### ⑤ `generate.py` — the overall inference flow

```python
# Processing order of main()

# 1. Load the checkpoint (trained model)
model_state, tokenizer, saved_args = load_checkpoint(args.checkpoint, device)

# 2. Rebuild a model with the same structure as at training time
model = build_model_from_args(args.task, tokenizer, saved_args)

# 3. Load the saved weights
model.load_state_dict(model_state)

# 4. Switch to inference mode (disable Dropout)
model.eval()

# 5. Run inference
result = run_generation(model, tokenizer, args.text, device, ...)
```

---

## 6. Understanding the Differences Between the 3 Models

### The most important concept: the "direction" of Attention

```
GPT (text generation):
  "the quick brown fox"
      ↑    ↑     ↑    ↑
  Each word can see only the words to its left

  Reason: if it could see the right side, it would be
          "cheating" by predicting with the answer already known

──────────────────────────────────────

BERT (sentiment analysis):
  "the quick brown fox"
      ↕    ↕     ↕    ↕
  Each word can refer to all the words

  Reason: to understand the meaning of a sentence correctly,
          you need context from both left and right

──────────────────────────────────────

Seq2Seq (summarization):
  Encoder (reads the source text):
    refers to all words bidirectionally (same as BERT)

  Decoder (writes the summary):
    refers only to the words to its left (same as GPT)
    + also refers to the encoder's output (Cross-Attention)
```

### Choosing among the 3 models

```
                What do you want to build?
                        │
          ┌─────────────┼──────────────┐
          │             │              │
   Text generation  Sentiment /     Translation /
  (write the rest)  classification  summarization
                    (make a         (transform text)
                     judgment)
          │             │              │
         GPT           BERT         Seq2Seq
    models/gpt.py  models/bert.py  models/seq2seq.py
```

---

## 7. Understanding How Training Works

### What is actually happening during "training"?

```
The essence of training: "predict" → "compare with the answer" → "correct a little" → repeat

Example: training GPT for text generation

Input sentence: "the quick brown fox jumps"

Step 1: The model makes a prediction (random at first)
  What comes after "the"? → predicts "cat" (wrong; the answer is "quick")

Step 2: Measure how wrong it was (Loss)
  Predicted "cat" but the answer is "quick" → Loss = a large value

Step 3: Correct slightly in the direction opposite to the error
  Change the numbers inside the model a little so that
  it becomes more likely to predict something close to "quick" after "the"

Step 4: Repeat the same thing with the next sample

→ After thousands of repetitions, the predictions get better
```

### Teacher Forcing (a trick for efficient training)

```
[Normal generation] (at inference time)
  t=0: BOS → generates "the"
  t=1: "the" → generates "quick" ("the" was generated by the model itself)
  t=2: "quick" → generates "brown"
  ...

[Teacher Forcing] (at training time)
  t=0: BOS → predicts "the" (answer is "the")
  t=1: "the" (ground truth) → predicts "quick" (answer is "quick")
  t=2: "quick" (ground truth) → predicts "brown"
  ...

Key point: during training, the "ground-truth word" is used as the next input
→ Mistakes are not carried forward, and predictions at all positions can be learned at once (fast!)
```

This is implemented by the "shift by one step" in `data/dataset.py`:

```python
ids        = [BOS, t1, t2, t3, EOS]
input_ids  = ids[:-1]  # [BOS, t1, t2, t3]   ← input to the model
target_ids = ids[1:]   # [t1,  t2, t3, EOS]  ← the correct answers to predict
```

### Gradient descent (the essence of how training works)

```
Mountaintop = a state with high Loss (making mistakes)
Mountain foot = a state with low Loss (predicting well)

Training = the work of descending the mountain

Gradient = "in which direction the mountain gets steeper"
         = "which parameter, changed in which direction, lowers the Loss"

optimizer.step() = move the parameters a small amount in the direction opposite to the gradient

Learning rate (lr) = the size of each step
  Too large → overshoots and flies past the valley floor (Loss becomes NaN)
  Too small → progress is slow (slow convergence)
```

---

## 8. Frequently Asked Questions (Q&A)

**Q: What is PyTorch?**

A: A Python library for machine learning. It makes matrix computation and automatic differentiation (gradient computation)  
   easy. It is one of the two major machine-learning frameworks, alongside TensorFlow.

---

**Q: What is a `tensor`?**

A: PyTorch's "multi-dimensional array." It is similar to a Python NumPy array, but  
   it can be computed quickly on a GPU and supports gradient computation.

```python
import torch

# 1-D tensor (= an ordinary list)
x = torch.tensor([1.0, 2.0, 3.0])

# 2-D tensor (= a matrix)
matrix = torch.tensor([[1, 2], [3, 4]])

# Check the shapes
print(x.shape)      # torch.Size([3])
print(matrix.shape) # torch.Size([2, 2])
```

---

**Q: What does the shape `(batch, seq_len, d_model)` mean?**

A: It expresses the "shape" (dimensions) of a tensor.

```
batch    = number of samples processed at once (e.g. 4 sentences at the same time)
seq_len  = sequence length (e.g. number of words in one sentence)
d_model  = how many dimensions the vector for each word has (e.g. 128 dimensions)

Example: a tensor of shape (4, 10, 128)
  → 4 sentences being processed at the same time
  → each sentence has at most 10 words
  → each word is a 128-dimensional vector
  → 4 × 10 × 128 = 5,120 numbers in total
```

---

**Q: What is `nn.Module`?**

A: The base class used when building a model in PyTorch.  
   By subclassing it and implementing the `forward()` method, you can build your own model.

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 64)  # linear layer

    def forward(self, x):
        return self.linear(x)  # define the processing

model = MyModel()
output = model(input_tensor)  # forward() is called automatically
```

---

**Q: What is the difference between `model.eval()` and `model.train()`?**

A:

| Mode | Dropout | BatchNorm | When to use |
|--------|---------|-----------|-------------|
| `train()` | Enabled (randomly zeroes) | Uses training-time statistics | During training |
| `eval()` | Disabled (uses all neurons) | Uses the estimated statistics | Inference / validation |

If you forget `eval()` at inference time, results may change on every run and accuracy may drop.

---

**Q: What is `@torch.no_grad()`?**

A: A declaration that "gradients are not computed" inside this function.  
   Parameters are not updated at inference time, so gradients are unnecessary.  
   Disabling them saves memory and time.

```python
@torch.no_grad()
def predict(model, x):
    return model(x)  # runs without gradients (fast, memory-efficient)
```

---

**Q: What is inside the checkpoint `.pt` file?**

A: What `train.py` saves:

```python
{
    'model_state': {  # all parameters of the model (a dictionary of weights)
        'encoder.embedding.weight': tensor(...),
        'encoder.layers.0.self_attn.W_q.weight': tensor(...),
        # ... for all parameters
    },
    'tokenizer': {'token2id': {'<PAD>': 0, '<BOS>': 1, ...}},  # the vocabulary dictionary
    'args': {  # hyperparameters used during training
        'task': 'generation',
        'd_model': 128,
        'num_heads': 4,
        # ...
    }
}
```

---

**Q: Can't I use this without a GPU?**

A: You can. It runs on the CPU alone.  
   With the sample data (15–20 items), training finishes in a few minutes even on a CPU.

---

## 9. Comprehension Check (Exercises)

Solve the following problems to check your understanding.  
We recommend verifying by actually running Python as you go.

---

### Problem 1: Try using the tokenizer

Read `data/tokenizer.py` and complete the following code.

```python
# * Run from the project's root directory

from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["hello world this is a test"])

# Q1: Encode "hello world" with BOS and EOS
ids = ____

# Q2: Pad that ID list to length 10
padded, mask = ____

print("IDs:", ids)
print("Padded:", padded)
print("Mask:", mask)
print("Vocab size:", tokenizer.vocab_size)
```

<details>
<summary>Show the answer</summary>

```python
ids = tokenizer.encode("hello world", add_bos=True, add_eos=True)
padded, mask = tokenizer.pad(ids, max_length=10)
```

</details>

---

### Problem 2: Check the shapes in Attention

```python
import torch
from transformer.attention import MultiHeadAttention

attn = MultiHeadAttention(d_model=64, num_heads=4)

x = torch.randn(2, 6, 64)  # batch=2, seq_len=6, d_model=64

output, weights = attn(x, x, x)

# Q1: What is the shape of output? (Guess first, then confirm with print)
# Q2: What is the shape of weights?
# Q3: What does each dimension of weights' shape mean?

print("Output shape:", ____)
print("Weights shape:", ____)
```

<details>
<summary>Show the answer</summary>

```python
print("Output shape:", output.shape)
# → torch.Size([2, 6, 64])  (batch, seq_len, d_model)

print("Weights shape:", weights.shape)
# → torch.Size([2, 4, 6, 6])  (batch, num_heads, seq_q, seq_k)

# Meaning of each dimension:
# 2 = batch size (2 samples processed at the same time)
# 4 = number of heads (Attention computed from 4 viewpoints)
# 6 = query length (each of the 6 words ...)
# 6 = key length (... decides which of the 6 words to attend to)
```

</details>

---

### Problem 3: Check the causal mask

```python
import torch
from transformer.transformer import Transformer

mask = Transformer.make_causal_mask(size=4, device=torch.device('cpu'))

# Q1: What is the shape of mask?
# Q2: What do you see when you print mask[0, 0]? What does it mean?
# Q3: Why does the Decoder's Self-Attention need this mask?

print("Mask shape:", ____)
print("Mask[0, 0]:\n", ____)
```

<details>
<summary>Show the answer</summary>

```python
print("Mask shape:", mask.shape)
# → torch.Size([1, 1, 4, 4])

print("Mask[0, 0]:\n", mask[0, 0])
# → tensor([[True,  False, False, False],
#            [True,  True,  False, False],
#            [True,  True,  True,  False],
#            [True,  True,  True,  True]])

# Meaning: each row shows "the positions that the word at that position can refer to"
# Word in row 0: can refer only to itself (position 0)
# Word in row 1: can refer to positions 0 and 1 (positions 2 and 3 are the future, so not visible)
# Word in row 3: can refer to all (all words are to its left)

# Why it is needed:
# If the model could see the "ground-truth future tokens" during training,
# the conditions would differ from inference time (when there is no ground truth)
```

</details>

---

### Problem 4: Follow the flow of the loss computation

```python
import torch
import torch.nn as nn
from models.gpt import GPT
from data.tokenizer import SimpleTokenizer

# Setup
tokenizer = SimpleTokenizer()
tokenizer.build_vocab(["the quick brown fox jumps"])

model = GPT(
    vocab_size=tokenizer.vocab_size,
    d_model=64,
    num_heads=4,
    num_layers=2,
    d_ff=256
)

# Data (a one-sentence sample)
sentence = "the quick brown fox"
ids = tokenizer.encode(sentence, add_bos=True, add_eos=True)
input_ids  = torch.tensor([ids[:-1]])  # [BOS, "the", "quick", "brown"]
target_ids = torch.tensor([ids[1:]])   # ["the", "quick", "brown", EOS]

# Q1: What is the shape of the output of model(input_ids)?
logits = model(input_ids)
print("Logits shape:", logits.shape)

# Q2: Compute the loss (ignore PAD with ignore_index=0)
criterion = nn.CrossEntropyLoss(ignore_index=0)
loss = ____
print("Loss:", loss.item())
```

<details>
<summary>Show the answer</summary>

```python
# Q1: (1, 4, vocab_size) ← (batch=1, seq_len=4, next-word score at each position)
print("Logits shape:", logits.shape)

# Q2: CrossEntropyLoss expects shapes (N, C) and (N,)
# → flatten with view(-1, ...) before passing
loss = criterion(
    logits.view(-1, logits.size(-1)),  # (4, vocab_size)
    target_ids.view(-1)                 # (4,)
)
print("Loss:", loss.item())
# → Since it is before training, you get a value close to random prediction (around log(vocab_size) = log(12) ≈ 2.5)
```

</details>

---

### Problem 5: Understand by following the code

Read the `train_epoch()` function in `train.py` and fill in the blanks below.

```
Flow of one training step (one batch):

1. optimizer.____()   → reset the previous batch's gradients
2. logits = model(___) → forward pass
3. loss = criterion(logits, target) → compute the loss
4. loss.____()        → backpropagation (gradient computation)
5. clip_grad_norm_()  → gradient clipping
6. optimizer.____()   → update the parameters
```

<details>
<summary>Show the answer</summary>

```
1. optimizer.zero_grad()   → reset the previous batch's gradients
2. logits = model(input)   → forward pass
3. loss = criterion(...)   → compute the loss
4. loss.backward()         → backpropagation
5. clip_grad_norm_(...)    → gradient clipping
6. optimizer.step()        → update the parameters
```

</details>

---

## 10. Next Steps

### What to do after building a solid foundation

**Step A: Read the code**
1. `transformer/attention.py` — follow all of the Attention code
2. `models/gpt.py` — follow GPT's generate() to understand how generation works
3. `models/seq2seq.py` — follow the loop in generate_summary()

**Step B: Experiment**
1. Change the value of `--temperature` and observe how the generated output changes
2. Change `--d_model` or `--num_layers` and observe how the Loss changes
3. Add your own sample data and train on it

**Step C: Modify**
1. Add your own text data to `get_sample_data()`
2. Change the number of classes in `BERTClassifier` and use it for a different classification task
3. Modify `run_sentiment()` in `generate.py` to display the probabilities of all classes

### Documents to refer to

| Document | Audience | Contents |
|------------|------|------|
| This file (onboarding.md) | Newcomers | Concepts, hands-on, exercises |
| [architecture.md](architecture.md) | Intermediate | Formulas and details of design decisions |
| [tutorial.md](tutorial.md) | Everyone | How to run, troubleshooting |
| [README.md](../../README.en.md) | Everyone | Project overview, quick start |

### When questions come up

1. **Read the comments in the code** — each file has detailed comments (in Japanese)
2. **Read docs/** — architecture.md has a detailed theoretical explanation
3. **Run it and check** — `print()` debugging is the most reliable

---

> If anything in this document is unclear, please don't hesitate to ask.  
> "I don't understand" is nothing to be ashamed of; it is a sign that the documentation is lacking.
