🌐 **English** | [日本語](../ml_fundamentals.md)

# Machine Learning & LLM Fundamentals

> Intended audience: beginners with almost no experience in machine learning or deep learning  
> Goal: after reading this document, you will understand "why and what" every piece of code in this repository does

---

## Table of Contents

| Part | Theme |
|--------|--------|
| [Part 1](#part-1-tensors-and-linear-algebra-basics) | Tensors and linear algebra basics |
| [Part 2](#part-2-basic-building-blocks-of-neural-networks) | Basic building blocks of neural networks |
| [Part 3](#part-3-components-of-the-transformer) | Components of the Transformer |
| [Part 4](#part-4-task-specific-models) | Task-specific models (GPT / BERT / Seq2Seq) |
| [Part 5](#part-5-training-and-inference-pipeline) | Training and inference pipeline |
| [Glossary](#glossary) | List of technical terms used in this document |

---

# Part 1: Tensors and Linear Algebra Basics

## 1-1. What Is a Tensor?

### Concept

A **tensor** is a multi-dimensional array that stores numbers.

| Dimensions | Name | Example |
|------|------|-----|
| 0-D | Scalar | 3.14 |
| 1-D | Vector | [1, 2, 3] |
| 2-D | Matrix | [[1,2],[3,4]] |
| 3-D or more | Tensor (in the broad sense) | Image (H×W×C), batch (B×L×D) |

### Reading tensor shapes in deep learning

The shape that appears most often in this project:

```
(B, L, D)
 ↑  ↑  ↑
 |  |  +-- D: d_model (dimension of the feature vector, e.g. 128)
 |  +-- L: seq_len (sequence length, e.g. 32 tokens)
 +-- B: batch_size (number of samples processed at once, e.g. 16)
```

### Code example

```python
import torch

# Scalar
s = torch.tensor(3.14)
print(s.shape)   # torch.Size([])

# Vector (1-D)
v = torch.tensor([1.0, 2.0, 3.0])
print(v.shape)   # torch.Size([3])

# Matrix (2-D)
m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(m.shape)   # torch.Size([2, 2])

# Batched sequences (3-D)
x = torch.zeros(16, 32, 128)   # B=16, L=32, D=128
print(x.shape)   # torch.Size([16, 32, 128])
```

---

## 1-2. Matrix Multiplication

### Why it is needed

The essence of a "transformation" in deep learning is matrix multiplication.  
For example, "compress a 128-dimensional vector to 64 dimensions" = just multiply by a 128×64 matrix.

### Rule

```
A: (m, n) × B: (n, p) → C: (m, p)
Matrices can be multiplied if the inner dimensions (n) match
```

### Numerical example

```
A = [[1, 2],     B = [[5, 6],      C = A @ B
     [3, 4]]          [7, 8]]

C[0,0] = 1×5 + 2×7 = 19
C[0,1] = 1×6 + 2×8 = 22
C[1,0] = 3×5 + 4×7 = 43
C[1,1] = 3×6 + 4×8 = 50

C = [[19, 22],
     [43, 50]]
```

### PyTorch code

```python
import torch

A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # (2, 2)
B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])  # (2, 2)

C = torch.matmul(A, B)   # or A @ B
# Input: A(2,2), B(2,2)
# Output: C(2,2)
print(C)
# tensor([[19., 22.],
#         [43., 50.]])

# The same notation works for 3-D batches (the batch dimension is broadcast automatically)
A3 = torch.randn(16, 32, 128)   # (B, L, D)
W  = torch.randn(128, 64)        # (D, D_out)
out = A3 @ W                     # (16, 32, 64)  ← the same W is applied to every token
```

---

## 1-3. Softmax

### Concept

A function that converts an arbitrary real-valued vector into a "probability distribution" (all elements sum to 1.0).

```
softmax(z_i) = exp(z_i) / Σ exp(z_j)
```

### Why use it for Attention?

Attention weights are proportions: "how much to attend to which token."  
Since they are proportions, they must sum to 1.0 → use Softmax.

### Numerical example

```
Input scores: z = [2.0, 1.0, 0.5]

exp(2.0) = 7.389
exp(1.0) = 2.718
exp(0.5) = 1.649
Sum      = 11.756

softmax = [7.389/11.756, 2.718/11.756, 1.649/11.756]
        = [0.629,        0.231,        0.140]
Sum     = 1.0  ✓
```

### Intuition

The larger the score, the larger the proportion (exp amplifies the differences).  
It has a winner-takes-most property: nearly all attention goes to the token with the maximum score.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.5])
w = F.softmax(z, dim=-1)
# Input: (3,)  → Output: (3,)  sum = 1.0
print(w)   # tensor([0.6291, 0.2312, 0.1397])
```

---

## 1-4. Broadcasting

### Concept

The mechanism by which PyTorch automatically aligns shapes when operating on tensors of different shapes.

```python
x = torch.randn(16, 32, 128)   # (B, L, D)
b = torch.randn(128)            # (D,)

out = x + b   # PyTorch automatically expands b from (1, 1, 128) to (16, 32, 128)
# The same bias is added at every token position
```

### A concrete example in Attention

```python
mask = torch.zeros(1, 1, 32, 32)   # (1, 1, L, L)  ← no head dimension
# attention scores for num_heads=4: (16, 4, 32, 32)
scores = scores + mask             # Broadcasting: mask is automatically expanded to (16,4,32,32)
```

---

# Part 2: Basic Building Blocks of Neural Networks

## 2-1. Linear Layer

### Concept

The simplest layer: it applies a matrix multiplication and a bias addition to the input vector.

```
y = x @ W^T + b
x: (*, in_features)
W: (out_features, in_features)  ← learnable parameter
b: (out_features,)              ← learnable parameter
y: (*, out_features)
```

### Why use it?

The role of a linear layer is to "learn combinations of features."  
For example, from the two features "fast" and "red" it can build the concept "sports car."

```python
import torch.nn as nn

# Convert 128 dimensions → 256 dimensions
layer = nn.Linear(128, 256)

x = torch.randn(16, 32, 128)   # (B, L, 128)
y = layer(x)                    # (B, L, 256)
```

---

## 2-2. Activation Functions

### Why they are needed

No matter how many linear layers you stack, mathematically the result is equivalent to a single linear transformation (a composition of linear maps is linear).  
Inserting a **nonlinear transformation**, an activation function, lets the network represent "complex patterns."

### Main activation functions

| Function | Formula | Characteristic | Use |
|------|-----|------|------|
| ReLU | max(0, x) | Negatives become 0, positives pass through | Classic standard |
| GELU | x × Φ(x) | A smoothed version of ReLU | Transformer FFN (this project) |
| Tanh | (e^x - e^-x)/(e^x + e^-x) | Squashes into -1 to 1 | BERT Pooler |
| Sigmoid | 1/(1+e^-x) | Squashes into 0 to 1 | Binary classification output |

### Why use GELU

GELU (Gaussian Error Linear Unit) is smoother than ReLU and has a gradient even near 0.  
It is used in many LLMs such as GPT-2 and BERT.

```python
import torch.nn.functional as F

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(F.relu(x))   # tensor([0., 0., 0., 1., 2.])
print(F.gelu(x))   # tensor([-0.0455, -0.1587, 0.0000, 0.8413, 1.9545])
#                              ↑ a little remains even for negatives  ↑ for positives it is close to ReLU
```

---

## 2-3. Loss Function

### Concept

A function that quantifies "how far the model's prediction is from the correct answer."  
Training updates the parameters so as to minimize this value.

### Cross-entropy loss (CrossEntropyLoss)

The standard for classification tasks. It trains the model to maximize the probability of the correct class.

```
L = -log(predicted probability of the correct class)
```

#### Numerical example

```
Number of classes = 3  (positive / negative / neutral)
Correct class = 0 (positive)
Model output = [0.7, 0.2, 0.1]  ← probabilities after softmax

Loss = -log(0.7) = 0.357  ← the higher the probability, the smaller the Loss
```

```python
import torch.nn as nn
import torch

criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD (index=0)

# Input: logits (B*L, vocab_size) and targets (B*L,)
logits = torch.randn(32 * 16, 1000)   # (B×L, vocab)
targets = torch.randint(0, 1000, (32 * 16,))   # (B×L,)
loss = criterion(logits, targets)
```

**Meaning of `ignore_index=0`**:  
Positions of the PAD token (index=0) are excluded from the loss computation.  
PAD is meaningless filler, so predicting it correctly has no value for learning.

---

## 2-4. Backpropagation and Gradients

### Concept

An algorithm that computes "in which direction each parameter should change to reduce the loss."

```
Gradient = ∂Loss / ∂parameter
         = the slope of "how Loss changes if this parameter is increased slightly"
```

Positive gradient → decreasing the parameter slightly lowers the Loss  
Negative gradient → increasing the parameter slightly lowers the Loss

### Chain rule

Gradients passing through multiple layers are multiplied together and propagated backward.

```
Loss ← output ← hidden ← input

∂Loss/∂hidden = (∂Loss/∂output) × (∂output/∂hidden)
```

In PyTorch, automatic differentiation runs just by calling `.backward()`.

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 3 * x + 1   # y = x^2 + 3x + 1

y.backward()   # automatic differentiation
print(x.grad)  # dy/dx = 2x + 3 = 2×2 + 3 = 7.0
```

---

## 2-5. Dropout

### Concept

A regularization technique that randomly sets some neurons to 0 ("drops" them) during training.

### Why use it?

To prevent overfitting, where the model relies too heavily on particular features.  
Multiple neurons learn cooperatively (an ensemble effect).

### Behavior at inference time

Training: with p=0.1, 10% of neurons are set to 0 and the rest are scaled by 1/(1-p)  
Inference: after calling `model.eval()`, Dropout does nothing (all neurons are used)

```python
dropout = nn.Dropout(p=0.1)

x = torch.ones(4)
# Training (model.train())
print(dropout(x))  # tensor([1.1111, 0.0000, 1.1111, 1.1111])  ← one is zeroed

dropout.eval()
# Inference
print(dropout(x))  # tensor([1., 1., 1., 1.])  ← everything passes through
```

---

## 2-6. Layer Normalization

### Concept

A technique that normalizes each token's feature vector to "mean 0, variance 1."

```
Input x: (B, L, D)
Normalize separately for each token position (D-dimensional vector)

mean = x.mean(dim=-1, keepdim=True)   # (B, L, 1)
std  = x.std(dim=-1, keepdim=True)    # (B, L, 1)
y = (x - mean) / (std + ε) × γ + β   # (B, L, D)
   γ, β: learnable scale and shift parameters
```

### Why use it?

It prevents the input distribution of each layer from constantly shifting during training (internal covariate shift) and stabilizes training.

### Difference from Batch Norm

| | Layer Norm | Batch Norm |
|--|-----------|-----------|
| Normalization axis | Feature dimension (D) | Batch dimension (B) |
| Depends on sequence length | No | No |
| Depends on batch size | No | Yes |
| Why Transformers use it | Stable even with small batch sizes | Advantageous with large batch sizes |

```python
layer_norm = nn.LayerNorm(128)   # D=128

x = torch.randn(16, 32, 128)    # (B, L, D)
y = layer_norm(x)               # (B, L, D)  ← the shape does not change
# Each token's 128-dimensional vector now has mean 0 and variance 1
```

---

# Part 3: Components of the Transformer

## 3-1. Word Embedding

### Concept

A "dictionary lookup" that converts a word (an integer index) into a dense vector.

```
Vocabulary: {"the":5, "fox":42, "quick":100, ...}
Embedding Table: a (vocab_size, d_model) matrix

"fox" → index 42 → Embedding[42] → [0.12, -0.34, ..., 0.87]  (d_model dimensions)
```

### Why turn words into vectors?

The "meaning" of a word is represented in a numerical space, and training makes words with similar meanings lie close together.  
Example: "king" - "man" + "woman" ≈ "queen" (the famous Word2Vec example)

### Code example

```python
import torch.nn as nn

vocab_size = 10000
d_model = 128

embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
# padding_idx=0: the embedding vector of the PAD token (index 0) is fixed at 0

# Input: token IDs (B, L)
token_ids = torch.tensor([[5, 42, 100, 0, 0],    # batch item 1: "the fox quick PAD PAD"
                           [200, 300, 0, 0, 0]])  # batch item 2
# Input shape: (2, 5)

out = embedding(token_ids)
# Output shape: (2, 5, 128)  ← each token becomes a 128-dimensional vector
```

**Why scale (multiply by √d_model)**:  
Following the original paper (Section 3.4), they are multiplied by √128 ≈ 11.3 (the paper does not state the reason).  
Whether the result matches the magnitude of the Positional Encoding (RMS 1/√2 ≈ 0.71) depends on how the embedding is initialized (measured with d_model=128, vocabulary size 128):

| Initialization | Model that uses it | Std. dev. before scaling | After scaling |
|---|---|---|---|
| `nn.Embedding` default N(0, 1) | BERTClassifier | 1.00 | 11.4 (much larger than the PE) |
| Xavier uniform | Seq2SeqSummarizer | 0.088 | 1.00 (close to the PE) |
| N(0, 0.02²) | GPT | 0.020 | 0.23 (smaller than the PE) |

---

## 3-2. Positional Encoding

### Why it is needed

The Transformer's self-attention mechanism processes tokens in parallel, so as it stands it has no way to know position information (which token is at which index).  
→ We teach it by adding position information to the embedding vectors.

### Sine/cosine PE formula

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

pos: token position (0, 1, 2, ...)
i:   dimension index (0, 1, 2, ..., d_model/2 - 1)
```

### Intuition

Sine is used for even dimensions and cosine for odd dimensions.  
The smaller the dimension index i, the shorter the period (distinguishing fine position differences); the larger i, the longer the period (distinguishing coarse position differences).

```
i=0: period = 2π       ← distinguishes adjacent tokens
i=1: period = 2π×100   ← distinguishes distant tokens
```

### Numerical example (a small one)

```
d_model = 4, pos = 0, 1, 2

PE[0] = [sin(0/1),   cos(0/1),   sin(0/100),   cos(0/100)]
      = [0.000,      1.000,      0.000,         1.000]

PE[1] = [sin(1/1),   cos(1/1),   sin(1/100),   cos(1/100)]
      = [0.841,      0.540,      0.010,         1.000]

PE[2] = [sin(2/1),   cos(2/1),   sin(2/100),   cos(2/100)]
      = [0.909,     -0.416,      0.020,         1.000]
```

```python
# Code (from transformer/positional_encoding.py)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Precompute the PE table: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        
        # Compute the denominator (use exp(log) for numerical stability)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)
        
        pe[:, 0::2] = torch.sin(position * div_term)  # even dimensions
        pe[:, 1::2] = torch.cos(position * div_term)  # odd dimensions
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model) ← add the batch dimension
        self.register_buffer('pe', pe)  # not trained, but saved as part of the model
    
    def forward(self, x):
        # x: (B, L, D)
        # self.pe[:, :L]: (1, L, D)  → broadcast to (B, L, D)
        x = x + self.pe[:, :x.size(1)]  # add the position information
        return self.dropout(x)  # Output: (B, L, D)
```

---

## 3-3. Scaled Dot-Product Attention

### This is the heart of the Transformer

**Q (Query)**: "What am I looking for?"  
**K (Key)**: "What kind of information do I have?"  
**V (Value)**: "The actual content to hand over"

Think of a library:
- A reader (Q) searches for "books about AI"
- Each book on the shelf (K) carries a label: "I'm an AI book," "I'm a cooking book"
- Q×K^T computes the degree of match, and the reader receives the contents (V) of the matching books

### Computation steps

```
Step 1: Compute scores
  scores = Q @ K^T / sqrt(d_k)
  Input: Q(B, L, d_k), K(B, L, d_k)
  Output: scores(B, L, L)  ← attention score for every token pair

Step 2: Apply the mask (if needed)
  scores[mask == 0] = -∞   ← exp(-∞) = 0 → disables tokens that should not be attended to
  (mask: True / 1 = may attend, False / 0 = do not attend)

Step 3: Normalize the attention weights
  weights = softmax(scores, dim=-1)
  Output: weights(B, L, L)  ← each row sums to 1.0

Step 4: Weighted sum with Value
  output = weights @ V
  Input: weights(B, L, L), V(B, L, d_k)
  Output: output(B, L, d_k)
```

### Why divide by √d_k?

When d_k is large, the values of Q×K^T become too large (because d_k element-wise products are summed).  
If the values are too large, softmax concentrates on a single point (the gradient vanishes for elements pushed toward 0), and training stalls.  
Dividing by √d_k normalizes the variance to 1.

```python
import math
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (B, num_heads, L, d_k)
    d_k = Q.size(-1)

    # Step 1: compute scores
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # Output: (B, num_heads, L, L)

    # Step 2: mask (True = may attend, False = do not attend)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 3: convert to probabilities
    weights = F.softmax(scores, dim=-1)  # (B, num_heads, L, L)

    # Step 4: weighted sum
    output = torch.matmul(weights, V)    # (B, num_heads, L, d_k)

    return output, weights
```

### Numerical example (seq=3, d_k=2)

```
Q = [[1, 0],   K = [[1, 0],   V = [[10, 0],
     [0, 1],        [0, 1],        [0, 10],
     [1, 1]]        [1, 1]]        [5,  5]]

Q @ K^T = [[1*1+0*0, 1*0+0*1, 1*1+0*1],   [[1, 0, 1],
           [0*1+1*0, 0*0+1*1, 0*1+1*1], =   [0, 1, 1],
           [1*1+1*0, 1*0+1*1, 1*1+1*1]]     [1, 1, 2]]

÷√2 = [[0.71, 0.00, 0.71],
       [0.00, 0.71, 0.71],
       [0.71, 0.71, 1.41]]

softmax (row-wise) = [[0.40, 0.20, 0.40],
                      [0.20, 0.40, 0.40],
                      [0.25, 0.25, 0.50]]

Output = weights @ V
Row 0: 0.40×[10,0] + 0.20×[0,10] + 0.40×[5,5] = [6.0, 4.0]
Row 1: 0.20×[10,0] + 0.40×[0,10] + 0.40×[5,5] = [4.0, 6.0]
Row 2: 0.25×[10,0] + 0.25×[0,10] + 0.50×[5,5] = [5.0, 5.0]
```

---

## 3-4. Multi-Head Attention

### Concept

Attention is computed in parallel from several "viewpoints (heads)," and the results are concatenated.

```
d_model = 128,  num_heads = 4
→ d_k = d_model / num_heads = 32

Each head computes an independent Attention in a 32-dimensional space
→ different heads learn grammatical relations, semantic relations, positional relations, ...
→ the 4 results are concatenated back to 128 dimensions
```

### Computation flow

```
Input x: (B, L, D=128)

[Q linear transform] x @ Wq → Q: (B, L, 128)
[K linear transform] x @ Wk → K: (B, L, 128)
[V linear transform] x @ Wv → V: (B, L, 128)

[Split into heads]  (B, L, 128) → (B, 4, L, 32)
                     ↑ num_heads ↑d_k

[Attention in each head]
  head_i: (B, 1, L, 32) → Scaled Dot-Product Attention → (B, 1, L, 32)

[Concatenate heads] (B, 4, L, 32) → (B, L, 128)

[Output linear transform] (B, L, 128) @ Wo → (B, L, 128)
```

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        # Four linear transforms: Q, K, V, output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (B, L, d_model) → (B, num_heads, L, d_k)
        B, L, D = x.shape
        x = x.view(B, L, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (B, num_heads, L, d_k)

    def forward(self, query, key, value, mask=None):
        # query, key, value: (B, L, d_model)
        Q = self.split_heads(self.W_q(query))  # (B, h, L, d_k)
        K = self.split_heads(self.W_k(key))    # (B, h, L, d_k)
        V = self.split_heads(self.W_v(value))  # (B, h, L, d_k)

        out, _ = scaled_dot_product_attention(Q, K, V, mask)  # (B, h, L, d_k)

        # Concatenate the heads
        B, h, L, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, L, h * d_k)  # (B, L, D)

        return self.W_o(out)  # (B, L, D)
```

---

## 3-5. Feed-Forward Network (FFN)

### Concept

A 2-layer MLP (multi-layer perceptron) applied independently to each token after Attention.

```
Input x: (B, L, D)
  ↓ Linear(D → 4D)  ← expands the information 4× (mixing information)
  ↓ GELU            ← nonlinear transformation
  ↓ Dropout
  ↓ Linear(4D → D)  ← compresses back to the original dimension
Output: (B, L, D)   ← the shape does not change
```

### Division of roles with Attention

- **Attention**: computes relationships between tokens ("which tokens to refer to")
- **FFN**: transforms each token's features ("how to process the information after referring")

### Why expand to 4D?

Expressive power is prioritized over computational cost. Think of it as "better ideas emerge in a spacious workshop than in a cramped room."  
d_ff = 4 × d_model is a rule of thumb that comes from the original GPT/BERT papers.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),   # 128 → 512
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),   # 512 → 128
        )

    def forward(self, x):
        # Input: (B, L, D)  → Output: (B, L, D)
        return self.net(x)
```

---

## 3-6. Residual Connection and Layer Norm

### Concept of the residual connection

A "shortcut path" that adds a layer's input directly to its output.

```
output = LayerNorm(x + sublayer(x))   ← Post-norm (original paper, BERT/Seq2Seq)
output = x + sublayer(LayerNorm(x))   ← Pre-norm  (GPT-2 style, this project's GPT)
```

### Why it is needed

In deep networks, gradients vanish as they travel back through the layers (the vanishing-gradient problem).  
With a residual path, a "highway" is created along which gradients propagate directly (the idea behind ResNet).

```
Gradient flow:
later layer ─── ∂Loss/∂output ──→ earlier layer
                    ↓
  With residual:    ∂Loss/∂output reaches the earlier layer directly (does not vanish)
  Without residual: it is multiplied by ×0.x at every layer and fades away
```

### Pre-norm vs Post-norm

```python
# Post-norm (BERT/Seq2Seq)
def encoder_layer_post_norm(x, attn, ffn, norm1, norm2):
    x = norm1(x + attn(x))   # Attention → residual → LayerNorm
    x = norm2(x + ffn(x))    # FFN → residual → LayerNorm
    return x

# Pre-norm (GPT)
def encoder_layer_pre_norm(x, attn, ffn, norm1, norm2):
    x = x + attn(norm1(x))   # LayerNorm → Attention → residual
    x = x + ffn(norm2(x))    # LayerNorm → FFN → residual
    return x
```

Advantage of Pre-norm: stable from the early stage of training. For deep models (12+ layers), Pre-norm is advantageous.

---

## 3-7. Types of Masks

The Transformer has two kinds of masks.  
As in this repository's code (`transformer/transformer.py`), the direction is always **True = may attend, False = do not attend**.
(PyTorch's `nn.MultiheadAttention` is the opposite: True = do not attend. Be careful when reading other code.)

### Padding Mask

To process sentences of different lengths in the same batch, shorter sentences are filled with PAD tokens.  
Attention must not be directed at these PAD positions.

```
Sentence 1: "I love dogs" → [1, 2, 3]
Sentence 2: "Hi"          → [4, 0, 0]  ← padded with PAD(0)

Padding Mask (True = may attend):
  Sentence 1: [True, True,  True]
  Sentence 2: [True, False, False]   ← PAD positions are not attended to
```

```python
def make_pad_mask(seq, pad_idx=0):
    # seq: (B, L)
    # Output: (B, 1, 1, L)  ← dimensions added for broadcasting
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)
```

### Causal Mask (Look-Ahead Mask)

Used in GPT and decoders. It prevents a token from referring to future tokens.

```
Position 0 can refer only to position 0
Position 1 can refer to positions 0, 1
Position 2 can refer to positions 0, 1, 2 (position 3 onward is masked)

Mask matrix (True = may attend, seq_len=4) = the lower triangle is True:
     [True,  False, False, False]   ← position 0: sees only itself
     [True,  True,  False, False]   ← position 1: sees 0, 1
     [True,  True,  True,  False]   ← position 2: sees 0, 1, 2
     [True,  True,  True,  True ]   ← position 3: sees everything
```

```python
def make_causal_mask(seq_len, device):
    # Build a matrix whose lower triangle (including the diagonal) is True
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    # Output: (1, 1, seq_len, seq_len)  ← for broadcasting
    return mask.unsqueeze(0).unsqueeze(0)
```

---

## 3-8. Encoder

### Concept

Converts the input token sequence into a sequence of "context vectors packed with meaning."  
Because it uses bidirectional attention (every token can refer to every other token), it can capture the context of the whole sentence.

### Structure of one layer

```
Input: (B, L, D)
  │
  ├── Self-Attention (bidirectional) ── residual, LayerNorm
  │
  └── FeedForward ── residual, LayerNorm
  │
Output: (B, L, D)   ← the shape is unchanged, but each vector now contains context information
```

### Why stack N layers?

1 layer = coarse context, roughly "referring to the neighboring tokens' information"  
N layers = reading the whole sentence over and over to form deep context

---

## 3-9. Decoder

### Concept

Generates output tokens one at a time while referring to the encoder's output (the context).  
The decoder has three kinds of attention mechanisms.

### Structure of one decoder layer

```
Input: (B, L_tgt, D)
  │
  ├── Masked Self-Attention  ← does not look at future tokens (causal mask)
  │   ├── Q: decoder input
  │   ├── K: decoder input
  │   └── V: decoder input
  │   └── residual, LayerNorm
  │
  ├── Cross-Attention  ← refers to the encoder's context
  │   ├── Q: the decoder's current state  ← "what do I want to know?"
  │   ├── K: encoder output               ← "what does each source-sentence token hold?"
  │   └── V: encoder output               ← "the source information actually handed over"
  │   └── residual, LayerNorm
  │
  └── FeedForward
      └── residual, LayerNorm

Output: (B, L_tgt, D)
```

### Teacher Forcing (speeding up training)

**Problem**: at inference time tokens are generated one by one, which is slow.  
**Solution**: during training, the entire correct token sequence is fed into the decoder and computed in parallel.

```
Ground truth: "The cat sat"
Teacher-forcing input:  [BOS, The, cat]     ← up to one before the end of the ground truth
Teacher-forcing target: [The,  cat, sat]    ← starting from one after the start of the ground truth
```

After training there is no "ground truth," so performance drops slightly at inference time (Exposure Bias).  
In practice this is within an acceptable range, so the technique is widely used.

---

# Part 4: Task-Specific Models

## 4-1. GPT (Text Generation)

### Architecture: Decoder-only

It has no encoder and consists only of a decoder.  
**Causal language model**: it is trained to predict the next token from the preceding token sequence.

```
Input:  ["the", "quick", "brown"]
Output: ["quick", "brown", "fox"]   ← prediction shifted by one
```

### Main features

| Feature | Details |
|------|------|
| Pre-norm | LayerNorm is placed before Attention/FFN (stabilizes training) |
| Weight Tying | The embedding matrix and the output matrix share weights (fewer parameters) |
| Causal mask | Used in all layers (does not refer to future tokens) |

### Why Weight Tying?

The embedding vectors and the output prediction vectors should share the "same semantic space."  
It reduces the parameter count while improving generalization (Press & Wolf, 2017).

```python
# Share weights between the embedding layer and the output layer
self.token_embedding = nn.Embedding(vocab_size, d_model)
self.head = nn.Linear(d_model, vocab_size, bias=False)
self.head.weight = self.token_embedding.weight  # ← points to the same object
```

### How text is generated

```python
@torch.no_grad()
def generate(model, input_ids, max_new_tokens=50, top_k=50, top_p=0.9, temperature=1.0):
    for _ in range(max_new_tokens):
        # 1. Compute the next-token probabilities for the current sequence
        logits = model(input_ids)          # (1, L, vocab)
        next_logits = logits[:, -1, :]     # (1, vocab) ← prediction at the last position

        # 2. Temperature scaling
        next_logits = next_logits / temperature
        # temperature < 1.0: probabilities concentrate (conservative generation)
        # temperature > 1.0: probabilities flatten (diverse generation)

        # 3. Top-k: exclude everything except the top k
        if top_k > 0:
            topk_values, _ = torch.topk(next_logits, top_k)
            threshold = topk_values[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = float('-inf')

        # 4. Top-p (Nucleus Sampling): keep only tokens within cumulative probability p
        probs = F.softmax(next_logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs - sorted_probs > top_p
        # ... (see models/gpt.py for details)

        # 5. Pick the next token by sampling
        next_token = torch.multinomial(probs, num_samples=1)

        # 6. Append it to the sequence and repeat
        input_ids = torch.cat([input_ids, next_token], dim=1)

    return input_ids
```

---

## 4-2. BERT (Sentiment Analysis / Classification)

### Architecture: Encoder-only

Encoder only (no decoder). Bidirectional attention compresses the meaning of the whole sentence.

### The [CLS] token

BERT inserts a special token [CLS] (Classification Token) at the beginning of the sentence.  
After passing through the bidirectional Attention of all layers, the final vector of [CLS] aggregates the "meaning of the whole sentence."

```
Input:  ["[CLS]", "I",  "love", "dogs"]
        ↓ bidirectional Attention (all tokens refer to each other)
Output: [v_CLS,  v_I,  v_love, v_dogs]

Take v_CLS and feed it to the classifier → positive / negative / neutral
```

```python
class BERTClassifier(nn.Module):
    def forward(self, src, attention_mask=None):
        # src: (B, L)  ← [CLS] + token sequence

        # Build the padding mask
        src_mask = None
        if attention_mask is not None:
            # attention_mask=1: attend, 0: ignore
            # Keep this direction (1 = may attend) and only change the shape to (B, 1, 1, L)
            src_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # Contextualize with the encoder
        x = self.embedding(src) * math.sqrt(self.d_model)  # (B, L, D)
        x = self.pos_encoding(x)                            # (B, L, D)
        x = self.encoder(x, mask=src_mask)                  # (B, L, D)

        # Extract the [CLS] token (position 0)
        cls_output = x[:, 0, :]   # (B, D)

        # Pooler (Tanh + linear transform)
        pooled = self.pooler(cls_output)  # (B, D)

        # Classifier
        return self.classifier(pooled)    # (B, num_classes)
```

---

## 4-3. Seq2Seq (Summarization)

### Architecture: Encoder-Decoder

The encoder converts the input sentence into context vectors, and the decoder generates the summary.

```
Input text (long): "The neural network was trained on a large dataset..."
                    ↓ encoder
         Context vector sequence: memory (B, L_src, D)
                    ↓ decoder (refers to memory via Cross-Attention)
Summary (short): "A neural network achieved SOTA..."
```

### Reusing the encoder at inference time

```python
def encode(self, src):
    # Run the encoder only once (expensive)
    x = self.embedding(src) * math.sqrt(self.d_model)
    x = self.pos_encoding(x)
    return self.encoder(x)   # memory: (B, L_src, D)

def decode_step(self, tgt, memory):
    # Run the decoder one step at a time (token-generation loop)
    # memory reuses the result of encode() every time (efficient)
    x = self.embedding(tgt) * math.sqrt(self.d_model)
    x = self.pos_encoding(x)
    return self.decoder(x, memory)   # (B, L_tgt, D)
```

### Greedy Decoding (inference)

At each step it keeps choosing the token with the highest probability (argmax).  
It is simple, but a locally best choice is not necessarily globally best (Beam Search gives higher quality).

```python
@torch.no_grad()
def generate(self, src, max_len=50):
    memory = self.encode(src)   # encode (only once)

    # Decoding loop
    tgt = torch.tensor([[BOS_ID]])  # (1, 1)  ← start from [BOS]
    for _ in range(max_len):
        out = self.decode_step(tgt, memory)   # (1, L_tgt, D)
        logits = self.head(out[:, -1, :])     # (1, vocab)
        next_token = logits.argmax(-1).unsqueeze(0)  # (1, 1)

        tgt = torch.cat([tgt, next_token], dim=1)

        if next_token.item() == EOS_ID:
            break

    return tgt
```

---

# Part 5: Training and Inference Pipeline

## 5-1. Optimization Algorithm: AdamW

### What is Adam?

An improved version of SGD (stochastic gradient descent).

| Algorithm | Characteristic |
|-------------|------|
| SGD | The same learning rate for all parameters. Simple but slow |
| Adam | An adaptive learning rate for each parameter. Fast |
| AdamW | Adam + correct Weight Decay (L2 regularization) |

### How Adam works

```
m_t = β1 × m_{t-1} + (1-β1) × gradient      ← first moment (moving average of the gradient)
v_t = β2 × v_{t-1} + (1-β2) × gradient²     ← second moment (moving average of the squared gradient)
θ_t = θ_{t-1} - lr × m̂_t / (√v̂_t + ε)     ← parameter update

β1=0.9, β2=0.999: used almost as defaults
ε=1e-8: prevents division by zero
```

### Difference between Adam and AdamW

Ordinary Adam folds L2 regularization (Weight Decay) into the gradient, so it gets divided by the adaptive learning rate, which differs from the intended behavior.  
AdamW applies Weight Decay directly to the parameters, independently of that (Loshchilov & Hutter, 2019).

```python
# Adam (inexact Weight Decay)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.01)

# AdamW (exact Weight Decay) ← this one is correct
optimizer_adamw = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
```

---

## 5-2. Learning-Rate Scheduling

### Importance of the learning rate

Learning rate too large → overshoots the optimum and diverges  
Learning rate too small → slow convergence and easily stuck in local optima

Solution: change the learning rate as training progresses.

### Cosine Annealing

The learning rate is decayed along a cosine curve over T_max epochs down to the minimum value eta_min.

```
lr(t) = eta_min + 0.5 × (lr_max - eta_min) × (1 + cos(π × t / T_max))

t: current step count
T_max: period (often set to the number of epochs)
```

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs,   # set the period to the number of epochs
    eta_min=1e-6        # minimum learning rate
)

for epoch in range(num_epochs):
    train(model, optimizer)
    scheduler.step()   # update the learning rate every epoch
```

---

## 5-3. Gradient Clipping

### Problem: gradient explosion

In deep networks, gradients can grow exponentially during backpropagation.  
→ The parameters change drastically at once and training breaks down.

### Solution

If the L2 norm of the gradient vector exceeds a threshold, scale it so that it does not.

```
The length (L2 norm) when the gradients of all parameters are lined up into one vector = ||g||₂

If ||g||₂ > max_norm:
  g ← g × (max_norm / ||g||₂)
```

```python
# Run after backward() and before optimizer.step()
loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0   # set the upper bound of the norm to 1.0 (a standard value for Transformers)
)

optimizer.step()
```

---

## 5-4. The Whole Training Loop

```python
def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    model.train()   # train mode: Dropout is active

    total_loss = 0
    for batch in dataloader:
        src = batch['input_ids'].to(device)
        tgt = batch['labels'].to(device)

        # Step 1: reset the gradients to zero
        optimizer.zero_grad()
        # ← without this, gradients accumulate

        # Step 2: forward computation (Forward Pass)
        logits = model(src)   # (B, L, vocab)

        # Step 3: compute the loss
        # logits: (B*L, vocab),  tgt: (B*L,)
        loss = criterion(
            logits.view(-1, logits.size(-1)),
            tgt.view(-1)
        )

        # Step 4: backward computation (Backward Pass) = gradient computation
        loss.backward()

        # Step 5: gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Step 6: update the parameters
        optimizer.step()

        total_loss += loss.item()

    # Step 7: update the learning rate
    scheduler.step()

    return total_loss / len(dataloader)
```

---

## 5-5. Evaluation Mode

```python
model.eval()           # eval mode: Dropout is disabled
with torch.no_grad():  # disable gradient computation (saves memory, faster)
    output = model(x)
```

### Difference between train() and eval()

| Behavior | model.train() | model.eval() |
|------|--------------|--------------|
| Dropout | Randomly turns neurons off | Uses all neurons |
| Batch Norm | Uses batch statistics | Uses stored statistics |
| Purpose | During training (every epoch) | Validation / inference |

---

## 5-6. Checkpoints (Saving and Loading a Model)

### Saving

```python
checkpoint = {
    'model_state': model.state_dict(),   # values of all parameters
    'tokenizer': tokenizer.to_dict(),    # vocabulary (a dict of only strings and integers)
    'args': vars(args),                  # hyperparameters
}
torch.save(checkpoint, 'checkpoints/gpt.pt')
```

### Loading

```python
checkpoint = torch.load('checkpoints/gpt.pt', map_location='cpu', weights_only=True)
# map_location='cpu': needed when loading a model saved on GPU onto CPU
# weights_only=True: loads only tensors and basic types. Merely loading a pickle can execute
#                    arbitrary code, so the vocabulary is also saved as a dict, not a pickle

# Rebuild the model with the same settings
args = checkpoint['args']
tokenizer = SimpleTokenizer.from_dict(checkpoint['tokenizer'])
model = GPT(vocab_size=tokenizer.vocab_size, d_model=args['d_model'], ...)

# Restore the parameters
model.load_state_dict(checkpoint['model_state'])
# strict=True (default): raises an error unless the structure matches the one at save time
```

---

## 5-7. Controlling Generation Quality

| Parameter | Effect | Recommended value |
|------------|------|--------|
| `temperature` | Higher → more diversity, lower → more conservative | 0.8–1.2 |
| `top_k` | Choose only from the top k | 20–100 |
| `top_p` | Choose from within cumulative probability p | 0.85–0.95 |

### When to use each

- **Temperature only**: simple and effective. Try this first
- **Top-k**: when the vocabulary is large (excludes rare, low-probability words)
- **Top-p (Nucleus)**: keeps the diversity of the text while preventing nonsensical output

---

# Glossary

| Term | In Japanese | Meaning |
|------|--------|------|
| Tensor | テンソル | A multi-dimensional array. PyTorch's basic data structure |
| Embedding | エンベディング | A layer that converts words into dense vectors |
| Attention | アテンション | A mechanism that aggregates information by focusing on relevant tokens |
| Q/K/V | クエリ/キー/バリュー | The three roles in Attention (query / index / value) |
| d_model | ディーモデル | Dimension of the embedding vectors |
| d_k | ディーケー | Dimension of Q/K/V in each head (= d_model / num_heads) |
| num_heads | ヘッド数 | Number of parallel heads in Multi-Head Attention |
| Positional Encoding | 位置符号化 | A mechanism that adds token-order information to the embeddings |
| LayerNorm | レイヤーノーム | Processing that normalizes each token's features |
| Residual Connection | 残差接続 | A shortcut that adds a layer's input to its output (counters vanishing gradients) |
| FFN | フィードフォワードネット | The 2-layer MLP after Attention |
| Encoder | エンコーダ | A stack of blocks that converts the input sequence into context vectors |
| Decoder | デコーダ | A stack of blocks that generates the output sequence while referring to the context vectors |
| Causal Mask | 因果マスク | A mask that prevents referring to future tokens |
| Padding Mask | パディングマスク | A mask that ignores PAD tokens |
| Teacher Forcing | 教師強制 | A technique that uses the ground-truth tokens as decoder input during training |
| Autoregressive | 自己回帰 | A scheme that generates a sequence by using its own output as the next input |
| Top-k Sampling | トップケーサンプリング | Random selection from the k most probable tokens |
| Nucleus Sampling | ニュークレアスサンプリング | Random selection from tokens within cumulative probability p |
| Weight Tying | ウェイトタイイング | A technique that shares weights between the embedding matrix and the output matrix |
| Pre-norm | プリノーム | A style that places LayerNorm before Attention/FFN |
| Post-norm | ポストノーム | A style that places LayerNorm after the residual connection (original paper) |
| AdamW | アダムダブリュー | The Adam optimizer with exact Weight Decay |
| Gradient Clipping | 勾配クリッピング | A technique that caps the gradient norm to prevent explosion |
| CosineAnnealingLR | コサインアニーリング | A scheduler that decays the learning rate along a cosine curve |
| CrossEntropyLoss | クロスエントロピー損失 | Loss function for classification tasks. Maximizes the probability of the correct class |
| ignore_index | イグノアインデックス | An index to ignore during loss computation (for the PAD token) |
| Checkpoint | チェックポイント | A file that stores the model's parameters and settings |
| state_dict | ステートディクト | A dictionary containing all parameters of a PyTorch model |
| register_buffer | レジスタバッファ | A PyTorch API that registers tensors that are not trained but should be saved |
| Exposure Bias | エクスポージャーバイアス | Error accumulation caused by the mismatch between input distributions at training and inference time |
| Greedy Decoding | グリーディーデコーディング | A method that keeps choosing the most probable token at each step |
| Beam Search | ビームサーチ | A decoding method that searches while keeping the top B candidates |
| Backpropagation | バックプロパゲーション | An algorithm that computes the gradient from the loss to each parameter |
| Softmax | ソフトマックス | A function that converts a real-valued vector into a probability distribution |
| GELU | ジェル | A smooth activation function used in GPT/BERT |
| Dropout | ドロップアウト | A regularization technique that randomly disables neurons during training |
| Overfitting | 過学習 | A state of being strong on training data but weak on unseen data |
| BOS/EOS | ビーオーエス/イーオーエス | Special tokens marking the beginning/end of a sentence |
| PAD | パッド | A filler token used to equalize lengths within a batch |
| vocab_size | ボキャブサイズ | Total number of words in the vocabulary |
| seq_len | シーケンスレン | Length of the token sequence |
| batch_size | バッチサイズ | Number of samples used in one update |

---

> Every concept that appeared in this document can be checked, together with actual tensor shapes and numbers,  
> by running `examples/step_by_step_demo.py`.
>
> ```bash
> python examples/step_by_step_demo.py
> ```
