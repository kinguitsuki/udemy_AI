🌐 **English** | [日本語](README.md)

# Reproducing and Comparing PHOTON (with a from-scratch Transformer NLP implementation)

🌐 **English** | [日本語](README.md)

A **reproduction-and-comparison study** of the hierarchical autoregressive model **PHOTON** (Ichikawa et al., ACL 2026): I re-implemented it in PyTorch from the paper and compared it with a vanilla Transformer and a Block Transformer. As the foundation, the repository also contains from-scratch Transformers (GPT, BERT, Seq2Seq).

- **What I built**: PHOTON from the paper (CPU version and a simplified GPU version), compared with a vanilla Transformer and a Block Transformer on the same data and the same number of steps (training compute was not matched)
- **Result**: the measured KV cache during generation equals the formula (1/12.8 to 1/63.4 of vanilla at a context of 8,256). **Quality is much lower than the vanilla Transformer's**
- **Limits**: simplified models of about 1.4M–10M parameters; not the paper's scale (0.6B–1.2B) and not a reproduction of the paper's numbers. Most of the quality gap is tied to one place I implemented by my own interpretation (the level-2 decoder input); see [docs/en/photon_interpretation.md](docs/en/photon_interpretation.md)

| Model (simplified GPU version, 3 seeds, 4,000 steps) | Test loss (bits / byte, lower is better) |
|---|---|
| Vanilla Transformer | 1.565 ± 0.048 |
| Block Transformer (simplified) | 1.734 ± 0.011 |
| PHOTON (level-2 input: default reading) | 3.216 ± 0.007 |
| PHOTON (level-2 input: alternative reading) | 1.827 ± 0.002 |

## Highlight: a small-scale reproduction of PHOTON (CPU version + GPU version)

<details>
<summary>Details of the progression (CPU version → GPU runs 1–3)</summary>

I implemented **PHOTON**, a hierarchical autoregressive model (Ichikawa et al., ACL 2026), in PyTorch from the paper, and compared it with a vanilla Transformer and a simplified Block Transformer using the same data and the same number of steps (training compute was not matched).
At a context of 8,256, the KV cache during generation is 1/12.8 (HierGen) and 1/63.4 (RecGen) of the vanilla Transformer's, and the measurements equal the formula. In exchange, **quality is much lower than the vanilla Transformer's** (best validation loss 1.640 → 2.549 nats / character).
What matched the paper's claims, what did not, and every simplification are listed in **[A Small-Scale Reproduction and Comparison of PHOTON](docs/en/photon_reproduction.md)**.
I then ran a **simplified** GPU version: WikiText-103 (bytes), about 10M parameters, context 1,024 (first run: 7 models × one seed × 3,000 steps; second run: the 4 main models × 3 seeds × 4,000 steps). Measured KV = formula held at every point, and the quality gap remained at the larger scale (second-run test: vanilla 1.565 ± 0.048, PHOTON default 3.216 ± 0.007 bits / byte). Most of the gap is tied to a part I implemented by my own interpretation (the level-2 decoder input; with the other reading it is 1.827 ± 0.002, Block 1.734 ± 0.011). That variant keeps the KV and speed advantages with HierGen, but its quality breaks down with RecGen. In a third run (one seed) I tried 4 fixes for RecGen and could not fix the paper-style RecGen. Instead, a variant that runs the level-1 encoder only inside the meta-context (my own idea, not in the paper) keeps the global KV equal to RecGen (1/62 of vanilla) while its generation matches teacher forcing. Training up to about 200M bytes with an early-stopping rule did not meet the rule (still improving) and did not change the ranking (test: vanilla 1.357, Block 1.538, fix 1.634). Details: **[A Simplified GPU Reproduction of PHOTON](docs/en/photon_gpu_reproduction.md)**.


</details>

![KV cache during generation (lines = formula, points = measured)](docs/img/photon_kv_memory_en.png)

> **Scale, and what is not verified**
> - CPU version: small character-level models of about 1.4M parameters (1.38M–1.52M). The main experiment uses 3 seeds and the chunk-length comparison uses 2. The training data is only about 110,000 characters of this repository's English documents
> - GPU version (simplified): byte-level, about 10M parameters (10.08M–10.92M). The first run trained on 9% of WikiText-103 (about 49M bytes) with **one seed**; the second run trained the 4 main models on 12% (about 65.5M bytes) with **3 seeds**; both less than one epoch. The learning curves are still falling. A laptop GPU (RTX 4060 Laptop, 8 GB)
> - **This is not the paper's scale (0.6B–1.2B parameters, the Pile, GPUs) and does not reproduce the paper's numbers.** Only the trends were examined
> - Some results did not match. An advantage over Block Transformer was not confirmed (PHOTON is better in memory and speed, Block in quality), and in this setting the upper-level context contributes little to the predictions
> - Changing one place that I implemented by interpretation (the level-2 decoder input) improved quality a lot (test 3.216 ± 0.007 → 1.827 ± 0.002, Block 1.734 ± 0.011; GPU version, 3 seeds), so much of the quality deficit may come from that interpretation rather than from the paper's method. Even so, Block is still better, and with RecGen (the generation method with the smallest KV) the quality breaks down
> - GPU speed was measured, but token-by-token generation at B = 1 is bound by launch overhead from Python. In the first run, re-measuring changed values by up to 3× (same ranking; in the second run's 3 separate processes, at most 17% from the mean). The paper's quality evaluation (HellaSwag, etc.) is not verified. Some parts follow my own interpretation because I could not check them against the paper's figures

## Supported Tasks

| Task | Model | Architecture | Description |
|--------|--------|--------------|------|
| Text generation | GPT | Decoder-only | Generates a continuation of the input text (supports top-k / top-p sampling) |
| Sentiment analysis | BERTClassifier | Encoder-only | 3-class classification: Positive / Negative / Neutral |
| Summarization | Seq2SeqSummarizer | Encoder-Decoder | Generates a summary from long text (Greedy Decoding) |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train text generation (100 epochs, memorizes the tiny training set so generation looks sensible; with 20 epochs at the default lr it only repeats "the the the")
python train.py --task generation --epochs 100 --lr 1e-3 --val_ratio 0 --save_path checkpoints/gpt.pt

# Text generation inference
python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "the quick brown fox"

# Train sentiment analysis
python train.py --task sentiment --epochs 30 --save_path checkpoints/bert.pt

# Sentiment analysis inference
python generate.py --task sentiment --checkpoint checkpoints/bert.pt --text "this is amazing"

# Train summarization
python train.py --task summarization --epochs 30 --save_path checkpoints/seq2seq.pt

# Summarization inference
python generate.py --task summarization --checkpoint checkpoints/seq2seq.pt \
    --text "the neural network was trained on a large dataset and achieved state of the art performance"
```

## Figures

| | |
|---|---|
| ![Memorization](docs/img/loss_overfit.png) | ![Causal mask](docs/img/attention_causal.png) |
| A small GPT memorizes a single sequence. The loss goes from 2.95 → 0.011 (random guessing is ln 20 ≈ 3.0). This confirms that the training wiring is correct | Attention weights. The right panel uses the causal mask (GPT-style): it does not attend to future positions (upper right) |
| ![RoPE](docs/img/rope_relative.png) | ![LoRA](docs/img/lora_params.png) |
| Q·K for RoPE. The diagonal stripes show that "the value is determined only by the difference in positions" | Number of trainable parameters in LoRA by rank. With r=8 it is 12,288 (about 2.1% of the 589,824 for training everything) |

You can regenerate them with `python scripts/make_figures.py` (tens of seconds on CPU).

### Implementation summary (with measurements)

| | |
|---|---|
| ![Learning curves](docs/img/en/impl_learning_curves.png) | ![Hyperparameters](docs/img/en/impl_hparam_sweep.png) |
| Learning curves from `train.py`. The training loss falls, but the validation loss barely falls or rises (overfitting, because there are only a dozen or so sentences) | Changing one hyperparameter at a time. The learning rate matters most |

Input and output shapes, the parameter breakdown, attention weights, RoPE rotation, probabilities by temperature, and differences from the papers are in the **[Implementation summary](docs/en/implementation_summary.md)**.

## Paper Implementations (`papers/`)

In addition to the core Transformer, four papers are implemented at small scale, and the properties each paper claims are checked by tests. For details and the mapping table, see [docs/en/papers.md](docs/en/papers.md).

| Implementation | Paper | Property checked |
|---|---|---|
| `papers/rope.py` | RoFormer (RoPE) | The dot product is determined only by relative position |
| `papers/photon.py` | Small-scale reproduction of PHOTON (Ichikawa et al., ACL 2026) + comparison with Block Transformer and a vanilla Transformer | Causality, generation matching teacher forcing (HierGen), measured KV = formula (also on GPU). Results: [docs/en/photon_reproduction.md](docs/en/photon_reproduction.md) (CPU), [docs/en/photon_gpu_reproduction.md](docs/en/photon_gpu_reproduction.md) (GPU, simplified) |
| `papers/rmsnorm.py` | RMSNorm | The RMS of the output is 1 |
| `papers/lora.py` | LoRA | Same output as the original before training. Only a small number of parameters are trained |

## Tests

```bash
pip install -r requirements.txt pytest matplotlib
pytest        # 149 tests (tens of seconds)
```

Scope of verification: properties that hold even with random initialization (shapes, causality, masks, the ability to memorize, the papers' properties), plus stopping and context length in generation, data preprocessing, saving and loading checkpoints, and `train.py` and the demo running to the end.
**Accuracy on real data is not evaluated.** The bundled training data is a dozen or so example sentences, and the results of `train.py` are "for smoke-testing only" (after 3 epochs the loss is around 4.7 and barely decreases).

## Project Structure

```
udemy_AI/
├── transformer/               # Basic Transformer components
│   ├── attention.py           # ScaledDotProductAttention, MultiHeadAttention
│   ├── positional_encoding.py # Sinusoidal positional encoding
│   ├── encoder.py             # FeedForward, EncoderLayer, Encoder
│   ├── decoder.py             # DecoderLayer, Decoder
│   └── transformer.py         # Transformer (Encoder-Decoder integration + mask generation)
│
├── models/                    # Task-specific models
│   ├── gpt.py                 # GPT (Decoder-only, text generation)
│   ├── bert.py                # BERTClassifier (Encoder-only, classification)
│   └── seq2seq.py             # Seq2SeqSummarizer (Encoder-Decoder, summarization)
│
├── data/                      # Data processing
│   ├── tokenizer.py           # SimpleTokenizer (word-level)
│   └── dataset.py             # Dataset classes for each task
│
├── train.py                   # Training script (argparse)
├── generate.py                # Inference script (argparse)
├── requirements.txt
└── docs/
    ├── implementation_summary.md # Implementation summary (measured tables and figures)
    ├── architecture.md        # Detailed architecture guide
    └── tutorial.md            # Setup, training, and inference guide
```

## What You Can Learn From This Code

### Transformer fundamentals
- **Scaled Dot-Product Attention**: how a context vector is computed from the dot products of Q/K/V
- **Multi-Head Attention**: learning multiple aspects (syntax, semantics, position) in parallel
- **Positional Encoding**: adding positional information to the embeddings with sines and cosines
- **Residual connections and Layer Norm**: stabilizing gradients in deep networks

### Differences among the three architectures
| | GPT | BERT | Seq2Seq |
|--|-----|------|---------|
| **Attention direction** | Left→right (causal) | Bidirectional | Encoder bidirectional + decoder left→right |
| **Mask** | Causal mask | PAD mask only | Causal mask + PAD mask |
| **Output** | Next-token prediction | Classification via [CLS] | Sequence generation |
| **Norm placement** | Pre-norm (GPT-2 style) | Post-norm (original paper) | Post-norm |

### Key implementation choices
- **Pre-norm vs Post-norm**: GPT uses Pre-norm to achieve stable deep training
- **Weight Tying**: GPT shares the weights of the embedding matrix and the output layer
- **Teacher Forcing**: a technique that speeds up training (and causes Exposure Bias relative to inference)
- **Greedy Decoding vs Sampling**: summarization is deterministic, generation is stochastic

### Training optimization
- **AdamW**: Adam + correct Weight Decay (L2 regularization)
- **Cosine Annealing**: decays the learning rate along a cosine curve
- **Gradient clipping**: prevents exploding gradients with `max_norm=1.0`
- **ignore_index**: ignores the loss on PAD tokens

## Main Hyperparameters

| Argument | Description | Default | Recommended range |
|------|------|----------|----------|
| `--d_model` | Embedding dimension | 128 | 64–512 (a multiple of num_heads) |
| `--num_heads` | Number of attention heads | 4 | 2–8 |
| `--num_layers` | Number of Transformer layers | 2 | 1–6 |
| `--epochs` | Number of training epochs | 10 | 10–50 |
| `--lr` | Learning rate | 1e-4 | 1e-5–1e-3 |
| `--seed` | Random seed (the same conditions give the same loss) | 42 | — |
| `--val_ratio` | Fraction set aside for validation (0 for no validation) | 0.2 | — |

## Documentation

| Document | Audience | Contents |
|------------|------|------|
| [Onboarding guide for newcomers](docs/en/onboarding.md) | **Beginners / new team members** | Analogies for the concepts, hands-on exercises, and practice problems |
| [Machine Learning & LLM Fundamentals](docs/en/ml_fundamentals.md) | **Complete ML beginners** | All the fundamentals, from tensors to the training loop, explained with numerical examples |
| [Small-scale reproduction of PHOTON](docs/en/photon_reproduction.md) | Intermediate and above | Mapping between the paper and the code, list of simplifications, measurements, what matched the claims and what did not |
| [Simplified GPU reproduction of PHOTON](docs/en/photon_gpu_reproduction.md) | Intermediate and above | WikiText-103, ~10M parameters (3 seeds for the 4 main models). Whether the CPU mismatches change with scale, varied inferred details, generation under the other level-2 input reading, fixes for RecGen, training to convergence and a matched-FLOPs comparison, GPU speed and KV |
| [Implementation summary](docs/en/implementation_summary.md) | Everyone | Structure, shapes, hyperparameters, measured tables and figures, differences from the papers, limitations |
| [Architecture guide](docs/en/architecture.md) | Intermediate and above | Formulas, details of design decisions, and diagrams |
| [Tutorial](docs/en/tutorial.md) | Everyone | Setup, usage examples, and troubleshooting |
