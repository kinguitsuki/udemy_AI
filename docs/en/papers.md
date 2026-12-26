🌐 **English** | [日本語](../papers.md)

# Papers and Their Implementations

Titles, authors, and submission dates were checked on each paper's arXiv abstract page (2026-12-25).
For differences from the papers (what is not done), see [section 8 of the implementation summary](implementation_summary.md#8-mapping-to-the-papers).

**The implementations are small, for learning, and do not reproduce the experimental results of the papers.** What the tests check are the "properties" that each paper claims.

## Main implementations in this repository

| Paper | arXiv | Implementation | What is checked |
|---|---|---|---|
| Vaswani et al., *Attention Is All You Need* (2017-06) | [1706.03762](https://arxiv.org/abs/1706.03762) | `transformer/`, `models/seq2seq.py` | Attention weights sum to 1, and weights at masked positions are 0 (`tests/test_transformer.py`) |
| Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018-10) | [1810.04805](https://arxiv.org/abs/1810.04805) | `models/bert.py` (Encoder only, classification) | Pre-training (MLM) is not included. Only the structure of the classifier |
| Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) | No arXiv version (an OpenAI report) | `models/gpt.py` | Causality: changing a later token does not change earlier outputs. Can memorize a single sequence |

## Paper implementations (`papers/`)

| Paper | arXiv | Implementation | Test of the paper's claim |
|---|---|---|---|
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021-04) | [2104.09864](https://arxiv.org/abs/2104.09864) | `papers/rope.py` | The Q·K dot product depends only on the position "difference". Vector length is unchanged because it is a rotation |
| Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* (ACL 2026) | arXiv version not checked ([ACL Anthology](https://aclanthology.org/2026.acl-long.1778/)) | `papers/photon.py` | Causality, chunk boundaries, HierGen generation matches teacher forcing, RecGen matches HierGen when the top-level inputs agree, measured KV = formula (`tests/test_photon.py`). Small-scale comparison: [photon_reproduction.md](photon_reproduction.md) (CPU), [photon_gpu_reproduction.md](photon_gpu_reproduction.md) (GPU, simplified; causality and measured KV = formula also checked on GPU in `tests/test_photon_gpu.py`) |
| Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019-10) | [1910.07467](https://arxiv.org/abs/1910.07467) | `papers/rmsnorm.py` | Output matches the formula. The output RMS is 1 |
| Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021-06) | [2106.09685](https://arxiv.org/abs/2106.09685) | `papers/lora.py` | Output before training matches the original (B=0). The trainable parameters number r·(d_in+d_out). Output is unchanged after `merge()` |

## Papers I want to implement next (not yet implemented)

| Paper | arXiv | Summary |
|---|---|---|
| Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023-05) | [2305.13245](https://arxiv.org/abs/2305.13245) | Share key/value heads to make the KV cache smaller |
| Shazeer, *GLU Variants Improve Transformer* (2020-02) | [2002.05202](https://arxiv.org/abs/2002.05202) | Gated variants of the FFN (SwiGLU, etc.) |
