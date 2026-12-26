🌐 **English** | [日本語](../photon_reproduction.md)

# A Small-Scale Reproduction and Comparison of PHOTON

Paper: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai,
*PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*,
ACL 2026 (Long Papers), pp.38365–38383 ([ACL Anthology](https://aclanthology.org/2026.acl-long.1778/)).

> **What this document is**: a comparison of small models (about 1.38M–1.52M parameters) that each train in a few
> minutes on a CPU. It does **not** reproduce the paper's numbers (0.6B–1.2B parameters, the Pile, NVIDIA DGX H200).
> What it checks is whether the **trends** the paper claims (smaller KV memory, lower quality, a quality–efficiency
> trade-off through the chunk lengths, etc.) are visible at a small scale.
>
> **Follow-up**: a simplified GPU version with ~10M parameters on WikiText-103 is in [A Simplified GPU Reproduction of PHOTON](photon_gpu_reproduction.md).

- Implementation: [`papers/photon.py`](../../papers/photon.py) (PHOTON, Block Transformer, vanilla Transformer)
- Tests: [`tests/test_photon.py`](../../tests/test_photon.py)
- Comparison script: [`scripts/photon_compare.py`](../../scripts/photon_compare.py)
- Raw numbers: [`docs/data/photon_results.json`](../data/photon_results.json)

## 1. Key points of the paper (as far as I could confirm in the PDF text)

A vanilla Transformer reads the KV cache of every past token at each generation step ("horizontal scanning").
With long contexts, decoding is bound by memory bandwidth rather than compute. PHOTON replaces this with
"vertical scanning" over coarse hierarchical states.

```text
 bottom-up (encoder)                                   top-down (decoder)
 L2  X^(2)_1 ─ X^(2)_2 ─ …   ← F^(2): causal Transformer (T/16 units)   X^(2)_{g-1} ─ U^(2) → R conditioning vectors
       ↑ C^(2): concat 4 + linear                                          ↓ G^(2): causal decoder inside the chunk
 L1  X^(1)_1 ─ … ─ X^(1)_4 ─ … ← F^(1): causal Transformer (T/4 units)  X̂^(1)_{g,1..4} ─ U^(1) → R conditioning vectors
       ↑ C^(1): concat the embeddings of 4 tokens                          ↓ G^(1): causal decoder inside the chunk
 L0  t1 t2 t3 t4 | t5 …                                                    t̂ (4 tokens at a time)
```

| Item | What the paper says (section) |
|---|---|
| Hierarchical encoder | Chunker C^(l) groups C_l units; context encoder F^(l) (causal Transformer) contextualizes them (§2.1.1). The chunker is concatenation (the representative choice in the paper), or a linear map / 1-D convolution |
| Hierarchical decoder | Converter U^(l) expands one vector into R_l conditioning vectors (1-D convolution); local decoder G^(l) attends causally over [U; previous states]. The span is R_l + C_l, independent of T (§2.1.2) |
| Training | L = L_token + α L_rec. L_rec is 1 − cosine similarity between encoder-side and decoder-side states (Eq. 1, §2.2). Main experiments use α = 0.0; Appendix C.1 finds α ≈ 0.3 best for downstream zero-shot accuracy |
| HierGen | Re-encodes generated tokens bottom-up and advances the global states of all levels (§2.3.2, Appendix B Def. B.2) |
| RecGen | During decoding only the top-level KV grows. The top level is updated from a summary of the decoder-side reconstruction X̂^(L-1) through the same chunker, without re-encoding (§2.3.3, Def. B.3) |
| Equivalence | If recursive consistency X̂^(L-1) = X^(L-1) holds, RecGen and HierGen give the same output distribution (Theorem B.6) |
| KV size | Global: Σ_l O(T/C̄_l) for HierGen, O(T/C̄_L) for RecGen. Local: O(R_l + C_l) (§2.3.2, §2.3.3) |
| Main setting | L = 2, C1 = C2 = 4, training context 2048, Llama tokenizer (32,000 vocab), one epoch of the Pile (§3, Appendix D.1) |

Main numbers in the paper (**only those I could confirm in the running text of the PDF**):

| Item | Paper's value |
|---|---|
| KV memory reduction, prefill-heavy (2048 in / 128 out) | 8.9× (600M), 8.1× (900M), 10.0× (1.2B) (§3.1) |
| Throughput, same setting | 44.0×, 35.5×, 45.2× |
| KV memory reduction, decode-heavy (128 in / 2048 out) | 10.0×, 13.1×, 10.8× |
| Throughput, same setting | 41.7×, 32.3×, 43.8× |
| WikiText perplexity (vanilla → PHOTON) | 600M: 22.38 → 29.91, 1.2B: 19.68 → 23.79 (§3.1). **Quality is lower than the vanilla Transformer** |
| Effect of RecGen (600M, vs. HierGen) | Throughput PF 39.14 → 87.67, DE 70.43 → 163.71 K tok/s; DE memory 0.023 → 0.012 GiB (Table 4) |
| Chunk lengths (600M) | (2,2) beats (4,4) in PPL (24.28 vs 29.91) but is slower (PF 11.58 vs 39.14 K tok/s) and uses more PF KV memory (0.066 vs 0.031 GiB) (Table 6) |
| Recursive loss (training context 2048 / 4096 / 8192) | 0.0740 / 0.0891 / 0.1041 (Table 3) |

The largest improvement in throughput per memory (TPM) is stated as "up to 103×" in the abstract and conclusion,
as "475×" for the 1.2B model in DE in §3.1 (2.56 → 1216.67 K tok/s/GiB), and as "up to ≈1,856×" with RecGen in §3.2.
The paper is not self-consistent here (I have not judged which is right).

**What I could not read**: Figures 1–5 are images, so the PDF text extraction gives only their captions. Table 2 and
others come out with scrambled rows, so only values that are also stated in the running text are listed above.
I have not read the original Block Transformer paper (Ho et al., 2024).

## 2. Mapping between the paper and the code

| Paper | Code (`papers/photon.py`) |
|---|---|
| Embedder (d = D/C1) + Ctx Chunker C^(1) (concatenation) | `PhotonLM.emb_enc` + `encode_units()` |
| Ctx Encoder F^(1), F^(2) | `encoder1`, `encoder2` (`_Stack`: causal Transformer with RMSNorm + RoPE + SwiGLU) |
| Ctx Chunker C^(2) (block=4, linear; Appendix Table 16) | `chunker2 = nn.Linear(C2·D, D)`, `summarize2()` |
| Learned starting latent X_0^(l) | `start2` |
| Ctx Converter U^(l) (1 → R_l vectors) | `converter2`, `converter1 = nn.Linear(D, R·D)` |
| Ctx Decoder G^(l) (chunk-local causal decoder) | `decoder2` (`reconstruct1()`), `decoder1` |
| Eq. (1) L_rec (1 − cosine similarity) | `rec` in `PhotonLM.loss()` |
| HierGen (Def. B.2) | `PhotonLM.decode(mode="hier")` |
| RecGen (Def. B.3), STEP of Eq. (2) | `PhotonLM.decode(mode="rec")`; `encoder2(…, cache2, …)` is one step |
| KV Cache Size (§2.3.2) | `kv_elements_formula()` (counts, constants included, the elements this implementation keeps) |
| Baseline: Block Transformer (layout of Appendix D.2 / Table 13) | `BlockTransformerLM` |
| Baseline: vanilla Transformer (LLaMA-style) | `VanillaLM` |

All three models use the same building block (`_Block`) with the same width and the same total number of layers
(vanilla 8 / Block 4+4 / PHOTON 2+2+2+2, the same ratio as the paper's 600M models: 16 / 8+8 / 4+4+4+4).

## 3. Simplifications relative to the paper (complete list)

1. **Scale**: the paper uses 0.6B–1.2B parameters, a 32,000 vocabulary, the Pile and a 2048 context. Here: about 1.38M–1.52M parameters, characters (vocabulary 248), a small corpus, a 256 context.
2. **Blocks**: a LLaMA-style block (RMSNorm + RoPE + SwiGLU) written as a small `_Block` (for the KV cache). RMSNorm reuses `papers/rmsnorm.py` and the RoPE angles reuse `papers/rope.py`. No GQA, no YaRN.
3. **Recursive loss**: computed only at the interface between the top level and the level below (L2 → L1). Eq. (1) sums over all levels. L1 → L0 is skipped because the encoder side (embeddings, dimension D/C1) and the decoder side (dimension D) differ, and I could not find in the text how the paper matches them. By default the gradient into the target (encoder) side is not stopped (the paper says nothing about it); for comparison a stop-gradient version (`rec_stop_grad=True`) was also trained (Section 5.5).
4. **Value of R_l**: I could not find it in the text. R = 2 is my choice. (The parameter count of the 600M Ctx Converter in Appendix Tables 13/16, 5,541,120, matches a biased linear map 1664 → 2×1664. This is my own calculation.)
5. **Input of the level-2 decoder**: the "previously decoded states" that G^(2) consumes autoregressively are its own outputs X̂^(1), in both training and inference. Appendix B.2 says that HierGen and RecGen run the same top-down decoders inside a meta-context (C1·C2 tokens) and re-encode once per meta-context; I read this as "real tokens are not fed back into the level-2 decoder within a meta-context". As a result, tokens in different level-1 chunks (4 tokens) of the same meta-context cannot see each other (test `test_chunk_boundaries_which_tokens_reach_which_positions`). I could not check this against Figures 1–2, so the paper's implementation may differ.
   **Check in the simplified GPU version**: a variant that feeds the level-2 decoder "the **encoder-side state X^(1)** of the previous level-1 chunk" (`dec2_input="enc"`), trained at about 10M parameters with one seed, lowers the test bits/byte from 3.281 (default) to 1.872, close to Block (1.788). Most of the quality deficit appears to be explained by this single interpretation. In the second run (3 seeds × 4,000 steps) it is 1.827 ± 0.002 (Block 1.734 ± 0.011, default 3.216 ± 0.007), with the same ranking for all 3 seeds. Generation was also implemented for this variant: HierGen gives the same output as teacher forcing, with KV at 1/12.8 of vanilla and 1/1.6 of Block, and GPU decoding 1.5–1.7× faster than Block. RecGen, which discards the level-1 encoder KV as in the paper, has to feed X̂^(1) instead of X^(1) to G^(2), and its generation NLL breaks down from 1.29 to 3.86 nats/byte. Also, this variant's HierGen seems not to fit, as is, Appendix B's statement that HierGen and RecGen run the same top-down decoder. See [section 3.6 of the GPU version](photon_gpu_reproduction.md). The results in this CPU version keep the default interpretation.
6. **Where the causal shift happens**: the level-1 decoder is conditioned on X̂^(1)_h, the level-2 decoder output at the same position. The causal "one step back" is applied once, at the top level, via X^(2)_{g-1} (and the starting latent). The per-level meaning of U_{g-1} could not be read unambiguously from the text, so I used the smallest interpretation that keeps causality.
7. **Converter**: the paper expands one vector into R vectors with a 1-D convolution; here `nn.Linear(D, R·D)` does the same thing (equivalent for a length-1 input).
8. **Block Transformer**: I have not read Ho et al. (2024). This is a simplified version built from the layout described in the PHOTON appendix (embedding D/C → block concatenation → BlockDecoder → Ctx Converter → TokenDecoder).
9. **Training budget**: the paper matches the training FLOPs of Block and vanilla to PHOTON. Here all three models get the same number of steps and the same batch (= the same number of tokens); FLOPs are not matched.
10. **Measurement**: the paper uses GPUs (H200), KV memory per sample (GiB) and K tokens/s. Here: CPU (PyTorch, 4 threads); KV = elements of the tensors actually held × 4 bytes (fp32); speed is measured including the Python loop.
11. **Initialization of the starting latent**: it was first initialized to zero. An all-zero vector then went through RMSNorm, the gradient became infinite, and PHOTON did not learn at all (gradient clipping turned every update into 0). It is now initialized from a standard normal, and the training script stops when the gradient norm is not finite. The paper says nothing about this point.

## 4. Experimental setup

| Item | Value |
|---|---|
| Corpus | Five English documents of this repository (`README.en.md`; architecture, ml_fundamentals, onboarding, tutorial in `docs/en/`). 114,870 characters in total, 248 distinct characters. The last 10% (11,487 characters) is held out and evaluated as 44 non-overlapping windows of 256 characters. SHA-256 prefix `975fe7ad49cd` (the content as of commit `4af533a`; results change if the documents change, so see "8. How to reproduce" for running under the same conditions) |
| Models | Width D = 128, 4 heads, SwiGLU hidden size 256, R = 2. Vanilla 8 layers / Block 4+4 (block length 4) / PHOTON 2+2+2+2 (C1 = C2 = 4) |
| Parameters (measured) | Vanilla 1,376,512 / Block 1,417,600 (+3.0%) / PHOTON 1,516,544 (+10.2%). PHOTON (2,2) 1,491,712, (8,4) 1,512,576 |
| Training | Context 256, batch 16, 800 steps (≈3.3M characters ≈ 32 passes over the training text), AdamW (lr 2e-3, β = (0.9, 0.95), weight decay 0.1), 50 warm-up steps → cosine down to 10%, gradient clipping 1.0. Validation every 50 steps |
| Seeds | 3 for the main experiment (0, 1, 2); 2 (0, 1) for chunk lengths (2,2) and (8,4). Mean ± std |
| Quality metric | Validation loss (nats / character). The vanilla Transformer starts to overfit partway, so both the **best validation loss** (minimum over the evaluations every 50 steps; slightly optimistic because it is selected on the validation data) and the final value are reported |
| Speed | CPU, PyTorch 2.16.0+cpu, 4 threads, measured with the training jobs stopped. Random prompt tokens. Only the time to generate 64 tokens greedily after the prefill is measured (prefill excluded). Mean ± std of 5 runs |
| Memory | Elements of the KV tensors held after generation × 4 bytes (global) + the peak KV of the local decoders. The formula is `kv_elements_formula()` |

## 5. Results

### 5.1 Learning curves and quality

![Validation loss curves](../img/photon_learning_curves_en.png)

| Model | Parameters | Best validation loss | Final validation loss | Best PPL (characters) |
|---|---|---|---|---|
| Vanilla Transformer | 1,376,512 | 1.640 ± 0.016 | 1.997 ± 0.055 | 5.15 |
| Block Transformer (simplified) | 1,417,600 | 1.617 ± 0.012 | 1.621 ± 0.013 | 5.04 |
| PHOTON (simplified, α = 0) | 1,516,544 | 2.549 ± 0.011 | 2.550 ± 0.009 | 12.79 |

- PHOTON is 0.91 nats / character worse than the vanilla Transformer in best validation loss (PPL 5.15 → 12.79). Block Transformer is about the same as vanilla.
- The vanilla Transformer's validation loss rises from around step 450–500 (overfitting the small corpus). Block and PHOTON keep improving until step 800.
- Generation samples (seed 0, greedy, 96 characters after the first 64 characters of a validation window): vanilla gives `l betweents the divider by from slightly adding positional information to the embedding vectors.`; Block repeats `lled of the same the same the model …`; PHOTON produced only spaces (HierGen) or spaces and `-` (RecGen).

### 5.2 KV cache memory (formula and measurement)

![KV cache memory](../img/photon_kv_memory_en.png)

| Context (prompt + 64 generated) | Vanilla | Block | PHOTON HierGen | PHOTON RecGen |
|---|---|---|---|---|
| 320 | 2,560 KiB | 340 KiB | 210 KiB | 50 KiB |
| 1,088 | 8,704 KiB | 1,108 KiB | 690 KiB | 146 KiB |
| 4,160 | 33,280 KiB | 4,180 KiB | 2,610 KiB | 530 KiB |
| 8,256 | 66,048 KiB | 8,276 KiB | 5,170 KiB | 1,042 KiB |
| Reduction vs. vanilla (8,256) | 1 | 8.0× | 12.8× | 63.4× |

- At every point, the measurement (elements of the tensors actually held) equals the formula (all 28 points for B = 1 and B = 8; also checked by `test_kv_memory_formula_matches_measured`).
- The ratios follow from layer counts × compression: vanilla holds 8 layers × T, HierGen 2 layers × T/4 + 2 layers × T/16, RecGen 2 layers × T/16 plus a constant local part. For long contexts they approach 12.8× and 64×.

### 5.3 CPU decode throughput

![Decode throughput](../img/photon_throughput_en.png)

B = 1 (tokens / s, mean ± std of 5 runs):

| Prompt length | Vanilla | Block | PHOTON HierGen | PHOTON RecGen |
|---|---|---|---|---|
| 256 | 662 ± 129 | 1,209 ± 97 | 1,637 ± 193 | 2,125 ± 84 |
| 1,024 | 518 ± 131 | 1,210 ± 31 | 1,783 ± 86 | 2,127 ± 87 |
| 4,096 | 276 ± 34 | 857 ± 152 | 1,569 ± 299 | 2,093 ± 85 |
| 8,192 | 167 ± 27 | 853 ± 142 | 1,626 ± 94 | 1,865 ± 398 |

B = 8:

| Prompt length | Vanilla | Block | PHOTON HierGen | PHOTON RecGen |
|---|---|---|---|---|
| 256 | 3,481 ± 178 | 6,877 ± 1,379 | 10,977 ± 604 | 11,826 ± 2,631 |
| 1,024 | 1,238 ± 98 | 6,987 ± 367 | 11,150 ± 348 | 10,910 ± 1,925 |
| 4,096 | 359 ± 46 | 5,122 ± 369 | 7,581 ± 696 | 13,075 ± 834 |

- The vanilla Transformer slows down as the context grows (662 → 167 at B = 1). PHOTON RecGen stays roughly flat, so its advantage grows from 3.2× (256) to 11.2× (8,192); 36× at B = 8 and 4,096.
- PHOTON is faster even at short contexts because it runs fewer layers per token (vanilla: 8 layers; PHOTON: mostly the 2-layer local decoder, with the upper levels running once per 4–16 tokens). This is not the GPU memory-bandwidth effect.
- RecGen / HierGen is 1.15–1.33× at B = 1 and 0.98–1.72× at B = 8. The spread is large; the difference is clear only at B = 8 and 4,096.

### 5.4 Sensitivity to the chunk lengths (C1, C2)

![Chunk-length sensitivity](../img/photon_chunk_sensitivity_en.png)

| (C1, C2) | Seeds | Parameters | Best validation loss | KV (T = 4,096, RecGen) | KV (same, HierGen) | Speed (B = 1, P = 1,024, RecGen, seed 0, 3 runs) |
|---|---|---|---|---|---|---|
| (2, 2) | 2 | 1,491,712 | 2.532 ± 0.077 | 2,054 KiB | 6,150 KiB | 1,408 ± 204 |
| (4, 4) | 3 | 1,516,544 | 2.549 ± 0.011 | 522 KiB | 2,570 KiB | 2,293 ± 33 |
| (8, 4) | 2 | 1,512,576 | 2.074 ± 0.007 | 274 KiB | 1,298 KiB | 2,543 ± 200 |

(For reference, KV at T = 4,096 is 32,768 KiB for vanilla and 4,116 KiB for Block.)

- The efficiency direction (smaller chunks → more KV, slower) matches Table 6 of the paper.
- For quality, the difference between (2,2) and (4,4) is within the seed-to-seed spread. (8,4) is much better (2.07).

### 5.5 RecGen vs. HierGen and the recursive-loss weight α

![RecGen vs. HierGen](../img/photon_recgen_en.png)

(C1, C2) = (4, 4), 3 seeds each. NLL: the first 64 characters of each of the 44 validation windows are the prompt and the remaining 192 are given as forced tokens. Agreement: fraction of identical characters between HierGen and RecGen when generating 64 characters greedily from 16 windows.

| Setting | Validation loss (teacher forcing) | L_rec (1 − cos) | NLL HierGen | NLL RecGen | Greedy agreement | Mean cosine between positions of X^(1) | NLL increase when the global context is swapped |
|---|---|---|---|---|---|---|---|
| α = 0 | 2.550 ± 0.009 | 1.011 ± 0.065 | 2.563 ± 0.012 | 2.770 ± 0.109 | 0.516 ± 0.045 | 0.843 ± 0.151 | +0.044 ± 0.024 |
| α = 0.3 | 2.568 ± 0.005 | 0.000026 | 2.582 ± 0.004 | 2.582 ± 0.004 | 1.000 | 1.000 | ±0.000 |
| α = 0.3, stop-grad target | 2.565 ± 0.015 | 0.116 ± 0.170 | 2.577 ± 0.014 | 2.579 ± 0.009 | 0.997 ± 0.005 | 0.915 ± 0.082 | +0.010 ± 0.017 |

- With α = 0 there is no recursive consistency (L_rec ≈ 1). RecGen does not match HierGen (52% agreement) and its NLL is 0.21 worse. This is what the theory predicts: Theorem B.6 needs consistency.
- With α = 0.3 (no stop-gradient on the target), L_rec goes to almost 0 and RecGen = HierGen. A diagnostic shows, however, that the encoder-side X^(1) collapsed to nearly the same vector at every position (cosine 1.000), and swapping the top-level input with another sequence's does not change the NLL. The global context carries no information, so the agreement is trivial.
- Stopping the gradient on the target (not described in the paper; added here for comparison) weakens the collapse (cosine 0.915), and RecGen and HierGen nearly agree (99.7%). L_rec varies a lot between seeds (0.037, 0.312, 0.0004).
- In every setting the global context contributes little (swapping it costs at most +0.04 nats). In this small character-level setting, PHOTON's predictions are decided almost entirely by the local decoder (a 4-character window).

## 6. Comparison with the paper's claims

| Paper's claim / trend | This experiment (small, CPU, characters) | Verdict |
|---|---|---|
| Much smaller KV memory than vanilla (PF 8.1–10.0×, DE 10.0–13.1×) | HierGen 12.8×, RecGen 63.4× smaller (context 8,256). Measured = formula | **Consistent** in direction (the ratio is set by layer counts and chunk lengths, so comparing it with the paper's numbers means little) |
| Much higher throughput (32.3–45.2×, GPU) | On CPU, RecGen is 3.2–11.2× faster (B = 1), up to 36× (B = 8, 4,096). The gap widens with context | **Consistent in direction**, but part of the reason is "fewer layers per token", not the paper's premise (memory bandwidth) |
| Lower quality than vanilla (600M: PPL 22.38 → 29.91, +0.29 nats / token) | +0.91 nats / character (PPL 5.15 → 12.79) | **Consistent in direction, much larger gap** |
| Dominates Block Transformer on the TPM–quality Pareto frontier | PHOTON beats Block on memory and speed, but Block is far better in quality (1.62 vs 2.55). Neither dominates | **Not consistent** (PHOTON's advantage is not confirmed in this setting) |
| RecGen gives 2.2–2.3× the throughput of HierGen and less memory (Table 4) | Speed 0.98–1.72× (mostly 1.1–1.3×), KV about 5× smaller | Memory consistent; the speed gain is smaller than in the paper |
| RecGen = HierGen under recursive consistency (Theorem B.6) | A test confirms that identical top-level inputs give identical outputs. After training: no match at α = 0, match at α > 0 | **Consistent** (but the match at α = 0.3 is trivial, caused by collapse) |
| The recursive loss converges to a small positive value (0.074 at α = 0.3, Table 3) | ≈ 0 without stop-gradient (collapse); 0.116 ± 0.170 with it | Not consistent (collapse happened) |
| The recursive loss decreases even with α = 0 (Appendix C.3) | L_rec stays ≈ 1.0 at α = 0 | Not consistent |
| Smaller chunks improve quality and reduce efficiency (Table 6) | Efficiency drops (consistent). Quality: (2,2) and (4,4) within noise, (8,4) best | Efficiency consistent, quality not |

**Hypotheses for the mismatches** (none of them tested):

1. **Interpretation in simplification 5**: tokens in different level-1 chunks of the same meta-context (16 characters) cannot see each other. At the character level words straddle 4-character chunks, so this constraint may hurt quality a lot, and the larger local window of (8,4) (8 characters) may be what helps. If the paper's implementation feeds real tokens back into the level-2 decoder within a meta-context, results could differ.
2. **Scale and tokenization**: 16 subword tokens in the paper span several words; 16 characters here span 2–3 words. The compression is relatively much harder.
3. **Amount of training**: with 800 steps, the model may have settled on a solution that lowers the loss with the local decoder alone before the global path (encoder → top level → decoder) develops (swapping the global context barely changes the NLL).
4. **Collapse of the recursive loss**: without a stop-gradient on the target, both the encoder and the decoder can move to the same constant vector and make L_rec zero. I could not find in the text how the paper avoids this.

## 7. Limitations

- The scale is 2–3 orders of magnitude smaller than the paper's, and the corpus is small (about 115,000 characters of documentation, modeled per character). The validation text comes from the same repository's documents, so its style is close to the training text.
- CPU speed depends heavily on the Python loop and on the number of small matrix calls. The setting the paper assumes, where GPU memory bandwidth is the bottleneck, is not reproduced here.
- Simplifications 5 and 6 are interpretations that I could not check against Figures 1–2. The flow of information may differ from the paper's implementation. Changing simplification 5 changed the quality a lot (GPU version, one seed; see simplification 5), so the "PHOTON quality deficit" in this CPU version includes the effect of my interpretation, not only of the paper's method.
- The paper's quality evaluation (WikiText, HellaSwag, SciQ, ARC-Easy) and self-consistency (§3.3) are not done here.
- Three seeds for the main experiment and two for the chunk-length sensitivity. Standard deviations are estimated from few seeds.

## 8. How to reproduce

The documents used as training data were edited after the measurements. To run on the same corpus as the tables above, first restore them to the version that was measured
(confirmed: the SHA-256 of the five files joined together starts with `975fe7ad49cd`).

```bash
git checkout 4af533a -- README.en.md docs/en/architecture.md docs/en/ml_fundamentals.md docs/en/onboarding.md docs/en/tutorial.md
# restore them after the experiment
git checkout HEAD -- README.en.md docs/en/architecture.md docs/en/ml_fundamentals.md docs/en/onboarding.md docs/en/tutorial.md
```

```bash
# tests (tens of seconds)
python -m pytest tests/test_photon.py -q

# the whole comparison (about 1.5–2 hours on a CPU). Weights go to checkpoints/photon/ (already in .gitignore)
python scripts/photon_compare.py all

# splitting the training into parallel jobs (example)
python scripts/photon_compare.py train --kind vanilla --seeds 0 1 2 --threads 3
python scripts/photon_compare.py train --kind block   --seeds 0 1 2 --threads 3
python scripts/photon_compare.py train --kind photon  --seeds 0 1 2 --threads 3
python scripts/photon_compare.py train --kind photon  --seeds 0 1 2 --alpha 0.3 --threads 3
python scripts/photon_compare.py train --kind photon  --seeds 0 1 2 --alpha 0.3 --rec_stop_grad --threads 3
python scripts/photon_compare.py train --kind photon  --seeds 0 1 --c1 2 --c2 2 --threads 3
python scripts/photon_compare.py train --kind photon  --seeds 0 1 --c1 8 --c2 4 --threads 3
python scripts/photon_compare.py bench --threads 4     # stop other heavy jobs first
python scripts/photon_compare.py report                # writes docs/data/photon_results.json and docs/img/photon_*.png
```
