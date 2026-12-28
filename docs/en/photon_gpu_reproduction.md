🌐 **English** | [日本語](../photon_gpu_reproduction.md)

# A Simplified GPU Reproduction of PHOTON (WikiText-103, ~10M parameters)

This continues the [small-scale CPU reproduction](photon_reproduction.md) (~1.4M parameters, 115K characters of this repository's documents).
The same implementation ([`papers/photon.py`](../../papers/photon.py)) was run on a GPU with a larger corpus, larger models and a longer context.

> **This is a simplified version.** About 10M parameters. The experiments were done in three runs.
> - **First run** (sections 1–3.5): 7 models × **one seed** × 3,000 steps (about 49M bytes, 9% of the training data). About 1 hour of GPU time.
> - **Second run** ([section 3.6](#36-additional-experiment-second-run-generation-speed-and-kv-for-g2-input--x1-3-seeds--4000-steps)): the 4 main models (vanilla, Block, PHOTON default, PHOTON G(2) input = X(1)) × **3 seeds** × 4,000 steps (about 65.5M bytes, 12% of the training data), plus generation (HierGen / RecGen), speed and KV for the G(2) input = X(1) variant. About 2 h 10 min of GPU time (117 min of training + about 7 min of measurement + tests).
> - **Third run** ([section 3.7](#37-additional-experiment-third-run-fixes-for-recgen-and-training-to-convergence)): 4 candidate fixes for RecGen of the G(2) input = X(1) variant (4,000 steps, **one seed**), and the 4 main models + the fixed variant trained with an early-stopping rule for up to 13,250 steps (about 217M bytes, 40% of the training data; **one seed**), a matched-training-FLOPs comparison, and generation, speed and KV of those models. GPU time about 3 h 22 min (+ GPU tests).
>
> This does not reproduce the paper's numbers (0.6B–1.2B parameters, the Pile, NVIDIA H200). The question was whether the mismatches found in the CPU version change when the model is ~7× larger and the corpus ~4,700× larger.

- Experiment script: [`scripts/photon_gpu.py`](../../scripts/photon_gpu.py)
- Tests: [`tests/test_photon_gpu.py`](../../tests/test_photon_gpu.py) (GPU tests are skipped automatically without CUDA)
- Numbers: [`docs/data/photon_gpu_results.json`](../data/photon_gpu_results.json)
- Summary of the paper, the paper ↔ code mapping and the list of simplifications: sections 1–3 of the [CPU document](photon_reproduction.md) (not repeated here)

## 0. Summary

| Question | Result (first run, one seed, unless noted) |
|---|---|
| Is PHOTON worse than Block Transformer (CPU mismatch 1)? | **Still worse, and the gap grew.** Test 3.281 bits/byte vs. 1.788 (vanilla Transformer: 1.604). In the second run (3 seeds, 4,000 steps): 3.216 ± 0.007 vs. 1.734 ± 0.011 (vanilla 1.565 ± 0.048) |
| Is the cause the inferred detail of the implementation (simplification 5)? | **Mostly, it seems.** Feeding the level-2 decoder "the encoder state of the previous level-1 chunk" improves it to 1.872, close to Block (1.788). In the second run (3 seeds) it is 1.827 ± 0.002; the gap to Block (1.734 ± 0.011), 0.093, is larger than the seed spread (Block is still better) |
| With that variant, do the memory/speed advantages remain while keeping the quality? (second run) | **Yes with HierGen; with RecGen the quality breaks down.** HierGen gives the same output as teacher forcing (identical NLL); its KV is 1/12.8 of vanilla and 1/1.6 of Block, and decoding is 1.5–1.7× faster than Block (B = 16 and 64, P = 8,192). RecGen cuts KV to 1/63 of vanilla, but the NLL degrades from 1.29 to 3.86 nats/byte (worse than the default variant's RecGen, 2.60) |
| Collapse of the reconstruction loss (CPU mismatch 2) | **Happened again.** With α = 0.3, L_rec went to about 0.000006 and the encoder-side states became the same vector at every position (cosine 1.000). Swapping the global context does not change the NLL |
| Measured KV cache = formula | **Matched at all 36 points** (GPU, bf16). In the second run, matched at all 62 points (7 generation procedures in total) × 3 processes |
| GPU decode speed | In the first and second runs, RecGen > HierGen > Block > vanilla in every measurement (in the third run, the order among PHOTON procedures changed from process to process; PHOTON > Block > vanilla held at the main points). However, **B = 1 is bound by kernel-launch overhead from Python**, and re-measuring the same setting changed values by up to 3×. The size of the ratios is not reliable |
| Chunk-length sensitivity | The efficiency direction (smaller chunks → larger KV) matches the paper. Quality was best at (8,4), the opposite of the paper's Table 6 (smaller chunks are better). But (8,4) did not use the global context |
| Can RecGen of the G(2) input = X(1) variant be fixed? (third run) | **The paper-style RecGen could not be fixed.** α = 0.3 with a stopped target gradient: 3.73 → 3.48 nats/byte (HierGen 1.31). Feeding X̂^(1) as the input already during training removes the mismatch, but quality falls to the default's level (about 3.3 bits/byte). Instead, a variant that runs the level-1 encoder only inside the meta-context (my own idea, not in the paper) **keeps the global KV equal to RecGen (1/62 of vanilla) while its generation matches teacher forcing**, and keeps the quality |
| Does training to convergence change things? (third run, one seed) | **The cap (11,000 steps + decay) was reached before the convergence rule (improvement below 0.5% over the last 10%) was met** (only default met the rule, at step 3,250, but in a control run without the rule it kept improving). Even after 200M bytes the ranking was the same and the gap to Block did not narrow (test: vanilla 1.357, Block 1.538, fix 1.634, G(2) input = X(1) 1.646, default 3.303; default reaches 3.092 in the control run without the rule). With matched training FLOPs, PHOTON never beat Block |

We make no claims such as "beats PHOTON" or "world first".

## 1. What was done

| Item | CPU version | GPU version (this document) |
|---|---|---|
| Corpus | 114,870 characters of this repository's English docs | WikiText-103 raw (540,568,191 training bytes) |
| Unit | characters (vocab 248) | UTF-8 bytes (vocab 256) |
| Evaluation | last 10% of the same documents | separate files (`wiki.valid.raw` 1,146,846 bytes, `wiki.test.raw` 1,290,590 bytes) |
| Model | width 128, ~1.4M | width 320, 5 heads, SwiGLU 864, ~10M |
| Context length | 256 | 1,024 |
| Training | 800 steps × 16 sequences (CPU, fp32) | 3,000 steps × 16 sequences (GPU, bf16 autocast) |
| Seeds | 3 (2 for chunk lengths) | **1** |
| Hardware | 4 CPU threads | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), PyTorch 2.6.0+cu124, Windows |

### 1.1 Corpus source and license

- **WikiText-103 (raw)**: Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher, *Pointer Sentinel Mixture Models*, arXiv:1609.07843 (2016).
  Built from English Wikipedia articles; license **CC BY-SA 3.0** (following the license of Wikipedia text).
- Source: `https://wikitext.smerity.com/wikitext-103-raw-v1.zip` (a public file, no authentication). SHA-256 of the zip: `91c00ae287f0…`.
  The Parquet version on Hugging Face was downloaded first, but in this environment the DLL of the Parquet library (pyarrow) was blocked by an application control policy, so it was not used and the public zip above was used instead.
- **The data itself is not committed.** SHA-256 of the extracted files (first 12 hex digits): train `654bc8001912`, valid `4cd0f6876d07`, test `173c87a53759` (full values in the JSON).
- Validation during training uses the first 128 windows of `wiki.valid.raw` (131,072 bytes); the final evaluation uses all of `wiki.valid.raw` and all of `wiki.test.raw` (non-overlapping 1,024-byte windows).

### 1.2 Models and training

| Item | Value |
|---|---|
| Layers (same ratio as the paper's 600M: 16 / 8+8 / 4+4+4+4) | vanilla 8 / Block 4+4 (block length 4) / PHOTON 2+2+2+2 (C1 = C2 = 4, R = 2) |
| Parameters (measured) | vanilla 10,081,920 / Block 10,308,160 (+2.2%) / PHOTON 10,924,160 (+8.4%). (2,2) 10,739,840, (8,4) 10,913,920 |
| Optimization | AdamW (lr 1.5e-3, β = (0.9, 0.95), weight decay 0.1), warmup 100 → cosine to 10%, gradient clip 1.0, bf16 autocast |
| Amount | 3,000 steps × 16 sequences × 1,024 bytes = 49,152,000 bytes (9.1% of the training data, less than one epoch) |
| Budget | Same number of steps and tokens for all models. Training FLOPs are not matched (the paper matches them) |
| Checkpoints | Saved every 500 steps; an interrupted run resumes to the identical result (test `test_resume_after_interruption_gives_identical_result`) |

### 1.3 The 7 runs (one seed each, 47.3 minutes in total)

| Name | What | Training time | Peak training memory |
|---|---|---|---|
| vanilla | vanilla Transformer | 9.0 min | 2.99 GiB |
| block | Block Transformer (simplified) | 7.3 min | 2.54 GiB |
| photon (4,4) α=0 | PHOTON (simplified), default | 6.1 min | 2.29 GiB |
| photon α=0.3 | reconstruction-loss weight 0.3 (inferred detail 1) | 6.3 min | 2.29 GiB |
| photon G(2) input = X(1) | different reading of the level-2 decoder input (inferred detail 2, section 2) | 4.9 min | 1.94 GiB |
| photon (8,4) | chunk lengths | 4.9 min | 1.82 GiB |
| photon (2,2) | chunk lengths | 8.8 min | 3.21 GiB |

## 2. Inferred details that were varied (only two)

Because this is a simplified run, only two of the inferred details listed in the CPU document (R, handling inside the meta-context, the shift position, the reconstruction-loss weight) were varied.

1. **Reconstruction-loss weight α**: 0 (default) and 0.3 (the value the paper's Appendix C.1 reports as best for downstream accuracy). The target's gradient is not stopped (to re-check, at a larger scale, the setting that collapsed in the CPU version).
2. **Input of the level-2 decoder G^(2)** (simplification 5 of the CPU version): by default it "feeds back its own output X̂^(1)", so inside a meta-context (16 bytes) the real tokens of different level-1 chunks (4 bytes) cannot see each other.
   For comparison, a variant that feeds back "the **encoder-side state X^(1)** of the previous level-1 chunk" (`dec2_input="enc"`) was added. It stays causal (test `test_dec2_enc_is_causal_and_differs_from_self`), and the real tokens of the previous chunk in the same meta-context reach the next chunk (test `test_dec2_enc_lets_previous_chunk_in_same_meta_context_reach`).
   In the first run this variant supported training and teacher-forced evaluation only. **In the second run, generation (HierGen / RecGen) was implemented, and speed, KV and generation quality were measured** ([section 3.6](#36-additional-experiment-second-run-generation-speed-and-kv-for-g2-input--x1-3-seeds--4000-steps)). Which reading is closer to the paper's implementation is unknown, because it could not be checked against the paper's Figures 1 and 2.

R and the shift position are **not verified**.

## 3. Results

### 3.1 Quality and learning curves

![Validation learning curves](../img/en/photon_gpu_learning_curves.png)

| Model | Parameters | Validation (full) | Test (full) | Gap to vanilla (test) |
|---|---|---|---|---|
| Vanilla Transformer | 10,081,920 | 1.588 | 1.604 | — |
| Block Transformer (simplified) | 10,308,160 | 1.761 | 1.788 | +0.184 |
| PHOTON (simplified, α = 0) | 10,924,160 | 3.264 | 3.281 | +1.677 |
| PHOTON α = 0.3 | 10,924,160 | 3.371 | 3.386 | +1.782 |
| PHOTON G(2) input = X(1) | 10,924,160 | 1.840 | 1.872 | +0.268 |

Units: bits / byte (nats / byte ÷ ln 2). One seed, so no error bars.

- At 3,000 steps the vanilla, Block and G(2) input = X(1) runs are still improving (the curves have not flattened). The default PHOTON and α = 0.3 improve only slowly after step 200 (default: 3.52 at step 200 → 3.29 at step 3,000; vanilla: 2.56 → 1.60).
- The default PHOTON is +1.677 bits/byte (+1.16 nats/byte) worse than vanilla, a larger gap than in the CPU version (+0.91 nats/char). The gap to Block also grew (CPU 0.93 nats/char → 1.49 bits/byte = 1.03 nats/byte).
- Changing only the level-2 decoder input moves it from 3.281 to 1.872. With the same parameter count and training amount, most of the gap is explained by this one place.
- Samples (greedy, 192 bytes after the first 128 bytes of the validation data): vanilla `. The species is a species of the species , and …`, Block `, and the state of the species of the state …`, the default PHOTON repeats `the the the and the the the …` under HierGen and `the the thee se the the thee se …` under RecGen.

### 3.2 KV cache (measured = formula)

![KV cache memory](../img/en/photon_gpu_kv_memory.png)

KV held after generating 128 tokens with B = 1 (bf16 = 2 bytes / element; global + peak local):

| Context (prompt + 128) | Vanilla | Block | PHOTON HierGen | PHOTON RecGen |
|---|---|---|---|---|
| 640 | 6,400 KiB | 800 KiB | 500 KiB | 100 KiB |
| 2,176 | 21,760 KiB | 2,720 KiB | 1,700 KiB | 340 KiB |
| 8,320 | 83,200 KiB | 10,400 KiB | 6,500 KiB | 1,300 KiB |
| Ratio to vanilla (8,320) | 1 | 1/8.0 | 1/12.8 | 1/64.0 |

- **At all 36 points** (B = 1, 16, 64 × prompts 512, 2,048, 8,192 × 4 variants) **the measured element count matched the formula `kv_elements_formula()`** (GPU, bf16; also checked by test `test_cuda_bf16_kv_formula_matches_measured_and_timing_is_synced`).
- The ratios are set by the number of layers and the compression rates only, so they are the same as in the CPU version (approaching 8 / 12.8 / 64×).

### 3.3 GPU decode speed

![Decode throughput](../img/en/photon_gpu_throughput.png)

Method: bf16 inference, random prompts, timing only the greedy generation of 128 tokens after prefill (prefill excluded). `torch.cuda.synchronize()` is called before reading the clock (`_now()` in `papers/photon.py`), and two warm-up runs (a short input, then an input of the same size) precede the measurement. Mean ± std of 3 runs.

Tokens / s:

| B | Prompt | Vanilla | Block | PHOTON HierGen | PHOTON RecGen | RecGen / vanilla |
|---|---|---|---|---|---|---|
| 1 | 512 | 153 ± 5 | 240 ± 20 | 327 ± 18 | 389 ± 42 | 2.5× |
| 1 | 2,048 | 150 ± 4 | 220 ± 5 | 367 ± 6 | 439 ± 30 | 2.9× |
| 1 | 8,192 | 161 ± 5 | 242 ± 8 | 363 ± 18 | 402 ± 27 | 2.5× |
| 16 | 512 | 2,549 ± 7 | 3,741 ± 327 | 5,971 ± 217 | 6,905 ± 160 | 2.7× |
| 16 | 2,048 | 2,137 ± 33 | 3,796 ± 149 | 5,779 ± 294 | 6,781 ± 141 | 3.2× |
| 16 | 8,192 | 627 ± 3 | 3,889 ± 223 | 5,568 ± 432 | 7,086 ± 504 | 11.3× |
| 64 | 512 | 7,699 ± 166 | 14,905 ± 1,185 | 24,439 ± 226 | 28,981 ± 348 | 3.8× |
| 64 | 2,048 | 2,465 ± 10 | 14,849 ± 236 | 21,583 ± 708 | 26,487 ± 439 | 10.7× |
| 64 | 8,192 | 79 ± 0.2 (*) | 5,007 ± 287 | 7,656 ± 644 | 12,680 ± 187 | (*) |

(*) For the vanilla Transformer at B = 64 and 8,192, the peak memory increase during measurement was 14.4 GiB, exceeding the GPU's 8 GB. The Windows driver spilled into shared (system) memory, so this value cannot be used for speed comparisons (it is close to "does not fit in memory").

- **With B = 1, no model depends much on the context length.** The per-token work is small, and issuing commands from Python to the GPU is the bottleneck (not memory bandwidth, which is the paper's premise). PHOTON is faster because fewer layers run per token (vanilla 8 layers; PHOTON mostly the 2-layer local decoder).
- **With large B and long contexts, only the vanilla Transformer slows down a lot** (B = 16: 2,549 → 627; B = 64: 7,699 → 2,465). This is the regime where reading the KV cache is the bottleneck, and the direction matches the paper's claim.
- RecGen / HierGen is 1.11–1.27× (1.66× only at B = 64, 8,192), smaller than the paper's Table 4 (2.2–2.3×).
- **Speed is poorly reproducible**: re-measuring P = 2,048 in a separate process after the benchmark gave vanilla B = 1 150 → 48, B = 16 2,137 → 730, and RecGen (4,4) B = 1 439 → 204–208 (`speed_recheck` in the JSON). We think the CPU clock or power state of the laptop changed, but the cause was not verified. **The ranking (RecGen > HierGen > Block > vanilla) was the same in every measurement, but the ratios can vary by 2–3×.**

### 3.4 Chunk-length (C1, C2) sensitivity

![Chunk-length sensitivity](../img/en/photon_gpu_chunk_sensitivity.png)

| (C1, C2) | Parameters | Test (bits/byte) | KV (T = 8,192, RecGen) | KV (same, HierGen) | Speed B = 1 (RecGen, P = 2,048) | Speed B = 16 | NLL increase when the global context is swapped |
|---|---|---|---|---|---|---|---|
| (2, 2) | 10,739,840 | 3.162 | 5,128 KiB | 15,368 KiB | 168 ± 5 | 2,704 ± 105 | +1.636 |
| (4, 4) | 10,924,160 | 3.281 | 1,293 KiB | 6,413 KiB | 216 ± 26 | 3,620 ± 76 | +0.212 |
| (8, 4) | 10,913,920 | 2.700 | 663 KiB | 3,223 KiB | 236 ± 25 | 2,540 ± 108 | ±0.000 |

(Reference: KV at T = 8,192 is 81,920 KiB for vanilla and 10,265 KiB for Block. Compare speeds only within this table. The (4,4) B = 1 value is 216 here rather than 439 as in section 3.3 because of the speed variability described above.)

- The efficiency direction (smaller chunks → larger KV, slower at B = 1) matches the paper's Table 6. At B = 16, (8,4) was slower than (4,4), so it was not monotonic.
- Quality was best at (8,4), the opposite of the paper (smaller chunks are better). However, (8,4) **does not use the global context at all** (swapping it does not change the NLL; the encoder-side states have collapsed, cosine 0.994). (8,4) is probably better because the local decoder's window grows to 8 bytes (same trend as the CPU version).
- (2,2) uses the global context the most (+1.64 nats), yet its quality is about the same as (4,4).

### 3.5 Reconstruction loss, RecGen vs. HierGen

![Reconstruction loss over training](../img/en/photon_gpu_reconstruction.png)

L_rec is measured on the full validation set (bf16 autocast); the rest on 1,024-byte validation windows (fp32), with 16 windows for the cosine and the swap test. NLL (nats / byte) uses the first 128 bytes of 32 windows as the prompt and the next 384 bytes as forced tokens. Agreement is the fraction of identical bytes between HierGen and RecGen when greedily generating 128 bytes from 16 windows.

| Setting | L_rec (1 − cos, full validation) | Mean cosine between X^(1) positions | NLL increase when the global context is swapped | NLL HierGen | NLL RecGen | Greedy agreement |
|---|---|---|---|---|---|---|
| (4,4) α = 0 | 1.043 | 0.297 | +0.212 | 2.314 | 2.430 | 0.778 |
| (4,4) α = 0.3 | 0.000006 | 1.000 | ±0.000 | 2.391 | 2.391 | 1.000 |
| (4,4) G(2) input = X(1) | 0.912 | 0.075 | +0.802 | (measured in the second run, section 3.6) | | |
| (2,2) α = 0 | 0.993 | 0.231 | +1.636 | 2.217 | 3.530 | 0.167 |
| (8,4) α = 0 | 0.966 | 0.994 | ±0.000 | 1.917 | 1.917 | 1.000 |
| Reference: Block | — | — | +3.050 | — | — | — |

- **The α = 0.3 collapse also happened at the larger scale.** L_rec dropped to 0 by step 200 and the encoder-side states became the same vector at every position. Since the global context carries no information, the RecGen/HierGen agreement (1.000) is trivial. Quality is also worse than α = 0 (3.386 vs. 3.281).
- With α = 0 there is no recursive consistency (L_rec ≈ 1); RecGen's NLL is 0.12 worse than HierGen's, with 78% agreement. For (2,2) the NLL gap grows to 1.31 (the more the model relies on the global context, the more RecGen's approximation error matters).
- Difference from the CPU version: for (4,4) α = 0, the contribution of the global context grew from +0.04 to +0.21 nats. With a larger scale and corpus, the upper level is used a little. It is still far smaller than Block's global path (+3.05).

### 3.6 Additional experiment (second run): generation, speed and KV for G(2) input = X(1); 3 seeds × 4,000 steps

This checks the two questions left by the first run: "when the G(2) input = X(1) variant generates, do the memory/speed advantages remain?" and "is the one-seed gap just chance?".
The 4 main models were retrained from scratch with **3 seeds (0, 1, 2) × 4,000 steps** (16 sequences × 1,024 bytes, 65,536,000 bytes in total). Other settings are as in section 1.2 (the cosine learning-rate schedule is re-drawn for 4,000 steps). Training took 117 minutes in total.

#### 3.6.1 Generation procedures for the G(2) input = X(1) variant (how faithful to the paper)

| Procedure | What it does | Relation to the paper |
|---|---|---|
| HierGen | Re-encodes each generated level-1 chunk (4 bytes) with the level-1 encoder and feeds its X^(1) back to the level-2 decoder G^(2), one step at a time. Updates the top level once per meta-context (16 bytes) | Same frame as the paper's HierGen (Definition B.2: re-encode generated tokens bottom-up). Feeding X^(1) to G^(2) is our reading |
| RecGen | After the prefill, **discards the level-1 encoder KV** (as in the paper's Definition B.3). Since X^(1) is not available, G^(2) gets its own output X̂^(1), and the top level is updated from a summary of X̂^(1) | Discarding the KV and updating the top level from the reconstruction follow the paper. Replacing X^(1) with X̂^(1) is our inference, assuming the paper's recursive consistency (X̂^(1) = X^(1)). **G^(2) gets a different input than in training** |
| rec_win | Like RecGen, discards the global level-1 KV, but runs the level-1 encoder **only within the current meta-context** (at most 3 chunks) and feeds that X^(1) to G^(2) | **Not in the paper**; our addition. Bounded KV, but different from the training-time X^(1) (which sees the full context) |

- The paper's Appendix B says that "HierGen and RecGen run the same top-down decoder stack and differ only in how the next top-level input is built". In this variant's HierGen the decoder depends on the encoder-side X^(1), so **it seems not to fit that statement as is**. The default reading (feeding back X̂^(1)) does fit it. Which reading is the paper's implementation remains unknown.
- Tests (`tests/test_photon_gpu.py`): HierGen logits match teacher forcing (prompt lengths 0, 3, 4, 13, 16, 32, around level-1 chunk and meta-context boundaries, max difference ≤ 1e-5); free greedy generation re-fed through teacher forcing gives the same argmax; RecGen / rec_win hold no level-1 encoder KV and their local KV does not depend on the context length; measured KV = formula. rec_win matches HierGen only inside the first meta-context, and RecGen departs from the second level-1 chunk (both by design). On the GPU, measured KV = formula was also checked in bf16.

#### 3.6.2 Quality over 3 seeds (full test set, bits / byte)

![Learning curves and test loss over 3 seeds](../img/en/photon_gpu_seeds.png)

| Model | Seeds | Steps | Test (mean ± std) | Range | Validation (mean ± std) | Time per run |
|---|---|---|---|---|---|---|
| Vanilla Transformer | 3 | 4,000 | 1.565 ± 0.048 | 1.522–1.617 | 1.550 ± 0.035 | 12.0–12.3 min |
| Block Transformer (simplified) | 3 | 4,000 | 1.734 ± 0.011 | 1.721–1.741 | 1.707 ± 0.010 | 10.2–10.7 min |
| PHOTON default | 3 | 4,000 | 3.216 ± 0.007 | 3.211–3.224 | 3.201 ± 0.007 | 8.1–10.6 min |
| PHOTON G(2) input = X(1) | 3 | 4,000 | 1.827 ± 0.002 | 1.825–1.828 | 1.798 ± 0.002 | 6.4–7.5 min |

- The ranking (vanilla < Block < G(2) input = X(1) < default) was the same for all 3 seeds. The gap between G(2) input = X(1) and Block (0.093) is larger than either model's seed spread (at most 0.02).
- Only the vanilla Transformer shows a large seed spread (range 0.095).
- **The learning curves have not flattened yet.** From step 3,600 to 4,000 the validation loss still fell by 0.013–0.022 (vanilla), 0.014–0.019 (Block), 0.010–0.017 (G(2) input = X(1)) and 0.003–0.005 (default) (range over 3 seeds). Training was stopped at 4,000 steps because of the GPU-time limit.
- All models improved over the first run (3,000 steps, seed 0), e.g. vanilla 1.604 → 1.522 and G(2) input = X(1) 1.872 → 1.825 (both seed 0).

#### 3.6.3 Generation quality (HierGen / RecGen / rec_win)

NLL (nats / byte, fp32) on 32 validation windows, with the first 128 bytes as the prompt and the next 384 bytes as forced tokens. Agreement is the fraction of 128 greedily generated bytes (16 windows) that equal HierGen's. Mean (range) over 3 seeds.

| Model | Teacher forcing | HierGen | RecGen | rec_win | Agreement RecGen | Agreement rec_win |
|---|---|---|---|---|---|---|
| PHOTON default | 2.265 (2.261–2.269) | 2.265 (same) | 2.604 (2.521–2.720) | — | 0.59 (0.54–0.64) | — |
| PHOTON G(2) input = X(1) | 1.287 (1.280–1.294) | 1.287 (same) | **3.865** (3.732–4.040) | 2.011 (2.010–2.013) | 0.11 (0.11–0.12) | 0.19 (0.19–0.20) |

- For both variants HierGen's logits matched teacher forcing (max difference ≤ 3.7e-5, fp32).
- **RecGen of the G(2) input = X(1) variant breaks down badly** (1.287 → 3.865). In training G^(2) receives the encoder-side X^(1), but in RecGen it receives X̂^(1). For this variant L_rec is about 0.9 (section 3.5 of the first run), so X̂^(1) is no substitute for X^(1). This is consistent with RecGen's premise (recursive consistency) not holding.
- Our rec_win (level-1 encoder within the meta-context only) gives 2.011: better than RecGen, but far from HierGen (1.287).
- Samples (greedy, seed 0, continuing the first 128 bytes of the validation data): HierGen `, and the strongest and state , and the state of the state of …`, RecGen `, anand and alitanitanitan ) ) . ) , ) …`, rec_win `, and the state ory . = = = = = = The ste state of …`.

#### 3.6.4 KV cache (measured = formula)

![KV and speed of the G(2) input = X(1) variant](../img/en/photon_gpu_enc_decode.png)

KV held after a prompt of 8,192 + 128 generated tokens, B = 1 (global + peak local, bf16).

| Procedure | KV elements | KiB | vs. vanilla | vs. Block |
|---|---|---|---|---|
| Vanilla Transformer | 42,598,400 | 83,200 | 1 | 8.0× |
| Block Transformer | 5,337,600 | 10,425 | 1/8.0 | 1 |
| PHOTON default HierGen | 3,334,400 | 6,512.5 | 1/12.8 | 1/1.6 |
| PHOTON default RecGen | 672,000 | 1,312.5 | 1/63.4 | 1/7.9 |
| G(2) input = X(1) HierGen | 3,340,800 | 6,525 | 1/12.8 | 1/1.6 |
| G(2) input = X(1) RecGen | 672,000 | 1,312.5 | 1/63.4 | 1/7.9 |
| G(2) input = X(1) rec_win | 682,240 | 1,332.5 | 1/62.4 | 1/7.8 |

- **Measured = formula at all 62 points (× 3 processes)**: 3 processes × B = 1, 16, 64 × P = 512, 2,048, 8,192 (vanilla at B = 64, P = 8,192 was not measured because it exceeded 8 GB in the first run).
- The G(2) input = X(1) HierGen has twice the default's local KV (it holds the G^(2) and G^(1) local caches at the same time: 12,800 vs. 6,400 elements), but the global KV (level-1 + level-2 encoders) dominates, so the totals are almost equal.

#### 3.6.5 Decode speed (3 separate processes)

Method: as in the first run (bf16, random prompt, only the greedy generation of 128 tokens after the prefill, `torch.cuda.synchronize()` before each timestamp, 2 warm-ups, 3 timed runs). This was repeated **in 3 separate processes** (shifting the measurement order per process); the table gives the mean and range of the per-process means. Tokens / s:

| B | P | Vanilla | Block | Default HierGen | Default RecGen | X(1) HierGen | X(1) RecGen | X(1) rec_win |
|---|---|---|---|---|---|---|---|---|
| 1 | 8,192 | 165 (151–180) | 242 (224–263) | 367 (344–402) | 431 (396–474) | 364 (329–403) | 428 (373–476) | 357 (321–400) |
| 16 | 2,048 | 2,073 (1,926–2,148) | 3,681 (3,268–3,930) | 5,667 (5,200–5,944) | 7,188 (6,736–7,480) | 5,887 (5,272–6,269) | 7,098 (6,586–7,433) | 6,133 (5,771–6,436) |
| 16 | 8,192 | 624 (618–628) | 3,770 (3,630–3,854) | 5,900 (5,539–6,605) | 6,460 (5,854–6,991) | 5,604 (5,423–5,703) | 6,666 (5,965–7,184) | 5,451 (5,265–5,573) |
| 64 | 2,048 | 2,466 (2,457–2,476) | 15,547 (15,168–16,005) | 22,930 (22,345–23,556) | 27,315 (26,227–28,690) | 22,905 (22,572–23,283) | 27,694 (27,117–28,584) | 24,236 (23,469–24,978) |
| 64 | 8,192 | (not measured) | 13,278 (12,938–13,519) | 22,039 (21,141–23,586) | 25,400 (23,657–26,276) | 22,367 (21,524–23,721) | 25,952 (25,231–27,266) | 22,947 (22,511–23,597) |

(All 62 points are in `second.genbench` of `docs/data/photon_gpu_results.json`.)

- The G(2) input = X(1) HierGen was 1.5–1.7× faster than Block (B = 16 and 64, P = 2,048 and 8,192) and 2.2× (B = 1) to 9.3× (B = 64, P = 2,048) faster than vanilla, about the same as the default HierGen.
- In these 3 processes, every per-process mean was within 17% of the 3-process mean (worst: Block at B = 1, P = 512); the "up to 3× on re-measurement" seen in the first run did not occur. As in the first run, B = 1 is bound by launch overhead from Python (independent of context length).

#### 3.6.6 Answer: once quality is recovered, do the memory/speed advantages remain?

- **Yes with HierGen** (at this scale and under this reading). The G(2) input = X(1) HierGen has the same quality as teacher forcing (test 1.827 ± 0.002 bits/byte), KV at 1/12.8 of vanilla and 1/1.6 of Block, and is 1.5–1.7× faster than Block.
- However, **Block still has better quality** (1.734 ± 0.011), so a Pareto advantage over Block (better in both quality and efficiency) cannot be claimed.
- **RecGen's large advantage (KV at 1/63 of vanilla) was not compatible with quality in this variant.** RecGen's premise, recursive consistency (X̂^(1) ≈ X^(1)), seems not to hold when training with α = 0. Combining it with α > 0 and a stopped target gradient was tried in the third run ([Section 3.7](#37-additional-experiment-third-run-fixes-for-recgen-and-training-to-convergence)).

### 3.7 Additional experiment (third run): fixes for RecGen, and training to convergence

This run addresses the two questions left by the second run: "can RecGen of the G(2) input = X(1) variant be fixed by reducing the mismatch with training?" and "do the ranking and gaps change if training continues until the curves flatten (they were not flat at 4,000 steps)?". Total GPU time: about 3 h 22 min (+ GPU tests) (breakdown in Section 3.7.5).

#### 3.7.1 Isolating why RecGen breaks down

RecGen of the G(2) input = X(1) variant differs from training in two places (Section 3.6.1):

1. **Input to G^(2)**: during training, the encoder-side X^(1) (the generated tokens passed through the level-1 encoder); in RecGen, its own output X̂^(1).
2. **Summary passed to the top level**: during training, a summary of X^(1); in RecGen, a summary of X̂^(1).

L_rec (1 − cos) is about 0.90, so X̂^(1) does not stand in for X^(1). Moreover, in RecGen **the generated tokens reach neither G^(2) nor the top level** (X̂^(1) depends only on the top-level state), so each level-1 chunk (4 bytes) does not know what was actually generated in the previous chunks. My guess is that this ("generated tokens never get back in") is the main cause, and that pulling X̂^(1) toward X^(1) alone may not be enough. I trained the following 4 variants under the same conditions as the second run (4,000 steps, cosine, seed 0) and compared them with the unfixed model (seed 0 of the second run). **None of them is described in the paper; all are my own guesses.**

| Variant | G^(2) input during training | Reconstruction loss | Aim |
|---|---|---|---|
| no fix | X^(1) | α = 0 | (seed 0 of the second run) |
| (a0) | X^(1) | α = 0.3, target (X^(1)) gradient stopped | pull X̂^(1) toward X^(1) (target gradient stopped to avoid the collapse) |
| (a1) `enc_hat_sg` | run G^(2) twice and feed the first-pass X̂^(1) as the second-pass input; **input gradient stopped** | α = 0.3, target gradient stopped | use X̂^(1) as the input already during training, as RecGen does |
| (a2) `enc_hat` | same, input gradient not stopped | same | same (stop-grad on/off comparison) |
| (b) `enc_local` | X^(1) from a level-1 encoder run **only inside each meta-context (16 bytes)**; the top-level summary also uses this X^(1) | α = 0 | if the level-1 encoder runs only inside the meta-context at generation time as well, the computation is **exactly the same** as in training (the second run's rec_win, matched from the training side) |

At generation time, (b) keeps the level-1 encoder KV only inside the current meta-context (at most 4 chunks) and drops it when the meta-context changes. The only KV left globally is that of the level-2 encoder, **the same size as RecGen**. However, because it re-encodes the generated tokens (inside the meta-context), it is **a different procedure from the paper's RecGen (which does not re-encode)**. This document calls it "local HierGen". Tests check that its logits match teacher forcing (prompt lengths 0, 3, 4, 13, 16, 32), that the level-1 states do not depend on tokens of other meta-contexts, and measured KV = formula.

#### 3.7.2 Results of the fixes (4,000 steps, seed 0)

![Fixes for RecGen](../img/en/photon_gpu_recgen_fix.png)

NLL is measured as in Section 3.6.3 (32 validation windows, prompt 128 + 384 forced bytes, nats / byte, fp32). Test is in bits / byte.

| Variant | Test | Teacher forcing | HierGen | RecGen | rec_win | L_rec | X^(1) mean cosine across positions | NLL increase when the global context is swapped | Greedy agreement (RecGen vs HierGen) |
|---|---|---|---|---|---|---|---|---|---|
| no fix | 1.825 | 1.294 | 1.294 | 3.732 | 2.010 | 0.900 | 0.081 | +0.832 | 0.11 |
| (a0) α = 0.3, target stop-grad | 1.846 | 1.310 | 1.310 | 3.476 | 1.842 | 0.505 | 0.149 | +0.817 | 0.16 |
| (a1) input X̂, input stop-grad | 3.384 | 2.390 | 2.390 | 2.390 | — | 0.00004 | 1.000 | ±0.000 | 1.00 |
| (a2) input X̂, with grad | 3.328 | 2.343 | 2.343 | 2.480 | — | 0.487 | 0.286 | +0.180 | 0.78 |
| (b) local level-1 encoder | **1.807** | **1.277** | **1.277** (local HierGen) | 3.952 | — | 0.950 | 0.067 | +0.890 | 0.15 |

- **No variant fixed the paper's RecGen (substituting X̂^(1)) while keeping quality.** (a0) did not collapse because the target gradient was stopped (L_rec 0.90 → 0.50), and RecGen improved slightly from 3.732 to 3.476, but it is far from HierGen (1.310).
- (a1) and (a2) use X̂^(1) as the input already during training, so the gap between RecGen and HierGen vanished or shrank (a1: agreement 1.00; a2: 2.343 vs 2.480). But **quality fell to the level of the default variant (Section 3.6.2, 3.2 bits/byte range)**. Since real tokens no longer reach G^(2), the model is back in the same shape as the default reading (simplification 5). In (a1), the encoder-side states collapsed (cosine 1.000, global context unused) even though both the input and the target gradients were stopped. The RecGen/HierGen agreement of (a1) is trivial.
- (a2)'s HierGen matched teacher forcing in NLL to 6 digits, but the maximum logit difference was 0.0028, larger than for the other variants (about 3e-5). I believe running G^(2) twice amplifies fp32 rounding differences, but have not verified it.
- (b) reached test 1.807, slightly better than no fix (1.825), and its teacher forcing and generation (local HierGen) agree. On the other hand, using the paper-style RecGen on the (b) model breaks down to 3.952 (the X̂^(1) substitution mismatch is the same).
- I therefore included **(b)** as the fixed variant in the training-to-convergence comparison (Section 3.7.3 onward). **Note that this does not "fix RecGen"; it builds a different generation procedure that matches training and has the same global KV size as RecGen.** With one seed, I have not checked whether the gap between (b) and no fix (0.018) is chance (the 3-seed range of the unfixed model in the second run was 0.003).

#### 3.7.3 Training to convergence: setup and early-stopping rule

Five models were trained with **one seed (seed 0)**: vanilla, Block, PHOTON default, PHOTON G(2) input = X(1), and fix (b). Because of the GPU time limit (about 4 hours in total), 2–3 seeds were not possible. The only guide to seed-to-seed variation is the spread from the second run (4,000 steps, 3 seeds).

| Item | Value |
|---|---|
| Learning rate | WSD: warmup 100 → **constant** (1.5e-3) → once decay starts, linear down to 10%. Decay length = decay-start step × 0.2 (minimum 1,000) |
| Early-stopping (start-of-decay) rule | During the constant phase, validate every 250 steps (first 256 windows of `wiki.valid.raw` = 262,144 bytes). Start decay after **2 consecutive evaluations where the relative improvement of validation loss over the last 10% of steps is below 0.5%** (checked from step 3,000; losses are averaged over 2 adjacent evaluations) |
| Cap | At most **11,000 steps** at constant LR. If the rule is not met, decay starts at 11,000 (13,250 steps in total = 217.09M bytes, 40% of the training data) |
| Other | As in Section 1.2 (batch 16 × 1,024, AdamW, bf16 autocast). Checkpoint every 500 steps (resuming gives the identical result; test `test_wsd_schedule_and_resume_gives_identical_result`) |
| Training FLOPs | Counted with `torch.utils.flop_counter` for one training step (forward + backward). Only matrix multiplications and attention (SDPA) are counted; causal attention is counted as the full matrix |

With a cosine schedule the learning rate always drops at the end, so the curve looks flat regardless; I judged it unsuitable for deciding "has it flattened?" and used WSD, which judges at a constant learning rate.

#### 3.7.4 Results: did it converge, and quality

![Training to convergence](../img/en/photon_gpu_converge.png)

| Model | Decay start (reason) | Last-10% improvement at that point | Total steps | Training FLOPs / step | Training FLOPs (total) | Training time | Validation (full) | Test (full) | Ref.: second run (4,000 steps, seed 0) test |
|---|---|---|---|---|---|---|---|---|---|
| Vanilla Transformer | 11,000 (cap) | 0.84% | 13,250 | 1.58e12 | 2.10e16 | 40.2 min | 1.352 | **1.357** | 1.522 |
| Block Transformer (simplified) | 11,000 (cap) | 0.83% | 13,250 | 7.65e11 | 1.01e16 | 32.5 min | 1.515 | **1.538** | 1.739 |
| PHOTON default | **3,250 (rule met)** | 0.40% | 4,250 | 6.22e11 | 2.64e15 | 8.6 min | 3.289 | **3.303** | 3.211 |
| PHOTON G(2) input = X(1) | 11,000 (cap) | 0.58% | 13,250 | 4.85e11 | 6.42e15 | about 22 min (*) | 1.621 | **1.646** | 1.825 |
| PHOTON fix (b), local X(1) | 11,000 (cap) | 0.80% | 13,250 | 4.76e11 | 6.30e15 | 24.6 min | 1.609 | **1.634** | 1.807 |

Bits / byte, one seed. (*) The PC went to sleep (hibernation) while G(2) input = X(1) was training, so the recorded training time is 805.7 minutes. The process simply continued after resume; removing the two sleep intervals (7,285 s and 39,773 s) from the per-evaluation times gives about 21.4 minutes (+ the final evaluation). The loss values are unaffected (the same process just continued).

- **Convergence: the 4 models that hit the cap did not meet the rule (below 0.5% over the last 10%).** At step 11,000 the improvement was 0.58–0.84%, so they were still improving. After decay, the last-10% improvement is 4.7–5.2%, but that drop comes from lowering the learning rate and does not mean convergence. **It cannot be said that they were "trained to convergence"; "trained up to 217M bytes (40% of the training data)" is accurate.**
- **Only PHOTON default met the rule** (0.40% at step 3,250), but its test of 3.303 is worse than the second run's cosine 4,000 steps (3.211 for seed 0). It may have been improving slowly rather than stopped. As a control, training default up to the cap without the rule (11,000 constant-LR steps + decay, 13,250 steps in total) brought the test loss down to **3.092** (validation 3.077), 0.211 better than the early-stopped run. Recomputing the last-10% improvement on the control curve gives 0.40% at step 3,250, 0.50% at 6,000 and 0.66% at 11,000; it fluctuated rather than kept shrinking. **The 0.5% rule stopped this slowly improving model too early** (the threshold is about the size of the loss fluctuations). Even the control is 1.55 bits/byte behind Block (1.538).
- The ranking is the same as in the second run (vanilla < Block < fix (b) ≈ G(2) input = X(1) < default). Gaps: Block − vanilla = 0.181 (second-run 3-seed mean 0.169), G(2) input = X(1) − Block = 0.109 (0.093), fix (b) − Block = 0.096, fix (b) − G(2) input = X(1) = −0.012. Training longer **did not narrow the gap to Block**. With one seed, I cannot tell whether the 0.012 gap between fix (b) and G(2) input = X(1) is chance.

#### 3.7.5 Comparisons with matched training tokens and matched training FLOPs

The 4 models other than default in the table above have the same total number of steps, so **their final values are already a matched-token comparison** (217.09M bytes). In addition, I read the validation loss (first 256 windows, bits / byte, linear interpolation between evaluations) at points of equal tokens and equal training FLOPs from the learning curves (in the constant-LR part).

| Matched | Point | Vanilla | Block | PHOTON default | G(2) input = X(1) | Fix (b) |
|---|---|---|---|---|---|---|
| tokens | step 3,250 (53.25M bytes; where default started decaying) | 1.620 | 1.834 | 3.375 | 1.917 | 1.913 |
| tokens | step 11,000 (180.22M bytes; default excluded) | 1.446 | 1.642 | — | 1.753 | 1.740 |
| training FLOPs | 2.02e15 (default's 3,250 steps) | 1.880 (step 1,276) | **1.863** (2,644) | 3.375 (3,250) | 1.882 (4,170) | 1.869 (4,252) |
| training FLOPs | 5.23e15 (fix (b)'s 11,000 steps; default excluded) | **1.616** (3,303) | 1.706 (6,842) | — | 1.757 (10,790) | 1.740 (11,000) |

- One PHOTON step costs 0.30–0.39× the FLOPs of vanilla and 0.62–0.81× that of Block (each stack runs on a shorter sequence). With matched FLOPs, PHOTON sees more tokens for the same compute.
- **At the small budget (2.02e15), Block, fix (b), vanilla and G(2) input = X(1) were nearly tied** (1.863–1.882, spread 0.019). At the larger budget (5.23e15) the order was vanilla < Block < fix (b) < G(2) input = X(1), with gaps of 0.04–0.14. **Even with matched FLOPs, no PHOTON variant beat Block at any point.**
- Caveats: one seed, validation on a 262,144-byte subset, values from the middle of the constant-LR phase (not the final post-decay values). flop_counter does not count elementwise operations or normalization. This is not the same FLOPs matching as in the paper (the paper does compare at matched training FLOPs).

#### 3.7.6 Generation quality, KV and speed of the converged models

Generation NLL (measured as in Section 3.6.3, nats / byte, seed 0):

| Model | Teacher forcing | HierGen | RecGen | rec_win | RecGen agreement | Ref.: RecGen at 4,000 steps, seed 0 |
|---|---|---|---|---|---|---|
| PHOTON default | 2.333 | 2.333 | 2.459 | — | 0.52 | 2.572 |
| G(2) input = X(1) | 1.159 | 1.159 | **4.371** | 1.989 | 0.12 | 3.732 |
| Fix (b) | **1.137** | **1.137** (local HierGen) | 4.316 | — | 0.12 | 3.952 |

- HierGen (local HierGen for fix (b)) matched teacher forcing in logits for all three (max difference ≤ 3.2e-5, fp32).
- **With longer training, the paper-style RecGen actually got worse** (G(2) input = X(1): 3.732 → 4.371). My guess (unverified) is that as teacher forcing improves (1.294 → 1.159), the model relies more on "real tokens reaching G^(2)", so substituting X̂^(1) causes a larger mismatch.
- Samples (greedy, continuing the first 128 bytes of the validation data): G(2) input = X(1) HierGen `, and the structure of the species of the state . The species of the species is a straight …`; RecGen `, an. Th1 @,as aexambetwbettbeneelectroptermterm …`; fix (b) local HierGen `, and the second stage of the state of the country . The species is a small strength of th…`; fix (b) RecGen `, anin tand , an, an, an, an, …`.

KV (B = 1, prompt 8,192 + 128 generated, bf16; global + local peak):

| Procedure | KV elements | KiB | vs. vanilla | vs. Block |
|---|---|---|---|---|
| Vanilla Transformer | 42,598,400 | 83,200 | 1 | 8.0× |
| Block Transformer | 5,337,600 | 10,425 | 1/8.0 | 1 |
| G(2) input = X(1) HierGen | 3,340,800 | 6,525 | 1/12.8 | 1/1.6 |
| G(2) input = X(1) RecGen | 672,000 | 1,312.5 | 1/63.4 | 1/7.9 |
| **Fix (b) local HierGen** | 682,240 | 1,332.5 | **1/62.4** | **1/7.8** |
| Fix (b) RecGen | 672,000 | 1,312.5 | 1/63.4 | 1/7.9 |

- **Measured = formula at all 80 points × 3 processes** (9 procedures × B = 1, 16, 64 × P = 512, 2,048, 8,192; vanilla at B = 64, P = 8,192 is not measured).
- Fix (b) local HierGen has the same global KV as RecGen (665,600 elements) and a local KV of 16,640 elements (G^(2), G^(1), and the level-1 encoder inside the meta-context).

Decode speed (tokens / s; mean and range of the per-process means over 3 separate processes; measured as in Section 3.6.5):

| B | P | Vanilla | Block | X(1) HierGen | X(1) RecGen | (b) local HierGen | (b) RecGen |
|---|---|---|---|---|---|---|---|
| 1 | 8,192 | 137 (61–175) | 219 (111–284) | 344 (176–438) | 413 (230–511) | 342 (151–444) | 404 (165–535) |
| 16 | 8,192 | 620 (604–639) | 2,486 (1,524–4,362) | 3,749 (2,280–6,573) | 4,177 (2,214–7,284) | 3,309 (1,722–5,970) | 4,452 (2,841–7,459) |
| 64 | 2,048 | 2,490 (2,467–2,519) | 8,895 (4,711–16,816) | 15,345 (11,088–23,764) | 17,157 (9,920–28,843) | 12,849 (7,146–23,320) | 16,955 (10,161–29,615) |
| 64 | 8,192 | (not measured) | 9,175 (6,626–13,793) | 12,918 (7,086–24,324) | 14,627 (8,016–27,606) | 13,277 (7,244–22,102) | 18,123 (12,490–27,835) |

(All 81 points are in `third.genbench` of `docs/data/photon_gpu_results.json`.)

- **Speed varied a lot this time.** In processes 1 and 2, the launch-bound models (Block, PHOTON) were about 3× slower than in process 0, while only the memory-bound vanilla (B = 64) was unchanged. The PC was on AC power (battery 100%). I suspect a change in CPU clock, but have not verified the cause.
- What can be said: at B = 1, P = 8,192; B = 16, P = 8,192; and B = 64, P = 2,048, **in every one of the 3 processes, every PHOTON procedure > Block > vanilla**. The order among PHOTON procedures changed from process to process (at B = 16, P = 2,048, fix (b) local HierGen was slower than Block in one process). The within-process ratio fix (b) local HierGen / Block was 1.36–1.70× (B = 1, P = 8,192), 1.13–1.42× (B = 16, P = 8,192) and 1.39–1.57× (B = 64, P = 2,048).

#### 3.7.7 Answers and GPU time

- **Fixing RecGen (task 1)**: no variant made the paper-style RecGen (substituting X̂^(1)) compatible with quality. What matched quality was fix (b), which re-encodes generated tokens only inside the meta-context: **its global KV stays the same as RecGen (1/62 of vanilla) and its generation matches teacher forcing**, with test loss on par with G(2) input = X(1) (1.634 vs 1.646, one seed). It is not the paper's RecGen, however.
- **To convergence (task 2)**: none of the 5 runs converged in the sense of the rule (4 hit the cap; default met the rule, but the control without the rule kept improving from 3.303 to 3.092, so it was too early). Even after 217M bytes, **the quality ranking, and Block being better than every PHOTON variant, did not change**. The same holds with matched training FLOPs.
- GPU time (total about 3 h 22 min (+ GPU tests)): training the 4 fix variants 27.0 min, measuring their generation quality about 1.5 min, the 5 convergence runs about 128 min (G(2) input = X(1) excluding sleep), FLOPs / speed / KV / generation-quality measurements 11.1 min, control (default, no plateau rule) 34.5 min, GPU tests.

## 4. Comparison with the paper and the CPU version

| Paper's claim / trend | CPU version | GPU version (simplified) | Verdict |
|---|---|---|---|
| KV memory drops sharply | measured = formula; 1/12.8 and 1/63.4 | measured = formula at 36 points; 1/12.8 and 1/64.0 | **Matches** (ratios are set by the configuration) |
| Throughput rises sharply (paper: 32.3–45.2× on H200) | 3.2–11.2× on CPU (B = 1) | 2.5–11.3× on GPU. B = 1 is launch-bound; the gap widens with large B and long contexts | **Direction matches.** Values vary a lot and cannot be compared with the paper's numbers |
| Quality is lower than the vanilla Transformer (paper 600M: +0.29 nats/token) | +0.91 nats/char | +1.16 nats/byte | Direction matches; the gap is much larger |
| Pareto advantage over Block Transformer | No (Block has better quality) | Default: no (gap widened). The G(2) input = X(1) variant: gap to Block 0.093 bits/byte over 3 seeds (Block still better); its HierGen has 1/1.6 of Block's KV and 1.5–1.7× its speed. In the third run (about 200M bytes, one seed) Block is still better (gap 0.096–0.109), also with matched training FLOPs | **Does not match** (efficiency: PHOTON, quality: Block) |
| RecGen is 2.2–2.3× faster than HierGen (Table 4) | 0.98–1.72× | 1.11–1.66× | Smaller speedup than the paper |
| Reconstruction loss converges to a small positive value (Table 3: 0.074) | collapses to 0 when the target gradient is not stopped | collapsed to 0 again (α = 0.3) | **Does not match** |
| Smaller chunks give better quality (Table 6) | (8,4) best | (8,4) best ((8,4) does not use the global context) | Does not match |

### 4.1 The paper's scale and the trend with model size (the paper's numbers; not measured here)

The paper ([arXiv 2512.20687 v2](https://arxiv.org/html/2512.20687v2)) compares 600M / 900M / 1.2B (Pile, context 2,048, two levels, C1 = C2 = 4). WikiText PPL from its Table 1 (lower is better; read from the main text):

| Size | Vanilla | Block | PHOTON | PHOTON ÷ vanilla | Gap (nats/token) |
|---|---|---|---|---|---|
| 600M | 22.38 | 27.25 | 29.91 | 1.34 | 0.29 |
| 900M | 20.41 | 26.37 | 26.23 | 1.29 | 0.25 |
| 1.2B | 19.68 | 22.84 | 23.79 | 1.21 | 0.19 |

- The gap to the vanilla Transformer shrinks as the model grows (the gap column is my calculation from the table). The direction is consistent with the idea that PHOTON pays off at larger scale.
- However, there are only 3 points and I did not check the number of seeds. The comparison with Block is not monotone (PHOTON is slightly better at 900M, Block is better at 1.2B). Zero-shot accuracy gaps and throughput ratios are not monotone in size either.
- The paper appears to state that its largest model is 1.2B and that the efficiency–quality trade-off at larger scales is not yet characterized (Limitations; **via a summary, not checked against the main text**). I found no sentence that explicitly says the advantage grows with size.
- This reproduction (about 10M parameters) is two orders of magnitude smaller than the paper's range. The curve in between was **not measured**. Nothing here shows an advantage at large scale.
- Level of confirmation: Table 1 and the setup were read from the main text; Limitations and the appendix come from a summary. The size-dependent trend of the Block Transformer paper could not be retrieved and is unchecked.

## 5. What we learned and what we do not know

What we learned (within the simplified runs; the 4 main models of the second run have 3 seeds, everything else one seed):

- The efficiency side (measured KV = formula; only the vanilla Transformer slows down with long contexts and large batches) follows the paper's direction on a GPU as well.
- The quality mismatch did not disappear at the larger scale. Most of it is tied to our reading (simplification 5) that the level-2 decoder does not get real tokens back inside a meta-context. With the other reading, PHOTON's quality approaches Block's.
- The reconstruction loss (with the target gradient not stopped) collapsed regardless of scale.
- The quality ranking (vanilla < Block < G(2) input = X(1) < default) is the same over 3 seeds. The G(2) input = X(1) variant keeps the efficiency advantage with HierGen, but its quality breaks down with RecGen.
- Third run: the breakdown of the paper-style RecGen was not fixed by the 3 training-side fixes tried ((a0)–(a2)). Variant (b), which runs the level-1 encoder only inside the meta-context, generates consistently with training with the same global KV as RecGen (a different procedure from the paper's RecGen). Training up to about 200M bytes did not change the ranking (one seed).

What we do not know / not verified:

- α = 0.3 and the chunk lengths (2,2), (8,4) from the first run, and the fixes and convergence runs of the third run, **have one seed**, so we cannot tell how much of those differences is chance (only the 4 main models at 4,000 steps have 3 seeds).
- How to make the paper-style RecGen (substituting X̂^(1)) compatible with quality; (a0)–(a2) in the third run did not fix it. How RecGen is trained in the paper's implementation (not checked against the paper's Figures 1 and 2).
- Varying R and the shift position.
- Training until the curves are really flat. In the third run, the 4 models that hit the cap did not meet the rule (below 0.5% over the last 10%) even at 13,250 steps (40% of the training data). The matched-FLOPs comparison uses values from the middle of the constant-LR phase (not the final post-decay values), with one seed.
- The paper's scale (0.6B–1.2B), a subword tokenizer, the Pile. Downstream evaluation (HellaSwag etc.). In the paper's numbers the PPL gap to the vanilla model shrinks as size grows (Section 4.1), so PHOTON being worse at small scale does not indicate the result at large scale. Our own size-scaling curve has not been run.
- The cause of the speed variability (we suspect the CPU clock / power state, unverified). Measurements with less launch overhead (e.g. CUDA graphs).

## 6. How to reproduce

```bash
# 0. Get and extract the data (~190 MB zip, CC BY-SA 3.0). Do not commit it
curl -L -o wikitext-103-raw-v1.zip https://wikitext.smerity.com/wikitext-103-raw-v1.zip
python -c "import zipfile; zipfile.ZipFile('wikitext-103-raw-v1.zip').extractall('.')"

# 1. Convert to bytes (saved under checkpoints/photon_gpu/data/, git-ignored)
python scripts/photon_gpu.py prepare --data_dir wikitext-103-raw

# 2. Train (5–9 minutes each on an RTX 4060 Laptop). Re-run the same command to resume after an interruption
python scripts/photon_gpu.py train --kind vanilla
python scripts/photon_gpu.py train --kind block
python scripts/photon_gpu.py train --kind photon
python scripts/photon_gpu.py train --kind photon --alpha 0.3
python scripts/photon_gpu.py train --kind photon --dec2_input enc
python scripts/photon_gpu.py train --kind photon --c1 8 --c2 4
python scripts/photon_gpu.py train --kind photon --c1 2 --c2 2

# 3. Measure, analyze, plot (docs/data/photon_gpu_results.json, docs/img/photon_gpu_*.png, docs/img/en/)
python scripts/photon_gpu.py bench      # ~9 minutes; stop other GPU work first
python scripts/photon_gpu.py analyze
python scripts/photon_gpu.py report

# Tests (GPU tests are skipped without CUDA)
python -m pytest tests/test_photon_gpu.py -q
```

`speed_recheck` (the re-measurement in section 3.3) was obtained by calling `gpu_time_decode()` in a separate process and writing the values to `checkpoints/photon_gpu/recheck.json`; the commands above do not create it.

Second run (section 3.6):

```bash
# 4 models × 3 seeds × 4,000 steps (about 40 min per seed on an RTX 4060 Laptop)
for s in 0 1 2; do
  python scripts/photon_gpu.py train --kind vanilla --seed $s --steps 4000 --tag 4k
  python scripts/photon_gpu.py train --kind block --seed $s --steps 4000 --tag 4k
  python scripts/photon_gpu.py train --kind photon --seed $s --steps 4000 --tag 4k
  python scripts/photon_gpu.py train --kind photon --dec2_input enc --seed $s --steps 4000 --tag 4k
done
# speed and KV in 3 separate processes (about 2 min each); NLL and agreement per generation procedure
for p in 0 1 2; do python scripts/photon_gpu.py genbench --tag 4k --proc $p; done
python scripts/photon_gpu.py genquality --tag 4k --seeds 0 1 2
python scripts/photon_gpu.py report
```

Third run (Section 3.7):

```bash
# fixes for RecGen (4,000 steps, seed 0; "no fix" is seed 0 of the second run)
python scripts/photon_gpu.py train --kind photon --dec2_input enc --alpha 0.3 --rec_stop_grad --seed 0 --steps 4000 --tag 4k
python scripts/photon_gpu.py train --kind photon --dec2_input enc_hat_sg --alpha 0.3 --rec_stop_grad --seed 0 --steps 4000 --tag 4k
python scripts/photon_gpu.py train --kind photon --dec2_input enc_hat --alpha 0.3 --rec_stop_grad --seed 0 --steps 4000 --tag 4k
python scripts/photon_gpu.py train --kind photon --dec2_input enc_local --seed 0 --steps 4000 --tag 4k
python scripts/photon_gpu.py fixquality --names photon_c4x4_a0_r2_enc_s0_4k photon_c4x4_a0.3sg_r2_enc_s0_4k \
    photon_c4x4_a0.3sg_r2_enc_hat_sg_s0_4k photon_c4x4_a0.3sg_r2_enc_hat_s0_4k photon_c4x4_a0_r2_enc_local_s0_4k
# to convergence (WSD with the early-stopping rule, at most 11,000 constant-LR steps); 9–40 min each
C="--seed 0 --tag conv --schedule wsd --stable_cap 11000"
python scripts/photon_gpu.py train --kind vanilla $C
python scripts/photon_gpu.py train --kind block $C
python scripts/photon_gpu.py train --kind photon $C
python scripts/photon_gpu.py train --kind photon --dec2_input enc $C
python scripts/photon_gpu.py train --kind photon --dec2_input enc_local $C
# training FLOPs, speed and KV (3 separate processes), generation quality
python scripts/photon_gpu.py flops --tag conv
for p in 0 1 2; do python scripts/photon_gpu.py genbench --tag conv --proc $p; done
python scripts/photon_gpu.py genquality --tag conv --seeds 0
# control: default without the plateau rule, up to the cap
python scripts/photon_gpu.py train --kind photon --seed 0 --tag convcap --schedule wsd --stable_cap 11000 --min_stable 11001
python scripts/photon_gpu.py report
```

### Access violations when running the tests with the GPU build of torch

Earlier, running the full test suite with the GPU build of torch (2.6.0+cu124) crashed the process with a native Windows access violation near `tests/test_photon.py` in 2 of 4 runs. This time we tried to isolate it under these conditions:

| Condition | Runs | Result |
|---|---|---|
| Current code, `python -X faulthandler -m pytest` (`-q` ×2, `-v` ×8) | 10 | all 181 passed |
| Current code, `python -m pytest -q` (same call as CI) | 6 | all 181 passed |
| Previous commit (94ce0cf), with faulthandler | 6 | all 167 passed |
| `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` | 2 | all passed |
| GPU idle (after training stopped), with faulthandler | 4 | all passed |
| `CUDA_VISIBLE_DEVICES=-1` (CUDA hidden) | 1 | 164 passed, 17 skipped |

- **It did not reproduce even once this time** (29 runs in total). Except for the 4 "GPU idle" runs, they were made while another training job was using the GPU. Since it did not reproduce, the test and the operation involved could not be identified. The cause is unknown.
- One unrelated problem was found along the way: with `CUDA_VISIBLE_DEVICES=` (empty string), in this environment `torch.cuda.is_available()` stays True while `device_count()` is 0, so `train.py` saved a checkpoint on CUDA and `tests/test_scripts.py` failed 4 tests by loading it without `map_location`. Fixed by adding `map_location="cpu"` in the test (separate from the access violation).
- Workaround if it appears again: run the GPU tests in a separate process (`python -m pytest tests/test_photon_gpu.py`, and the rest with `--ignore=tests/test_photon_gpu.py`). To investigate, run `python -X faulthandler -m pytest -v` to keep the failing test name and stack.

**It occurred again during the third-run verification (2026-12-27).** That day the torch DLL of the CPU venv could no longer be loaded because of the application control policy (it worked earlier the same day; I did not work around it), so I verified with the GPU build of torch.

| Condition | Runs | Result |
|---|---|---|
| current code, CUDA available, faulthandler (full suite) | 2 | 219 passed each time |
| current code, `tests/test_photon_gpu.py` only (GPU) | 2 | all passed (65 and 70 tests) |
| current code, `CUDA_VISIBLE_DEVICES=-1` | 3 | 2 access violations; 1 run with 197 passed, 22 skipped |
| current code, `CUDA_VISIBLE_DEVICES=-1`, 1 thread | 2 | access violation both times |
| previous commit (eb3de05), `CUDA_VISIBLE_DEVICES=-1` | 2 | 1 access violation; 1 run with 164 passed, 17 skipped |

- The crash site differed every time (forward of RMSNorm and `nn.Linear`, `torch.save`, the GPT forward in `tests/test_scripts.py`, and `shutil.rmtree` while pytest removed a temporary folder). Since the previous commit also crashed, **I believe this is a problem of this PC's environment rather than of the current changes**, but the cause has not been verified.

