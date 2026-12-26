🌐 **English** | [日本語](../photon_gpu_reproduction.md)

# A Simplified GPU Reproduction of PHOTON (WikiText-103, ~10M parameters)

This continues the [small-scale CPU reproduction](photon_reproduction.md) (~1.4M parameters, 115K characters of this repository's documents).
The same implementation ([`papers/photon.py`](../../papers/photon.py)) was run on a GPU with a larger corpus, larger models and a longer context.

> **This is a simplified version.** About 10M parameters. The experiments were done in two runs.
> - **First run** (sections 1–3.5): 7 models × **one seed** × 3,000 steps (about 49M bytes, 9% of the training data). About 1 hour of GPU time.
> - **Second run** ([section 3.6](#36-additional-experiment-second-run-generation-speed-and-kv-for-g2-input--x1-3-seeds--4000-steps)): the 4 main models (vanilla, Block, PHOTON default, PHOTON G(2) input = X(1)) × **3 seeds** × 4,000 steps (about 65.5M bytes, 12% of the training data), plus generation (HierGen / RecGen), speed and KV for the G(2) input = X(1) variant. About 2 h 10 min of GPU time (117 min of training + about 7 min of measurement + tests).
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
| GPU decode speed | RecGen > HierGen > Block > vanilla in every measurement. However, **B = 1 is bound by kernel-launch overhead from Python**, and re-measuring the same setting changed values by up to 3×. The size of the ratios is not reliable |
| Chunk-length sensitivity | The efficiency direction (smaller chunks → larger KV) matches the paper. Quality was best at (8,4), the opposite of the paper's Table 6 (smaller chunks are better). But (8,4) did not use the global context |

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
- **RecGen's large advantage (KV at 1/63 of vanilla) was not compatible with quality in this variant.** RecGen's premise, recursive consistency (X̂^(1) ≈ X^(1)), seems not to hold when training with α = 0. Whether training with α > 0 and a stopped target gradient (which weakened the collapse in the CPU version) changes this is not verified.

## 4. Comparison with the paper and the CPU version

| Paper's claim / trend | CPU version | GPU version (simplified) | Verdict |
|---|---|---|---|
| KV memory drops sharply | measured = formula; 1/12.8 and 1/63.4 | measured = formula at 36 points; 1/12.8 and 1/64.0 | **Matches** (ratios are set by the configuration) |
| Throughput rises sharply (paper: 32.3–45.2× on H200) | 3.2–11.2× on CPU (B = 1) | 2.5–11.3× on GPU. B = 1 is launch-bound; the gap widens with large B and long contexts | **Direction matches.** Values vary a lot and cannot be compared with the paper's numbers |
| Quality is lower than the vanilla Transformer (paper 600M: +0.29 nats/token) | +0.91 nats/char | +1.16 nats/byte | Direction matches; the gap is much larger |
| Pareto advantage over Block Transformer | No (Block has better quality) | Default: no (gap widened). The G(2) input = X(1) variant: gap to Block 0.093 bits/byte over 3 seeds (Block still better); its HierGen has 1/1.6 of Block's KV and 1.5–1.7× its speed | **Does not match** (efficiency: PHOTON, quality: Block) |
| RecGen is 2.2–2.3× faster than HierGen (Table 4) | 0.98–1.72× | 1.11–1.66× | Smaller speedup than the paper |
| Reconstruction loss converges to a small positive value (Table 3: 0.074) | collapses to 0 when the target gradient is not stopped | collapsed to 0 again (α = 0.3) | **Does not match** |
| Smaller chunks give better quality (Table 6) | (8,4) best | (8,4) best ((8,4) does not use the global context) | Does not match |

## 5. What we learned and what we do not know

What we learned (within the simplified runs; the 4 main models of the second run have 3 seeds, everything else one seed):

- The efficiency side (measured KV = formula; only the vanilla Transformer slows down with long contexts and large batches) follows the paper's direction on a GPU as well.
- The quality mismatch did not disappear at the larger scale. Most of it is tied to our reading (simplification 5) that the level-2 decoder does not get real tokens back inside a meta-context. With the other reading, PHOTON's quality approaches Block's.
- The reconstruction loss (with the target gradient not stopped) collapsed regardless of scale.
- The quality ranking (vanilla < Block < G(2) input = X(1) < default) is the same over 3 seeds. The G(2) input = X(1) variant keeps the efficiency advantage with HierGen, but its quality breaks down with RecGen.

What we do not know / not verified:

- α = 0.3 and the chunk lengths (2,2), (8,4) from the first run **still have one seed**, so we cannot tell how much of those differences is chance (the 4 main models got 3 seeds in the second run).
- How to make RecGen of the G(2) input = X(1) variant compatible with quality (e.g. α > 0 with a stopped target gradient). Our rec_win also fell short of HierGen.
- Varying R and the shift position. α > 0 with the target gradient stopped (in the CPU version this weakened the collapse).
- Training to convergence (until the curves flatten); the curves were still falling at 4,000 steps. A comparison with matched training FLOPs.
- The paper's scale (0.6B–1.2B), a subword tokenizer, the Pile. Downstream evaluation (HellaSwag etc.).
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
