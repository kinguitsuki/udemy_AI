🌐 **English** | [日本語](../photon_gpu_reproduction.md)

# A Simplified GPU Reproduction of PHOTON (WikiText-103, ~10M parameters)

This continues the [small-scale CPU reproduction](photon_reproduction.md) (~1.4M parameters, 115K characters of this repository's documents).
The same implementation ([`papers/photon.py`](../../papers/photon.py)) was run on a GPU with a larger corpus, larger models and a longer context.

> **This is a simplified version.** About 10M parameters, **one seed**, 3,000 steps per model (about 49M bytes, 9% of the training data).
> GPU time: 47 minutes of training + about 12 minutes of measurement + a few minutes of probing, about 1 hour in total. With a single seed, **no error bars (seed variance) can be given**.
> This does not reproduce the paper's numbers (0.6B–1.2B parameters, the Pile, NVIDIA H200). The question was whether the mismatches found in the CPU version change when the model is ~7× larger and the corpus ~4,700× larger.

- Experiment script: [`scripts/photon_gpu.py`](../../scripts/photon_gpu.py)
- Tests: [`tests/test_photon_gpu.py`](../../tests/test_photon_gpu.py) (GPU tests are skipped automatically without CUDA)
- Numbers: [`docs/data/photon_gpu_results.json`](../data/photon_gpu_results.json)
- Summary of the paper, the paper ↔ code mapping and the list of simplifications: sections 1–3 of the [CPU document](photon_reproduction.md) (not repeated here)

## 0. Summary

| Question | Result (one seed) |
|---|---|
| Is PHOTON worse than Block Transformer (CPU mismatch 1)? | **Still worse, and the gap grew.** Test 3.281 bits/byte vs. 1.788 (vanilla Transformer: 1.604) |
| Is the cause the inferred detail of the implementation (simplification 5)? | **Mostly, it seems.** Feeding the level-2 decoder "the encoder state of the previous level-1 chunk" improves it to 1.872, close to Block (1.788). Generation (RecGen) is not implemented for this variant, so its speed and memory were not measured |
| Collapse of the reconstruction loss (CPU mismatch 2) | **Happened again.** With α = 0.3, L_rec went to about 0.000006 and the encoder-side states became the same vector at every position (cosine 1.000). Swapping the global context does not change the NLL |
| Measured KV cache = formula | **Matched at all 36 points** (GPU, bf16) |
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
   **This variant supports training and teacher-forced evaluation only; generation (HierGen/RecGen) is not implemented**, so its speed and memory were not measured. Which reading is closer to the paper's implementation is unknown, because it could not be checked against the paper's Figures 1 and 2.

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
| (4,4) G(2) input = X(1) | 0.912 | 0.075 | +0.802 | (generation not implemented) | | |
| (2,2) α = 0 | 0.993 | 0.231 | +1.636 | 2.217 | 3.530 | 0.167 |
| (8,4) α = 0 | 0.966 | 0.994 | ±0.000 | 1.917 | 1.917 | 1.000 |
| Reference: Block | — | — | +3.050 | — | — | — |

- **The α = 0.3 collapse also happened at the larger scale.** L_rec dropped to 0 by step 200 and the encoder-side states became the same vector at every position. Since the global context carries no information, the RecGen/HierGen agreement (1.000) is trivial. Quality is also worse than α = 0 (3.386 vs. 3.281).
- With α = 0 there is no recursive consistency (L_rec ≈ 1); RecGen's NLL is 0.12 worse than HierGen's, with 78% agreement. For (2,2) the NLL gap grows to 1.31 (the more the model relies on the global context, the more RecGen's approximation error matters).
- Difference from the CPU version: for (4,4) α = 0, the contribution of the global context grew from +0.04 to +0.21 nats. With a larger scale and corpus, the upper level is used a little. It is still far smaller than Block's global path (+3.05).

## 4. Comparison with the paper and the CPU version

| Paper's claim / trend | CPU version | GPU version (simplified) | Verdict |
|---|---|---|---|
| KV memory drops sharply | measured = formula; 1/12.8 and 1/63.4 | measured = formula at 36 points; 1/12.8 and 1/64.0 | **Matches** (ratios are set by the configuration) |
| Throughput rises sharply (paper: 32.3–45.2× on H200) | 3.2–11.2× on CPU (B = 1) | 2.5–11.3× on GPU. B = 1 is launch-bound; the gap widens with large B and long contexts | **Direction matches.** Values vary a lot and cannot be compared with the paper's numbers |
| Quality is lower than the vanilla Transformer (paper 600M: +0.29 nats/token) | +0.91 nats/char | +1.16 nats/byte | Direction matches; the gap is much larger |
| Pareto advantage over Block Transformer | No (Block has better quality) | Default: no (gap widened). The G(2) input = X(1) variant narrows the gap to Block to 0.08 bits/byte, but Block is still better, and its speed was not measured | **Does not match** |
| RecGen is 2.2–2.3× faster than HierGen (Table 4) | 0.98–1.72× | 1.11–1.66× | Smaller speedup than the paper |
| Reconstruction loss converges to a small positive value (Table 3: 0.074) | collapses to 0 when the target gradient is not stopped | collapsed to 0 again (α = 0.3) | **Does not match** |
| Smaller chunks give better quality (Table 6) | (8,4) best | (8,4) best ((8,4) does not use the global context) | Does not match |

## 5. What we learned and what we do not know

What we learned (within a one-seed, simplified run):

- The efficiency side (measured KV = formula; only the vanilla Transformer slows down with long contexts and large batches) follows the paper's direction on a GPU as well.
- The quality mismatch did not disappear at the larger scale. Most of it is tied to our reading (simplification 5) that the level-2 decoder does not get real tokens back inside a meta-context. With the other reading, PHOTON's quality approaches Block's.
- The reconstruction loss (with the target gradient not stopped) collapsed regardless of scale.

What we do not know / not verified:

- **Only one seed**, so we cannot tell how much of each difference is chance (in the CPU version, the main differences were well above seed variance).
- Generation (HierGen/RecGen), speed and KV for the G(2) input = X(1) variant. RecGen discards the level-1 encoder KV, so under this reading RecGen's advantage may shrink (not verified).
- Varying R and the shift position. α > 0 with the target gradient stopped (in the CPU version this weakened the collapse).
- Training to convergence (until the curves flatten). A comparison with matched training FLOPs.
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
