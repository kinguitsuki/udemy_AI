# PHOTON: what I interpreted, what I changed, and what happened

🌐 **English** | (Japanese: [photon_gpu_reproduction.md](../photon_gpu_reproduction.md), section 2 and 3.6)

This note explains, in one place, the single implementation choice that explains most of the quality gap between my PHOTON re-implementation and the baselines. It is written so that I can explain it in an interview. Every number below comes from the full reports ([CPU version](photon_reproduction.md), [GPU version](photon_gpu_reproduction.md)); nothing here is a new measurement.

## 1. The ambiguity

PHOTON (Ichikawa et al., ACL 2026) encodes text bottom-up into levels (level 1 = chunks of 4 tokens, level 2 = meta-contexts of 16 tokens) and decodes top-down. The level-2 decoder G^(2) works autoregressively, so it needs "the previously decoded states" as input.

The paper's Appendix B.2 says that HierGen and RecGen run **the same top-down decoders** inside a meta-context and differ only in how the next top-level input is built. It does not say, in a way I could resolve from the text alone, whether G^(2) is fed

- **(A, my default)** its own outputs X̂^(1) (so no real token is fed back inside a meta-context), or
- **(B, alternative)** the encoder-side states X^(1) of the previous level-1 chunk (`dec2_input="enc"`).

I could not check this against the paper's Figures 1 and 2, so I do not know which one the authors implemented.

## 2. What I chose, and the consequence

I started with (A), because it is consistent with the Appendix B statement above. The consequence: inside one meta-context, tokens in different level-1 chunks (4 tokens) cannot see each other. At byte/character level, words straddle chunk borders, so this removes information the model needs. (A unit test, `test_chunk_boundaries_which_tokens_reach_which_positions`, pins down which tokens reach which positions.)

## 3. What I changed, and what happened

I added (B), kept everything else identical (same parameters count, same data, same steps), and compared. Test loss in bits/byte (lower is better), GPU version:

| Run | Vanilla | Block (simplified) | PHOTON (A, default) | PHOTON (B, alternative) |
|---|---|---|---|---|
| 1st run (1 seed, 3,000 steps) | 1.604 | 1.788 | 3.281 | 1.872 |
| 2nd run (3 seeds, 4,000 steps) | 1.565 ± 0.048 | 1.734 ± 0.011 | 3.216 ± 0.007 | 1.827 ± 0.002 |

- Changing only this one place moves PHOTON from 3.2–3.3 to 1.8–1.9. In the second run the gap between (B) and Block (0.093) is larger than the seed-to-seed spread, and the ranking was the same for all 3 seeds. Block is still better.
- So most of the quality deficit I reported for PHOTON is **probably caused by my interpretation, not by the paper's method**. I cannot claim the paper's method is worse.

## 4. The price of (B)

| | (A) default | (B) alternative |
|---|---|---|
| Quality (test, 2nd run) | 3.216 | 1.827 |
| HierGen generation | works | works; same output as teacher forcing; KV 1/12.8 of vanilla, 1/1.6 of Block; decoding 1.5–1.7× faster than Block |
| RecGen generation (discards level-1 encoder KV, as in the paper) | works, quality poor | **breaks down**: NLL 1.29 → 3.86 nats/byte, because RecGen must feed X̂^(1) where training used X^(1) |

RecGen's premise is recursive consistency (X̂^(1) ≈ X^(1)); in my training that premise did not hold (reconstruction loss about 0.9 for (B)). In a third run I tried 4 fixes and could not repair the paper-style RecGen. A variant that runs the level-1 encoder only inside the meta-context (my own idea, not in the paper) kept the global KV equal to RecGen (1/62 of vanilla) with generation matching teacher forcing.

Also, (B)'s HierGen does not fit Appendix B's "same decoder" statement as is, while (A) does. So neither reading is clearly the paper's.

## 4.1 How I would say it in one minute

"The paper left one detail ambiguous: what the level-2 decoder consumes inside a meta-context. I implemented the reading that matched the appendix, got a large quality gap, then tested the other reading with everything else fixed. That one change recovered most of the gap (3.2 → 1.8 bits/byte, 3 seeds), but the other reading breaks RecGen, so I can't tell which one the authors used. My conclusion is that my numbers show the effect of this interpretation, not that PHOTON's method is worse."

## 5. Not verified

- Which reading the paper uses: I could not check it against the paper's Figures 1–2.
- Anything at the paper's scale (0.6B–1.2B parameters, the Pile). These runs are about 10M parameters on WikiText-103 bytes.
- The paper's downstream quality evaluation (HellaSwag, etc.).
