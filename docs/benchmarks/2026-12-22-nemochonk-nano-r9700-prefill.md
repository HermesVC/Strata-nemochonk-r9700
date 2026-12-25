# NemoChonk Nano on Windows / R9700: prefill round 2

**Evidence date:** 2026-12-22. Custom measurements on one machine, not a `strata bench run` result. Machine, model, runtime and daily
flags are those of the [2026-12-21 report](2026-12-21-nemochonk-nano-r9700-windows.md); only the engine changed (branch `nc-pp2`).

## Speed

Same prompts, same flags, frozen expert profile; "before" is the build of 2026-12-21.

| | before | after |
| --- | ---: | ---: |
| 131072-token prompt in one call | 71.3 s (1838 tok/s) | **26.1 s (5029 tok/s)** |
| 299008-token prompt in one call | 172.4 s (1735 tok/s) | **60.0 s (4987 tok/s)** |
| server mode: 0 to 131K | 67.2 s | 23.5 s |
| server mode: 146K to 299K | 92.6 s | 30.9 s |
| 1.5K new tokens at 131K / 300K | 1.15-1.30 / 1.39 s | 0.83-0.91 / 0.88-0.90 s |
| 4K new tokens at 134K / 302K | 2.21 / 2.69 s | 1.03 / 1.12 s |
| 8K new tokens at 138K / 306K | 4.46 / 5.39 s | 1.61 / 1.81 s |
| decode, 8 greedy chats (384 tokens each) | 73.5 tok/s, 31.2 ms per step | **98.1 tok/s, 23.6 ms per step** |
| ... Russian chat / English chat / code | 67.2 / 82.1 / 78.7 | 88.8 / 111.7 / 103.3 |

The "server mode" and "new tokens" rows of the old build were measured with a BF16 KV cache, all others with the daily `--kv q8`; the format made no
consistent difference to speed in the earlier report. Decode speeds depend on the text and on what the expert cache holds.

## Where the time of a 4096-token chunk went (ms, at ~120K context, level-3 profile)

| Part | before | after | how |
| --- | ---: | ---: | --- |
| routed experts | 865 | 191 | MXFP4 to BF16 by register lookup, tiled activations, no shared memory |
| waiting for expert copies | 192 | 8 | up to 3 chunks go through a layer together, each missing expert is copied once for all of them |
| indexer scores and top-k | 302 | 85 | a score bound from every 16th key, then candidate lists instead of full score rows |
| GDP recurrence | 224 | 67 | 8 tokens at a time: matrix products plus a small forward substitution |
| GDP input projection | 145 | 126 | read in place by the next kernels, packed weights unpacked once per 3 chunks |
| GDP convolution | 55 | 17 | cut into segments that run at once |
| sparse attention | 124 | 53 | keys straight from the cache, four waves with their own sums |
| everything else | 245 | 247 | |
| **chunk** | **2152** | **794** | |

Prompts of one or two thousand tokens at depth stay bound by PCIe: nearly every expert is needed and about 290 of 512 per layer are not in VRAM.

## Decode

- BF16 matrices that are not exactly E4M3 are stored in 12 bits per weight: a byte of sign and mantissa, a 4-bit distance of the exponent below the
  row's largest, and a list of the few weights that do not fit. Every matrix is decoded and compared bit for bit while loading; 161 matrices,
  1.43 GiB less to store and to read, 14 more expert slots per layer.
- Experts copied for a decode window stay in the staging area as a cache (-8 % per step).
- After each draft the MTP head's own probability decides whether another one pays. Every draft is still verified, so the output does not depend on it.

## Quality

The rule of this work: nothing beyond floating-point rounding. What was checked:

- **Prompt path against the float32 reference** (512 tokens of a README): KL 5.1e-4, top-1 509/512 (build of 2026-12-20: 5.4e-4, 510/512).
- **Decode path against the float32 reference**, one token at a time, three texts of 512 tokens:

| text | KL old | KL new | new - old [95 %] | KL old vs new | top-1 old / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| README, mean of 3 runs each | 5.73e-4 | 5.86e-4 | +0.13e-4 [-1.1, +1.3]e-4 | 6.3e-4 | 508.3 / 506.3 |
| Python code | 17.3e-4 | 16.7e-4 | -0.5e-4 [-3.1, +1.8]e-4 | 17.0e-4 | 505 / 503 |
| medical text in a chat prompt | 5.1e-2 | 5.4e-2 | +0.3e-2 [-1.3, +2.1]e-2 | 5.8e-2 | 483 / 479 |

  The two builds are as far from each other as each is from the reference, and a single run of either build moves between 4.9 and 6.9e-4 on the
  README when only the split of experts between GPU and CPU changes: that is rounding, not a biased kernel. The top-1 count is lower by 2, 2 and 4
  of 512 on the three texts (README [-4.0, -0.3], the others include 0). On the README all of these are near-ties (the reference's two best tokens within
  0.26 logits). **Eight more runs on 2026-12-25** (code and medical text, both builds, all missing experts on the CPU or on the GPU; three runs per build with the
  ones above): code 503.3 old / 503.0 new [-3, +2], KL 17.0 / 16.1e-4 [-2.4, +0.7]; medical 485.7 / 481.3 [-11.0, +2.7], KL 4.6 / 5.3e-2 [-0.1, +1.6]e-2; the loss on the
  real next token is the same (2.637 / 2.636 and 5.785 / 5.784). Both intervals include zero, so no loss is shown; on the medical text, where the model
  itself is unsure, the runs scatter too much to exclude a small one.
- **Reproducible prompts:** the expert sums are fixed-point and the top-k is ordered, so two runs of a prompt give the same bytes, whatever the number of
  expert slots and with 1 or 3 chunks per layer (final states and MTP keys compared). The old engine did not repeat itself.
- **At depth, where no reference exists:** the loss on the text's real next tokens and the KL between builds, over the last 4095 positions.

| | KL new vs old | top-1 | old runs among themselves | loss on the next token, new - old [95 %] |
| --- | ---: | ---: | --- | ---: |
| 131K | 8.7-10.5e-4 | 98.9 % | 8.7-11.2e-4 | +0.0002 [-0.0014, +0.0018] |
| 299K | 8.1-8.3e-4 | 98.7-98.9 % | 7.6-7.8e-4, 98.7-99.0 % | +0.0003 [-0.0011, +0.0018] |

- The filtered indexer returns the keys of the full one (compared key by key in the unit tests; 1.87 million rows of a 299K-token text never needed the
  fallback). The kernels that sum in another order are compared with float64 in the unit tests and are as close to it as the ones they replace.
- Needle test, eight turns up to 496K tokens: 38/38 (as before); the last turns decode at 75-80 tok/s (59-62 before).
