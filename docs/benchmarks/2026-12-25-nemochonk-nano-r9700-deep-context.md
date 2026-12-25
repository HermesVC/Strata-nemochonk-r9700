# NemoChonk Nano on Windows / R9700: contexts past 426K tokens

**Evidence date:** 2026-12-25. Custom measurements on one machine, not a `strata bench run` result. Machine, model, runtime and daily flags are
those of the [2026-12-22 report](2026-12-22-nemochonk-nano-r9700-prefill.md), with `--ctx 600000`; "before" is the build of that report.

## What was wrong

The ordered top-k of the sparse-attention indexer marks the keys it keeps in a shared-memory bitmap of 425,984 keys. Longer rows silently went back to full
score rows and the six-pass radix top-k, for prompts and for decode windows. Reads fell from ~4600 to ~2000 tok/s there.

## What changed

- The kept keys are written out in parts of 425,984, so the candidate filter and the ordered top-k serve rows of up to 1,048,576 keys.
- Prompt filter (`k_dsa_scores_filter`): 12 queries per wave instead of 8, products issued in order (fewer registers), visibility and key order looked at
  only for tiles that hold a candidate. 2.92 -> ~2.3 ms per 300 queries at 600K keys.
- Decode windows (`k_dsa_indexer_scores_window`, 2-15 tokens): queries stay in registers, the sums use DPP instead of shuffles through shared memory. The kernel
  is now bound by reading the keys: 8 layers over 575K keys take 2.5 ms instead of 5.1 for 4 tokens, 2.1 instead of 3.9 for 3.

All scores are bit-identical to the kernels they replace.

## Speed

One growing conversation over HTTP, frozen expert profile, both builds one after the other, one run each. Decode: greedy, 511 tokens, Russian reasoning / Python code.

| Context | read, before | read, after | 1.5K new tokens | decode before | decode after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 - 129K | 5572 tok/s | 5600 | 0.8-0.9 -> 0.8-0.9 s | 76.3 / 82.3 | 77.0 / 81.0 |
| 129 - 297K | 5028 | 5086 | 0.9-1.0 -> 0.9-1.0 s | 69.0 / 68.6 | 71.5 / 71.1 |
| 297 - 447K | 3996 | 4569 | 1.0 -> 0.8 s | 58.4 / 67.6 | 64.3 / 74.4 |
| 447 - 572K | **2081** | **4235** | 1.2-1.3 -> 0.85 s | 56.2 / 62.0 | 61.4 / 68.7 |
| 572K from nothing | 154 s | **118 s** | | | |

A 520,192-token prompt in one call: 127.9 and 128.6 s before, 108.0 and 108.1 s after. In the needle test, whose answers are more predictable, the turns at 516K and 590K
decode at 88-89 tok/s.

What still grows with depth is the indexer itself (29 % of a chunk at 550K before the filter change, 17 % at 250K) and the expert slots the KV cache takes (237 -> ~190 per layer).

## Quality

- **Below 426K nothing changed:** the final states of the last 4096 positions of a 131K and of a 299K prompt equal the previous build's byte for byte.
- **At 520K**, where the old path added the kept keys in the order its atomics landed, last 4095 positions:

| | KL | top-1 | loss on the text's next token |
| --- | ---: | ---: | ---: |
| old, run 1 | | | 0.6431 |
| old, run 2 | 3.1e-4 against run 1 | 99.63 % | 0.6430 |
| new | 3.3e-4 / 2.9e-4 against runs 1 / 2 | 99.63 / 99.71 % | 0.6426 (-0.0005 [-0.0017, +0.0006] to run 1) |

  The new build is as close to the old one as the old one is to itself. It also repeats itself: two builds of the new code gave equal bytes at 520K.
- **Needle test, eight turns of 72K tokens up to 590,431:** 37 of 38, every question past 426K right. The miss is the two-hop question L2 in turn 2, at 147K;
  the previous build gives the same wrong answer to the same prompt.
- **Against the reference, larger sample** (2026-12-24, build of 2026-12-22, BF16 KV cache): the released checkpoint in float32/64 on an 8192-token window of agent sessions, a
  Russian chat and code; 3328 tokens the model wrote itself are scored, 95 % block bootstrap. Text the model did not write (tool results, user messages) is left out: no build predicts it
  steadily, and it would dominate the mean.

| | KL, prompt path | KL, decode path | same top token, prompt / decode |
| --- | ---: | ---: | ---: |
| build of 2026-12-22 | 0.0018 [0.0014, 0.0022] | 0.0016 [0.0013, 0.0019] | 98.38 / 98.41 % |
| first build of 2026-12-18, before these kernels | 0.0017 | 0.0018 | 98.11 / 98.62 % |

  The speed gained since then cost no measurable quality. Of the 1439 tokens the reference gives at least 90 %, none changed. Not repeated on the build of this report, whose
  prompt output is the same bytes at 131K and 299K.
- Unit tests: 164 checks. The top-k against a host sort at 425,983 / 425,984 / 425,985 / 445,984 / 854,968 / 1,048,576 keys with ties cut across the border of a part;
  the filter against the dense path at the same depths with missing and overflowed lists and negative bounds; the window scorer bit for bit against the
  per-query kernel for windows of 2-15 tokens up to 575K keys.

Not tested: contexts past 590K in the engine (the kernels are tested to 1,048,576 keys).
