# NemoChonk Nano GSQ-RCO IQ3_S on Windows / R9700

**Evidence date:** 2026-12-26. Custom measurements on one machine, not a `strata bench run` result. Machine, runtime and daily flags are those of the
[2026-12-25 report](2026-12-25-nemochonk-nano-r9700-deep-context.md) (`--ctx 600000 --kv q8`, drafts on).

**Model:** `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, IQ3_S, 39,965,122,144 bytes: experts IQ3_S / IQ3_XXS / IQ2_S / IQ2_XXS, dense matrices IQ2 .. IQ4_XS,
Q4_K, Q8_0 and BF16. The GGUF has no draft layer; it comes from the released checkpoint (`--mtp-dir`). "MXFP4" below is that checkpoint on the same engine.

## What changed

- **No int8 activations.** The K-quant kernels round activations to int8 and leave prompts to slow paths. The new kernels turn the integer codes into BF16, which holds every code of
  these types exactly, multiply them on the matrix cores and apply the block scales to fp32 partial sums. No weight is rounded, except once to BF16 for the dense prompt GEMMs.
- **Weights are laid out again while loading**: the same bits in the same number of bytes, in the order a wave reads them (`nc_tile_quant.hpp`). One loop then serves prompt
  experts, decode windows and dense products (`nc_tile_kernels.cu`).
- **The rest of the fast path** now takes such experts: prompt passes, staging area, exclusive host copies, and an expert pool whose layers may have experts of different sizes.
- Sums over a token's experts are in fixed point in decode too, so the result does not depend on which experts were cached.
- **For the MXFP4 checkpoint:** its decode windows use the matrix cores as well. Prompts are untouched.

A GGUF with other expert types stays on the K-quant kernels, and the engine says so while loading. `NC_IQ_KERNEL=int8` forces them.

## Speed

One growing conversation over HTTP, one run each, greedy, 511 tokens, Russian reasoning / Python code. MXFP4: 2026-12-25.

| Context | read, MXFP4 | read, IQ3_S | 1.5K new tokens | decode MXFP4 | decode IQ3_S |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 - 129K | 5600 tok/s | 5524 | 0.8-0.9 -> 0.4 s | 77.0 / 81.0 | **121.9 / 135.4** |
| 129 - 297K | 5086 | 5017 | 0.9-1.0 -> 0.4-0.5 s | 71.5 / 71.1 | **121.1 / 124.3** |
| 297 - 447K | 4569 | 4563 | 0.8 -> 0.4-0.5 s | 64.3 / 74.4 | **106.1 / 121.1** |
| 447 - 572K | 4235 | 4245 | 0.85 -> 0.5 s | 61.4 / 68.7 | **95.9 / 117.4** |

| Eight short greedy chats, tok/s | Russian | English | code | all | ms per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4, build of 2026-12-25, measured again | 89.4 | 109.8 | 98.9 | 97.8 | 24.4 |
| MXFP4, this build | 88.1 | 115.0 | 101.7 | 98.8 | 23.9 |
| IQ3_S, this build | **170.2** | **190.1** | **171.6** | **176.6** | **13.9** |

Memory with IQ3_S: 362 expert slots per layer (301 when the KV cache is full) instead of 236 (189). An expert is either in VRAM or in RAM, so RAM holds 14.8 GiB of experts instead of
the file's 33; the whole process stayed at 17.3-17.4 GB while a conversation grew from nothing to 573K tokens.

## Quality

3328 tokens the model wrote itself, BF16 KV cache, 95 % block bootstrap. Two references in float32/64: the GGUF's **own** weights, which shows what the engine adds, and the released
checkpoint, which shows what the quantization costs.

| | KL | same top token |
| --- | ---: | ---: |
| **Against the GGUF's own weights** | | |
| this engine, decode | 0.0017 [0.0015, 0.0020] | 98.4 % |
| this engine, decode, two other summation orders (an earlier build; another recurrence kernel) | 0.0014, 0.0015 | 98.6, 98.4 % |
| this engine, prompt path | 0.0016 [0.0013, 0.0019] | 98.5 % |
| Strata 0.1.93, its float kernels | 0.0014 [0.0013, 0.0016] | 98.3 % |
| **Against the released weights** | | |
| IQ3_S on this engine, prompt / decode | 0.0356 / 0.0353 | 92.3 / 92.0 % |
| IQ3_S on Strata 0.1.93, prompt / decode (2026-12-24) | 0.0351 / 0.0337 | 91.9 / 92.2 % |
| MXFP4 on this engine, decode, with the new window kernels | 0.0017 [0.0014, 0.0021] | 98.1 % |
| MXFP4, build of 2026-12-22, decode | 0.0016 [0.0013, 0.0019] | 98.4 % |

- **The engine adds rounding only**, as much as with the MXFP4 checkpoint and as much as official Strata's float kernels on this file. One run proves little here: builds that differ only in the
  order of additions land between 0.0014 and 0.0018. Nobody changed one of the ~1430 tokens the reference
  gives at least 90 %.
- **The quant itself is a real step away from the released weights**: about 20 times the KL of the MXFP4 checkpoint on this engine. Three agent benchmark tasks run on official Strata with this file
  came out at the level of the MXFP4 weights, one run each; they were not repeated on this engine.
- **Needle test, eight turns of 72K tokens up to 583K:** 38 of 38.
- **MXFP4 prompts:** final states, logits and the attention keys of every position of a 131K and of a 520K prompt equal the previous build's byte for byte.
- Unit tests: 168 checks. New: the layout bit for bit on random blocks of eight types; all kernels against fp64, 1-64 tokens per group, padded rows, mixed types in one launch; the slot
  formula of the pool. The compiled MXFP4 prompt kernels are unchanged.
- The GGUF's tokenizer gives the official one's prompt tokens on three requests (Russian with emoji, 60 KB of code, a tool call with its result).

Not tested: other cards (the kernels exist for gfx12 only), GGUF files with a draft layer of their own, contexts past 590K.

## Tried without a gain

- Kernels reading missing experts straight from page-locked RAM: the PCIe transfer costs the same.
- One kernel for dense matrices of all types: twice the registers, slower. One launch per type is what is used.
- Eight waves sharing one copy of the activations in the prompt kernels: 2-5 % of the expert time. Without any memory read these kernels still take 84 % of their time.
- Drafts of 4 or 5 tokens, a lower promotion threshold, host copies of all experts: inside the noise.
