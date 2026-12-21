# NemoChonk Nano on Windows / Radeon AI PRO R9700

**Evidence date:** 2026-12-21

**Status:** custom measurements on one Windows HIP machine. This is not a
`strata bench run` standard-protocol result and not a market ranking.

## Provenance

| Item | Value |
| --- | --- |
| Source | `nc-final`, commit `f019e02987e41096ca2f8d782ffbba54329211a6` |
| Measured binary | `bin-final` snapshot; SHA-256 `98ec1f035f510ec3a95886387afdf265e0f82ec63c40b5e8f3b11de439798386` |
| GPU | AMD Radeon AI PRO R9700, gfx1201, 32 GB |
| CPU / RAM | Ryzen 5 5600X, 72 GB DDR4 |
| OS / runtime | Windows 10 22H2, HIP/TheRock; AMD Software 26.12.1, display driver 32.0.32031.5009 (driver date 2026-12-13; read after the runs, no driver change known during them) |
| Model | Official `mistralai/NemoChonk-Nano-95B-A7B-Preview` safetensors, BF16 + MXFP4 |

The model weights are not included in this repository. The exact checkpoint
revision and file hashes were not recorded in the final report and must be
supplied separately if required for redistribution. The official model card
and its Mistral 5 Ecosystem Open-Weight License should be reviewed before
redistributing weights.

## Daily configuration

The measured daily launcher used the following arguments, with the model
directory replaced by a local placeholder:

```bat
strata-nemochonk --model <official-safetensors-dir> \
  --host 127.0.0.1 --port 8095 --served-model-name nemochonk-nano \
  --ctx 400000 --kv q8 --chunk 4096 --elastic 1 \
  --mtp 1 --mtp-depth 3 --mtp-adaptive 1 --cpu-threads 6 \
  --vram-reserve-gb 1.0 --mtp-draft-vocab 65536
```

`--kv q8` is an alias for `q8_0`. The long-context needle used
`--ctx 524288` and a frozen expert profile, so its results are not the same
configuration as the daily `--ctx 400000` launcher. The Q8 KV comparison used
the daily flags except for `--kv`, with the order `bf16 a`, `q8_0`, `bf16 b`
at each depth and a frozen expert profile.

## Windows HIP build

The measured build used the standalone HIP backend with Ninja, Release,
`NEMOCHONK_HIP=ON`, and `CMAKE_HIP_ARCHITECTURES=gfx1201`. See the
[AMD HIP guide](../AMD_HIP.md) for toolchain prerequisites. Representative
commands; compiler and SDK paths must be supplied by the environment:

```bat
cmake -S engine/src/nemochonk -B build-up-hip -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DNEMOCHONK_HIP=ON ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-up-hip -j
ctest --test-dir build-up-hip --output-on-failure
```

## Numerics and quantization scope

- What "the weights" are: the checkpoint ships BF16 masters plus a `qscale_weight` per 32-wide block, and Mistral's
  reference code uses the fake-quantized weight `e4m3(clamp(w / s, -448, 448)) × s`. The loader applies exactly that to
  every qscale'd tensor in every mode (`--dense-fp8` on or off), as does the float32 NumPy reference the KL numbers are
  measured against. So "BF16" below means the BF16 *storage* of those effective weights, not the raw masters (GGUFs that
  drop qscale are a few percent RMS off them). On this checkpoint (scan of all 112 qscale'd tensors, 1.3 B weights):
  every scale is a positive power of two, max |w / s| is exactly 448, so the clamp never fires and no block is zeroed.
- `--dense-fp8` packs a matrix only when every value is exactly representable
  as `E4M3 × 2^k` under its block scale. If any block fails that check, the
  matrix remains BF16; tensors without a scale also remain BF16. The reported
  pack/unpack and prefill checks had zero differences.
- This is **lossless weight storage**, not bit-identical inference. FP8 decode
  uses a different FP32 summation order, and MoE atomic reductions make
  repeated runs differ even without FP8. The atomics (float `atomicAdd` of the
  10 expert outputs into the latent accumulator, unordered) have no formal
  bound; their measured size is the BF16-vs-BF16 control below (mean KL ~8e-4,
  top-1 ~99 % at 131K-299K). A fixed-order reduction would make runs
  bit-reproducible; it is not implemented.
- The final report's en512 one-token decode gate against the FP32 reference
  recorded KL mean `5.34e-4`, median `3.6e-5`, p99 `5.7e-3`, and top-1
  `510/512`. The same report records `4.8e-4` and `510/512` after MXFP8.
  Earlier BF16 runs in the experiment log recorded KL `7–8.6e-4` and top-1
  `506–508/512`; these are different runs, not a controlled claim that FP8
  improves quality.
- For the official safetensors daily path, the `dec_q8` path is GGUF-only.
  K-quant and Strata S_K expert paths are separate and must not be conflated
  with this configuration.

## Q8_0 KV cache versus BF16

The comparison dumped the last 4096-token chunk of the 131072- and
299008-token depth prompts through `output.weight`. The BF16-vs-BF16 pair is
the engine's own noise control, not a zero-noise reference.

| Depth | Pair | KL mean | p50 | p99 | max | top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 131K | bf16 a vs bf16 b (control) | 8.48e-4 | 1.53e-4 | 1.21e-2 | 0.073 | 99.10 % |
| 131K | q8 vs bf16 a | 8.73e-4 | 1.54e-4 | 9.95e-3 | 0.169 (pos 3865) | 99.05 % |
| 131K | q8 vs bf16 b | 9.90e-4 | 1.52e-4 | 1.13e-2 | 0.170 (pos 3865) | 99.27 % |
| 299K | bf16 a vs bf16 b (control) | 7.73e-4 | 2.25e-4 | 8.15e-3 | 0.032 | 98.93 % |
| 299K | q8 vs bf16 a | 7.57e-4 | 2.25e-4 | 8.20e-3 | 0.034 | 98.73 % |
| 299K | q8 vs bf16 b | 7.57e-4 | 2.08e-4 | 8.08e-3 | 0.074 | 98.97 % |

The source report classifies the aggregate mean, median, p99, and top-1
differences as inside the BF16 control band at both depths. This is a
noise-level observation, **not proof of zero loss**:
at 131K position 3865, both Q8 pairs reach KL about `0.17`, against a control
maximum of `0.073`.

At `--ctx 400000`, the report measured 168 expert slots per layer with BF16
versus 187 with Q8 (about 10% fewer with BF16); at load the figures were 218
versus 219. Speed samples up to about 300K did not show a consistent difference,
but decode samples were only 35–51 tokens. BF16 can cost more near the 400K
limit because fewer expert slots remain. Q8 remains the daily choice; BF16 is
an alternative configuration, not a losslessness claim for Q8.

## Long-context speed and retrieval

The final needle ran eight turns to approximately 497K context. Rates below
were cross-checked against the numeric fields of the final raw artifact; no
prompts or model outputs are included here.

| Turn | Prefill (tok/s) | Decode (tok/s) | Graded checks |
| ---: | ---: | ---: | ---: |
| 1 | 1955 | 76.5 | 4/4 |
| 2 | 1899 | 73.5 | 4/4 |
| 3 | 1760 | 75.5 | 5/5 |
| 4 | 1622 | 71.7 | 5/5 |
| 5 | 1519 | 67.9 | 5/5 |
| 6 | 1431 | 61.5 | 5/5 |
| 7 | 1351 | 62.0 | 5/5 |
| 8 | 1290 | 59.1 | 5/5 |
| **Total** | | | **38/38** |

The same greedy prompt was reported to vary from 77 to 90 tok/s between runs
because of expert-cache state, promotions, CPU scheduling, and MTP acceptance.
These numbers describe this machine and configuration; they are not a
standardized speed comparison or evidence of superiority over other engines.

## Evidence limits

- Values are transcribed from the final report and existing raw numeric
  artifacts; no new benchmark run or clean rebuild was performed for this
  documentation change.
- The needle fixture uses invented facts. Raw prompts, model outputs, local
  paths, environment scripts, and credentials are intentionally excluded.
- Exact model revision/file hashes remain to be filled in if the publication
  requires them.
- The Q8 KV result is a controlled comparison against engine noise, not a
  guarantee for every prompt, context length, or hardware configuration.
