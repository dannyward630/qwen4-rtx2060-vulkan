# Qwen4 Vulkan throughput on an RTX 2060

This project records a Windows Vulkan optimization for the Qwen4-35B-A3B UD-IQ1_S model. It includes the prior runtime and the direct FP16 recurrent-state variant as source patches against a pinned llama.cpp commit.

<!-- BEGIN MEASURED RESULTS -->

## Preliminary result at eight concurrent requests

**0/3 optimized runs exceeded 200 accepted tok/s with primed prefixes.** The three optimized runs pooled **130.71 tok/s**. Across 2 matched pairs, throughput moved from **119.48** to **131.18 tok/s** (+9.8%). The paired quality score moved from **187/254** to **186/254**. Both arms used the same synthetic throughput inputs, token counts and cache reuse within each pair.

| Pair | Runtime | Actual context/request | Primed tok/s | Initial fill | Tok/s with fill | Quality | Retrieval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Before | 1,720 | 123.50 | 11.89 s | 99.68 | 94/127 | 3/3 |
| 1 | After | 1,720 | 132.35 | 13.22 s | 103.02 | 91/127 | 3/3 |
| 2 | Before | 1,720 | 115.72 | 14.47 s | 90.94 | 93/127 | 3/3 |
| 2 | After | 1,720 | 130.03 | 13.26 s | 101.53 | 95/127 | 3/3 |
| 3 | Before, deferred | - | - | - | - | - | - |
| 3 | After | 1,720–1,721 | 129.78 | 13.38 s | 101.19 | 95/127 | 3/3 |

The baseline start in pair 3 was deferred by the lab RAM guard. Pair comparisons use the two complete pairs. The three-run optimized result includes every completed rerun.

### Paired quality tradeoffs

| Pair | ARC before / after | Exact answers before / after | Matching answers | Improved | Regressed |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 35/40 / 35/40 | 7/12 / 8/12 | 120/127 | 1 | 4 |
| 2 | 35/40 / 36/40 | 9/12 / 8/12 | 117/127 | 4 | 2 |

### Earlier 32-request benchmarks

The single 206.14 tok/s result used 32 concurrent requests. These historical runs used different output lengths and host conditions. The eight-request pairs above hold the workload fixed.

| Runtime | Output/request | Actual context/request | Accepted | Primed tok/s | Initial fill | Tok/s with fill | Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short before | 512 | 1,464–1,465 | 16,384 | 196.22 | 44.98 s | 127.52 | 9/11 |
| Short after | 768 | 1,720–1,721 | 24,576 | 206.14 | 47.95 s | 147.01 | 9/11 |
| Long before | 2,560 | 3,512–3,513 | 81,920 | 191.23 | 44.72 s | 173.15 | 95/127 |
| Long after | 2,048 | 3,480–3,481 | 65,536 | 199.19 | 69.66 s | 164.39 | 98/127 |

<!-- END MEASURED RESULTS -->

## What changed

The baseline already uses IQ1/IQ2 Vulkan lookup kernels, tuned expert dispatch, FP16 recurrent-state storage, and batched greedy sampling. The optimized arm reads resident FP16 recurrent state directly during eligible one-token Turing Vulkan decode and writes it back in place, keeping the computation in FP32. It groups greedy token and score reads and retains immutable mask inputs across graph reuse. It also raises the upper limit for the widened expert matvec from 32 to 40 routed rows. That widened path is ineligible for an eight-row decode batch. Both arms run the model's full eight active experts.

See the [baseline patch](patches/01-baseline-vulkan.patch), [optimization patch](patches/02-direct-state-and-readback.patch), [writeback shader](patches/gated-delta-net-f16-state.comp), and [reference comparison](proof/direct-store.log).

## Setup

- NVIDIA GeForce RTX 2060 12 GiB (Turing), NVIDIA driver 616.92, Intel Core i5-10400 with 6 cores and 12 logical processors, 64 GiB RAM, and Windows 11 Pro build 26300.
- The upstream b12973 Windows x64 frontend reports Clang 22.1.8. The modified DLLs were built with MSVC 14.44.35207, CMake, Ninja, and Vulkan SDK 1.4.357.0. The client used CPython 3.11.9. The server and client ran at Above Normal after server readiness. [Upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
- Upstream llama.cpp commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. [Source commit](https://github.com/ggml-org/llama.cpp/commit/59b716523f1ba73be12a9f0f51eb4c072b7fa523)
- Two Unsloth `Qwen4-35B-A3B-UD-IQ1_S` GGUF shards from revision `85a51187d937d87d799be9a10fa30732ee31432c`. [Pinned model revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ1_S)
- Dedicated 4,096-token slots with Q4_0 K/V, GPU offload requested for all layers, token embeddings on CPU, Vulkan flash attention, memory-mapped lazy loading, four decode and four prefill threads, batch 4,096, microbatch 64, and GPU-backed greedy top-k of one. The eight-slot server uses 12 HTTP threads and listens on loopback.

[Exact eight-slot launch arguments, environment, model hashes, and measured runtime hashes](results/setup.json).

## Build and replay

Use an x64 Visual Studio Developer PowerShell with Git, Ninja, Python 3.11, and `VULKAN_SDK` pointing at SDK 1.4.357.0. Place both pinned model shards in the same directory and verify their SHA-256 digests against `results/setup.json`. Extract the b12973 Windows x64 Vulkan release in `C:/tools/llama-b12973-vulkan` or adjust the example paths. The build script checks the release component digests before copying the binaries into its own runtime directory.

```powershell
python build.py before --base-runtime C:/tools/llama-b12973-vulkan
python build.py after --base-runtime C:/tools/llama-b12973-vulkan
python bench/replay.py --before work/before/runtime/llama-server.exe --after work/after/runtime/llama-server.exe --model C:/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
```

The replay script starts a fresh loopback server for each arm and creates a short-lived local authorization key. It runs three pairs in alternating order with eight concurrent requests and writes local data under `bench/local-runs`. To mirror the two historical optimized workloads, use `--slots 32 --output-tokens 768 --prefix-words 928 --pairs 1` and `--slots 32 --output-tokens 2048 --prefix-words 1408 --pairs 1`, respectively, with distinct `--results` directories. These replay recipes match the optimized arms. The historical control runs used the output lengths in the table.

The measured baseline overlaid `llama.dll` and `ggml-vulkan.dll` on b12973. The optimized arm also overlaid `ggml-base.dll`. The clean-checkout recipe reconstructs those source changes and may produce different binary hashes. Both patch sets applied to the pinned source. The optimized tree configured successfully with CMake, and the regenerated SPIR-V matched the measured writeback shader bytes. The throughput and quality measurements used the original staged binaries. The replay script packages the original workload generation and grading for standalone use.

## Measurement

Each run first warms the server with an unrelated synthetic request. Each slot then receives a deterministic 928-word record and a one-token completion to prime its cache. The timed wave reuses those prefixes, appends the same short question to each, and requests 768 output tokens per slot with EOS ignored and speculative decoding disabled. Each eight-request run therefore measures 6,144 accepted tokens. The timer includes request scheduling, fresh prompt processing and receipt of the streamed responses. The numerator uses accepted token counts from the final server timing records. Cache fill uses a separate timer. Actual context in the tables is cached input plus fresh input plus output tokens, measured per request. The configured slot capacity is 4,096 tokens.

Quality checks run after timing. The suite has 127 cases, including 40 public ARC-Challenge validation questions, three retrieval prompts of 4,085 tokens, and 12 exact short-answer probes. Results report correctness and answer agreement. The same quality suite runs on every repeat. The paired comparison checks matched prompt digests, cache counts and token lengths. A setup control was stopped while correcting the activation check for the eight-row dispatch width, before any optimized run was timed. The probes measure greedy responses on this suite.

[Per-request timings, cache counts, and paired quality evidence](results/measurements.json). The matching `.log` files retain timing and activation events selected by [the export script](bench/export_evidence.py).

## Numerical checks

The Vulkan direct-writeback fixture checks scalar and vector gates at 1, 32 and 36 slots against the original explicit-cast path. It compares outputs and recurrent state. All 72,916,992 values matched exactly across the six cases. The fixture and sanitized log are in [proof](proof/). To rerun it after building the optimized runtime, use `powershell -File proof/run-check.ps1` in the same developer shell with the GPU idle.

[Data attribution and license notices](NOTICE.md).
