# GEAK fast lane, prebuilt vLLM kernels, and two more tests
Work of 25 December 2026, on a PC without an AMD GPU. Emulator times mean nothing, so there are none here. GPU times were measured on an NVIDIA A4000.

**On this page:** [GEAK lane](#1-geak-cpu-fast-lane-works-calculated-saving-28-to-35--of-gpu-test-time) · [vLLM kernels](#2-part-1-mi300x-kernels-can-be-built-ahead-without-a-gpu) · [geometric-nn-ops](#3-part-2-amds-geometric-nn-ops) · [The checker](#4-part-3-one-command-that-says-pass-or-fail)

How to use the tools: [`geak-lane/`](../geak-lane/README.md) · [`vllm-prebuild/`](../vllm-prebuild/README.md) · [`check/`](../check/README.md)

## 1. GEAK CPU fast lane: works. Calculated saving: 28 to 35 % of GPU test time
With `geak-lane/`, a copy of AMD's public GEAK V5 checks each new kernel in the emulator before the GPU test. It is off by default: one new folder and 9 changed lines, installed with `geak-lane/install.sh GEAK_DIR`.

**Does it stop the right kernels?**
- Planted set: **25 of 25 broken kernels stopped, 0 of 12 good ones stopped.** 11 to 30 kernels per minute on 10 cores.
- 71 real recorded kernels from GEAK v3.2: 63 pass, 7 fail, 1 unclear (goes to the GPU). One of the 7 is a topk kernel recorded as 1.31x faster that **returns wrong values**; I confirmed it on the A4000.

**GPU time** (measured with GEAK's own tests on the A4000, because there is no AMD GPU here):

| Task | Full test, correct kernel | With the lane | Correct but not a winner |
|---|---|---|---|
| GEMM | 41.2 s | 24.2 s | -41 % |
| RMSnorm | 43.4 s | 21.6 s | -50 % |
| topk | 38.0 s | 21.8 s | -43 % |

- A broken kernel costs 9 to 16 s without the lane and 0 s with it. A possible winner costs 3 to 4 s more, because it still gets the full GPU test.
- **Whole run, calculated** with AMD's recorded rate (22 of 85 attempts kept) and no broken kernels: GEMM 28 %, topk 29 %, RMSnorm 35 % less. With 11 of 69 kept: 33 to 41 %.
- Most of it comes from moving the correctness checks of all correct kernels to the CPU. Stopping only the broken ones saves 0 % with no broken kernels and 10 to 15 % if 30 % are broken.

**When it saves nothing**
- **Total time hardly changes: -5 % to +9 %** (22 of 85 kept), since the CPU check takes 7 to 17 s itself. V5 keeps the GPU reserved for one task all the time, also while the agent thinks. So the gain is only real if another task uses the GPU meanwhile.
- When most kernels are winners, when timing is nearly the whole test (checks under about 27 %), and for HIP or assembly kernels, which the lane can't check.

**Was the fastest candidate a wrong one?** Recorded: yes in 1 of 16 aiter GEMM sweeps, in 1 quantized GEMM run, and in 2 of 6 GEAK v3.2 kernels. Small sizes catch 6 of the 7 failing recorded kernels, but miss the topk one and the quantized GEMM winner. So the lane also runs the real sizes, up to 600 MB, and the winner still needs the full GPU test.

**Steps of a new kernel in V5:** the agent writes it (GPU reserved, not needed) -> source check (CPU) -> correctness gates (GPU today, **CPU with the lane**) -> timing (GPU) -> second timing if close (GPU) -> keep or drop (CPU) -> two cold checks and the final test of the winner (GPU, unchanged).

**Not proven:** the lane on a real AMD GPU, or inside a full GEAK run with an agent. I tested GEAK's real measuring and evidence steps with it.

## 2. Part 1: MI300X kernels can be built ahead without a GPU
- **Count:** vLLM's tuning of its Triton MoE kernel tries 40,000 raw settings. After vLLM's own pruning (Mixtral-8x7B sizes) 21,952 build jobs with **43,904 different kernels** are left. (Qwen3-30B-A3B: 25,760 settings.)
- **Build time, all of them, 10 cores: 61 minutes**, 0 failed, 3.4 GB. One by one: about **5.5 to 6.3 hours**. I calculated that from two samples built both ways (704 jobs: 216 s against 40 s; 200 random jobs: 271 s against 141 s); I did not run the full one-by-one build. About 1 % of the settings (256x256 tiles with 1 wave) take 38 % of the time.
- **Proof in the emulator:** all 43,904 kernels were found in the prebuilt cache and loaded on the emulated MI300X, **0 compiled**. 3,716 random settings (7,432 kernels) also ran: all outputs right, no race.
- **Byte for byte:** 440 of 440 normally built kernels have the same GPU code and metadata. Only a small list file differs, because it holds the full folder name. So a cache moved to another folder misses every kernel until its names are corrected (`prebuild.sh move`).
- **What must match on a real MI300X machine:** the same Triton version in the same install path, the same `fused_moe.py` (one new line above a kernel is enough to compile it again), the same GPU name (gfx942), the same tuning sizes, and the same `TRITON_DISABLE_LINE_INFO` setting. The cache folder, vLLM's folder and the ROCm driver version do not matter for the key. Not tested on a real MI300X.
- **One clean command:** `vllm-prebuild/prebuild.sh build | move | check`, with a README. Tested from an empty folder with both kernel sets: 11 of 11 cases right each, also the ones that must fail (moved cache, other GPU, changed kernel, missing file).
- **vLLM's other Triton kernels too:** attention with split decode and KV cache writing (10 common model shapes, 1 to 8 GPUs) 2,182 kernels, DeepSeek-style MLA 1,344, LoRA 246. Together **3,772 kernels, about 14 minutes on 2 cores, 1.4 GB, in one shared cache that I then moved. 0 compiled when loaded in the emulator, and 0 missing in 60,000 random batches.** My first batch lists had gaps; the random batches found them. Not covered: more than 32,768 tokens per batch, very short context limits (16 tokens or less), attention with FP8 or INT8 KV cache (MLA has bf16 and FP8).
- **Watch out with Triton 3.8.0:** its compiler has a known bug that can give wrong output (llvm-project #225054). I searched all 47,676 prebuilt files for its pattern: 260 MoE kernels have it, 0 of the others. That pattern alone proves nothing, so I rebuilt and ran all 260 settings on real numbers: **260 of 260 right.** (4 of them came out without the pattern in my test, so 256 count as a test of it.) The second known 3.8.0 bug (Triton #11696, a missing wait in the ping-pong schedule) can't affect them: none of the 47,676 files uses that schedule, and in all of them every shared-memory read is waited for before a barrier (`scripts/pingpong_scan.py`).

## 3. Part 2: AMD's geometric-nn-ops
99 cases on each emulated GPU, against plain float64 math. MI300X: 80 right, 12 wrong, 7 don't start. MI350X: 82, 12, 5.
- **New, not in their public issue list:** the Triton triangle update stops with a CompilationError when a norm weight or bias is `None`. `None` is the function's own default, and the PyTorch version accepts it. Cause: `triton_layernorm` has no switch for a missing weight or bias; the linear layers have one for bias. Confirmed on the A4000. Script: `repro/trimul_none_norm.py`.
- **All other failures are already reported:** wrong output and writes outside the buffer for sliced or expanded inputs (#16), too much shared memory for wide heads (#19), layer norm with large offsets or tiny values (#21), fully masked rows (#24).
- **Races:** 40 reports in 10 cases of `_attn_bwd_dbias_dq`. A barrier always lies between the write and the read, but the wait before it is missing. AMD's compiler often leaves it out on purpose, and all outputs were right here. It can still go wrong on a real GPU (Triton #11696 did, on MI300X; AMD's own question about it, rocm-systems #18029, is open). So: unclear, needs a real GPU.

## 4. Part 3: one command that says pass or fail
`check/check.sh ORIGINAL.py CHANGED.py DRIVER.py` (or an AgentKernelArena task folder as the driver). It answers PASS, FAIL or UNCLEAR with the reason. Only problems the original does not have on the same Triton version count.
- 89 changed copies of 24 AMD kernels: **45 of 45 real planted bugs got FAIL, 0 of 38 harmless changes did** (1 UNCLEAR). 6 more planted changes change nothing at the sizes used, so they pass.
- The first run found 44 of 45. The missed one, an attention kernel, only breaks above about 512 tokens. The checker now also tries a larger odd size, and at 1,037 tokens it sees 24,576 bytes written outside the buffer.
- If a barrier lies between the two instructions and only the wait before it is missing, the answer is UNCLEAR, not FAIL (an earlier version said PASS with a note, which was too optimistic).
- **208 more harmless changes, final checker: 187 PASS, 21 UNCLEAR, 0 FAIL.** Of the UNCLEAR ones, 17 are large kernels that did not finish all sizes in time, and 4 have a new write-after-write report whose values could not be compared.
- Idea taken from AMD's AgentKernelArena: fixed sizes with odd ones, and a separate slow reference for right and wrong.

