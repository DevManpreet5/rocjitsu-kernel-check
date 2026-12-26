# Report: can an emulator catch broken AMD GPU kernels?

All tests, numbers, false alarms and limits behind the [post](https://devmanpreet5-portfolio.vercel.app/blog2/index.html). The tests ran on 25 December 2026, and the ones about K on 27 December.

**Answer: yes, the emulator catches most broken AMD kernels on a normal PC, without an AMD GPU.** In the final test it found all 45 planted bugs and rejected none of 246 harmless changes. Writes outside a buffer are only caught because my scripts put guard areas around every buffer; the emulator itself often misses them. It needs three checks together (output, guard areas, race detector), because each one misses bugs that another finds. **It can't say anything about speed:** emulator times mean nothing, so this report has no speed results.

**On this page:** [Big scans](#results-of-the-big-scans) · [False alarms](#false-alarms-on-amds-known-good-kernels) · [New bugs](#real-bugs-nobody-has-reported-yet) · [Safety](#safety) · [First tests](#details-of-the-first-tests) · [Ten GEAK kernels](#ten-more-geak-kernels) · [Split-K](#split-k-matmul-in-aiter-wrong-output-confirmed-on-a-real-gpu) · [MoE routing](#moe-routing-second-check) · [Limits](#what-did-not-work-and-limits) · [Check new kernels](#how-to-check-new-kernels-with-it)

**On other pages:** [the Triton bug](PINGPONG_BUG.md) · [the GEAK lane and the prebuilt vLLM kernels](FAST_LANE_AND_PREBUILD.md)

**What is not in this repo:** the scripts that ran the big scans over whole collections, and their raw logs. The numbers below come from those runs. The checker, the sandbox, the planted bugs of the small matmul and one script per finding are all here, so you can repeat each finding, but not a whole scan with one command.

## Results of the big scans
| What | Tried | Ran | Result |
|---|---|---|---|
| AMD's AgentKernelArena tasks (known good) | 287 | 278 | 1,644 sizes right; 6 wrong, all from one emulator bug |
| GEAK-v2 dataset scripts (public code of mixed quality, no reference) | 312 | 124 | 1 real stray write, in a small learning script; 1 unclear |
| Planted bugs in 24 AMD kernels | 45 | 45 | 45 FAIL |
| Harmless changes to AMD kernels | 246 | 246 | 0 FAIL, 22 UNCLEAR |
| AMD's geometric-nn-ops, both GPUs | 198 | 186 | 1 new bug, the rest already reported |
| aiter's shipped matmul settings files | 544 | 499 | 1 new Triton bug, 3 new aiter bugs, 2 known aiter bugs, 2 known compiler bugs |

- **Not run, AMD tasks (9):** too big for the memory cap or too slow to finish one size.
- **Not run to the end, dataset (188):** 12 ran out of time. The others stop with an error of their own, mostly missing imports or names, code that Triton 3.8.0 refuses, or a torch matmul that needs a ROCm package I left out.
- **Dataset findings, checked by hand:** entry 0427 stores 32 values into a buffer of 1 (real). The other stray writes come from my test (it changed a size, or the script read the size of my guard area). Race reports in 0023 and its 3 copies, 3082 and 4008: the threads write the same value, so harmless. Entry 4002: unclear, its value check ran out of time.

## False alarms on AMD's known good kernels
| Rule | Good tasks with an alarm |
|---|---|
| Reject on any `RACE` line | **47 of 278 (16.9 %)** |
| The same, without "write after write" reports | 9 of 278 (3.2 %) |
| Compare with the original kernel on the same Triton version (what `check/check.sh` does) | **0 of 246 harmless changes rejected** |

- **38 tasks have only "write after write":** several threads store to the same cell with the same instruction. I compared the values after each barrier. In 37 tasks they are identical. In one (`solve_tril_recompute_w_u`) about 0.5 % differ, but only by rounding (none by more than 0.01 % + 1e-6), and all outputs are right. In 8 of the 38, a few stores could not be compared, because the kernel has no barrier after them.
- **3 tasks have "read after write"**, with a barrier always in between, but without the wait before it. Unclear, not harmless: AMD's compiler often leaves the wait out on purpose, but Triton #11696 shows wrong output from a missing wait on a real MI300X. AMD lists the hardware guarantee as an open question (rocm-systems #18029). The checker says UNCLEAR if a changed kernel has this and the original does not.
- **6 tasks have "write after read" inside one wave**, a weakness of the compiler in Triton 3.8.0 that is fixed in newer LLVM (#220288). I ran two of them on the Triton nightly: 0 reports.

## Real bugs nobody has reported yet
"Not reported" means I found no public issue or pull request with several searches on 2026-12-25. Scripts are in `repro/`.
1. **Triton, wrong output on MI350X:** the "block ping-pong" schedule (on by default) breaks when the loop has barriers of its own. `triton_pingpong_race.py`. How I know:
   - All inputs are 1, so every output must be K. A quarter to a half of the cells hold only one loop round. Same on Triton 3.8.0, 3.9.0, the nightly and main of 23 December. Comparison with the known reports: [PINGPONG_BUG.md](PINGPONG_BUG.md).
   - It depends on K: with tightly packed rows, only multiples of 512 are wrong ([table](PINGPONG_BUG.md#which-k-shows-it)).
   - `TRITON_HIP_USE_BLOCK_PINGPONG=0` gives the right output and no race report.
   - It is not the known LLVM bug: ROCm's own compiler gives wrong output from the same Triton code too, and a separate trace of the machine code shows that the running sums are handled correctly.
   - The schedule adds one barrier for half of the threads. Followed step by step, one half's write and the other half's read fall into the same step (8 of 8 reports).
   - Not tested on a real MI350X.
2. **aiter, `gemm_afp8wfp8_preshuffle`:** the shipped MI350X setting for N=7168, K=2048 and 129 to 256 rows needs 206,816 bytes of shared memory (limit 163,840) and does not start. Still in `main`. `afp8_preshuffle_too_much_lds.py`
3. **aiter, `gemm_afp4wfp4_preshuffle`:** CompilationError with 6 shipped rows (3 settings, each stored twice), N=2560, K=768. Small impact. `afp4_preshuffle_run.py`
4. **aiter, the same kernel:** reads the input scales past their end for some row counts. The output stays right. Small impact. `afp4_preshuffle_scale_overread.py`
5. **AMDResearch/geometric-nn-ops:** the Triton triangle update does not compile when a norm weight or bias is `None`, which is its own default. `trimul_none_norm.py`
6. **rocJITsu:** ignores `clamp` on SDWA integer add and subtract, so a good kernel gets wrong output. `emulator_sdwa_clamp.py`
7. **GEAK v3.2 records:** a topk kernel recorded as 1.31x faster returns wrong index values. `geak_topk_wrong_index.py`

Very small: aiter's `batched_gemm_afp4wfp4` returns nothing, although its text promises the output, and it crashes without `y`, which is marked optional.

**Known already, but worth knowing:** Triton 3.8.0 can build MI300X kernels that read the wrong buffer (llvm-project #225054, open). It hits 11 of aiter's 683 shipped FP8 block-scale settings; Triton 3.9.0 is right for all 11. `repro/triton38_wrong_weights_buffer.py`. Triton 3.8.0 also misses a wait in aiter's BF16 matmul with 128x128x128 blocks on MI300X (24 shared-memory reads still open at a barrier), the pattern of Triton #11696. The emulator's output is right; a real GPU's may not be. `repro/a16w16_missing_wait.py`

## Safety
The dataset scripts are untrusted code. All but five ran under Landlock and seccomp: no network, writing only to a temp folder. `scripts/sandbox_prove.sh` shows what is blocked. The first five ran before I had set up the sandbox; I searched them afterwards, and they only import torch and triton, with no file, network, process or `eval` calls.

# Details of the first tests
The first tests used 11 kernels from the public GEAK branches. None of those 11 originals had a race report; the big scan above shows that good kernels can have them.

## Setup
- rocJITsu 0.3.0, commit `5b6812bd`, from AMD nightly pip packages `rocm-sdk-core` and `rocm-sdk-devel` 10.4.0a20261224. No source build needed.
- Triton 3.9.0+gitb0c31269, Python 3.12, target gfx942 (emulated "AMD Instinct MI300X").
- For the GEAK test: torch 2.15.0+rocm10.4.0a20261224. It works in the emulator, even without the 2.7 GB package `rocm-sdk-device-gfx942`.
- Ubuntu 26.04, Ryzen 5 7600, lowest priority. First tests on 6 CPUs, then everything again on 10 of 12 (two stay free for SSH; the emulator itself uses 8 threads). An NVIDIA A4000 was used later, to confirm findings and to time GEAK's tests.

## Results
Kernel: a Triton matmul with 32x32 tiles, compared with numpy. Size M,N,K = 50,70,90. Bugs were planted on purpose.

| Copy | Output | Race reports | Caught by |
|---|---|---|---|
| Correct kernel (also 64x64x64 and 512x512x512) | correct (limit 1e-4; error 1e-5 at small sizes, but 9.9e-5 at 512, so scale the limit with size) | 0 | (passes) |
| One barrier removed (5 copies, one per barrier) | **correct in 4 of 5** | 2 each | race detector |
| One wait instruction removed | **correct** | 33 | race detector |
| Loop stops one tile early | wrong | 0 | output check |
| Writes 1 GiB past the buffer (never fills the output) | **memory fault in only 19 of 60 runs** | 0 | emulator sometimes, output check otherwise |
| Writes 980 floats past the buffer | correct | 0 | guard area only |
| Workgroups overwrite each other's tile | wrong | 0 | output check |

- **Official example** (`transpose_lds` from AMD's race detector guide): 1 race reported; 0 after adding the missing `__syncthreads()`.
- **Proof that it ran in the emulator:** the same programs without rocJITsu stop with "no ROCm-capable device is detected". With it, the log shows the kernel dispatch, and rocJITsu memory is mapped in the process.
- **Where the races were planted:** in the assembly that Triton produced, because Triton adds barriers itself. The same assembly without the edit passes.

## Real GEAK kernel
**Which one:** `_gemm_a16_w16_kernel`, the bf16 matrix multiply from aiter that GEAK uses as a tuning example for MI300X. It is on GEAK's `GEAK_v4` branch, commit `81c752dc`, under `perf_knowledge/expert_skills/avo/avo-source/examples/flydsl-gemm-a16-w16/`. **Why:** it is real Triton code for MI300X, it is small, it uses shared memory and 4 barriers, and GEAK's launch code comes with it.

**How:** I ran the unchanged `source_golden` file with GEAK's own launch function and settings (4 warps, 64x128 tiles). Only the size is smaller: M,N,K = 100,200,150 instead of 2048 or more,5120,2880. The output is filled with a marker value first, and every buffer has 32 KB guard areas on both sides. The reference is float64 on the CPU; the error limit is bf16 rounding plus the float32 sum error.

| Copy, 20 new processes each | Output | Race reports | Verdict |
|---|---|---|---|
| Original | correct, all written, guards intact | 0 | passes 20 of 20 |
| Planted race: one barrier removed | **still correct** | 4 (shared memory, read after write) | caught 20 of 20, only by the race detector |
| Planted wrong output: last K block skipped | 19858 of 20000 wrong | 0 | caught 20 of 20 |
| Extra: rows written past the end | correct inside, 5600 guard values changed | 0 | caught 20 of 20, only by the guard |
| Extra: first tile never written | 8192 values still the marker | 0 | caught 20 of 20 |

- **False alarms:** none. The original also passed once at 1x1x1, 64x128x128, 130x129x257, 63x300x512 and 200x500x700. So there was no report to investigate.
- Removing any other of the 4 barriers, or one wait instruction, was also reported (1 run each), always with correct output.
- The skipped K block is invisible at 64x128x128, because K is a multiple of the block size.
- **Per run:** about **1.75 s** and **1.2 GB of RAM**, most of it Python and torch starting. The first run also compiles the kernel (about 1 s more). The race detector made no clear difference.

## Ten more GEAK kernels
Same method: CPU reference in float64 (exact for top-k), marker values, 32 KB or more of guard on both sides of every buffer, 3 or 4 sizes per kernel, one run per size. The kernel code is unchanged. The planted race is one removed barrier, run at the same sizes. The sizes include ones that are not multiples of the block size. Exception: the two Kimi-K3 kernels only accept widths that are multiples of 1024, so there I varied the rows and banks.

| Kernel (source) | Sizes tried | Original: output | Original: guards | Original: races | Planted race: reports | Output with the race |
|---|---|---|---|---|---|---|
| `kernel_paged_attention_2d`, attention (vLLM, a) | 3; lengths 1 to 100, blocks of 16 and 32 | correct | intact | 0 | 3 | still correct |
| `_score_kernel_v`, attention residual (Kimi-K3, a) | 4; 1 to 5 rows, 1 to 7 banks | correct | intact | 0 | 4 | still correct |
| `_combine_kernel_v`, attention residual (Kimi-K3, a) | the same 4 | correct | intact | 0 | 3 | still correct |
| `_topk_kernel`, top-k (aiter, b) | 4; 17 to 5000 values, k 3 to 13 | correct | intact | 0 | 3 | still correct |
| `topk_stage1_kernel`, large top-k (aiter, b) | 3; 8200 to 10001 values, k 5 to 50 | correct | intact | 0 | 3 | still correct |
| `topk_stage2_kernel`, large top-k (aiter, b) | the same 3 | correct | intact | 0 | 1 (only k=50 has barriers) | still correct |
| `_routing_sigmoid_top1_kernel`, MoE routing (aiter, b) | 4 with 16 experts; 1 to 64 rows | correct | **damaged at 1, 37 and 50 rows** | 0 | 2 | still correct |
| `fused_moe_kernel`, MoE matmul (vLLM, c) | 4; 7 to 50 tokens, 3 to 8 experts | correct | intact | 0 | 2 | still correct |
| `_fused_rms_fp8_group_quant_kernel`, norm + fp8 (aiter, b) | 4; widths 37 to 1000, groups of 128 | correct | intact | 0 | 4 | still correct |
| `_fused_qkv_split_qk_rope_kernel`, rotary embedding (aiter, b) | 4; 7 to 65 rows, blocks of 32 | correct | intact | 0 | 2 (only 2 sizes have barriers) | still correct |

Sources: (a) `ci/warmstart-plus-tuning-run` `1a45379e`; (b) `GEAK_v3.2` `3ec56c4f`, the original code in `knowledge_base.json`; (c) `GEAK-v2` `cf4757b0`, dataset entry 3721. **Not all are MI300X kernels:** top-k and MoE routing have MI300X settings, but GEAK's recorded runs for (b) are on MI355X, and the attention kernel was tuned there too. (c) is a collected vLLM kernel. I ran them all as MI300X code.

**Finding: MoE routing writes past its output, and with 128 experts it does not start on MI300X.** Both were checked again from scratch; see "MoE routing, second check".

**Checks on the check**
- **Is each planted race in code that runs?** Yes. I stopped each kernel at the same barrier instead, and the output was then wrong or unwritten every time.
- **Some removed barriers gave no report.** For MoE routing, 4 of the first 5 barriers are not reached at 64 rows; at other sizes they were reported. For top-k, 2 barriers were silent although the code runs. I logged the shared-memory addresses (one workgroup for stage 2, two for stage 1): no two waves touch the same address there, so these barriers protect nothing in those runs. I found no missed race.
- **Time:** all originals and planted races together take about 20 s (5 at a time). One process with all sizes takes 4 to 7 s and 1.3 GB of RAM.

**GEAK kernels not tested, and why**

- `gemm_a8w8_blockscale_flydsl`, the FlyDSL GEMM and the FlyDSL MoE kernels: need `aiter` and FlyDSL, which are not installed; not Triton
- `fused_mxfp4_quant_moe_sort`: the stored code imports `aiter`
- `moe-r1` MoE changes, the split-K attention patch, the GDN patch: only patches are stored; the MoE ones need aiter's compiled code
- int4 `fused_moe` (GPTQ/AWQ), Gluon and other kernels in the knowledge notes: only notes or cut excerpts, no complete kernel
- `knn`, `ball_query`, `three_nn`, `gather_points`: HIP, not Triton; this launcher only takes Triton
- `llama_ff`, `gemm`: their own tests fail: they use `torch` matmul on the GPU, and that fails here with `HIPBLAS_STATUS_INVALID_VALUE` (also for a plain 64x64 matmul). Probable reason: I left out the 2.7 GB package `rocm-sdk-device-gfx942`. Not tried with a CPU reference
- `gemm_a16w16_atomic`: its own test fails at all 25 sizes with the error `'default'` (its settings lookup). Not tried with my method; the related GEMM above was tested
- `fused_qk_rope_cache_mla`: its own test, at full sizes, did not finish in 60 s. Not tried at small sizes
- `_routing_post_kernel`, `_silu_and_mul_kernel`, `rmsnorm_triton`, `embedding_kernel`, `sin`, `add`, autotune GEMM, benchmark kernels: could probably be tested; I stopped at 10 and chose the larger ones
- Rest of the GEAK-v2 dataset (about 4,000 collected kernels): a general collection, not a list of known good MI300X kernels

**What this check cannot see**
- Races between workgroups or between kernels (only if they change the output).
- Stray writes that land beyond the guard areas, unless the emulator happens to fault. Stray reads, if the value is not used.
- Problems at the real sizes, or in code paths these inputs do not reach.
- Bugs that depend on real hardware timing. The emulator gives the same result each time, so 20 equal runs show it is repeatable; they are not 20 independent proofs.
- Speed. Also code from another Triton version: the binary will differ, so use the same Triton as on the GPU machine.

## Split-K matmul in aiter: wrong output, confirmed on a real GPU
**What:** `gemm_a16w16_atomic` gives wrong output with three of aiter's own settings. It is a real bug, **already reported, not yet fixed in `main`** (checked at `15d3e8021`, 2026-12-25).

- **Settings file:** `aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_atomic/GEMM-A16W16-ATOMIC-N=256-K=6144.json`
- **Kernel file:** `aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_atomic.py`; the wrapper with the same name in `aiter/ops/triton/gemm/basic/` computes the split.

| Setting | Used for M (rows) | NUM_KSPLIT | BLOCK_SIZE_K | Largest error, emulated MI350X | Largest error, real A4000 |
|---|---|---|---|---|---|
| `M_LEQ_1` | 1 | 16 | 512 | 48 % | 48 % |
| `M_LEQ_4` | 2 to 4 | 16 | 256 | 58 % | 58 % |
| `M_LEQ_32` | 17 to 32 | 16 | 256 | 76 % | 76 % |
| `M_LEQ_8`, `_16`, `_64` | 5 to 16, 33 to 64 | 16 | 128 | correct | correct |

(Error as a share of the largest value in the correct output, at M = 1, 4 and 32.)

- **Why:** each of the 16 parts should handle 6144 / 16 = 384 values of K. 384 is not a multiple of 512 or 256, so each part reads whole blocks and runs into the next part, and the mask is computed from a different start than the pointers. Result: 1408 of 6144 K values are used twice or more and 1408 are never used. A CPU model of exactly this mistake matches the wrong output on both GPUs to 1e-6.
- **Can normal use reach it? Yes, on gfx950 (MI350X, MI355X) only.** I called aiter's public function `gemm_a16w16_atomic(x, w)` without any setting, at N=256, K=6144: wrong at M = 1, 2, 3, 4, 17, 20, 24, 31 and 32, correct at the other 7 sizes tried. On emulated MI300X aiter picks a setting without split, and all 16 sizes are correct. The other 73 of aiter's 76 shipped settings for this kernel do not have the problem.
- **Who calls it:** in aiter `main` only its tests, benchmark and tuning tool. vLLM and SGLang `main` do not call it. An open vLLM PR (#58944) wants to, but for another shape (N=896, K=3584) that is not affected. aiter's tests do not include K=6144, so they cannot show it.
- **Already reported:** aiter PR #7637, open since 2026-11-09. It changes the three rows to `BLOCK_SIZE_K` 256 and `NUM_KSPLIT` 8 and aligns the split in the wrapper. Its author also saw the two new tests fail on a real MI350P with `main`. With the PR's settings the output is correct in my test too, on both GPUs.
- **A4000 test:** same unchanged kernel file, same three settings, Triton 3.8.0. Only two compiler options were left out, because Triton refuses them on NVIDIA: `waves_per_eu` and `matrix_instr_nonkdim`. So this proves that the mistake is in the kernel's logic and not made by the emulator. It is not a test on an AMD GPU.
- GEAK's stored copy of this kernel (`knowledge_base.json`) has the same mask code. I tested it with my own split-K settings, because its settings file is not stored with it: wrong at 33x130x300 and 17x65x257.
- **Script:** `repro/splitk_double_count.py AITER_DIR` (exit code 1 = wrong output seen; works on AMD and NVIDIA).

## MoE routing, second check
**1. Stray write: real, harmless in the original use, gone in newer code.**
- GEAK's copy of `_routing_sigmoid_top1_kernel` is old. It exists only in `knowledge_base.json` on `GEAK_v3.2` (2026-07-20) and older branches, not on `main` or `GEAK_v4`.
- The newest AMD copy, in the separate repo AMD-AGI/AgentKernelArena, has masks on both stores, and its README names this bug. It passes my check at 6 of 6 sizes.
- aiter never fixed it: all 8 versions of the kernel have the two stores without a mask. aiter **deleted** the kernel on 2026-08-25 (#4833). The name does not exist in vLLM or SGLang.
- 1 row gives 15 extra rows, 50 rows give 14, 48 and 64 give none. torch reserves memory in steps of 512 bytes, which covers this with the original wrapper.

**2. 128 experts do not start on MI300X: real, but GEAK's copy causes it, not aiter.** 
- GEAK's copy has the settings pasted in, and its gfx942 rows for 128 experts differ from aiter's file. aiter has `num_stages` 1 for the three smaller rows, and `BLOCK_K` 128 with 8 warps for the largest. GEAK has 2 stages everywhere, and `BLOCK_K` 256 with 4 warps for the largest.
- On emulated gfx942, with Triton 3.4, 3.6, 3.8 and 3.9: all 4 of GEAK's settings fail (73728 or 81920 bytes needed, 65536 available), and all 4 of aiter's start with correct output.
- Would GEAK use them on MI300X? Yes, the code picks the table by GPU type and ignores its `config` argument. But GEAK's recorded runs were on MI355X, where these sizes ran. There only the largest setting fails in the emulator, and only with Triton 3.8 and 3.9.
- **Scripts:** `repro/routing_overrun.py` and `repro/routing_128_experts.py`.

## What did not work, and limits
- The detector only sees races **inside one workgroup**. It was silent when workgroups overwrote each other.
- **Memory faults are not reliable.** On 10 CPUs the wild write faulted in 19 of 60 runs; with the 6-CPU setting in 24 of 24. Probable reason: AMD's build guide says a bad GPU address can fall through to the same address in the host process, so it depends on the memory layout. A kernel with correct output plus a wild write can pass unseen.
- Daemon mode (emulator in its own process) might be stricter, but it did not start here: "failed to generate simulated KFD topology" (2 tries).
- All other verdicts were the same in every repeat (20 to 40 runs each).
- The emulator did not notice the small overrun. My launcher finds it with a guard area after the output buffer.
- **The exit code is 0 even when a race is found.** Scripts must search the log for lines that start with `RACE`.
- The loop bug was invisible at 64x64x64. Use sizes that are not multiples of the tile size.
- Triton's default `tl.dot` uses low-precision `xf32` on MI300X (error about 0.03 here). This is not an emulator bug: a numpy model of xf32 matches to about 1e-5. The main kernel uses `input_precision="ieee"`.
- An empty `CUDA_VISIBLE_DEVICES` hides the emulated GPU. Leave it unset.
- `hipcc` did not work with only these packages. Calling clang directly does.
- The old index `rocm.nightlies.amd.com` stops in August 2026. Use `nightly.repo.amd.com`.

## How to check new kernels with it
1. After GEAK writes a candidate, compile it for the target GPU and run it here before it gets GPU time.
2. Run the **original kernel and the candidate** at the same few sizes, with the **same Triton version**, including odd sizes. Put guard areas around every buffer and turn the race detector on.
3. **Do not reject on any `RACE` line.** Good kernels get reports too. Reject only what the original does not have: a failed start, a timeout, a write outside a buffer, a changed input, missing or wrong output, or a **new** race report. Reports are matched by kernel, kind of race and the two instruction names, because addresses move when the code changes (idea from AMD's AgentKernelArena).
4. If the new report is "several threads write the same place with the same instruction", compare the written values. Same value: harmless. Different values: reject.
5. Say UNCLEAR and let the real GPU decide if the only new report is "write after read inside one wave" (AMD's own text calls this rule conservative), or if a barrier lies in between and only the wait before it is missing.
6. Give the reason back to the agent. A pass does not prove that the kernel is correct. Final correctness and all timing stay on the real GPU.

One command does steps 2 to 5: `check/check.sh ORIGINAL.py CHANGED.py DRIVER.py`. For GEAK V5, `geak-lane/` is ready to use.
