<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.gif">
  <img src="docs/img/hero-light.gif" width="860" alt="Catching broken AMD GPU kernels without an AMD GPU. A pass/fail checker on AMD's emulator, and the Triton bug it found.">
</picture>

<p align="center">
  <a href="https://devmanpreet5-portfolio.vercel.app/blog2/index.html"><b>Read the interactive post</b></a> ·
  <a href="docs/REPORT.md">Full report</a> ·
  <a href="docs/PINGPONG_BUG.md">The Triton bug</a> ·
  <a href="repro/README.md">Repro scripts</a> ·
  <a href="docs/SETUP.md">Setup</a>
</p>

I ran more than a thousand AMD GPU kernels and settings on a desktop PC that has no AMD GPU. The emulator caught every bug I planted. It also led me to **a bug in Triton that gives wrong results**, and I found no public report of it.

This repo has the checker, the sandbox, a script for every bug and the full numbers. None of it is confirmed on a real AMD GPU yet.

## The idea

AI agents now write and tune GPU kernels. Every attempt needs time on an expensive GPU, even if the kernel crashes or returns wrong numbers. AMD also has [rocJITsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu), an emulator that runs real MI300X and MI350X machine code on a normal CPU. So my question was simple: can it throw out the broken kernels first?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/idea-dark.gif">
  <img src="docs/img/idea-light.gif" width="860" alt="Animation. Kernels move along a line. Broken ones drop out at the emulator, and only good ones reach the GPU.">
</picture>

<sub>The mix of good and broken kernels is made up for the drawing.</sub>

## Three checks, and you need all of them

I took a small Triton matrix multiply and broke it on purpose, one way at a time. Each check misses bugs that another one finds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/checks-dark.gif">
  <img src="docs/img/checks-light.gif" width="860" alt="Six planted bugs. The race detector catches a removed barrier and a removed wait. The output check catches a loop that stops early, a write 1 GiB past the buffer and workgroups that overwrite each other. Only the guard areas catch 980 numbers written too many.">
</picture>

- **Output:** compare with a slow, exact reference from the CPU.
- **Guard areas:** known values on both sides of every buffer. If they change, the kernel wrote outside.
- **Race detector:** the emulator watches shared memory and reports every race it sees.

**A missing barrier usually still gives the right answer.** I removed one barrier from each of ten real kernels, among them attention, top-k and rotary embedding. The output stayed right all ten times. The race detector flagged all ten.

## Good kernels raise alarms too

47 of 278 kernels that AMD ships as known good still get a race report. So a report alone is no reason to throw a kernel away. What works is **comparing with the original**: a changed kernel is rejected only for a problem that its original doesn't have.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/alarms-dark.gif">
  <img src="docs/img/alarms-light.gif" width="860" alt="Rejecting on any race report throws away 47 of 278 good kernels. Ignoring write after write still throws away 9. Comparing with the original throws away 0 of 246 harmless changes, and 22 come back as unclear.">
</picture>

One command does this and answers `PASS`, `FAIL` or `UNCLEAR`. I planted 45 bugs in 24 AMD kernels to test it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/score-dark.png">
  <img src="docs/img/score-light.png" width="860" alt="45 planted bugs caught, 0 got through.">
</picture>

<sub>The first version missed one bug, in an attention kernel that only breaks above about 512 tokens. The checker now also tries a larger odd size, and this is the score after that fix.</sub>

## The bug in Triton

A matrix multiply in a loop has two kinds of work: load the next tiles, and multiply the current ones. Triton's "block ping-pong" splits the 8 waves into two halves that take turns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pingpong-dark.gif">
  <img src="docs/img/pingpong-light.gif" width="860" alt="Animation of ping-pong as planned. Waves 0 to 3 multiply while waves 4 to 7 load, and at every barrier they swap.">
</picture>

This is safe as long as the loop has only the barriers that ping-pong planned for. If the kernel also rounds its input to FP4 inside the loop, the compiler adds more barriers. The two halves still run one barrier apart, but the steps no longer match:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/breaks-dark.gif">
  <img src="docs/img/breaks-light.gif" width="860" alt="Animation between two barriers. Waves 0 to 3 write to shared memory after 171 instructions. Waves 4 to 7 read the same place after 592 instructions and get the overwritten data.">
</picture>

No wait is missing, and every wave passes every barrier. The barriers just pair up the wrong steps, and the output is wrong without any error.

| Test on the emulated MI350X | Triton | Wrong with ping-pong on | Off |
|---|---|---:|---:|
| Small kernel, all inputs 1 | 3.9.0 | 20,480 of 65,536 | 0 |
| Small kernel, all inputs 1 | AMD's nightly | 26,624 of 65,536 | 0 |
| Small kernel, all inputs 1 | main, 23 December 2026 | 20,480 of 65,536 | 0 |
| Random inputs, rounded inside the loop | 3.9.0 | 20,471 of 65,536 | 0 |
| **Control:** the same, but the input is already in FP4 | 3.9.0 | 0 of 65,536 | 0 |
| aiter's own kernel, 257 × 512 × 1024 | main, 23 December 2026 | 32,768 of 131,584 | 0 |

**It is easy to miss.** With tightly packed rows, K must be a multiple of 512 for the bug to show. A test with K = 768 passes and proves nothing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/which-k-dark.png">
  <img src="docs/img/which-k-light.png" width="860" alt="Loop rounds against scales per row. All wrong results are in the columns 16, 32, 48 and 64. K = 1024 gives wrong output.">
</picture>

**Until there is a fix**, `TRITON_HIP_USE_BLOCK_PINGPONG=0` avoids it. Start with an empty Triton cache after changing it.

The cause in Triton's source, the machine code and a comparison with every known report are in [docs/PINGPONG_BUG.md](docs/PINGPONG_BUG.md).

## The other finds

| Where | What goes wrong | Script |
|---|---|---|
| GEAK's records, a top-k kernel | Recorded as 1.31x faster, but for long rows it returns the largest value k times | [`geak_topk_wrong_index.py`](repro/geak_topk_wrong_index.py) |
| geometric-nn-ops, triangle update | Does not compile when a norm weight or bias is `None`, the function's own default | [`trimul_none_norm.py`](repro/trimul_none_norm.py) |
| aiter, `gemm_afp8wfp8_preshuffle` | One shipped MI350X setting needs 206,816 bytes of shared memory. The GPU has 163,840 | [`afp8_preshuffle_too_much_lds.py`](repro/afp8_preshuffle_too_much_lds.py) |
| aiter, `gemm_afp4wfp4_preshuffle` | Compile error with shipped settings for N = 2560, K = 768 | [`afp4_preshuffle_run.py`](repro/afp4_preshuffle_run.py) |
| rocJITsu itself | Ignores the `clamp` flag on two kinds of integer instructions | [`emulator_sdwa_clamp.py`](repro/emulator_sdwa_clamp.py) |

The first one shows why this kind of check matters: **a kernel can be faster because it is wrong.** The first two also fail on a real NVIDIA A4000. I found no public report of any of these on 25 December 2026. Known bugs that showed up again are in [`repro/`](repro/README.md).

## What I ran

| Source | Tried | Ran | Result |
|---|---:|---:|---|
| AMD's [AgentKernelArena](https://github.com/AMD-AGI/AgentKernelArena) tasks, known to be good | 287 | 278 | 1,644 sizes right, 6 wrong, all from one bug in the emulator |
| GEAK-v2 dataset scripts, mixed quality | 312 | 124 | 1 real write outside a buffer, 1 unclear |
| AMD's [geometric-nn-ops](https://github.com/AMDResearch/geometric-nn-ops), on two emulated GPUs | 198 | 186 | 1 new bug, the rest already reported |
| Matmul settings files from [aiter](https://github.com/ROCm/aiter), AMD's kernel library | 544 | 499 | 4 new bugs, 4 known ones |

The dataset scripts are code from strangers. All but the first five ran in a [sandbox](scripts/README.md#the-sandbox) with no network and no access to my files.

## Try it

You need Linux x86-64, Python 3.12 and no AMD GPU. [docs/SETUP.md](docs/SETUP.md) installs the emulator, torch and Triton. Then:

```bash
# is my changed kernel still correct? PASS, FAIL or UNCLEAR, with the reason
check/check.sh ORIGINAL.py CHANGED.py DRIVER.py

# the matmul from above and its copies with planted bugs
scripts/run_all.sh

# the Triton bug: WRONG, and with the schedule off: OK
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py TRITON_HIP_USE_BLOCK_PINGPONG=0
```

## Putting it to work

**In front of GEAK's GPU test.** AMD's [GEAK](https://github.com/AMD-AGI/GEAK) lets an agent tune kernels and tests each one on the GPU. [`geak-lane/`](geak-lane/README.md) runs the correctness checks in the emulator first. It stopped 25 of 25 planted bugs and none of 12 good kernels. For a kernel that is correct but not faster, the GPU then only has to do the timing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/gpu-time-dark.png">
  <img src="docs/img/gpu-time-light.png" width="860" alt="GPU time to test one kernel. GEMM: 41.2 seconds, or 24.2 with the CPU check. RMSnorm: 43.4 or 21.6. Top-k: 38.0 or 21.8.">
</picture>

<sub>Measured with GEAK's own tests on an NVIDIA A4000, not in the emulator. Over a whole run that comes to 28 to 35 % less GPU test time, calculated. Total time hardly changes, so it only helps if another job can use the GPU in the meantime.</sub>

**vLLM's kernels, built ahead of time.** vLLM's tuning for its mixture-of-experts kernel needs 43,904 different Triton kernels. [`vllm-prebuild/`](vllm-prebuild/README.md) built them all on the CPU in 61 minutes on 10 cores. The emulated MI300X then loaded all of them and compiled none.

## What is here

| Folder | What |
|---|---|
| [`check/`](check/README.md) | The checker: compares a changed kernel with its original |
| [`repro/`](repro/README.md) | One script per bug, and whether it is already reported |
| [`scripts/`](scripts/README.md) | The emulator launcher, the sandbox, and the matmul with planted bugs |
| [`mi355x/`](mi355x/README.md) | The Triton bug as a test for real hardware |
| [`geak-lane/`](geak-lane/README.md) | The CPU check for GEAK V5 |
| [`vllm-prebuild/`](vllm-prebuild/README.md) | Builds vLLM's Triton kernels without a GPU |
| [`docs/`](docs/REPORT.md) | The full report, the Triton bug, and the setup |

## What the emulator can't tell you

- **Speed.** Its timings mean nothing.
- **Races between workgroups,** unless they change the output.
- **Hardware timing.** It gives nearly the same result every time. Twenty equal runs are not twenty proofs.
- **That a kernel is correct.** A pass means that nothing was found at these sizes.

So it can't replace the GPU: the final test and all timing still belong there. But it can make sure that the GPU's time goes to kernels that have a chance.

---

<sub>By [Manpreet Singh](https://github.com/DevManpreet5). Some files come from AMD projects, see [NOTICE.md](NOTICE.md). The work was done with Claude Code.</sub>
