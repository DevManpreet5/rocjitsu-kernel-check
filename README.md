# rocjitsu-kernel-check

**Catching broken AMD GPU kernels without an AMD GPU.**

[Read the post](https://devmanpreet5-portfolio.vercel.app/blog2/index.html) · [Full report](docs/REPORT.md) · [The Triton bug](docs/PINGPONG_BUG.md) · [Setup](docs/SETUP.md) · [All repro scripts](repro/README.md)

AI agents and tuning tools write a lot of GPU kernels, and every broken one still takes a turn on an expensive GPU. AMD's emulator [rocJITsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu) runs real MI300X and MI350X machine code on a normal CPU. This repo tests if it can throw out the broken kernels first.

**Short answer: yes**, for crashes, wrong output, writes outside a buffer and most races inside a workgroup. The checker rejected 45 of 45 planted bugs and 0 of 246 harmless changes. On the way it led to a bug in Triton that gives wrong results on the emulated MI350X.

> [!IMPORTANT]
> Everything here ran in the emulator, and three findings also on an NVIDIA A4000. **Nothing is confirmed on a real AMD GPU yet.** Emulator timings mean nothing, so there are no speed results from it.

## Have an MI350X or MI355X? Please run this
One file, about a minute. It needs only torch and Triton, and it installs and changes nothing.
```bash
curl -fLO https://raw.githubusercontent.com/DevManpreet5/rocjitsu-kernel-check/main/mi355x/pingpong_check.py
python pingpong_check.py
```
It ends with `PASS`, `FAIL` or `NOT TESTED`. Whatever it says, [please post the full output](https://github.com/DevManpreet5/rocjitsu-kernel-check/issues/new?template=mi355x-result.yml). More in [`mi355x/`](mi355x/README.md).

## The Triton bug in short
Triton's "block ping-pong" schedule is on by default. It lets one half of the threads run one barrier ahead of the other half. If the loop also has barriers of its own, for example because it rounds its input to FP4, the barriers pair up the wrong steps. One half then overwrites shared memory that the other half still has to read.

- **Seen on:** emulated MI350X, Triton 3.8.0, 3.9.0, AMD's nightly and `main` of 23 December 2026.
- **Until there is a fix:** set `TRITON_HIP_USE_BLOCK_PINGPONG=0` and start with an empty Triton cache.
- **Easy to miss:** with tightly packed rows it only shows if K is a multiple of 512. A test with K = 768 passes and proves nothing.
- **Status:** I found no public report of it, and I haven't filed one yet, because I want a run on real hardware first.

The cause, the machine code side by side and the comparison with every known report are in [docs/PINGPONG_BUG.md](docs/PINGPONG_BUG.md).

## Why it takes three checks
Each check misses bugs that another one finds. This is a small matmul, broken on purpose in one way at a time:

| Planted bug | Output | Guard areas | Race detector |
|---|:---:|:---:|:---:|
| One barrier removed | – | – | **caught** |
| One wait removed | – | – | **caught** |
| Loop stops one tile early | **caught** | – | – |
| 980 numbers written past the end | – | **caught** | – |
| Written 1 GiB past the buffer | **caught** | – | – |
| Workgroups overwrite each other | **caught** | – | – |

A missing barrier usually still gives the right answer: here in 4 of 5 cases, and in all ten larger kernels I tried. A normal output test passes, and the bug waits for a bad day on real hardware.

- **Output:** compared with a slow, exact reference from the CPU. Buffers start full of a marker value, so cells that were never written show up too.
- **Guard areas:** at least 32 KB of known values on both sides of every buffer. The emulator itself often misses stray writes.
- **Race detector:** built into rocJITsu. It only sees races inside one workgroup.

## Results
| What | Tried | Ran | Result |
|---|---:|---:|---|
| Planted bugs in 24 AMD kernels | 45 | 45 | **45 rejected** |
| Harmless changes to AMD kernels | 246 | 246 | **0 rejected**, 22 unclear |
| AMD's AgentKernelArena tasks, known to be good | 287 | 278 | 1,644 sizes right, 6 wrong, all from one bug in the emulator |
| GEAK-v2 dataset scripts, mixed quality | 312 | 124 | 1 real write outside a buffer, 1 unclear |
| AMD's geometric-nn-ops, on two emulated GPUs | 198 | 186 | 1 new bug, the rest already reported |
| aiter's shipped matmul settings | 544 | 499 | 1 new Triton bug, 3 new aiter bugs, 4 known bugs |

**Don't reject a kernel just because it has a race report.** 47 of AMD's 278 known good kernels (17 %) get one. What works is comparing with the original kernel on the same Triton version, and that is what the checker does.

"New" means that I found no public report on 25 December 2026. Every finding has a script in [`repro/`](repro/README.md).

## Quick start
You need Linux x86-64 and no AMD GPU. Install everything with [docs/SETUP.md](docs/SETUP.md), then:
```bash
scripts/run_all.sh                                          # a small matmul and its copies with planted bugs
check/examples/test_all.sh                                  # the checker on 4 harmless and 8 broken changes
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py    # the Triton bug: WRONG
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py TRITON_HIP_USE_BLOCK_PINGPONG=0    # schedule off: OK
```
Check your own change to a kernel:
```bash
check/check.sh ORIGINAL.py CHANGED.py DRIVER.py             # PASS, FAIL or UNCLEAR, with the reason
```
The driver says which sizes to run and how to call the kernel. [`check/README.md`](check/README.md) shows a complete one in seven lines.

## What is here
| Folder | What |
|---|---|
| [`mi355x/`](mi355x/README.md) | The one-minute test for a real MI350X or MI355X |
| [`check/`](check/README.md) | The checker: compares a changed kernel with its original |
| [`repro/`](repro/README.md) | One script per bug, and whether it is already reported |
| [`scripts/`](scripts/README.md) | The launcher `emu.sh`, the sandbox for untrusted kernels, a matmul with planted bugs, and a scanner for compiled kernels |
| [`geak-lane/`](geak-lane/README.md) | An optional CPU check for AMD's [GEAK](https://github.com/AMD-AGI/GEAK) V5 that runs before its GPU test |
| [`vllm-prebuild/`](vllm-prebuild/README.md) | Builds vLLM's Triton kernels for an AMD GPU ahead of time, without a GPU |
| `configs/` | rocJITsu settings for the MI300X (`gfx942`) and the MI350X (`gfx950`), with and without the race detector |
| `docs/` | [Report](docs/REPORT.md), [the Triton bug](docs/PINGPONG_BUG.md), [GEAK lane and vLLM cache](docs/FAST_LANE_AND_PREBUILD.md), [setup](docs/SETUP.md) |

## What the emulator can't tell you
- **Speed.** Its timings mean nothing.
- **Races between workgroups**, unless they change the output.
- **Hardware timing.** It gives nearly the same result every time, so twenty equal runs are not twenty proofs.
- **That a kernel is correct.** A PASS means that nothing was found at these sizes. The final test and all timing belong on the real GPU.

## Credits
Some files come from AMD projects, with their licenses in [NOTICE.md](NOTICE.md). The work was done with Claude Code.

Written by [Manpreet Singh](https://github.com/DevManpreet5). Found a mistake, or have a result from real hardware? [Open an issue](https://github.com/DevManpreet5/rocjitsu-kernel-check/issues).
