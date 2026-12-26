# CPU fast lane for GEAK (off by default)

Checks a new kernel in AMD's rocJITsu emulator before GEAK's GPU unit test, so the GPU does not spend time on broken kernels.
It uses the task's own inputs, call, float64 reference and error bound. It runs odd sizes (1, 17, 33, 131 ... within the contract's limits) and then the task's real sizes, small to large, as far as they fit in `KC_MB` (600 MB of data). Real sizes matter: a big size can take another code path that no small size reaches.

| Result | Meaning | What happens |
|---|---|---|
| FAIL | does not compile or start, wrong output, writes outside its buffers, changes its inputs, returns the same buffer twice, or has a race report the installed kernel does not have | no GPU test; the reason goes into `.measure.log`, where the agent and `record_rejected` read it |
| PASS | none of that | see the modes below |
| UNCLEAR | the lane cannot tell: timeout, missing tool, an op the emulator lacks, a race kind known to give false alarms, or a missing wait before a barrier (can be real on the GPU, see Triton issue 11696) | normal full GPU test |

## Turn it on
- `GEAK_CPU_LANE=1`: failed kernels skip the GPU. All others get the normal full GPU test.
- `GEAK_CPU_LANE=timing`: as above, and a kernel that passes is only *timed* on the GPU first. If it is fast enough to be kept, GEAK's full GPU test still runs (it reuses that timing). So every winner has the full GPU check, then GEAK's cold checks as usual.
  Before the timing, `warm.py` launches each real size once (2 to 4 s). Without it GEAK timed some new kernels twice, because they were still compiling.
- Not set: GEAK behaves exactly as before.
- `LANE_ODD=gpu`: a kernel that is wrong only at sizes missing from the task's real list goes to the GPU test instead of being stopped. (Default: stop it, because the contract allows those sizes. GEAK's GPU test would let it through.)
- Many kernels at once: `python3 lane.py TASK_DIR a.py b.py c.py -j 5` (each file replaces the bound source file; one JSON line per kernel).

## Move it into another GEAK copy
`geak-lane/install.sh GEAK_DIR` from this repo does steps 1 to 3: it copies the lane and the checker, writes `lane.env` for this machine and applies the patch. Then do step 4. By hand:
1. Copy this folder to `geakx/stages/optimize/cpu_lane/`.
2. Apply `geak.patch` (from the GEAK folder: `patch -p1 < geakx/stages/optimize/cpu_lane/geak.patch`). It is the only change to existing files:
   7 lines in `geakx/stages/optimize/measure.sh` (function `default_measure`), one name in `geakx/engine/campaign/scheduler.py` so that workers see the switch, and
   one line in `geakx/engine/campaign/worker.sh` that tells the hook the best speedup so far (without it the lane still works, but runs more full GPU tests).
3. Edit `lane.env`: Python with torch + the server's Triton version, the `rocjitsu` program, and a work folder (`KC_ROOT`; everything the sandbox may read must be below it).
4. Run `lane.py` once on an unchanged task. It must say PASS. If not, do not turn it on for that task.

## Results
It stopped 25 of 25 planted bugs and none of 12 good kernels. Calculated over a whole run, it saves 28 to 35 % of the GPU test time, but hardly any total time. How I measured this: [docs/FAST_LANE_AND_PREBUILD.md](https://github.com/DevManpreet5/rocjitsu-kernel-check/blob/main/docs/FAST_LANE_AND_PREBUILD.md).

## Limits
- It has not run on a real AMD GPU yet, or inside a full GEAK run with an agent.
- It frees GPU time, not clock time. V5 reserves the GPU for a task the whole time, so the gain is only real if other work can use the GPU while the CPU checks run.
- Emulator times mean nothing. Speed is only ever measured on the GPU.
- Sizes that do not fit are not checked, and real hardware can behave differently. That is why the winner still gets the full GPU test.
- Triton/Python kernels only. HIP, asm and multi-GPU kernels come back UNCLEAR and use the GPU as before.
- `checker/sandbox.py` needs Linux with Landlock ABI 6 (kernel 6.12 or newer); without it nothing runs and the result is UNCLEAR.
