# rocjitsu-kernel-check

Can broken AMD GPU kernels be caught **before** they use time on a real GPU? This repo tests that with [rocJITsu](https://github.com/ROCm/rocm-systems), AMD's GPU emulator, on a normal PC without an AMD GPU. It holds a pass/fail checker, a sandbox for untrusted kernels, scripts for the bugs that turned up, and a one-minute test for a real MI355X.

**Short answer: yes, for crashes, wrong output, stray writes and most races inside a workgroup.** In the final test the checker rejected 45 of 45 planted bugs and 0 of 246 harmless changes (22 came back UNCLEAR). It needs three checks together: output, guard areas around every buffer, and the race detector.

> **Everything here ran in the emulator** (three findings also on an NVIDIA A4000). Nothing is confirmed on a real AMD GPU yet. Emulator timings mean nothing, so there are no speed results.

## What is here
| Folder | What |
|---|---|
| `mi355x/` | **Have an MI350X or MI355X? Please run this.** `python pingpong_check.py` takes about a minute, needs only torch and Triton, and ends with PASS, FAIL or NOT TESTED |
| `docs/BUG1.md` | The most important finding: Triton's "block ping-pong" schedule gives wrong output (emulated MI350X), compared with all known reports, instructions side by side |
| `docs/REPORT.md` | All tests, numbers, false alarms and limits |
| `docs/FAST_LANE_AND_PREBUILD.md` | The GEAK lane and the vLLM kernel cache |
| `check/` | `check.sh ORIGINAL.py CHANGED.py DRIVER.py`: PASS, FAIL or UNCLEAR, with the reason |
| `repro/` | One script per bug, see `repro/README.md` |
| `scripts/` | The launcher `emu.sh`, the sandbox, a small matmul with planted bugs, and a scanner for compiled kernels |
| `vllm-prebuild/` | Builds vLLM's Triton kernels for an AMD GPU ahead of time, without a GPU |
| `geak-lane/` | An optional CPU check for AMD's [GEAK](https://github.com/AMD-AGI/GEAK) V5 that runs before its GPU test |

## Setup
Linux x86-64, Python 3.12, systemd, about 10 GB of disk. The sandbox needs kernel 6.12 or newer (Landlock ABI 6). These are the versions I used; nightly packages can disappear after a while.
```bash
python3.12 -m venv venv && . scripts/env.sh
I=https://nightly.repo.amd.com/rocm/whl-next; V=10.4.0a20261224; mkdir -p tmp/wheels
curl -fL --remote-name-all --output-dir tmp/wheels $I/rocm-sdk-core/rocm_sdk_core-$V-py3-none-linux_x86_64.whl \
  $I/rocm-sdk-devel/rocm_sdk_devel-$V-py3-none-linux_x86_64.whl \
  $I/triton/triton-3.9.0%2Bgitb0c31269.rocm$V-cp312-cp312-linux_x86_64.whl
for f in tmp/wheels/*%2B*; do [ -e "$f" ] && mv "$f" "${f//%2B/+}"; done
pip install --no-deps --no-compile --no-cache-dir tmp/wheels/*.whl
pip install --no-deps --no-compile --no-cache-dir --index-url $I/ "torch==2.15.0+rocm$V" \
  "amd-torch-device-gfx942==2.15.0+rocm$V" "rocm-sdk-libraries==$V" "rocm==$V" rocm-bootstrap
pip install --no-cache-dir numpy sympy networkx jinja2 fsspec filelock typing-extensions setuptools psutil
pip install --no-deps --target tritons/3.8.0 triton==3.8.0      # the public Triton; other versions go next to it
```
- `venv` in the commands below means the nightly Triton in `venv/`.
- Triton 3.9.0 in my tests is the build that aiter installs (`.github/scripts/install_triton.sh` in [aiter](https://github.com/ROCm/aiter), git `24d5394c`). Put it in `tritons/3.9.0`.
- Some scripts need `third_party/aiter` or `third_party/geometric-nn-ops`: clone them there. No links that point out of this folder, the sandbox refuses them.

## Try it
```bash
scripts/run_all.sh                                                        # a matmul and its copies with planted bugs
check/examples/test_all.sh                                                # the checker on 4 harmless and 8 broken changes
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py                  # the ping-pong bug: WRONG
scripts/emu.sh gfx950 venv repro/triton_pingpong_race.py TRITON_HIP_USE_BLOCK_PINGPONG=0      # schedule off: OK
scripts/emu.sh gfx950 venv mi355x/pingpong_check.py -- --seconds 1 --sizes 1x4      # the MI355X test, small, in the emulator: FAIL
scripts/sandbox_prove.sh                                                  # shows what the sandbox blocks
```
`CPUS=0-3` in front of a command keeps it on these cores. The emulator is heavy: give it several cores and 10 GB of RAM.

## Good to know
- rocJITsu's exit code is 0 even when it finds a race. Search the log for lines that start with `RACE`.
- **Don't reject a kernel just because it has a race report.** 17 % of AMD's own known good kernels get one. Compare with the original kernel on the same Triton version.
- A PASS does not prove that a kernel is correct. The final test and all timing belong on the real GPU.

Parts of this repo come from AMD projects; see `NOTICE.md`. The work was done with Claude Code.
