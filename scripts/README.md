# Scripts

| Script | What it does |
|---|---|
| `emu.sh ARCH TRITON SCRIPT.py [VAR=value ..] [-- args]` | Runs a Python script in the sandbox and the emulator, with the race detector on. `ARCH` is `gfx942` (MI300X) or `gfx950` (MI350X, MI355X) |
| `run_all.sh` | Compiles the small matmul, plants the bugs and checks every copy |
| `check.sh TAG [M N K]` | Checks one of those copies and prints one line. To compare two versions of your own kernel, use [`check/check.sh`](../check/README.md) instead |
| `sandbox_prove.sh` | Tries forbidden things outside the sandbox, inside it, and inside it under the emulator, and prints the three answers side by side |
| `pingpong_scan.py FOLDER` | Searches compiled kernels (`*.hsaco`) for Triton's ping-pong schedule, and for a barrier that is passed while shared-memory reads may still run |
| `races.py LOG...` | Groups the race reports in a log |
| `show_pcs.py FILE.dis A B` | Shows the instructions between two code positions that matter for memory order |

Used by the others:

| File | What it does |
|---|---|
| `env.sh` | Paths and caches. Everything stays inside the repo folder |
| `limit.sh` | A memory limit for each run and for all runs together, with systemd |
| `sandbox.py`, `sandbox_test.py` | The sandbox, and the forbidden things that `sandbox_prove.sh` tries |
| `kernels.py`, `compile_triton.py`, `run_kernel.py` | The small matmul, its planted bugs and its launcher |
| `ldscheck.py` | Checks if threads that store to the same place store the same value |

## The sandbox
Kernels from the internet are code from strangers. `sandbox.py` uses Landlock and seccomp and needs no root rights:
- no network and no access to other programs
- it reads only system libraries and the project folders it needs, and writes only to its own temp folder
- if any part of it can't be set up, the command does not run

It lowers the risk, but it is not a virtual machine. For code that you really don't trust, use one.
