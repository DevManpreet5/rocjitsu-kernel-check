# Setup

You need:
- Linux x86-64 with systemd, and kernel 6.12 or newer for the sandbox (Landlock ABI 6)
- Python 3.12
- about 10 GB of disk and 10 GB of free RAM. The emulator is heavy, so give it several cores

You don't need an AMD GPU, root rights or a source build. I used Ubuntu 26.04 on a Ryzen 5 7600.

## 1. Emulator, torch and Triton
Run this in the repo folder. These are the exact versions I used. Nightly packages can disappear after a while; the links worked on 27 December 2026.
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
pip install --no-deps --target tritons/3.8.0 triton==3.8.0
pip install --no-deps --target tritons/3.9.0 --index-url https://pypi.amd.com/triton/release-1031/rocm-7.2.0/simple/ \
  "triton==3.9.0+amd.rocm7.2.0.git24d5394c"
```
The caches, temp files and the emulator's own files all stay inside the repo folder, and git ignores them.

## 2. Which Triton is which
The commands in this repo name a Triton version as their second argument:

| Name | What | Where |
|---|---|---|
| `venv` | AMD's nightly from step 1 | `venv/` |
| `3.8.0` | the public release | `tritons/3.8.0`, from step 1 |
| `3.9.0` | AMD's build of Triton commit `24d5394c`, the one that [aiter](https://github.com/ROCm/aiter) installs (`.github/scripts/install_triton.sh`) | `tritons/3.9.0`, from step 1 |

Any other version works the same way: install it with `pip install --no-deps --target tritons/NAME ...` and use `NAME`.

## 3. Other repos, only for some scripts
Clone them into `third_party/`. Don't use links that point out of this folder, because the sandbox refuses them.
```bash
git clone https://github.com/ROCm/aiter third_party/aiter
git clone https://github.com/AMDResearch/geometric-nn-ops third_party/geometric-nn-ops
```
[`repro/README.md`](../repro/README.md) says which script needs what.

## 4. Check that it works
```bash
scripts/run_all.sh           # "matmul" and "matmul_reasm" must PASS, all others must FAIL
scripts/sandbox_prove.sh     # shows what the sandbox blocks
```

## Settings
Put these in front of a command:

| Setting | Meaning |
|---|---|
| `CPUS=0-3` | stay on these cores |
| `MEM=10G` | memory limit of one `emu.sh` run |
| `TOTAL_MEM=40G` | memory limit of all runs together |
| `KEEP=1` | `emu.sh` keeps the compiled kernels and the full log |
| `RACE=0` | `emu.sh` runs without the race detector |

## If something goes wrong
- **"no ROCm-capable device is detected":** the program runs without the emulator, or `CUDA_VISIBLE_DEVICES` is set to an empty value. That hides the emulated GPU too, so leave it unset. `scripts/env.sh` does this for you.
- **A race is reported, but the exit code is 0:** rocJITsu always does that. Search the log for lines that start with `RACE`.
- **`HIPBLAS_STATUS_INVALID_VALUE`:** torch's own matmul on the GPU doesn't run with these packages. Compute the reference on the CPU.
- **`hipcc` fails:** it doesn't work with only these packages. Call `clang` directly, as `scripts/compile_triton.py` does.
- **"Landlock ABI ... is too old":** the kernel is older than 6.12. The sandbox then refuses to run anything.
- **Old guides name `rocm.nightlies.amd.com`:** that index stops in August 2026. Use `nightly.repo.amd.com`.
