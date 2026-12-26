# Build vLLM's Triton kernels for an AMD GPU ahead of time

Triton compiles each kernel the first time it is used. This tool does it earlier, on any Linux machine with a CPU. No GPU is needed.

vLLM's tuning for its mixture-of-experts kernel needs 43,904 different kernels. They took 61 minutes on 10 cores, and the emulated MI300X then loaded all of them and compiled none. More numbers: [docs/FAST_LANE_AND_PREBUILD.md](../docs/FAST_LANE_AND_PREBUILD.md).

    export VLLM_SRC=/path/to/vllm          # vLLM's source, same version as on the GPU machine
    ./prebuild.sh build vllm_moe       /path/cache -j 10       # every setting vLLM's MoE tuning tries
    ./prebuild.sh build vllm_attention /path/cache  -j 10      # attention and KV cache for 10 common model shapes
    ./prebuild.sh build vllm_mla       /path/cache  -j 10      # DeepSeek-style attention (MLA), bf16 and FP8 KV cache
    ./prebuild.sh build vllm_lora      /path/cache  -j 10      # LoRA adapters

Copy the cache folder to the GPU machine (for example with `rsync -a`), then there:

    ./prebuild.sh move  /path/cache                    # corrects the folder names inside; needed after every move
    ./prebuild.sh check vllm_moe /path/cache           # for each set: loads every kernel, fails if one would be compiled
    export TRITON_CACHE_DIR=/path/cache                # then start vLLM

`check` ends with one line. Good is `"compiled": 0, "settings failed": 0` and exit code 0.
You can skip `move` if you build with `--for /final/path`. All sets can go into the same folder; vLLM reads only one.

## What must be the same on both machines
- **Triton**: the same build, and also the same **folder path**. Triton puts the path of its own bundled libraries into the cache key.
- **Kernel files**: the same vLLM version. One extra line above a kernel is enough to compile it again.
- **GPU name**: `gfx942` is MI300X and MI325X, `gfx950` is MI350X and MI355X (`--gpu gfx950`).
- **Environment**: `TRITON_DISABLE_LINE_INFO` and the other `TRITON_` settings that change the code.

`check` compares these and says what differs.

## Settings
| Variable | Meaning |
|---|---|
| `PYTHON` | Python with torch and Triton (default `python3`) |
| `TRITON` | folder of another Triton to use (optional) |
| `MOE_SIZES` | `experts,intermediate size,hidden size,experts per token`; default is Mixtral-8x7B on 2 GPUs |
| `ROCJITSU` | the command `rocjitsu --config ...`: runs `check` in AMD's emulator, without a GPU |

Other models: add a line to `MODELS` in `sets/vllm_attention.py`. Another kernel: write a new file in `sets/` with `jobs(gpu)`, `launch(job, device)` and `FILES`.

## Limits
- Tested only in the emulator, not yet on a real MI300X.
- `vllm_attention` covers bf16 with a bf16 KV cache. Not covered: FP8, INT8 or INT4 KV cache, ALiBi, softcap, image prefixes.
- `RANDOM_OF=vllm_mla ./prebuild.sh check random_batches CACHE` does the same for `vllm_mla` and `vllm_lora`.
- `vllm_attention_random` (only for `check`) tries 20,000 random batches on those kernels. Two cases need extra kernels and are left out: more than 32,768 tokens in one batch, and a context of at most 16 tokens.
- Pieces of vLLM that only choose sizes are replaced by small stand-ins (`sets/stubs.py`). The kernel files themselves are vLLM's own, unchanged.
