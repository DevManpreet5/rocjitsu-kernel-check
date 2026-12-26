# One script per finding
New here? Start with the first row: it is the Triton bug from the [post](https://devmanpreet5-portfolio.vercel.app/blog2/index.html), in 19 lines. [docs/SETUP.md](../docs/SETUP.md) installs what you need.

Run them with `scripts/emu.sh ARCH TRITON repro/SCRIPT.py [-- args]`, or directly with Python on a real GPU. "Not reported" means: several searches on 2026-12-25 found no public issue or pull request.

| Script | Run it with | What it shows | Status |
|---|---|---|---|
| `triton_pingpong_race.py` | gfx950, any Triton from 3.8.0 to main | Triton's ping-pong schedule gives wrong output, plain Triton, all inputs 1. Add `-- rounds=3` for a K where it does not show ([why](../docs/PINGPONG_BUG.md#which-k-shows-it)) | not reported, emulator only |
| `pingpong_control.py -- round` / `noround` | gfx950 | the same kernel is wrong only if the loop also rounds its input | control for the one above |
| `batched_a16wfp4_big_tile.py` | gfx950 3.9.0, aiter | the same bug through aiter with a shipped setting | not reported |
| `afp8_preshuffle_too_much_lds.py` | gfx950 3.9.0, aiter | a shipped setting needs more shared memory than the GPU has | not reported |
| `afp4_preshuffle_run.py`, `afp4_preshuffle_uneven_k.py` | gfx950 3.9.0, aiter | CompilationError with 6 shipped rows; the second script only reads files and lists them | not reported |
| `afp4_preshuffle_scale_overread.py -- 90` | gfx950 3.9.0, aiter | reads the scales past their end; here that is a memory fault on purpose | not reported, small |
| `trimul_none_norm.py` | geometric-nn-ops, best on a real GPU | the Triton path does not compile without a norm weight or bias, which is its default. In the emulator only the two `norm_in` rows show it, the others stop earlier at a torch matmul the emulator can't run | not reported, also seen on an NVIDIA A4000 |
| `emulator_sdwa_clamp.py` | gfx942 3.8.0 | rocJITsu ignores `clamp` on SDWA integer add and subtract | not reported |
| `geak_topk_wrong_index.py` | gfx950 3.8.0 | a kernel recorded in GEAK v3.2 as 1.31x faster returns wrong values | not reported, also seen on an NVIDIA A4000 |
| `splitk_double_count.py -- AITER_DIR` | gfx950, aiter | split-K matmul uses part of K twice and skips part of it | known: [aiter #7637](https://github.com/ROCm/aiter/pull/7637), also seen on an NVIDIA A4000 |
| `a16wfp4_scale_overread.py -- AITER_DIR` | gfx950 3.9.0, aiter | reads the weight scales past their end; the output can become NaN | known: [aiter #8122](https://github.com/ROCm/aiter/pull/8122) |
| `triton38_wrong_weights_buffer.py` | gfx942 3.8.0, aiter | a compiler bug in Triton 3.8.0 reads the wrong buffer | known: [llvm-project #225054](https://github.com/llvm/llvm-project/issues/225054) |
| `a16w16_missing_wait.py` | gfx942 3.8.0, aiter | the missing wait of Triton #11696 in one of aiter's kernels; the output is right in the emulator | known pattern |
| `routing_overrun.py`, `routing_128_experts.py` | gfx942 3.8.0 | an old MoE routing kernel writes past its output; GEAK's stored settings for 128 experts don't start | gone in newer code |
| `afp4_pingpong.py` | gfx950 3.9.0, aiter | FP4 matmul with ping-pong: right output, but race reports | unclear |

## Public scripts used for comparison
Not copied here, because they belong to their authors. Get them from the reports: [aotriton #295](https://github.com/ROCm/aotriton/issues/295), [ROCm/triton #985](https://github.com/ROCm/triton/issues/985), [triton #11696](https://github.com/triton-lang/triton/issues/11696). To run them in the emulator, put them in `third_party/` and change one line in each: compute the reference on the CPU (for example `torch.mm(a.cpu(), b.cpu()).cuda()`), because the emulator can't run AMD's BLAS library.
