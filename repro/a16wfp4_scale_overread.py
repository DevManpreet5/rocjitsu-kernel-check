"""aiter gemm_a16wfp4: the weight scales are read past the end of their buffer when K is not a multiple of BLOCK_SIZE_K.
If a byte there is 0xFF (= NaN as a scale), a whole output column becomes NaN, although the value is multiplied by zeros.
Usage: python repro/a16wfp4_scale_overread.py AITER_DIR [N] [K]    exit code 1 = wrong output seen. Works in the emulator (gfx950) and on NVIDIA."""
import sys, os
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/aiter/jit/utils"]; os.environ["AITER_TRITON_ONLY"] = "1"
import torch, json, glob, triton
nv = "NVIDIA" in torch.cuda.get_device_name(0); N, K = (int(a) for a in (sys.argv[2:4] or (7168, 768))); n, M = 144, 4; F = torch.float64
import aiter.ops.triton.gemm.basic.gemm_a16wfp4 as mod
if nv: mod.arch_info.is_any_fp4_avail = lambda: True
from aiter.ops.triton._triton_kernels.gemm.basic import gemm_a16wfp4 as km
f = glob.glob(sys.argv[1] + f"/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16wfp4/*-N={N}-K={K}.json"); row = json.load(open(f[0]))["M_LEQ_8"]; cfg = dict(row)
if nv: [cfg.pop(k, None) for k in ("cache_modifier",)]; cfg["cache_modifier"] = ""; K0 = mod._gemm_a16wfp4_kernel
torch.manual_seed(0); T = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=F)
x4 = torch.randint(0, 16, (M, K)); x4[:, ::32] = 7; q = torch.randint(0, 16, (n, K)); sc = torch.randint(124, 128, (n, K // 32), dtype=torch.uint8)
x = T[x4].to(torch.bfloat16); w = (q[:, ::2] | q[:, 1::2] << 4).to(torch.uint8); ref = T[x4] @ (T[q] * (2.0 ** (sc.to(F) - 127)).repeat_interleave(32, 1)).T
print("GPU", torch.cuda.get_device_name(0), "Triton", triton.__version__, "| shipped setting for N, K =", (N, K), {k: row[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "NUM_KSPLIT")}, "| K / BLOCK_SIZE_K =", K / row["BLOCK_SIZE_K"]); bad = 0
for lay in ("rows (N, K/32)", "columns, as in aiter's own test"):
    for fill in (0, 127, 255):
        s = sc if lay[0] == "r" else sc.T.contiguous(); b = torch.full((s.numel() + 4096,), fill, dtype=torch.uint8); b[:s.numel()] = s.reshape(-1); b = b.cuda(); t = b[:s.numel()].view(s.shape); t = t if lay[0] == "r" else t.T
        y = mod.gemm_a16wfp4(x.cuda(), w.cuda(), t, config=cfg).cpu().to(F); nan = torch.isnan(y); e = ((y - ref).abs().nan_to_num(0).max() / ref.abs().max()).item(); bad += int(nan.any())
        print(f"  scales stored as {lay}, bytes behind them = {fill:3d}: NaN {int(nan.sum())} of {y.numel()} (columns {nan.any(0).nonzero()[:, 0].tolist()[:4]}{'...' if nan.any(0).sum() > 4 else ''}), error of the rest {e:.1e}")
sys.exit(bad > 0)
