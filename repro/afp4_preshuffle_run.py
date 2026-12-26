"""aiter: gemm_afp4wfp4_preshuffle(x, w, ...) without any setting. N=2560, K=768 stops with a CompilationError at M=65..512; K=1024 or M=64 works.
Run on MI350X or in the emulator (gfx950): AITER_TRITON_ONLY=1 python afp4_preshuffle_run.py"""
import torch, triton
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4_preshuffle
V = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64); print("Triton", triton.__version__); bad = 0
def fp4(r, k): lo, hi = torch.randint(0, 16, (2, r, k // 2), dtype=torch.uint8); return lo | hi << 4, V[torch.stack([lo, hi], -1).reshape(r, k).long()]
def sc(s): t = shuffle_scale(s); return t.view(-1, t.shape[1] * 32)
for M, N, K in ((64, 2560, 768), (128, 2560, 768), (256, 2560, 768), (512, 2560, 768), (128, 2560, 1024)):
    (x, X), (w, W) = fp4(M, K), fp4(N, K); one = lambda r: torch.full((r, K // 32), 127, dtype=torch.uint8)       # all scales 1.0
    try: y = gemm_afp4wfp4_preshuffle(x.cuda(), shuffle_weight(w).reshape(N // 16, -1).cuda(), sc(one(M)).cuda(), sc(one(N)).cuda()).cpu().double(); r = X @ W.T; print(M, N, K, "ok, largest error", float((y - r).abs().max() / r.abs().max()))
    except Exception as e: bad += 1; print(M, N, K, "FAILS:", type(e).__name__, str(e)[-600:].strip())
raise SystemExit(bad)
