"""afp4_pingpong.py [M N K] [ones] : aiter gemm_afp4wfp4 on MI350X with the shipped 256x256x256 tile (setting "any" of the default file). Output against plain math on the CPU."""
import sys, os, torch, triton
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4 as f
q = [int(a) for a in sys.argv[1:] if a.isdigit()]; M, N, K = q + [512, 256, 1024][len(q):]; g = torch.Generator().manual_seed(1)
c = {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": 2, "num_warps": 8, "num_stages": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 32, "cache_modifier": None, "NUM_KSPLIT": 1}
V = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)
def fp4(r, k): lo, hi = (torch.randint(0, 16, (r, k // 2), generator=g, dtype=torch.uint8) for _ in "ab"); return lo | hi << 4, V[torch.stack([lo, hi], -1).reshape(r, k).long()]
def sc(r, k): s = torch.randint(124, 129, (r, k // 32), generator=g, dtype=torch.uint8); return s, (2.0 ** (s.double() - 127)).repeat_interleave(32, 1)
(a, A), (b, B), (s, S), (t, T) = fp4(M, K), fp4(N, K), sc(M, K), sc(N, K); y = f(a.cuda(), b.cuda(), s.cuda(), t.cuda(), config=dict(c)).double().cpu(); r = (A * S) @ (B * T).T; e = float((y - r).abs().max() / r.abs().max())
print(f"Triton {triton.__version__} M={M} N={N} K={K} ping-pong={os.environ.get('TRITON_HIP_USE_BLOCK_PINGPONG', 'on')} error={e:.3g}", "WRONG" if not e < .03 else "OK")
