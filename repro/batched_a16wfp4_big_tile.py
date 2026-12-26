"""batched_a16wfp4_big_tile.py [M N K B] [gsm=64] [bm=256] [bn=256] : aiter batched_gemm_a16wfp4 with the shipped MI350X setting for N=8192, K=8192, more than 256 rows (256x256x256 tiles).
All inputs are 1 and all scales are 1, so every output must be K. Prints which cells are wrong."""
import sys, torch
from aiter.ops.triton.gemm.batched.batched_gemm_a16wfp4 import batched_gemm_a16wfp4 as f
q = [int(a) for a in sys.argv[1:] if "=" not in a]; o = dict(a.split("=") for a in sys.argv[1:] if "=" in a); M, N, K, B = q + [257, 512, 1024, 1][len(q):]
c = {"BLOCK_SIZE_M": int(o.get("bm", 256)), "BLOCK_SIZE_N": int(o.get("bn", 256)), "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": int(o.get("gsm", 64)), "num_warps": 8, "num_stages": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 16, "cache_modifier": None, "NUM_KSPLIT": 1}
x = torch.ones(B, M, K, dtype=torch.bfloat16).cuda(); w = torch.full((B, N, K // 2), 0x22, dtype=torch.uint8).cuda(); s = torch.full((B, N, K // 32), 127, dtype=torch.uint8).cuda()        # FP4 code 2 = 1.0
y = f(x, w, s, config=dict(c)).float().cpu(); bad = y != K; r = bad.any(2).nonzero()[:, 1].unique().tolist(); n = bad.any(1).nonzero()[:, 1].unique().tolist()
print(f"M={M} N={N} K={K} {o}: wrong {int(bad.sum())} of {y.numel()}; rows {r[:3]}..{r[-3:]} ({len(r)}), columns {n[:3]}..{n[-3:]} ({len(n)}); values {y[bad][:4].tolist()}", "WRONG" if bad.any() else "OK")
