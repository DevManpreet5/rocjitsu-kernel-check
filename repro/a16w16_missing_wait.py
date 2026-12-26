"""a16w16_missing_wait.py : aiter's BF16 matmul gemm_a16w16 with the 128x128x128 tile it ships for MI300X. Shows whether the race detector finds the pattern of Triton issue 11696."""
import os, torch, triton
from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16 as f
c = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "NUM_KSPLIT": 1, "SPLITK_BLOCK_SIZE": 1024, "num_warps": 8, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "cache_modifier": ".cg"}
g = torch.Generator().manual_seed(1); x, w = (torch.randn(a, 1024, generator=g).to(torch.bfloat16) for a in (256, 256)); y = f(x.cuda(), w.cuda(), config=dict(c)).double().cpu(); r = x.double() @ w.double().T; e = float((y - r).abs().max() / r.abs().max())
print(f"Triton {triton.__version__} ping-pong={os.environ.get('TRITON_HIP_USE_BLOCK_PINGPONG', 'on')} error={e:.3g}", "WRONG" if not e < .03 else "OK (in the emulator)")
