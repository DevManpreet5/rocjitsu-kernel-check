"""Triton 3.8.0 on MI300X (gfx942): aiter's gemm_a8w8_blockscale gives wrong output with one of aiter's own settings (N=4096, K=512, 129 to 256 rows).
Known cause, still open: llvm/llvm-project#225054. The compiler parks the address of the weights in a register slot and later writes another address into the same slot,
so from the second loop round on the weights are read from the wrong buffer. Triton 3.9.0 (the version aiter installs) and the nightly are right.
All inputs are 1, so every output must be 512. Run:  AITER_TRITON_ONLY=1 rocjitsu --config gfx942.json -- python this.py"""
import torch, triton
from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import gemm_a8w8_blockscale
cfg = dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4, num_stages=2, waves_per_eu=4, matrix_instr_nonkdim=16, cache_modifier=None, NUM_KSPLIT=1, kpack=2)      # GEMM-A8W8_BLOCKSCALE-N=4096-K=512.json, row M_LEQ_256
M, N, K = 193, 4096, 512; one = lambda *s: torch.ones(*s, device="cuda"); f8 = torch.float8_e4m3fn
y = gemm_a8w8_blockscale(one(M, K).to(f8), one(N, K).to(f8), one(M, K // 128), one(N // 128, K // 128), config=cfg).cpu().float()
print("Triton", triton.__version__, "| output values:", y.unique().tolist()[:6], "| must be [512.0] |", "OK" if bool((y == 512).all()) else "WRONG"); raise SystemExit(not bool((y == 512).all()))
