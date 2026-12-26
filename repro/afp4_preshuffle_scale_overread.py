"""aiter gemm_afp4wfp4_preshuffle reads x_scales past the end when ceil(M/32) is not a multiple of BLOCK_SIZE_M/32.
Cause: offs_asm = (...) % M, but the packed scales have only ceil(M/32) rows, so the wrap-around never happens. The value read is not used in the result.
Proof: x_scales sits at the very end of its own memory mapping, so one byte too far is a memory fault. Run:  AITER_TRITON_ONLY=1 rocjitsu --config gfx950.json -- python this.py M [BLOCK_SIZE_M]"""
import sys, torch
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4_preshuffle
M, BM = int(sys.argv[1]), int((sys.argv + ["128"])[2]); N, K = 256, 512; rows = -(-M // 32); need = -(-M // BM) * (BM // 32)
cfg = dict(BLOCK_SIZE_M=BM, BLOCK_SIZE_N=128, BLOCK_SIZE_K=256, GROUP_SIZE_M=1, NUM_KSPLIT=1, num_warps=4, num_stages=2, waves_per_eu=1, matrix_instr_nonkdim=16, cache_modifier=None)
x = torch.zeros(M, K // 2, dtype=torch.uint8, device="cuda"); w = torch.zeros(N // 16, K // 2 * 16, dtype=torch.uint8, device="cuda"); ws = torch.full((N // 32, K), 127, dtype=torch.uint8, device="cuda"); out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
size = 32 << 20; blocks = [torch.zeros(size, dtype=torch.uint8, device="cuda") for _ in range(4)]; block = max(blocks, key=lambda b: b.data_ptr())      # the block with the highest address: nothing of ours follows it
xs = block[size - rows * K:].view(rows, K); xs.fill_(127)
print(f"M={M} BLOCK_SIZE_M={BM}: x_scales has {rows} rows, the kernel reads rows 0..{need - 1}", flush=True)
y = gemm_afp4wfp4_preshuffle(x, w, xs, ws, y=out, config=cfg); print("finished, output all zero:", bool((y.cpu() == 0).all()), flush=True)
