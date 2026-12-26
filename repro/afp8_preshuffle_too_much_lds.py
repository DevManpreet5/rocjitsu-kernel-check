"""afp8_preshuffle_too_much_lds.py [M] : aiter gemm_afp8wfp8_preshuffle on MI350X with its own shipped setting for N=7168, K=2048. For 129 to 256 rows the setting needs more shared memory than the GPU has."""
import sys, torch, triton
from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8_preshuffle as f
M = int(sys.argv[1]) if len(sys.argv) > 1 else 200; N, K = 7168, 2048; z = lambda *s, v=127: torch.full(s, v, dtype=torch.uint8, device="cuda")
try: f(z(M, K, v=0), z(N, K, v=0), z(M, K // 128), z(N // 128, K // 128)); print(f"Triton {triton.__version__} M={M}: starts, OK")
except Exception as e: print(f"Triton {triton.__version__} M={M}: does not start: {str(e)[:120]}")
