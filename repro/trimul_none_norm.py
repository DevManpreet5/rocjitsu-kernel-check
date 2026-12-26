"""geometric-nn-ops 2931e60: triangle_multiplicative_update(norm_*_weight=None or norm_*_bias=None) works on the PyTorch path and stops on the Triton path.
None is the function's own default. Cause: triton_layernorm (_kernels/trimul.py) has no "is there a weight / bias" switch, so tl.load gets None. The linear layers have one (HAS_BIAS).
Usage: python trimul_none_norm.py   (best on a real GPU. In the emulator only the two norm_in rows get as far as the bug; the others stop earlier at a torch matmul, which needs AMD's BLAS library)"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)) + "/../third_party/geometric-nn-ops")
from geometric_nn_ops_torch.triangle import triangle_multiplicative_update as tmu
L, Z, H = 8, 16, 8; g = torch.Generator().manual_seed(0); r = lambda *s: torch.randn(*s, generator=g)
x = r(1, L, L, Z); w = dict(norm_in_weight=torch.ones(Z), norm_in_bias=torch.zeros(Z), p_in_weight=r(2 * H, Z), p_in_bias=r(2 * H), g_in_weight=r(2 * H, Z), g_in_bias=r(2 * H), norm_out_weight=torch.ones(H), norm_out_bias=torch.zeros(H),
                            p_out_weight=r(Z, H), p_out_bias=r(Z), g_out_weight=r(Z, Z), g_out_bias=r(Z))
c = lambda k, d: {n: None if t is None or n in k else t.to(d) for n, t in w.items()}
for k in ((), ("norm_in_bias",), ("norm_out_bias",), ("norm_in_weight",), ("norm_out_weight",)):
    cpu = tmu(x, **c(k, "cpu"))                                        # weight 1 and bias 0 mean the same as None, so all rows must give the same answer
    try: o = tmu(x.cuda(), **c(k, "cuda")).cpu(); s = f"Triton path runs, largest difference to the CPU {float((o - cpu).abs().max()):.1e}"
    except Exception as e: s = f"Triton path stops: {type(e).__name__}: " + [l.strip() for l in str(e).splitlines() if l.strip()][-1][:120]
    print("None:", (", ".join(k) or "nothing").ljust(16), "| PyTorch path (CPU) runs |", s)
