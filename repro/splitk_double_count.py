"""aiter's split-K matmul gemm_a16w16_atomic uses part of K twice and skips part of it
when ceil(K / NUM_KSPLIT) is not a multiple of BLOCK_SIZE_K.

Kernel file and settings file are read from an aiter checkout and used unchanged. Works on AMD and NVIDIA GPUs.
  python splitk_double_count.py AITER_DIR        exit code 1 = wrong output seen"""
import importlib.util, json, sys, types
import torch, triton

ops = sys.argv[1] + "/aiter/ops/triton/"
KERNEL = ops + "_triton_kernels/gemm/basic/gemm_a16w16_atomic.py"
CONFIG = ops + "configs/gfx950/triton/gemm/gemm_a16w16_atomic/GEMM-A16W16-ATOMIC-N=256-K=6144.json"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    sys.modules[name] = m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

# Load the kernel without aiter's compiled parts: empty packages, plus two helpers that do not affect the result.
base = "aiter.ops.triton."
for n in ("aiter", "aiter.ops", "aiter.ops.triton", base + "_triton_kernels", base + "_triton_kernels.common", base + "utils",
          base + "utils._triton", base + "utils._triton.kernel_repr", base + "utils.gemm_config_utils"):
    sys.modules[n] = types.ModuleType(n); sys.modules[n].__path__ = []
sys.modules[base + "utils._triton.kernel_repr"].make_kernel_repr = lambda *a, **k: None   # only for debug names
sys.modules[base + "utils.gemm_config_utils"].get_gemm_config = None                      # not used here
load(base + "_triton_kernels.common.pid_preprocessing", ops + "_triton_kernels/common/pid_preprocessing.py")
kernel = load("gemm_a16w16_atomic", KERNEL)._gemm_a16_w16_atomic_kernel

N, K, failed = 256, 6144, False
rows = json.load(open(CONFIG))
if not torch.version.hip:      # NVIDIA: Triton refuses these two AMD-only compiler options; they do not change the maths
    rows = {k: {o: v for o, v in r.items() if o not in ("waves_per_eu", "matrix_instr_nonkdim")} for k, r in rows.items()}
print(torch.cuda.get_device_name(0), "| torch", torch.__version__, "| triton", triton.__version__)
def run(M, label, cfg):
    cfg = dict(cfg); split = cfg["SPLITK_BLOCK_SIZE"] = triton.cdiv(K, cfg["NUM_KSPLIT"])     # as aiter's wrapper does
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(M, K, generator=g).bfloat16(), torch.randn(K, N, generator=g).bfloat16()
    X, W, Y = x.cuda(), w.cuda(), torch.zeros(M, N, device="cuda")
    grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]) * cfg["NUM_KSPLIT"],)
    kernel[grid](X, W, Y, M, N, K, *X.stride(), *W.stride(), *Y.stride(), NUM_XCDS=1, **cfg)
    ref = x.double() @ w.double(); err = float((Y.cpu().double() - ref).abs().max() / ref.abs().max())
    # What the overlap predicts: split p starts at p*split, but its mask counts whole blocks from p*blocks*BLOCK_SIZE_K.
    bk, blocks, used = cfg["BLOCK_SIZE_K"], triton.cdiv(split, cfg["BLOCK_SIZE_K"]), torch.zeros(K).double()
    for p in range(cfg["NUM_KSPLIT"]):
        for b in range(blocks):
            n = max(0, min(bk, K - (p * blocks + b) * bk)); s = p * split + b * bk; used[s:s + n] += 1
    pred = (x.double() * used) @ w.double(); dev = float((Y.cpu().double() - pred).abs().max() / ref.abs().max())
    print(f"M={M:<3} {label:11} NUM_KSPLIT={cfg['NUM_KSPLIT']:<3} BLOCK_SIZE_K={bk:<4} split={split:<4} error {err:.1e} {'WRONG' if err > .01 else 'ok   '}"
          f" | of {K} K values: {int((used == 0).sum())} skipped, {int((used > 1).sum())} used twice or more | distance from this prediction {dev:.0e}")
    return err > .01
for M, name in ((1, "M_LEQ_1"), (4, "M_LEQ_4"), (8, "M_LEQ_8"), (16, "M_LEQ_16"), (32, "M_LEQ_32"), (64, "M_LEQ_64")):
    failed |= run(M, name, rows[name])
for M, name in ((1, "M_LEQ_1"), (4, "M_LEQ_4"), (32, "M_LEQ_32")):          # control: the settings of open PR #7637
    assert not run(M, "PR #7637", {**rows[name], "BLOCK_SIZE_K": 256, "NUM_KSPLIT": 8})
sys.exit(int(failed))
