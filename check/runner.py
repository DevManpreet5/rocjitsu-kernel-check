"""runner.py KERNEL.py DRIVER.py OUTDIR : (inside sandbox + emulator) run one version of a kernel for every size of the driver.
Every GPU buffer gets guard zones filled with NaN, empty buffers start as NaN, inputs are watched for changes."""
import sys, os, json, traceback, importlib.util, warnings; warnings.filterwarnings("ignore")
import torch, triton
kf, df, out = sys.argv[1:4]; PAD = 65536; bufs = []; n_launch = [0]; twice = [False]; torch.zeros(1).to("cuda")
assert "memfd:rocjitsu_" in open("/proc/self/maps").read(), "not in the emulator"
if os.environ.get("LDSCHECK"): sys.path.insert(0, os.environ["LDSCHECK"]); import ldscheck, atexit; atexit.register(ldscheck.report)
to0, cuda0, R = torch.Tensor.to, torch.Tensor.cuda, {}
NANS = torch.tensor([0xC1, 0x7F], dtype=torch.uint8)
def guard(t, kind):
    if t.numel() == 0 or t.layout != torch.strided or t.is_complex(): return to0(t, "cuda")
    rg = t.requires_grad; t = t.detach().contiguous(); nb = t.numel() * t.element_size(); c = NANS.repeat(PAD + nb // 2 + 8)[:2 * PAD + (nb + 7) // 8 * 8]
    c[PAD:PAD + nb] = t.reshape(-1).view(torch.uint8); d = to0(c, "cuda"); bufs.append((d, c, nb, list(t.shape), str(t.dtype)[6:], kind)); o = d[PAD:PAD + nb].view(t.dtype).view(t.shape); return o.requires_grad_() if rg else o
def cud(d): return d is not None and str(d).startswith(("cuda", "0"))
def wrap(n):
    fn = getattr(torch, n); R[n] = fn; kind = "output" if n.startswith(("empty", "zeros", "full", "ones")) else "input"
    def g(*a, **k):
        d = k.get("device")
        if d is None and n.endswith("_like") and a and a[0].is_cuda: d = "cuda"; a = (a[0].cpu(),) + a[1:]
        if not cud(d) or k.get("pin_memory"): return fn(*a, **k)
        k["device"] = "cpu"; k.pop("generator", None); t = fn(*a, **k)
        if n.startswith("empty") and t.numel(): b = t.contiguous().reshape(-1).view(torch.uint8); b[:] = NANS.repeat(len(b) // 2 + 1)[:len(b)]
        return guard(t, kind)
    return g
W = {n: wrap(n) for n in ("empty", "zeros", "ones", "full", "randn", "rand", "randint", "arange", "tensor", "empty_like", "zeros_like", "ones_like", "full_like", "randn_like", "rand_like", "randperm")}
def to1(s, *a, **k):
    d = a[0] if a and isinstance(a[0], (str, torch.device, int)) else k.get("device")
    if cud(d) and not s.is_cuda: dt = k.get("dtype") or next((x for x in a if isinstance(x, torch.dtype)), None); return guard(s if dt is None else to0(s, dt), "input")
    return to0(s, *a, **k)
from triton.runtime import jit as J
run0 = J.JITFunction.run
def run1(self, *a, **k): r = run0(self, *a, **k); n_launch[0] += 1; return r
J.JITFunction.run = run1
for n, w in W.items(): setattr(torch, n, w)
torch.Tensor.to = to1; torch.Tensor.cuda = lambda s, *a, **k: s if s.is_cuda else guard(s, "input")
def load_kernel(f):
    """the kernel may import files next to it (`from .helpers import x`); a changed copy in another folder finds them next to the original (KC_PKG)"""
    import types; p = types.ModuleType("kc_pkg"); p.__path__ = [os.path.dirname(f)] + [x for x in [os.environ.get("KC_PKG")] if x]; sys.modules["kc_pkg"] = p; s = importlib.util.spec_from_file_location("kc_pkg.kernel", f); m = importlib.util.module_from_spec(s); sys.modules["kc_pkg.kernel"] = sys.modules["kernel"] = m; s.loader.exec_module(m); return m
def load(f, name): s = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
def short(e):
    l = [x.strip() for x in str(e).strip().splitlines() if x.strip()]; return f"{type(e).__name__}: " + (l[0] if len(l) == 1 else f"{l[0]} ... {l[-1]}" if l else "")[:300]
def say(**k): print("KC " + json.dumps(k), flush=True)
def flat(o): return {str(i): x for i, x in enumerate(o)} if isinstance(o, (list, tuple)) else o if isinstance(o, dict) else {"out": o}
try: ker = load_kernel(kf); drv = ker if df == "-" else load(df, "driver"); sizes = [x for x in drv.SIZES if str(x) == os.environ.get("KC_ONLY", str(x))]
except BaseException as e: say(load_error=short(e)); sys.exit(0)
say(sizes=[str(s) for s in sizes], tol=getattr(drv, "TOL", None))
for i, s in enumerate(sizes):
    bufs.clear(); n_launch[0] = 0; torch.manual_seed(0); say(start=i)
    once = lambda: {k: v for k, v in flat(drv.run(s) if drv is ker else drv.run(ker, s)).items() if isinstance(v, torch.Tensor)}
    try: g = once(); torch.cuda.synchronize(); o = {k: v.detach().cpu() for k, v in g.items()}
    except BaseException as e:
        f = traceback.extract_tb(e.__traceback__)[-1]; say(size=i, error=short(e), at=f"{os.path.basename(f.filename)}:{f.lineno}"); continue
    hits, changed = [], []
    for j, (d, c, nb, sh, dt, kind) in enumerate(bufs):
        x = to0(d, "cpu") != c; inside = bool(x[PAD:PAD + nb].any()); x[PAD:PAD + nb] = False; ix = x.nonzero()[:, 0]
        if len(ix): hits.append([j, f"{len(ix)} bytes written outside {kind} buffer {j} {sh} {dt}: from byte {int(ix[0]) - PAD} to {int(ix[-1]) - PAD}, buffer size {nb}"])
        if inside and kind == "input": changed.append([j, f"input buffer {j} {sh} {dt} was changed"])
    if hasattr(drv, "reference") and not os.environ.get("KC_NOREF"): torch.manual_seed(0); r = flat(drv.reference(s)); torch.save({k: v.detach().cpu().float() if v.dtype == torch.float64 and v.numel() > 1 << 25 else v.detach().cpu() for k, v in r.items()}, f"{out}/ref{i}.pt")          # very large ones as float32, to save disk space
    torch.save(o, f"{out}/out{i}.pt"); shared = []; nl = n_launch[0]
    if not twice[0]:                                     # once per kernel: a second call must not hand out the first call's buffer again
        twice[0] = True
        try: h = once(); shared = [k for k in g if k in h and g[k].is_cuda and g[k].numel() and g[k].data_ptr() == h[k].data_ptr()]
        except BaseException as e: shared = ["second call fails: " + short(e)]
    say(size=i, launches=nl, outside=hits, inputs_changed=changed, outputs=list(o), shared=shared)
say(done=True)
