"""geak_driver.py : lets the checker run a GEAK V5 unit test task (KC_TASK = a private copy of the task folder) on odd sizes and on its real sizes.
Inputs, the call and the float64 reference all come from the task's own frozen files (cases.py, ut_contract.py, reference_f64.py); only the sizes are chosen here.
  run mode     : imported by checker/runner.py inside the sandbox and the emulator
  compare mode : geak_driver.py compare ORIGINAL_DIR CHANGED_DIR   (no GPU) judges the outputs with the task's own contract"""
import importlib.util, json, os, sys
T = os.environ["KC_TASK"]; LIM = int(os.environ.get("KC_MB", "600")) << 20
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != T]          # the task has a file called unittest.py
import torch
def load(n):
    if n in sys.modules and getattr(sys.modules[n], "__file__", "") == f"{T}/{n}.py": return sys.modules[n]
    s = importlib.util.spec_from_file_location(n, f"{T}/{n}.py"); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
META = json.load(open(T + "/meta.json"))
for m in META.get("server_preimports") or []: importlib.import_module(m)
C = load("cases"); C._device = lambda: "cpu"; U, DOC = C.U, C.CONTRACT                # build every input on the CPU, move it over afterwards
VAR = {n: a for n, a in DOC["axes"].items() if a.get("var")}
def fit(a, v): q = a.get("multiple_of") or 1; v = max(a["lo"], min(a["hi"], v)); v -= v % q; return v if v >= a["lo"] else v + q
def nbytes(spec):
    s = U.symbols_for(DOC, spec["axes"]); t = 0
    for d in list(DOC["inputs"].values()) + list(DOC["outputs"].values()):
        if "shape" not in d or not U.present(d, s): continue
        n = 2
        for x in U.shape_of(d, s): n *= int(x)
        t += n
    return t
def sizes():
    """odd sizes of the axes that may change, then the task's real cases, small to large, up to KC_MB of data in all. KC_SET=small: only the two smallest real cases.
    Real sizes matter: a big size can take another code path, with other block sizes or another kernel, that no small size reaches."""
    real = sorted((c for c in C.MANIFEST["cases"] if c.get("random")), key=nbytes); L = [dict(c, name=" ".join(f"{k}={v}" for k, v in (c.get("axes") or {}).items()) or c["sig"]) for c in (real[:2] if os.environ.get("KC_SET") == "small" else real)]
    if VAR and real:
        for i, v in enumerate(((1, 1, 1), (17, 33, 5), (131, 77, 43))):
            ax = dict(real[0].get("axes") or {}); ax.update({n: fit(a, v[j % 3]) for j, (n, a) in enumerate(VAR.items()) if n in ax}); L.append(dict(real[0], axes=ax, m=None, sig=f"lane_odd{i}", name=" ".join(f"{k}={x}" for k, x in ax.items())))
    out, seen, left = [], set(), LIM; L = L[len(real) if os.environ.get("KC_SET") != "small" else 2:] + L[:len(real) if os.environ.get("KC_SET") != "small" else 2]       # odd sizes first, then real ones, small to large, while they fit
    for c in L:
        try: n = nbytes(c); ok = n <= left
        except U.ContractError: continue                       # a size the contract forbids
        if ok and c["name"] not in seen: seen.add(c["name"]); out.append(c); left -= n
    return out
SPEC = {c["name"]: c for c in sizes()}; SIZES = list(SPEC)
def args(n, logical=False): return C.make_args(SPEC[n], seed=C.case_seed(SPEC[n]), with_logical=logical)
def move(x):
    if isinstance(x, torch.Tensor): y = x.to("cuda"); y.__dict__.update(x.__dict__); return y
    if isinstance(x, dict): return {k: move(v) for k, v in x.items()}
    return type(x)(map(move, x)) if type(x) in (list, tuple) else x
def run(kernel, n):
    a = args(n); return U.name_outputs(DOC, C.call({k: v if k.startswith("_") else move(v) for k, v in a.items()}), a["_sym"])
def compare(od, cd):
    R = load("reference_f64")
    for i, n in enumerate(SIZES):
        f, g = f"{od}/out{i}.pt", f"{cd}/out{i}.pt"
        if not (os.path.exists(f) and os.path.exists(g)): continue
        base, cand = torch.load(f), torch.load(g); name = U.f64_reference(DOC); refs = mags = None
        J = lambda x: U.compare_outputs(DOC, x, base, sym=a["_sym"], refs=refs, magnitudes=mags, inputs={k: v for k, v in a.items() if isinstance(v, torch.Tensor)})
        say = lambda r: [f"output {k} breaks the task's contract: " + ", ".join(f"{x}={y:.3g}" if isinstance(y, float) else f"{x}={y}" for x, y in v.items() if x != "ok" and isinstance(y, (int, float, str)))[:260] for k, v in r["outputs"].items() if not v.get("ok")]
        try:
            a = args(n, bool(name))
            if name: refs, mags = R.reference(name, a["_logical"], a["_sym"], None)
            b0 = say(J(base))
        except Exception as e: print("KC " + json.dumps({"compare": i, "skip": 1, "bad": [], "note": [f"the task's own reference cannot judge this size ({type(e).__name__}: {str(e)[:120]}), output not compared"]}), flush=True); continue
        try: bad = say(J(cand))
        except Exception as e: bad = [f"output cannot be compared: {type(e).__name__}: {str(e)[:200]}"]
        own = b0 if bad else []                                   # is the original outside its own contract here too?
        if bad and own and all(k in cand and torch.equal(cand[k].cpu(), base[k].cpu()) for k in base): bad, own = [], ["the original " + own[0] + " (same bits in both)"]
        print("KC " + json.dumps({"compare": i, "bad": bad, "note": own}), flush=True)
if __name__ == "__main__" and sys.argv[1:2] == ["compare"]: compare(*sys.argv[2:4])
