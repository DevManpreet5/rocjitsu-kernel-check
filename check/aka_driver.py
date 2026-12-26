"""Driver for a task folder of AMD's AgentKernelArena (KC_TASK=folder): AMD's own inputs and reference, two small sizes, two odd ones and one larger odd one (some kernels use bigger tiles only then)."""
import os, sys
from pathlib import Path
import torch
ws = Path(os.environ["KC_TASK"]); sys.path.insert(0, str(ws)); os.chdir(ws)
from _aka_eval import contract as C, values as V
ct = C.load_contract(); cpu = torch.device("cpu"); var = {n: a for n, a in ct.axes.items() if a["kind"] == "var"}; LIM = int(os.environ.get("KC_MB", "300")) << 20; mt = torch.empty
def nbytes(case):
    s = ct.symbols(case); t = 0
    for d in list(ct.inputs.values()) + list(ct.outputs.values()):
        if d.get("kind", "tensor") == "tensor":
            n = mt(0, dtype=V._dtype(d["dtype"])).element_size()
            for x in ct.shape(d, s): n *= x
            t += n
    return t
def fit(a, v): m = a.get("multiple_of", 1); v = max(a["min"], min(a["max"], v)); return max(a["min"], v - v % m)
byb = sorted(ct.cases, key=nbytes); CASES, SIZES, _in = {}, [], {}
for c in byb[:2] + [C.Case(f"odd{i}", {n: fit(a, v[j % 5]) for j, (n, a) in enumerate(var.items())}, byb[0].scalars, (), byb[0].seeds) for i, v in enumerate(((17, 33, 5, 9, 3), (131, 77, 43, 19, 23), (1037, 523, 131, 67, 29)))]:
    if c.axes not in [x.axes for x in CASES.values()] and (nbytes(c) <= 2 * LIM and nbytes(c) - nbytes(byb[0]) <= LIM // 4 if c.case_id == "odd2" else nbytes(c) <= LIM):          # the larger odd size: only what it adds counts, a fixed KV cache does not
        n = " ".join(f"{k}={c.axes[k]}" for k in var) or c.case_id
        try: _in[n] = V.make_inputs(ct, c, c.seeds[0], cpu)          # sizes that AMD's own input generator refuses are left out
        except Exception: continue
        CASES[n] = c; SIZES.append(n)
def run(kernel, n):
    c = CASES[n]; s = ct.symbols(c); kin = {k: v.clone().to("cuda") if isinstance(v, torch.Tensor) else v for k, v in _in[n].kernel.items()}
    out = {k: torch.empty(ct.shape(d, s), dtype=V._dtype(d["dtype"]), device="cuda") for k, d in ct.outputs.items()}; kernel.run(**kin, **out); return {**out, **{k: kin[k] for k in ct.mutable if k in kin}}
def reference(n): r = V.reference_outputs(ct, _in[n].logical); return {k: v for k, v in r.items() if isinstance(v, torch.Tensor)}
