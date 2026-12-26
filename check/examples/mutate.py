"""mutate.py KERNEL.py OUTDIR : writes changed copies of a real kernel. good_*: harmless changes. bad_*: planted bugs."""
import ast, sys, os, copy
f, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); src = open(f).read(); base = ast.parse(src); made = []
is_tl = lambda n, x: isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == x and isinstance(n.func.value, ast.Name) and n.func.value.id in ("tl", "triton")
jit = lambda t: [n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in n.decorator_list)]
def save(name, t, n):
    if n: open(f"{out}/{name}.py", "w").write("# changed copy: " + name + "\n" + ast.unparse(t)); made.append(f"{name}({n})")
def option(name, key, fn):
    t = copy.deepcopy(base); n = 0; js = {id(x) for j in jit(t) for x in ast.walk(j)}
    for c in ast.walk(t):
        if id(c) in js: continue
        if isinstance(c, ast.Call):
            for k in c.keywords:
                if k.arg == key and isinstance(k.value, ast.Constant) and isinstance(k.value.value, int) and fn(k.value.value) != k.value.value: k.value = ast.Constant(fn(k.value.value)); n += 1
        if isinstance(c, ast.Dict):
            for i, k in enumerate(c.keys):
                if isinstance(k, ast.Constant) and k.value == key and isinstance(c.values[i], ast.Constant) and isinstance(c.values[i].value, int) and fn(c.values[i].value) != c.values[i].value: c.values[i] = ast.Constant(fn(c.values[i].value)); n += 1
    save(name, t, n)
option("good_warps", "num_warps", lambda v: v // 2 if v > 2 else v * 2); option("good_stages", "num_stages", lambda v: 1 if v > 1 else 2)
t = copy.deepcopy(base); save("good_same", t, 1)
t = copy.deepcopy(base); n = 0                                                 # every store loses its mask
for j in jit(t):
    for c in ast.walk(j):
        if is_tl(c, "store"):
            m = [k for k in c.keywords if k.arg == "mask" and not (isinstance(k.value, ast.Constant) and k.value.value is None)]
            if m or len(c.args) > 2: c.keywords = [k for k in c.keywords if k not in m]; c.args = c.args[:2]; n += 1
save("bad_store_mask", t, n)
t = copy.deepcopy(base); n = 0                                                 # the last step of the first loop is skipped
for j in jit(t):
    for c in ast.walk(j):
        if not n and isinstance(c, ast.For) and isinstance(c.iter, ast.Call) and ast.unparse(c.iter.func).endswith("range"):
            a = c.iter.args; i = 0 if len(a) == 1 else 1
            if not isinstance(a[i], ast.Constant): a[i] = ast.BinOp(a[i], ast.Sub(), ast.Constant(1) if len(a) < 3 else a[2]); n += 1
save("bad_last_step", t, n)
t = copy.deepcopy(base); n = 0                                                 # wrong place: the first program id is one too high for programs above 0 .. all tiles shift
for j in jit(t):
    for c in ast.walk(j):
        if not n and isinstance(c, ast.Assign) and is_tl(c.value, "program_id"): c.value = ast.BinOp(c.value, ast.Add(), ast.Constant(1)); n += 1
save("bad_tile_shift", t, n); print(" ".join(made))
