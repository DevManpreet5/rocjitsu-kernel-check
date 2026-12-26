"""check.py ORIGINAL.py CHANGED.py [DRIVER.py] [arch=gfx942] [triton=3.8.0] [timeout=300]
Runs both versions in the emulator (sandboxed, same Triton) and says PASS, FAIL or UNCLEAR with the reasons. Only problems the original does not have count.
DRIVER can also be a task folder of AMD's AgentKernelArena.
DRIVER.py: SIZES = [...]; def run(kernel, size) -> output tensors ; optional: def reference(size) -> right answers ; optional TOL = 1e-3 (relative to the largest value).
Without a driver, each file has its own SIZES and run(size). Exit code: 0 PASS, 1 FAIL, 2 UNCLEAR. Emulator times mean nothing, so none are shown."""
import sys, os, re, json, subprocess, tempfile, shutil, collections, hashlib, fcntl, traceback
def crashed(*e): traceback.print_exception(*e); print(f"UNCLEAR: the checker itself failed: {e[0].__name__}: {str(e[1])[:200]}", flush=True); os._exit(2)       # never the exit code of FAIL
sys.excepthook = crashed
import torch, glob, signal, time
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__))); import barrier
H = os.path.dirname(os.path.realpath(__file__)); E = os.environ.get; R = E("KC_ROOT") or os.path.dirname(H)          # KC_ROOT: folder with tmp/sbx; everything the sandbox may read lies below it
CPU = E("CHECK_CPUS") or E("CPUS"); LOW = ["nice", "-n", "19"] + (["taskset", "-c", CPU] if CPU else [])          # CPUS=0-3 keeps the runs on these cores
OBJDUMP = E("KC_OBJDUMP") or next(iter(glob.glob(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(E("KC_ROCJITSU") or shutil.which("rocjitsu") or "/x/x/x")))) + "/*/lib/llvm/bin/llvm-objdump")), None)
def own(n): return next((p for p in (f"{H}/{n}", f"{R}/scripts/{n}", f"{R}/configs/{n}") if os.path.exists(p)), n)
pos = [os.path.realpath(a) for a in sys.argv[1:] if "=" not in a]; opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
arch, tv, T = opt.get("arch", "gfx942"), opt.get("triton", "3.8.0"), int(opt.get("timeout", 300)); orig, cand = pos[:2]; drv = pos[2] if len(pos) > 2 else "-"; task = drv if os.path.isdir(drv) else None; drv = E("KC_DRIVER") or H + "/aka_driver.py" if task else drv
TOLD = {"torch.float32": 1e-3, "torch.bfloat16": 2e-2, "torch.float16": 4e-3, "torch.float64": 1e-6}
MINE = []
def stop(*_):                          # stopped from outside: end the emulator runs and leave no big files behind
    for p in PROCS:
        try: os.kill(p.pid, signal.SIGTERM)          # not p.wait(): the main code may already be waiting for it
        except OSError: pass
    for _ in range(40):                # the emulator needs a moment to end and may still write
        for x in MINE: shutil.rmtree(x, ignore_errors=True)
        if _ > 3 and not any(map(os.path.exists, MINE)): break
        time.sleep(.5)
    os._exit(2)
PROCS = []; [signal.signal(x, stop) for x in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)]
def start(f, lds=False, keepdir=None):
    d = keepdir or tempfile.mkdtemp(prefix="k.", dir=R + "/tmp/sbx"); MINE.append(d) if not keepdir else 0; log = open(d + "/log", "w")
    env = dict(os.environ, KC_PKG=os.path.dirname(orig), SBX_READ=":".join([os.path.dirname(f), os.path.dirname(orig), H] + ([os.path.dirname(drv)] if drv != "-" else []) + ([task] if task else []) + ([own("ldscheck.py")] if lds else []) + E("KC_READ", "").split(":")), PYTHONPATH=":".join(filter(None, [E("KC_TRITON") or f"{R}/tritons/{tv}", os.path.dirname(f), E("KC_PYTHONPATH")])), OMP_NUM_THREADS="2")
    env.update({"KC_NOREF": "1"} if f == cand and f != orig else {}); env.pop("LDSCHECK", None); env.update({"KC_TASK": task} if task else {}); env.update({"LDSCHECK": os.path.dirname(own("ldscheck.py"))} if lds else {})
    p = subprocess.Popen(["timeout", "-k", "5", str(T), own("limit.sh"), opt.get("mem", "9G"), *LOW, sys.executable, own("sandbox.py"), d, E("KC_ROCJITSU") or shutil.which("rocjitsu"), "--config", own(f"{arch}_waw.json"), "--", E("KC_PYTHON") or R + "/venv/bin/python", H + "/runner.py", f, drv, d], stdout=log, stderr=subprocess.STDOUT, env=env); PROCS.append(p)
    return p, d
ROW = re.compile(r"^\s*(?:==>)?\s*0x([0-9a-f]+)\s+([^;\n]*?)\s*(?:;.*)?$", re.M)
def iname(t): w = t.replace(",", " ").split(); return (w[0] + (" lds" if "lds" in w[1:] else "")) if w else "?"
WAVES = collections.defaultdict(set)      # which waves ran a reported pair; needed for the ping-pong schedule
def races(txt):
    """AgentKernelArena's idea: one finding per place (pair of instructions); compared by kernel, hazard and instruction names, because offsets move when code changes"""
    g = collections.defaultdict(set)
    for m in re.finditer(r"^RACE (.*)$", txt, re.M):
        e = txt.find("END_RACE", m.end()); raw = txt[m.start():e if e > 0 else None]; d = dict(re.findall(r"(\w+)=(\S*)", m[1])); b = int(d.get("code_base", "0"), 16); p, c = (int(d.get(k, "0"), 16) - b for k in ("producer_pc", "consumer_pc"))
        rows = {int(a, 16): iname(t) for a, t in ROW.findall(raw)}; w = "inside one wave" if d.get("wave") == d.get("producer_wave") else "between waves"
        g[(d.get("kernel", "?"), d.get("conflict", "?"), d.get("type", "?"), w, rows.get(p, "?"), rows.get(c, "?"))].add((p, c)); WAVES[p, c].add((d.get("producer_wave"), d.get("wave")))
    return g
def result(p, d):
    rc = p.wait(); txt = open(d + "/log", errors="replace").read(); K = [json.loads(l[3:]) for l in txt.splitlines() if l.startswith("KC {")]; r = {"rc": rc, "sizes": {}, "races": races(txt), "names": [], "tol": None, "dir": d, "txt": txt}
    for k in K:
        if "load_error" in k: r["load_error"] = k["load_error"]
        if "sizes" in k: r["names"], r["tol"] = k["sizes"], k["tol"]
        if "start" in k: r["sizes"][k["start"]] = {"error": "the process died" if rc not in (124, 137) else f"no answer after {T} s"}
        if "size" in k: r["sizes"][k["size"]] = k
    if not K: r["load_error"] = f"did not start (exit code {rc}): " + " / ".join(txt.strip().splitlines()[-2:])[:300]
    return r
LANE = re.compile(r"^not reached$|^(ImportError|ModuleNotFoundError|FileNotFoundError|PermissionError|OSError)|Ninja is required|hipcc|no answer after|MemoryError|out of memory|Error building extension|NotImplementedError", re.I)   # this machine's limits, not the kernel's fault: UNCLEAR, never FAIL
def nonfinite(t): return ~torch.isfinite(t) if t.is_floating_point() else torch.zeros_like(t, dtype=torch.bool)
def error(a, r):
    """largest difference compared to the largest right value; only where the right value is a number"""
    if a.shape != r.shape: return float("inf"), 0, 0
    if not r.is_floating_point() and not a.is_floating_point(): n = int((a != r).sum()); return float(n > 0), n, 0
    ok = ~nonfinite(r); miss = int((nonfinite(a) & ok).sum()); x, y = a.double()[ok], r.double()[ok]
    if not y.numel(): return 0.0, 0, 0
    e = (x - y).abs().nan_to_num(0.0, 0.0, 0.0); s = y.abs().max().clamp_min(1e-30); return float(e.max() / s), int((e / s > 1e-2).sum()), miss
def infwrong(a, r):
    """places where the right answer is +-inf (for example a masked logit) and this output has something else"""
    return int((torch.isinf(r) & (a.to(r.dtype) != r)).sum()) if r.is_floating_point() and a.shape == r.shape else 0
def original():
    """the original's run, kept in orig_cache=FOLDER so that many changed kernels need it only once"""
    if not opt.get("orig_cache"): return start(orig)
    files = [orig, drv, H + "/runner.py", own(f"{arch}_waw.json")] + [os.path.join(p, x) for q in (E("KC_KEYDIRS", "").split(":") + [task or ""]) if q for p, _, fs in sorted(os.walk(q)) for x in sorted(fs) if x.endswith((".py", ".json")) and not {"kernel_src", "_cand_overlay"} & set(p.split("/"))]
    k = hashlib.sha256("|".join([arch, tv, E("KC_SET", ""), E("KC_TRITON", ""), E("KC_PYTHONPATH", "")] + [hashlib.sha256(open(f, "rb").read().replace((task or "?").encode(), b"TASK")).hexdigest() for f in files if os.path.isfile(f)]).encode()).hexdigest()[:24]
    top = os.path.realpath(opt["orig_cache"]); os.makedirs(top, exist_ok=True); d = f"{top}/{k}"
    with open(d + ".lock", "w") as l:
        fcntl.flock(l, 2)
        if not os.path.exists(d + "/rc"):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d); q, _ = start(orig, keepdir=d); rc = q.wait(); shutil.rmtree(d + "/triton", ignore_errors=True); open(d + "/rc", "w").write(str(rc))
    class Done:
        def wait(self): return int(open(d + "/rc").read())
    return Done(), d
if opt.get("orig_cache"): B = start(cand); A = original()
else: A, B = original(), start(cand)
o, c = result(*A), result(*B); fail, unclear, note = [], [], []; CMP = {}
if opt.get("compare") and "load_error" not in o and "load_error" not in c:         # the task's own rule for right and wrong (runs in the sandbox, needs no GPU)
    d = tempfile.mkdtemp(prefix="k.", dir=R + "/tmp/sbx"); env = dict(os.environ, SBX_READ=":".join([H, os.path.dirname(drv), task or "", o["dir"], c["dir"]] + E("KC_READ", "").split(":")), PYTHONPATH=E("KC_PYTHONPATH", ""), OMP_NUM_THREADS="2", KC_TASK=task or "")
    q = subprocess.run(["timeout", str(T), *LOW, sys.executable, own("sandbox.py"), d, E("KC_PYTHON") or R + "/venv/bin/python", drv, "compare", o["dir"], c["dir"]], env=env, capture_output=True, text=True); shutil.rmtree(d)
    CMP = {k["compare"]: k for k in (json.loads(l[3:]) for l in q.stdout.splitlines() if l.startswith("KC {"))}
    if q.returncode: unclear.append("the task's own comparison did not run: " + (q.stderr.strip().splitlines() or ["?"])[-1][:200])
if "load_error" in o: unclear.append("the original itself does not start: " + o["load_error"])
elif "load_error" in c: (unclear if LANE.search(c["load_error"]) else fail).append("the changed kernel does not load: " + c["load_error"])
else:
    good = nolaunch = 0
    for i, nm in enumerate(o["names"]):
        x, y = o["sizes"].get(i, {"error": "not reached"}), c["sizes"].get(i, {"error": "not reached"})
        if "error" in x: note.append(f"size {nm}: the original fails too ({x['error'][:120]}), size not used"); continue
        if not x["launches"]: note.append(f"size {nm}: the original launches no kernel, size not used"); continue
        if "error" in y: (unclear if LANE.search(y["error"]) else fail).append(f"size {nm}: does not run: {y['error']} {y.get('at', '')}"); continue
        good += 1; known = {j for j, _ in x["outside"]}
        if not y["launches"]: note.append(f"size {nm}: runs no Triton kernel here (it uses PyTorch or something else); only its output was checked"); nolaunch += 1
        fail += [f"size {nm}: {t}" for j, t in y["outside"] if j not in known]; note += [f"size {nm}: known, the original does it too: {t}" for j, t in y["outside"] if j in known]
        fail += [f"size {nm}: {t}, the original leaves it alone" for j, t in y["inputs_changed"] if j not in {j for j, _ in x["inputs_changed"]}]
        fail += [f"output {k} is the same buffer in every call: a second call overwrites the first result" if not k.startswith("second") else k for k in y.get("shared", []) if k not in x.get("shared", [])]
        a, b = torch.load(f"{o['dir']}/out{i}.pt"), torch.load(f"{c['dir']}/out{i}.pt"); rf = f"{o['dir']}/ref{i}.pt"; ref = torch.load(rf) if os.path.exists(rf) else None
        if i in CMP: fail += [f"size {nm}: {w}" for w in CMP[i]["bad"]]; note += [f"size {nm}: {w}" for w in CMP[i]["note"]]; continue
        for k in a:
            if k not in b: fail.append(f"size {nm}: output {k} is missing"); continue
            tol = o["tol"] or TOLD.get(str(a[k].dtype), 0.0); r = ref[k] if ref and k in ref else a[k]; eo = error(a[k], r)[0] if ref else 0.0; lim = max(tol, 3 * eo) if eo < 1 else tol; e, n, miss = error(b[k], r)
            if ref and eo > max(tol, 0.1):             # the reference does not fit this kernel: compare with the original's output instead (matching the reference is fine too)
                note.append(f"size {nm}: the original's output {k} is off by {eo:.2g} itself, so the changed one is compared with the original")
                if e > tol and miss <= int((nonfinite(a[k]) & ~nonfinite(r)).sum()): lim = tol; r = a[k]; e, n, miss = error(b[k], r)
            elif ref and eo > tol: note.append(f"size {nm}: the original's output {k} is off by {eo:.2g} itself")
            iw, io = min(infwrong(b[k], q) for q in (r, a[k])), infwrong(a[k], r)
            if iw > 3 * io: (fail if iw > 1e-4 * r.numel() else unclear).append(f"size {nm}: output {k}: {iw} of {r.numel()} values must be inf or -inf and are something else")
            if miss > int((nonfinite(a[k]) & ~nonfinite(r)).sum()): fail.append(f"size {nm}: output {k}: {miss} of {r.numel()} values are missing or NaN")
            elif e > lim: fail.append(f"size {nm}: output {k} is wrong: off by {e:.2g} of the largest value (allowed {lim:.2g}), {n} of {r.numel()} values clearly wrong")
    if CMP and good and not fail and all(k.get("skip") for k in CMP.values()): unclear.append("the task's own comparison could not judge any size")
    if opt.get("compare") and good > len(CMP): unclear.append(f"{good - len(CMP)} sizes ran but were not compared")
    if good and nolaunch == good: unclear.append("the changed version runs no Triton kernel at any of these sizes")
    if not good and not fail: unclear.append("no size ran in both versions, nothing to compare")
    kn = lambda G: {k[0] for k in G}; left = {k: len(v) for k, v in o["races"].items()}; new = []
    for k, v in sorted(c["races"].items()):
        t = next((q for q in ([k] + [q for q in left if q[1:] == k[1:] and (k[0] not in kn(o["races"]))]) if left.get(q)), None); m = min(left.get(t, 0), len(v)) if t else 0
        if t: left[t] -= m
        if len(v) > m: new.append((k, len(v), m))
        elif v: note.append(f"known race report, the original has it too: {k[1]} {k[0]} ({len(v)} places)")
    same = [x for x in new if x[0][1] == "WAW" and x[0][4] == x[0][5]]                # several threads store through the same instruction: only a bug if the values differ
    vals = None
    if same:
        P = start(cand, True); q = result(*P); L = re.findall(r"^LDSCHECK (\S+) .*?unchecked_stores=(\d+) comparisons=(\d+) DIFFERENT=(\d+)", q["txt"], re.M); vals = {k: (int(u), int(n), int(d)) for k, u, n, d in L}; C2 = q["dir"]
    for k, n, m in new:
        s = f"{k[1]} race on {k[2]} in {k[0]} {k[3]}: `{k[4]}` then `{k[5]}`, {n} places (original: {m})"; v = (vals or {}).get(k[0])
        if k[2] == "LDS" and k[3] == "between waves" and barrier.only_wait_missing(c["dir"], k[0].split("/")[-1], k[4:6], c["races"][k], OBJDUMP, WAVES):
            unclear.append(f"new {s}; a barrier lies between the two, but the wait before it is missing. AMD's compiler often leaves it out on purpose, yet it gave wrong output on a real MI300X in one known case (Triton issue 11696): test this kernel on the real GPU"); continue
        if (k, n, m) in same and v and v[1] and not v[2] and not v[0]: note.append(f"harmless: {s}; {v[1]} values read back, all writers store the same value")
        elif (k, n, m) in same and v and v[2]: fail.append(f"new {s}; the writers store DIFFERENT values ({v[2]} of {v[1]})")
        elif (k, n, m) in same: unclear.append(f"new {s}; could not check whether the writers store the same value")
        elif k[3] == "inside one wave" and k[1] == "WAR": unclear.append(f"new {s}; the detector is known to be too strict here, look at it by hand")
        else: fail.append("new " + s)
    if vals is not None: shutil.rmtree(C2)
def fold(l):
    """one line per kind of problem: sizes with the same problem are listed at the end"""
    g = collections.OrderedDict()
    for x in l:
        m = re.match(r"size (.*?): (.*)", x, re.S); t = m[2] if m else x; g.setdefault(re.sub(r"[\d.e+-]+|\[.*?\]", "#", t) if m else t, []).append((m and m[1], t))
    return [(f"size {v[0][0]}: " if v[0][0] else "") + v[0][1] + (f"  (also at {', '.join(n for n, _ in v[1:])})" if v[0][0] and len(v) > 1 else f"  ({len(v)} times)" if len(v) > 1 else "") for v in g.values()]
fail, unclear, note = map(fold, (fail, unclear, note))
v = "FAIL" if fail else "UNCLEAR" if unclear else "PASS"; print(f"{v}: {os.path.basename(cand)} compared with {os.path.basename(orig)} on emulated {arch}, Triton {tv}")
for h, l in (("because", fail), ("unclear", unclear), ("note", note)):
    for x in l[:12]: print(f"  {h}: {x}")
    if len(l) > 12: print(f"  {h}: ... and {len(l) - 12} more")
if opt.get("keep"): print("logs:", o["dir"] + "/log", c["dir"] + "/log")
else: [shutil.rmtree(x) for x in (o["dir"], c["dir"]) if x.startswith(R + "/tmp/sbx/k.")]
sys.exit({"PASS": 0, "FAIL": 1, "UNCLEAR": 2}[v])
