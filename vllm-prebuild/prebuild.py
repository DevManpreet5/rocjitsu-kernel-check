"""prebuild.py - compile Triton kernels for an AMD GPU ahead of time, on a machine without one. Start it with ./prebuild.sh; see README.md.
  build SET CACHE [-j N] [--gpu gfx942] [--for FOLDER] [--limit N]   compile every kernel of the set into CACHE
  move  CACHE [--for FOLDER]                                         after moving CACHE: correct the folder names in it
  check SET CACHE [--limit N]                                        on the GPU machine (or in rocJITsu): load every kernel, fail if one would be compiled"""
import argparse, base64, collections, glob, hashlib, importlib, inspect, json, os, random, select, signal, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/sets")
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("what", choices=("build", "move", "check")); p.add_argument("names", nargs="+")
p.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 2) - 2)); p.add_argument("--gpu", default="gfx942"); p.add_argument("--for", dest="final"); p.add_argument("--limit", type=int); p.add_argument("--timeout", type=float, default=180)
a = p.parse_args(); cache = os.path.abspath(a.names[-1]);
if len(a.names) != (1 if a.what == "move" else 2): p.error(f"{a.what} needs " + ("CACHE" if a.what == "move" else "SET and CACHE"))

def move(final):
    """Triton's __grp__ files hold absolute paths. With a wrong one Triton silently compiles that kernel again."""
    n = 0
    for g in glob.glob(cache + "/*/__grp__*"):
        d = json.load(open(g)); here = os.path.dirname(g); new = {k: f"{final}/{os.path.basename(here)}/{k}" for k in d["child_paths"]}; lost = [k for k in new if not os.path.exists(f"{here}/{k}")]
        if lost: sys.exit(f"{here}: files are missing: {lost}. Copy the cache again.")
        open(g + ".tmp", "w").write(json.dumps(dict(d, child_paths=new))); os.replace(g + ".tmp", g); n += 1
    print(f"{n} entries now point to {final}"); return n
if a.what == "move": sys.exit(0 if move(os.path.abspath(a.final) if a.final else os.path.realpath(cache)) else "no kernels found in " + cache)

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ["PREBUILD"] = a.what
if a.what == "check": tmp = tempfile.TemporaryDirectory(); os.environ["TRITON_CACHE_DIR"] = tmp.name          # Triton builds a small helper at its first contact with the GPU
else: os.environ["TRITON_CACHE_DIR"] = cache
import torch, triton
from triton.runtime import driver, jit
def facts(gpu, S): return {"triton": triton.__version__, "triton folder": os.path.dirname(os.path.realpath(triton.__file__)), "gpu": gpu, "TRITON_DISABLE_LINE_INFO": os.environ.get("TRITON_DISABLE_LINE_INFO", ""), "kernel files": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in S.FILES}}
if a.what == "build":
    class NoGpu:                                   # only says what to compile for; there is nothing to launch on
        def get_current_device(self): return 0
        def get_current_stream(self, d): return 0
        def get_current_target(self): from triton.backends.compiler import GPUTarget; return GPUTarget("hip", a.gpu, 64)
    driver.set_active(NoGpu())
else: gpu = driver.active.get_current_target().arch; os.environ["TRITON_CACHE_DIR"] = cache
J = jit.JITFunction; run0 = J.run; S = importlib.import_module(a.names[0]); jobs = S.jobs(a.gpu if a.what == "build" else gpu); INFO = f"{cache}/prebuilt.{getattr(S, 'BASE', a.names[0])}.json"      # one per set, so several sets can share a cache
if a.what == "check" and not os.path.exists(INFO): sys.exit(f"{INFO} is missing: this set was not built into this cache")

if a.what == "check":                                                                  # ---- check
    from triton import knobs; from triton.compiler import compiler
    was, now = json.load(open(INFO)), facts(gpu, S); bad = [k for k in now if was[k] != now[k]]
    for k in bad: print(f"DIFFERENT {k}: built with {was[k]}, here {now[k]}")
    if bad: print("Triton will not find these kernels" if bad != ["kernel files"] else "Triton compiles a kernel again if its own lines changed or moved; the numbers below say if that happened")
    hit, miss, err = set(), set(), collections.Counter(); knobs.compilation.listener = lambda metadata=None, cache_hit=None, **k: (hit if cache_hit else miss).add(metadata["hash"])
    def no(*x, **k): raise RuntimeError("not in the cache, Triton wanted to compile")
    compiler.ASTSource.make_ir = no
    def load(self, *x, grid, warmup, **k): r = run0(self, *x, grid=grid, warmup=True, **k); r._init_handles(); assert r.module and r.function; return r
    J.run = load; ask = [j for j in jobs if was["limit"] is None or json.dumps(j) in was["jobs"]]; ask = ask[:a.limit]
    for j in ask:
        try: S.launch(j, "cuda")
        except Exception as e: err[f"{type(e).__name__}: {str(e)[:160]}"] += 1
    print(json.dumps({"gpu": gpu, "settings": len(ask), "kernels loaded": len(hit), "compiled": len(miss), "settings failed": sum(err.values()), "why": err.most_common(3)})); sys.exit(bool(miss or err or not hit))

# ---- build. First list the different kernels (many settings share one), then compile them in worker processes
from triton.compiler.compiler import get_cache_key, get_cache_invalidating_env_vars
J.run = lambda self, *x, grid, warmup, **k: run0(self, *x, grid=grid, warmup=True, **k)      # compile only, never launch
if a.final and glob.glob(cache + "/*/__grp__*"): move(cache)                         # a second run into the same cache: read it from here again
t0 = time.time(); real = J._do_compile; seen, todo, cur = {}, {}, [None]; sig = inspect.signature(real)
def only_key(self, *x, **k):
    b = sig.bind(self, *x, **k).arguments
    if b["key"] not in seen: h = get_cache_key(self.ASTSource(self, b["signature"], b["constexprs"], b["attrs"]), self.device_caches[b["device"]][3], b["options"], get_cache_invalidating_env_vars()); seen[b["key"]] = h; todo.setdefault(h, cur[0])
J._do_compile = only_key
for j in jobs: cur[0] = json.dumps(j); S.launch(j, "cpu")
J._do_compile = real; J_ = list(dict.fromkeys(todo.values())); random.Random(7).shuffle(J_); J_ = J_[:a.limit]; n = sum(v in set(J_) for v in todo.values()) if a.limit else len(todo)
print(f"{len(jobs)} settings need {len(todo)} different kernels; building {n} with {a.j} processes", flush=True); os.makedirs(cache, exist_ok=True); live, errors, nxt, done = {}, [], iter(J_), 0
def fresh():                                          # the listing above filled Triton's in-memory cache with nothing: forget it
    import gc
    for o in gc.get_objects():
        if issubclass(type(o), J):
            for c in getattr(o, "device_caches", {}).values(): c[0].clear()
fresh()
def start():
    r, w = os.pipe(); r2, w2 = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(w); os.close(r2); [os.close(f) for k, v in live.items() for f in (k, v[1])]; f = os.fdopen(r)
        for l in f:
            try: S.launch(json.loads(l), "cpu"); z = ""
            except Exception as e: z = f"{type(e).__name__}: {str(e)[:200]}"
            os.write(w2, json.dumps(z).encode() + b"\n")
        os._exit(0)
    os.close(r); os.close(w2); live[r2] = [pid, w, None, 0]; give(r2)
def give(c):
    v = live[c]; v[2] = next(nxt, None); v[3] = time.time()
    if v[2] is None: os.close(v[1]); os.close(c); os.waitpid(v[0], 0); del live[c]
    else: os.write(v[1], v[2].encode() + b"\n")
def lose(c, why): v = live.pop(c); errors.append((v[2], why)); os.kill(v[0], signal.SIGKILL); os.waitpid(v[0], 0); os.close(v[1]); os.close(c); start()
for _ in range(min(a.j, len(J_))): start()
tell = time.time()
while live:
    for c in select.select(list(live), [], [], 1)[0]:
        s = os.read(c, 1 << 16)
        if not s: lose(c, "the worker died"); continue
        done += 1; z = json.loads(s); z and errors.append((live[c][2], z)); give(c)
    for c in [c for c, v in live.items() if time.time() - v[3] > a.timeout]: lose(c, f"no result after {a.timeout:.0f} s")
    if time.time() - tell > 60: tell = time.time(); print(f"  {done} of {len(J_)} settings, {time.time() - t0:.0f} s", flush=True)
folder = lambda h: base64.b32encode(hashlib.sha256(h.encode()).digest()).decode().replace("=", "")      # how Triton names the folder of a kernel
have = sum(bool(glob.glob(f"{cache}/{folder(h)}/*.hsaco")) for h in todo); json.dump({**facts(a.gpu, S), "set": a.names[0], "limit": a.limit, "jobs": J_ if a.limit else [], "kernels": have}, open(INFO, "w"), indent=1)
print(f"{have} kernels in {cache}, {len(errors)} failed, {time.time() - t0:.0f} s"); [print("  FAILED", *e) for e in errors[:5]]
if a.final: move(os.path.abspath(a.final))
sys.exit(bool(errors or have < n))
