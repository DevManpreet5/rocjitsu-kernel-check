"""lane.py TASK_DIR [CANDIDATE.py ...] [-j N]  : GEAK CPU fast lane (see README.md)
Runs a kernel in AMD's rocJITsu emulator on small and odd sizes and compares it with the installed kernel. Never touches the GPU or TASK_DIR.
Without CANDIDATE files: checks what is in kernel_src/ now.  With files: each one takes the place of the bound source file; N are checked at once.
Exit code 0 PASS, 1 FAIL (do not spend GPU time), 2 UNCLEAR (let the GPU test decide). Emulator times mean nothing and are not shown."""
import concurrent.futures as F, json, os, shutil, subprocess, sys, tempfile, time
H = os.path.dirname(os.path.realpath(__file__)); E = os.environ
if os.path.exists(H + "/lane.env"):
    for l in open(H + "/lane.env"):
        k, _, v = l.strip().partition("=")
        if v and not k.startswith("#"): E.setdefault(k, os.path.expandvars(v))
ROOT = E["KC_ROOT"]; SB = ROOT + "/tmp/sbx"; os.makedirs(SB, exist_ok=True); PY = E.get("KC_PYTHON") or sys.executable
av = sys.argv[1:]; J = int(av[av.index("-j") + 1]) if "-j" in av else 1
if "-j" in av: i = av.index("-j"); del av[i:i + 2]
task = os.path.realpath(av[0]); meta = json.load(open(task + "/meta.json")); bind = meta.get("candidate_bind") or {}
def prepare(src=None):
    """a private copy of the task with both overlays, built by the task's own frozen helper"""
    d = tempfile.mkdtemp(prefix="lane.", dir=SB); t = d + "/task"; shutil.copytree(task, t, ignore=shutil.ignore_patterns("_cand_overlay", "ut_report*", "*.log", "__pycache__", "cold*"), symlinks=False)
    if src: shutil.copyfile(src, f"{t}/{bind['file']}")
    r = subprocess.run([PY, "-c", "import sys, json; sys.path.append(sys.argv[1]); import harness_lib as h; print(*h.build_candidate_overlay(sys.argv[1], json.load(open(sys.argv[1] + '/meta.json'))), sep='\\n')", t], capture_output=True, text=True, cwd=d)
    if r.returncode: shutil.rmtree(d); raise RuntimeError("cannot build the candidate overlay: " + (r.stderr.strip().splitlines() or ["?"])[-1][:300])
    for o in ("baseline_overlay", "_cand_overlay"): open(f"{t}/{o}/lane_leg.py", "w").write("# empty on purpose: the overlay in this folder decides which kernel runs\n")
    return d, t
REAL = {" ".join(f"{k}={v}" for k, v in (c.get("axes") or {}).items()) or c["sig"] for c in json.load(open(task + "/run/ut_cases.json"))["cases"]} if os.path.exists(task + "/run/ut_cases.json") else set()
def real_size_hit(out):
    for l in out.splitlines():
        if l.startswith("  because: "):
            if not l.startswith("  because: size "): return True
            names = [l[16:].split(": ")[0]] + (l.rsplit("(also at ", 1)[1].rstrip(")").split(", ") if "(also at " in l else [])
            if REAL & set(names): return True
    return False
def check(src=None):
    t0 = time.time()
    try: d, t = prepare(src)
    except Exception as e: return 2, f"UNCLEAR: {e}", 0.0
    try:
        env = dict(E, KC_DRIVER=H + "/geak_driver.py", KC_READ=":".join(filter(None, [H, E.get("KC_READ")])), KC_KEYDIRS=t + "/baseline_overlay")
        r = subprocess.run([PY, H + "/checker/check.py", t + "/baseline_overlay/lane_leg.py", t + "/_cand_overlay/lane_leg.py", t, "arch=" + E.get("LANE_ARCH", "gfx950"), "triton=server", "timeout=" + E.get("LANE_TIMEOUT", "300"), "mem=" + E.get("LANE_MEM", "9G"), f"compare={H}/geak_driver.py"] + (["orig_cache=" + SB + "/lane_orig"] if E.get("LANE_CACHE", "1") == "1" else []), capture_output=True, text=True, env=env); E.get("LANE_DEBUG") and print(r.stdout, r.stderr, file=sys.stderr)
        out = r.stdout.replace("lane_leg.py compared with lane_leg.py", os.path.basename(src or bind.get("file", "kernel")) + " compared with the installed kernel") or "UNCLEAR: the checker itself failed: " + r.stderr[-400:]; rc = {("PASS", 0): 0, ("FAIL", 1): 1}.get((r.stdout.split(":")[0], r.returncode), 2)       # text and exit code must agree
    finally: shutil.rmtree(d, ignore_errors=True)
    if rc == 1 and not real_size_hit(out):           # wrong only at odd sizes that the contract allows but the task's list does not hold
        out += "\n  only at sizes that are not in the task's own list of real sizes (the contract allows them). LANE_ODD=gpu sends such kernels to the GPU test instead"
        if E.get("LANE_ODD") == "gpu": rc = 2; out = out.replace("FAIL:", "UNCLEAR:", 1)
    return rc, out.strip(), time.time() - t0
if len(av) == 1:
    rc, out, _ = check(); print("CPU fast lane (rocJITsu emulator, no GPU):", out); sys.exit(rc)
t0 = time.time(); n = [0, 0, 0]
with F.ThreadPoolExecutor(J) as ex:
    jobs = {ex.submit(check, os.path.realpath(c)): c for c in av[1:]}
    for f in F.as_completed(jobs): rc, out, s = f.result(); n[rc] += 1; print(json.dumps({"candidate": jobs[f], "verdict": ("PASS", "FAIL", "UNCLEAR")[rc], "seconds": round(s, 1), "why": [l.strip() for l in out.splitlines()[1:] if l.startswith(("  because", "  unclear", "  only at"))] or out.splitlines()[:1]}), flush=True)
dt = time.time() - t0; print(f"LANE {sum(n)} kernels in {dt:.0f} s ({sum(n) / dt * 60:.1f} per minute): {n[0]} PASS, {n[1]} FAIL, {n[2]} UNCLEAR (the GPU test decides)"); sys.exit(1 if n[1] else 0)
